"""Shot detection, multi-person ArcFace identity lock, and per-shot same-source keyframe anchor swapper.

Zero extra pip dependencies and zero GPU VRAM usage:
- Shot detection runs in <1 ms/frame on CPU via HSV histogram + LAB tint + downscaled structural L1 diff.
- ONNX models (RetinaFace 10G, ArcFace W600K R50, HyperSwap 1a 256, GPEN-BFR 512, BiSeNet ResNet-34)
  run strictly on CPU using:
    1) Python `onnxruntime` (CPUExecutionProvider) if installed in the active environment;
    2) Zero-dependency ctypes bindings to a local `onnxruntime.dll` (ORT C API v17, CPUExecutionProvider);
    3) `cv2.dnn.readNetFromONNX` fallback for OpenCV-compatible models (RetinaFace, ArcFace, BiSeNet).
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np


_COMFY_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_MODEL_DIRS = (
    _COMFY_ROOT / "models" / "facefusion",
    _COMFY_ROOT / "models" / "face_parsing",
    _COMFY_ROOT / "models" / "onnx",
    _COMFY_ROOT.parent.parent / "vswap" / "models" / "facefusion",
)
_DEFAULT_ORT_DLL_CANDIDATES = (
    _COMFY_ROOT / "models" / "onnx" / "onnxruntime.dll",
    _COMFY_ROOT.parent.parent / "vswap" / "env" / "facefusion" / "Lib" / "site-packages" / "onnxruntime" / "capi" / "onnxruntime.dll",
)

# Verified canonical 5-point alignment templates (normalized [0, 1]) from FaceFusion / vswap
TEMPLATE_ARCFACE_112_V2 = np.array(
    [
        [0.34191607, 0.46157411],
        [0.65653393, 0.45983393],
        [0.50022500, 0.64050536],
        [0.37097589, 0.82469196],
        [0.63151696, 0.82325089],
    ],
    dtype=np.float32,
)

TEMPLATE_ARCFACE_128 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
)

TEMPLATE_FFHQ_512 = np.array(
    [
        [0.37691676, 0.46864664],
        [0.62285697, 0.46912813],
        [0.50123859, 0.61331904],
        [0.39308822, 0.72541100],
        [0.61150205, 0.72490465],
    ],
    dtype=np.float32,
)

# Verified yakhyo BiSeNet ResNet-34 (CelebAMask-HQ 19-class) class layout:
# 0:bg, 1:skin, 2:l_brow, 3:r_brow, 4:l_eye, 5:r_eye, 6:eye_g,
# 7:l_ear, 8:r_ear, 9:ear_r, 10:nose, 11:mouth, 12:u_lip, 13:l_lip,
# 14:neck, 15:neck_l, 16:cloth, 17:hair, 18:hat
BISENET_FACE_FG = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
BISENET_KEEPOUT = (7, 8, 9, 14, 15, 16, 17, 18)
BISENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
BISENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# =============================================================================
# Data structures
# =============================================================================


@dataclass
class ShotSegment:
    shot_index: int
    start: int          # inclusive frame index
    end: int            # exclusive frame index
    has_target: bool    # True if target person appears in this shot
    anchor_frame: int   # best frontal/sharp/unobstructed frame index within [start, end), or -1
    valid_frames: int   # number of frames in this shot with target person


# =============================================================================
# Model discovery & zero-VRAM CPU ONNX runtime (Python ORT -> ctypes ORT -> cv2.dnn)
# =============================================================================


def find_model_file(env_var: str, filename: str) -> Path | None:
    candidates: list[Path] = []
    env_val = os.environ.get(env_var)
    if env_val:
        candidates.append(Path(env_val))
    for base in _DEFAULT_MODEL_DIRS:
        candidates.append(base / filename)
    for p in candidates:
        if p.is_file():
            return p
    return None


def _find_ort_dll() -> Path | None:
    env_val = os.environ.get("WAN_ANIMATE_ORT_DLL")
    candidates: list[Path] = []
    if env_val:
        candidates.append(Path(env_val))
    candidates.extend(_DEFAULT_ORT_DLL_CANDIDATES)
    for p in candidates:
        if p.is_file():
            return p
    return None


class _OrtCapiRuntime:
    """Minimal zero-dependency ctypes binding to ONNX Runtime C API (CPUExecutionProvider, 0 VRAM)."""

    _ORT_TENSOR_ELEMENT_DATA_TYPE_TO_NP = {
        1: np.float32,
        2: np.uint8,
        3: np.int8,
        4: np.uint16,
        5: np.int16,
        6: np.int32,
        7: np.int64,
        9: np.bool_,
        10: np.float16,
        11: np.float64,
    }
    _NP_TO_ORT_TENSOR_ELEMENT_DATA_TYPE = {
        np.dtype(np.float32): 1,
        np.dtype(np.uint8): 2,
        np.dtype(np.int8): 3,
        np.dtype(np.uint16): 4,
        np.dtype(np.int16): 5,
        np.dtype(np.int32): 6,
        np.dtype(np.int64): 7,
        np.dtype(np.bool_): 9,
        np.dtype(np.float16): 10,
        np.dtype(np.float64): 11,
    }

    def __init__(self, dll_path: Path):
        self.dll_path = dll_path
        self._lib = ctypes.CDLL(str(dll_path))

        class _OrtApiBase(ctypes.Structure):
            _fields_ = [
                ("GetApi", ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint32)),
                ("GetVersionString", ctypes.CFUNCTYPE(ctypes.c_char_p)),
            ]

        self._lib.OrtGetApiBase.restype = ctypes.POINTER(_OrtApiBase)
        base = self._lib.OrtGetApiBase().contents
        self.version = base.GetVersionString().decode("utf-8", "replace")

        api_ptr = None
        for ver in (17, 16, 14, 12, 10, 8, 1):
            api_ptr = base.GetApi(ver)
            if api_ptr:
                self.api_version = ver
                break
        if not api_ptr:
            raise RuntimeError(f"Failed to acquire OrtApi table from {dll_path}")

        fn_table = ctypes.cast(api_ptr, ctypes.POINTER(ctypes.c_void_p))

        def _fn(idx: int, restype, *argtypes):
            return ctypes.CFUNCTYPE(restype, *argtypes)(fn_table[idx])

        c_vp = ctypes.c_void_p
        c_vp_p = ctypes.POINTER(c_vp)
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_sz = ctypes.c_size_t
        c_cp = ctypes.c_char_p
        c_path = ctypes.c_wchar_p if os.name == "nt" else ctypes.c_char_p

        # Frozen ORT v1 C API vtable indices (append-only since ORT 1.0)
        self._GetErrorMessage = _fn(2, c_cp, c_vp)
        self._CreateEnv = _fn(3, c_vp, c_i32, c_cp, c_vp_p)
        self._CreateSession = _fn(7, c_vp, c_vp, c_path, c_vp, c_vp_p)
        self._Run = _fn(
            9, c_vp, c_vp, c_vp, ctypes.POINTER(c_cp), c_vp_p, c_sz, ctypes.POINTER(c_cp), c_sz, c_vp_p
        )
        self._CreateSessionOptions = _fn(10, c_vp, c_vp_p)
        self._SetSessionGraphOptLevel = _fn(23, c_vp, c_vp, c_i32)
        self._SetIntraOpNumThreads = _fn(24, c_vp, c_vp, c_i32)
        self._SetInterOpNumThreads = _fn(25, c_vp, c_vp, c_i32)
        self._SessionGetInputCount = _fn(30, c_vp, c_vp, ctypes.POINTER(c_sz))
        self._SessionGetOutputCount = _fn(31, c_vp, c_vp, ctypes.POINTER(c_sz))
        self._SessionGetInputName = _fn(36, c_vp, c_vp, c_sz, c_vp, c_vp_p)
        self._SessionGetOutputName = _fn(37, c_vp, c_vp, c_sz, c_vp, c_vp_p)
        self._CreateTensorWithData = _fn(
            49, c_vp, c_vp, c_vp, c_sz, ctypes.POINTER(c_i64), c_sz, c_i32, c_vp_p
        )
        self._GetTensorMutableData = _fn(51, c_vp, c_vp, c_vp_p)
        self._GetTensorElementType = _fn(60, c_vp, c_vp, ctypes.POINTER(c_i32))
        self._GetDimensionsCount = _fn(61, c_vp, c_vp, ctypes.POINTER(c_sz))
        self._GetDimensions = _fn(62, c_vp, c_vp, ctypes.POINTER(c_i64), c_sz)
        self._GetTensorTypeAndShape = _fn(65, c_vp, c_vp, c_vp_p)
        self._CreateCpuMemoryInfo = _fn(69, c_vp, c_i32, c_i32, c_vp_p)
        self._AllocatorFree = _fn(76, c_vp, c_vp, c_vp)
        self._GetAllocatorWithDefaultOptions = _fn(78, c_vp, c_vp_p)
        self._ReleaseEnv = _fn(92, None, c_vp)
        self._ReleaseStatus = _fn(93, None, c_vp)
        self._ReleaseMemoryInfo = _fn(94, None, c_vp)
        self._ReleaseSession = _fn(95, None, c_vp)
        self._ReleaseValue = _fn(96, None, c_vp)
        self._ReleaseTensorTypeAndShapeInfo = _fn(99, None, c_vp)
        self._ReleaseSessionOptions = _fn(100, None, c_vp)

        self._env = c_vp()
        # Severity 3 = ORT_LOGGING_LEVEL_ERROR (suppresses benign initializer warnings)
        self._check(self._CreateEnv(3, b"wan_animate_shot_id", ctypes.byref(self._env)))
        self._mem_info = c_vp()
        # OrtArenaAllocator=1, OrtMemTypeDefault=0
        self._check(self._CreateCpuMemoryInfo(1, 0, ctypes.byref(self._mem_info)))
        self._alloc = c_vp()
        self._check(self._GetAllocatorWithDefaultOptions(ctypes.byref(self._alloc)))

    def _check(self, status: int | None) -> None:
        if status:
            msg_b = self._GetErrorMessage(status)
            msg = msg_b.decode("utf-8", "replace") if msg_b else "unknown ORT error"
            self._ReleaseStatus(status)
            raise RuntimeError(f"ONNX Runtime C-API error: {msg}")

    def create_session(self, model_path: Path, intra_threads: int) -> "_OrtCapiSession":
        opts = ctypes.c_void_p()
        self._check(self._CreateSessionOptions(ctypes.byref(opts)))
        try:
            self._check(self._SetSessionGraphOptLevel(opts, 99))  # ORT_ENABLE_ALL
            self._check(self._SetIntraOpNumThreads(opts, max(1, int(intra_threads))))
            self._check(self._SetInterOpNumThreads(opts, 1))
            sess = ctypes.c_void_p()
            path_arg = str(model_path) if os.name == "nt" else str(model_path).encode("utf-8")
            self._check(self._CreateSession(self._env, path_arg, opts, ctypes.byref(sess)))
        finally:
            self._ReleaseSessionOptions(opts)
        return _OrtCapiSession(self, sess)


class _OrtCapiSession:
    """Thread-safe wrapper around a single OrtSession executing on CPU."""

    def __init__(self, rt: _OrtCapiRuntime, session_ptr: ctypes.c_void_p):
        self._rt = rt
        self._sess = session_ptr
        self._lock = threading.Lock()
        self.input_names = self._query_names(is_input=True)
        self.output_names = self._query_names(is_input=False)

    def _query_names(self, is_input: bool) -> list[str]:
        cnt = ctypes.c_size_t()
        if is_input:
            self._rt._check(self._rt._SessionGetInputCount(self._sess, ctypes.byref(cnt)))
        else:
            self._rt._check(self._rt._SessionGetOutputCount(self._sess, ctypes.byref(cnt)))
        names: list[str] = []
        for idx in range(cnt.value):
            p = ctypes.c_void_p()
            if is_input:
                self._rt._check(self._rt._SessionGetInputName(self._sess, idx, self._rt._alloc, ctypes.byref(p)))
            else:
                self._rt._check(self._rt._SessionGetOutputName(self._sess, idx, self._rt._alloc, ctypes.byref(p)))
            try:
                raw = ctypes.cast(p, ctypes.c_char_p).value
                names.append(raw.decode("utf-8", "replace") if raw else "")
            finally:
                self._rt._AllocatorFree(self._rt._alloc, p)
        return names

    def run(self, feed_dict: dict[str, np.ndarray], output_names: Sequence[str] | None = None) -> list[np.ndarray]:
        rt = self._rt
        req_outputs = list(output_names) if output_names is not None else list(self.output_names)

        in_names_b = [k.encode("utf-8") for k in feed_dict.keys()]
        in_name_arr = (ctypes.c_char_p * len(in_names_b))(*in_names_b)
        in_vals = (ctypes.c_void_p * len(in_names_b))()

        out_names_b = [k.encode("utf-8") for k in req_outputs]
        out_name_arr = (ctypes.c_char_p * len(out_names_b))(*out_names_b)
        out_vals = (ctypes.c_void_p * len(out_names_b))()

        keep_bufs: list[np.ndarray] = []
        created_in = 0
        try:
            for idx, arr in enumerate(feed_dict.values()):
                arr_c = np.ascontiguousarray(arr)
                ort_dtype = rt._NP_TO_ORT_TENSOR_ELEMENT_DATA_TYPE.get(arr_c.dtype)
                if ort_dtype is None:
                    arr_c = np.ascontiguousarray(arr_c, dtype=np.float32)
                    ort_dtype = 1
                keep_bufs.append(arr_c)
                dims = (ctypes.c_int64 * arr_c.ndim)(*arr_c.shape)
                val = ctypes.c_void_p()
                rt._check(
                    rt._CreateTensorWithData(
                        rt._mem_info,
                        ctypes.c_void_p(arr_c.ctypes.data),
                        ctypes.c_size_t(arr_c.nbytes),
                        dims,
                        ctypes.c_size_t(arr_c.ndim),
                        ctypes.c_int32(ort_dtype),
                        ctypes.byref(val),
                    )
                )
                in_vals[idx] = val
                created_in += 1

            with self._lock:
                rt._check(
                    rt._Run(
                        self._sess,
                        None,
                        in_name_arr,
                        in_vals,
                        ctypes.c_size_t(len(in_names_b)),
                        out_name_arr,
                        ctypes.c_size_t(len(out_names_b)),
                        out_vals,
                    )
                )

            results: list[np.ndarray] = []
            for idx in range(len(out_names_b)):
                ov = out_vals[idx]
                info = ctypes.c_void_p()
                rt._check(rt._GetTensorTypeAndShape(ov, ctypes.byref(info)))
                try:
                    ndim = ctypes.c_size_t()
                    rt._check(rt._GetDimensionsCount(info, ctypes.byref(ndim)))
                    dims = (ctypes.c_int64 * ndim.value)()
                    rt._check(rt._GetDimensions(info, dims, ndim.value))
                    shape = tuple(int(dims[d]) for d in range(ndim.value))
                    etype = ctypes.c_int32()
                    rt._check(rt._GetTensorElementType(info, ctypes.byref(etype)))
                finally:
                    rt._ReleaseTensorTypeAndShapeInfo(info)

                data_ptr = ctypes.c_void_p()
                rt._check(rt._GetTensorMutableData(ov, ctypes.byref(data_ptr)))
                np_dt = rt._ORT_TENSOR_ELEMENT_DATA_TYPE_TO_NP.get(etype.value, np.float32)
                n_elems = int(np.prod(shape)) if shape else 1
                nbytes = n_elems * np.dtype(np_dt).itemsize
                if nbytes == 0:
                    arr_out = np.empty(shape, dtype=np_dt)
                else:
                    buf = (ctypes.c_ubyte * nbytes).from_address(int(data_ptr.value))
                    arr_out = np.frombuffer(buf, dtype=np_dt).reshape(shape).copy()
                results.append(arr_out)
            return results
        finally:
            for idx in range(len(out_names_b)):
                if out_vals[idx]:
                    rt._ReleaseValue(out_vals[idx])
            for idx in range(created_in):
                if in_vals[idx]:
                    rt._ReleaseValue(in_vals[idx])


class _PythonOrtSession:
    """Thin thread-safe adapter over official Python onnxruntime.InferenceSession (CPU only)."""

    def __init__(self, sess):
        self._sess = sess
        self._lock = threading.Lock()
        self.input_names = [i.name for i in sess.get_inputs()]
        self.output_names = [o.name for o in sess.get_outputs()]

    def run(self, feed_dict: dict[str, np.ndarray], output_names: Sequence[str] | None = None) -> list[np.ndarray]:
        req = list(output_names) if output_names is not None else list(self.output_names)
        with self._lock:
            return list(self._sess.run(req, feed_dict))


class _Cv2DnnSession:
    """Thread-safe fallback adapter using cv2.dnn.Net (CPU only) when ORT is unavailable."""

    def __init__(self, net: cv2.dnn.Net):
        self._net = net
        self._lock = threading.Lock()
        self.output_names = list(net.getUnconnectedOutLayersNames())

    def run(self, feed_dict: dict[str, np.ndarray], output_names: Sequence[str] | None = None) -> list[np.ndarray]:
        with self._lock:
            if len(feed_dict) == 1:
                arr = next(iter(feed_dict.values()))
                self._net.setInput(np.ascontiguousarray(arr, dtype=np.float32))
            else:
                for k, arr in feed_dict.items():
                    self._net.setInput(np.ascontiguousarray(arr, dtype=np.float32), k)

            req = list(output_names) if output_names is not None else list(self.output_names)
            if len(req) == 1 and len(self.output_names) > 1 and req[0] == self.output_names[0]:
                # OpenCV 5 ENGINE_NEW requires forward() without arg or all output names
                return [self._net.forward()]
            if len(req) == 1 and len(self.output_names) == 1:
                return [self._net.forward()]
            outs = self._net.forward(req)
            return list(outs) if isinstance(outs, (list, tuple)) else [outs]


_CACHE_LOCK = threading.Lock()
_ORT_CAPI_SINGLETON: _OrtCapiRuntime | None = None
_ORT_CAPI_INIT_ATTEMPTED = False
_SESSION_CACHE: dict[str, Any] = {}


def _get_ort_capi_runtime() -> _OrtCapiRuntime | None:
    global _ORT_CAPI_SINGLETON, _ORT_CAPI_INIT_ATTEMPTED
    if _ORT_CAPI_INIT_ATTEMPTED:
        return _ORT_CAPI_SINGLETON
    _ORT_CAPI_INIT_ATTEMPTED = True
    dll_path = _find_ort_dll()
    if dll_path is None:
        return None
    try:
        _ORT_CAPI_SINGLETON = _OrtCapiRuntime(dll_path)
        logging.info(
            "shot_identity: loaded local ONNX Runtime C-API v%s (%s, CPU-only / 0 VRAM)",
            _ORT_CAPI_SINGLETON.version,
            dll_path,
        )
    except Exception as exc:
        logging.warning("shot_identity: failed to initialize ONNX Runtime C-API from %s (%s)", dll_path, exc)
        _ORT_CAPI_SINGLETON = None
    return _ORT_CAPI_SINGLETON


def get_cached_onnx_session(
    env_var: str,
    filename: str,
    allow_cv2_fallback: bool = True,
    prefer_cv2: bool = False,
) -> Any | None:
    """Load and cache a thread-safe CPU ONNX runner for `filename` (0 VRAM).

    When `prefer_cv2=True` (used for RetinaFace, ArcFace, BiSeNet), tries `cv2.dnn` first so
    those models do not spawn extra spinning ORT thread pools that contend with HyperSwap/GPEN.
    """
    model_path = find_model_file(env_var, filename)
    if model_path is None:
        return None
    key = str(model_path.resolve())
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        # Cap ORT intra-op threads to <=4 (half logical cores) so multiple cached sessions
        # never oversubscribe spin-wait pools on multi-core CPUs.
        threads = max(2, min(4, (os.cpu_count() or 4) // 2))

        if prefer_cv2 and allow_cv2_fallback:
            try:
                net = cv2.dnn.readNetFromONNX(key)
                sess = _Cv2DnnSession(net)
                _SESSION_CACHE[key] = sess
                logging.info("shot_identity: loaded %s via cv2.dnn (CPU)", filename)
                return sess
            except Exception as exc:
                logging.warning("shot_identity: cv2.dnn failed for %s (%s); trying ORT", filename, exc)

        # Tier 1: Python onnxruntime if installed in current environment
        try:
            import onnxruntime as ort  # type: ignore

            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            sess = _PythonOrtSession(ort.InferenceSession(key, sess_options=so, providers=["CPUExecutionProvider"]))
            _SESSION_CACHE[key] = sess
            logging.info("shot_identity: loaded %s via Python onnxruntime (CPU, %d threads)", filename, threads)
            return sess
        except ImportError:
            pass
        except Exception as exc:
            logging.warning("shot_identity: Python onnxruntime failed for %s (%s)", filename, exc)

        # Tier 2: Zero-dependency ctypes ORT C-API on local onnxruntime.dll
        rt = _get_ort_capi_runtime()
        if rt is not None:
            try:
                sess = rt.create_session(model_path, intra_threads=threads)
                _SESSION_CACHE[key] = sess
                logging.info("shot_identity: loaded %s via ORT C-API (CPU, %d threads)", filename, threads)
                return sess
            except Exception as exc:
                logging.warning("shot_identity: ORT C-API failed for %s (%s)", filename, exc)

        # Tier 3: OpenCV cv2.dnn fallback
        if allow_cv2_fallback and not prefer_cv2:
            try:
                net = cv2.dnn.readNetFromONNX(key)
                sess = _Cv2DnnSession(net)
                _SESSION_CACHE[key] = sess
                logging.info("shot_identity: loaded %s via cv2.dnn fallback (CPU)", filename)
                return sess
            except Exception as exc:
                logging.warning("shot_identity: cv2.dnn failed for %s (%s)", filename, exc)

        return None


# =============================================================================
# Shot & major lighting/appearance change detector
# =============================================================================


def _compute_shot_features(frame_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute lightweight per-frame features (<0.3 ms/frame even at 1080p):
    - hs_hist: 16x8 normalized 2D Hue-Saturation histogram
    - v_hist: 16-bin normalized Value histogram
    - gray_small: 64x36 float32 luminance image in [0, 1]
    - lab_mean: 3-element float32 mean CIE-LAB color vector
    """
    h, w = frame_rgb.shape[:2]
    step_y = max(1, h // 72)
    step_x = max(1, w // 128)
    sub = frame_rgb[::step_y, ::step_x]
    small_rgb = cv2.resize(sub, (64, 36), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    hs_hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
    hs_sum = float(hs_hist.sum())
    if hs_sum > 0:
        hs_hist /= hs_sum

    v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).astype(np.float32)
    v_sum = float(v_hist.sum())
    if v_sum > 0:
        v_hist /= v_sum

    gray_small = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_mean = lab.reshape(-1, 3).mean(axis=0)
    return hs_hist, v_hist, gray_small, lab_mean


def _hist_bhatt(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(max(0.0, min(1.0, cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))))


def detect_shots(
    frames_rgb: Iterable[np.ndarray],
    cut_threshold: float = 0.42,
    min_shot_frames: int = 6,
) -> list[tuple[int, int]]:
    """Fast CPU (<1 ms/frame) shot boundary & major lighting/appearance change detector.

    Accepts any sequence or single-pass streaming iterable of RGB uint8 frames so
    long videos can be scanned with O(1) frame RAM.

    Detects:
      1. Hard camera cuts via combined HSV Bhattacharyya distance, 64x36 grayscale L1 diff,
         and LAB color-temperature shift.
      2. Gradual major lighting / costume shifts relative to the shot's anchor histogram.
      3. Debounces 1-2 frame flash glitches and enforces `min_shot_frames`.

    Returns contiguous `(start, end)` intervals covering `[0, num_frames)`.
    """
    min_len = max(1, int(min_shot_frames))
    thresh = float(cut_threshold)

    hs_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    gray_list: list[np.ndarray] = []
    lab_list: list[np.ndarray] = []

    for f in frames_rgb:
        hs, vh, gr, lm = _compute_shot_features(f)
        hs_list.append(hs)
        v_list.append(vh)
        gray_list.append(gr)
        lab_list.append(lm)

    n = len(hs_list)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]

    def _pair_dist(i: int, j: int) -> float:
        d_hs = _hist_bhatt(hs_list[i], hs_list[j])
        d_v = _hist_bhatt(v_list[i], v_list[j])
        d_hist = 0.72 * d_hs + 0.28 * d_v
        d_l1 = float(np.mean(np.abs(gray_list[i] - gray_list[j])))
        d_lab = min(1.0, float(np.linalg.norm(lab_list[i] - lab_list[j])) / 58.0)
        return max(d_hist, 0.55 * d_hist + 0.85 * d_l1 + 0.28 * d_lab)

    def _drift_dist(anchor_hs: np.ndarray, anchor_v: np.ndarray, anchor_lab: np.ndarray, i: int) -> float:
        d_hs = _hist_bhatt(anchor_hs, hs_list[i])
        d_v = _hist_bhatt(anchor_v, v_list[i])
        d_hist = 0.72 * d_hs + 0.28 * d_v
        d_lab = min(1.0, float(np.linalg.norm(lab_list[i] - anchor_lab)) / 52.0)
        return max(d_hist, 0.65 * d_hist + 0.45 * d_lab)

    # Pass 1: find candidate hard cuts & major gradual lighting/appearance drift cuts
    boundaries: list[int] = [0]
    shot_start = 0
    anchor_hs = hs_list[0].copy()
    anchor_v = v_list[0].copy()
    anchor_lab = lab_list[0].copy()
    gradual_thresh = max(thresh * 1.28, 0.54)

    for i in range(1, n):
        d_adj = _pair_dist(i - 1, i)
        is_hard_cut = d_adj >= thresh

        is_drift_cut = False
        if not is_hard_cut and (i - shot_start) >= max(min_len, 8):
            d_drift = _drift_dist(anchor_hs, anchor_v, anchor_lab, i)
            if d_drift >= gradual_thresh:
                is_drift_cut = True

        if is_hard_cut or is_drift_cut:
            boundaries.append(i)
            shot_start = i
            anchor_hs = hs_list[i].copy()
            anchor_v = v_list[i].copy()
            anchor_lab = lab_list[i].copy()
        elif (i - shot_start) <= 2:
            # Stabilize shot anchor over first 3 frames
            k = float(i - shot_start + 1)
            anchor_hs = ((k - 1.0) * anchor_hs + hs_list[i]) / k
            anchor_v = ((k - 1.0) * anchor_v + v_list[i]) / k
            anchor_lab = ((k - 1.0) * anchor_lab + lab_list[i]) / k

    boundaries.append(n)
    segs: list[tuple[int, int]] = [(boundaries[k], boundaries[k + 1]) for k in range(len(boundaries) - 1)]

    # Pass 2: absorb 1-2 frame flash glitches whose flanking frames belong to the same shot
    merged = True
    while merged and len(segs) >= 3:
        merged = False
        for idx in range(1, len(segs) - 1):
            s, e = segs[idx]
            if (e - s) < 3:
                prev_end = segs[idx - 1][1] - 1
                next_start = segs[idx + 1][0]
                if _pair_dist(prev_end, next_start) < thresh * 0.92:
                    segs[idx - 1] = (segs[idx - 1][0], segs[idx + 1][1])
                    del segs[idx : idx + 2]
                    merged = True
                    break

    # Pass 3: debounce any remaining short shards (< min_shot_frames) into closest neighbor
    if n < min_len:
        return [(0, n)]

    def _seg_mean_hs(seg: tuple[int, int]) -> np.ndarray:
        s, e = seg
        return np.mean(hs_list[s:e], axis=0).astype(np.float32)

    while len(segs) > 1:
        short_idx = -1
        short_len = min_len
        for idx, (s, e) in enumerate(segs):
            if (e - s) < short_len:
                short_len = e - s
                short_idx = idx
        if short_idx < 0:
            break

        cur_hs = _seg_mean_hs(segs[short_idx])
        if short_idx == 0:
            segs[1] = (segs[0][0], segs[1][1])
            del segs[0]
        elif short_idx == len(segs) - 1:
            segs[-2] = (segs[-2][0], segs[-1][1])
            del segs[-1]
        else:
            d_prev = _hist_bhatt(cur_hs, _seg_mean_hs(segs[short_idx - 1]))
            d_next = _hist_bhatt(cur_hs, _seg_mean_hs(segs[short_idx + 1]))
            if d_prev <= d_next:
                segs[short_idx - 1] = (segs[short_idx - 1][0], segs[short_idx][1])
                del segs[short_idx]
            else:
                segs[short_idx + 1] = (segs[short_idx][0], segs[short_idx + 1][1])
                del segs[short_idx]

    return segs


# =============================================================================
# 5-point facial landmarks (DWPose 68-pt / body fallback + RetinaFace 10G)
# =============================================================================


def _kp_xy(kp: Any, w: int, h: int) -> tuple[float, float] | None:
    if kp is None:
        return None
    x, y = float(kp.x), float(kp.y)
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return x * w, y * h
    return x, y


def extract_face_box_from_pose(pose: Any, w: int, h: int) -> tuple[float, float, float, float] | None:
    """Extract tight `(x1, y1, x2, y2)` face box from a DWPose `PoseResult`."""
    if pose is None:
        return None
    pts = []
    if getattr(pose, "face", None):
        for kp in pose.face:
            xy = _kp_xy(kp, w, h)
            if xy is not None:
                pts.append(xy)
    if len(pts) >= 8:
        arr = np.asarray(pts, dtype=np.float32)
        x1, y1 = float(arr[:, 0].min()), float(arr[:, 1].min())
        x2, y2 = float(arr[:, 0].max()), float(arr[:, 1].max())
        if (x2 - x1) >= 8.0 and (y2 - y1) >= 8.0:
            return x1, y1, x2, y2

    body = pose.body.keypoints if getattr(pose, "body", None) else []
    head_pts = []
    for idx in (0, 14, 15, 16, 17):
        if idx < len(body):
            xy = _kp_xy(body[idx], w, h)
            if xy is not None:
                head_pts.append(xy)
    if len(head_pts) >= 2:
        arr = np.asarray(head_pts, dtype=np.float32)
        cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        span = max(
            float(arr[:, 0].max() - arr[:, 0].min()),
            float(arr[:, 1].max() - arr[:, 1].min()),
            min(w, h) * 0.08,
        )
        r = span * 0.85
        return cx - r, cy - r * 0.9, cx + r, cy + r * 1.1
    return None


def extract_lm5_from_pose(pose: Any, w: int, h: int) -> np.ndarray | None:
    """Extract `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]` (5x2 float32) from DWPose.

    Uses 68-pt `pose.face` (eyes 36..41 / 42..47 mean, nose 30, mouth 48 / 54), with fallback
    to COCO/OpenPose body eyes (14, 15) + nose (0) when `pose.face` is missing.
    """
    if pose is None:
        return None

    face = getattr(pose, "face", None)
    if face and len(face) >= 55:

        def _avg(indices) -> np.ndarray | None:
            pts = [_kp_xy(face[k], w, h) for k in indices]
            pts = [p for p in pts if p is not None]
            if not pts:
                return None
            return np.mean(np.asarray(pts, dtype=np.float32), axis=0)

        le = _avg(range(36, 42))
        re = _avg(range(42, 48))
        nose = _kp_xy(face[30], w, h)
        lm = _kp_xy(face[48], w, h)
        rm = _kp_xy(face[54], w, h)
        if not any(v is None for v in (le, re, nose, lm, rm)):
            lm5 = np.array([le, re, nose, lm, rm], dtype=np.float32)
            if float(np.linalg.norm(lm5[1] - lm5[0])) >= 4.0:
                return lm5

    # Fallback: OpenPose 18-pt body keypoints (0=nose, 14=subject right eye, 15=subject left eye)
    body = pose.body.keypoints if getattr(pose, "body", None) else None
    if body and len(body) > 15:
        nose_xy = _kp_xy(body[0], w, h)
        e_a = _kp_xy(body[14], w, h)
        e_b = _kp_xy(body[15], w, h)
        if nose_xy is not None and e_a is not None and e_b is not None:
            ea = np.asarray(e_a, dtype=np.float32)
            eb = np.asarray(e_b, dtype=np.float32)
            nose = np.asarray(nose_xy, dtype=np.float32)
            # Order viewer-left eye first, viewer-right eye second
            if ea[0] <= eb[0]:
                le, re = ea, eb
            else:
                le, re = eb, ea
            eye_vec = re - le
            eye_dist = float(np.linalg.norm(eye_vec))
            if eye_dist >= 4.0:
                eye_mid = 0.5 * (le + re)
                down_vec = nose - eye_mid
                # Approximate mouth line symmetrically below nose along face axis
                if float(np.linalg.norm(down_vec)) < 0.15 * eye_dist:
                    # Fallback perpendicular downward vector
                    u = eye_vec / eye_dist
                    down_vec = np.array([-u[1], u[0]], dtype=np.float32) * (0.56 * eye_dist)
                    if down_vec[1] < 0:
                        down_vec = -down_vec
                mouth_center = nose + down_vec * 0.85
                half_mouth = eye_vec * 0.41
                lm = mouth_center - half_mouth
                rm = mouth_center + half_mouth
                return np.array([le, re, nose, lm, rm], dtype=np.float32)

    return None


def _create_retinaface_anchors(det_size: int = 640) -> list[np.ndarray]:
    anchors_per_stride: list[np.ndarray] = []
    for stride in (8, 16, 32):
        gh = det_size // stride
        gw = det_size // stride
        # Match face_math.hpp & face_helper.py anchor order: row-major (cy, cx), 2 anchors per cell
        xs = np.arange(gw, dtype=np.float32) * stride
        ys = np.arange(gh, dtype=np.float32) * stride
        grid_x, grid_y = np.meshgrid(xs, ys)
        pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
        pts = np.repeat(pts, 2, axis=0)
        anchors_per_stride.append(pts)
    return anchors_per_stride


_RETINAFACE_ANCHORS_640 = _create_retinaface_anchors(640)


def detect_faces_retinaface(
    rgb: np.ndarray,
    score_thresh: float = 0.45,
    nms_thresh: float = 0.40,
) -> list[dict[str, Any]]:
    """Run local `retinaface_10g.onnx` (CPU) and return detections sorted by prominence.

    Each detection dict has keys: `box` (x1, y1, x2, y2), `score` (float), `lm5` ((5, 2) float32).
    """
    sess = get_cached_onnx_session(
        "WAN_ANIMATE_RETINAFACE_ONNX", "retinaface_10g.onnx", allow_cv2_fallback=True, prefer_cv2=True
    )
    if sess is None or rgb is None or rgb.size == 0:
        return []

    h, w = rgb.shape[:2]
    det_size = 640
    scale = min(det_size / float(w), det_size / float(h), 1.0)
    sw = max(1, int(round(w * scale)))
    sh = max(1, int(round(h * scale)))
    rw = float(w) / sw
    rh = float(h) / sh

    resized = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    # Verified: retinaface_10g expects BGR (x - 127.5) / 128.0 top-left padded into 640x640 NCHW
    canvas = np.zeros((det_size, det_size, 3), dtype=np.float32)
    canvas[:sh, :sw, :] = resized[:, :, ::-1].astype(np.float32)
    blob = np.ascontiguousarray(((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None, ...], dtype=np.float32)

    outs = sess.run({"input": blob}, ["0", "1", "2", "3", "4", "5", "6", "7", "8"])
    if len(outs) < 9:
        return []

    strides = (8, 16, 32)
    boxes_all: list[np.ndarray] = []
    scores_all: list[float] = []
    kps_all: list[np.ndarray] = []

    for s_idx, stride in enumerate(strides):
        sc = outs[s_idx].reshape(-1)
        keep = np.where(sc >= score_thresh)[0]
        if keep.size == 0:
            continue
        anchors = _RETINAFACE_ANCHORS_640[s_idx][keep]
        bb = outs[s_idx + 3].reshape(-1, 4)[keep] * float(stride)
        kp = outs[s_idx + 6].reshape(-1, 10)[keep] * float(stride)

        x1 = (anchors[:, 0] - bb[:, 0]) * rw
        y1 = (anchors[:, 1] - bb[:, 1]) * rh
        x2 = (anchors[:, 0] + bb[:, 2]) * rw
        y2 = (anchors[:, 1] + bb[:, 3]) * rh

        lm_x = (anchors[:, 0:1] + kp[:, 0::2]) * rw
        lm_y = (anchors[:, 1:2] + kp[:, 1::2]) * rh
        lms = np.stack([lm_x, lm_y], axis=-1).astype(np.float32)

        for idx in range(keep.size):
            bx1, by1, bx2, by2 = float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx])
            if bx2 <= bx1 or by2 <= by1:
                continue
            boxes_all.append(np.array([bx1, by1, bx2, by2], dtype=np.float32))
            scores_all.append(float(sc[keep[idx]]))
            kps_all.append(lms[idx])

    if not boxes_all:
        return []

    # Greedy IoU NMS sorted by confidence
    order = np.argsort(scores_all)[::-1]
    suppressed = np.zeros(len(boxes_all), dtype=bool)
    results: list[dict[str, Any]] = []

    for oi in range(len(order)):
        i = int(order[oi])
        if suppressed[i]:
            continue
        bi = boxes_all[i]
        area_i = max(0.0, float(bi[2] - bi[0])) * max(0.0, float(bi[3] - bi[1]))
        results.append(
            {
                "box": (float(bi[0]), float(bi[1]), float(bi[2]), float(bi[3])),
                "score": float(scores_all[i]),
                "lm5": kps_all[i],
            }
        )
        for oj in range(oi + 1, len(order)):
            j = int(order[oj])
            if suppressed[j]:
                continue
            bj = boxes_all[j]
            xx1 = max(float(bi[0]), float(bj[0]))
            yy1 = max(float(bi[1]), float(bj[1]))
            xx2 = min(float(bi[2]), float(bj[2]))
            yy2 = min(float(bi[3]), float(bj[3]))
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            area_j = max(0.0, float(bj[2] - bj[0])) * max(0.0, float(bj[3] - bj[1]))
            union = area_i + area_j - inter
            if union > 0.0 and (inter / union) > nms_thresh:
                suppressed[j] = True

    # Sort primarily by face area (largest prominent subject first)
    results.sort(key=lambda d: max(0.0, (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])), reverse=True)
    return results


def detect_lm5_retinaface(rgb: np.ndarray, score_thresh: float = 0.45) -> np.ndarray | None:
    """Detect primary face 5-point landmarks on a single RGB image using RetinaFace 10G."""
    dets = detect_faces_retinaface(rgb, score_thresh=score_thresh)
    if not dets:
        return None
    return dets[0]["lm5"]


# =============================================================================
# Affine alignment helper
# =============================================================================


def _warp_face_by_lm5(
    frame_rgb: np.ndarray,
    lm5: np.ndarray,
    template_norm: np.ndarray,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    src = np.asarray(lm5, dtype=np.float32).reshape(5, 2)
    dst = (template_norm * float(crop_size)).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=100)
    if M is None or not np.all(np.isfinite(M)):
        return None
    scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
    if not (0.02 <= scale <= 50.0):
        return None
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    crop = cv2.warpAffine(
        frame_rgb,
        M,
        (crop_size, crop_size),
        flags=interp,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop, M.astype(np.float32)


# =============================================================================
# ArcFace Identity Matcher & Multi-Person Shot-Aware Tracker
# =============================================================================


class ArcFaceMatcher:
    """Thread-safe ArcFace W600K R50 identity embedder and shot-aware target tracker (0 VRAM)."""

    def __init__(self, env_var: str = "WAN_ANIMATE_ARCFACE_ONNX", filename: str = "arcface_w600k_r50.onnx"):
        self._env_var = env_var
        self._filename = filename
        self._sess: Any | None = None

    def _ensure_loaded(self) -> Any | None:
        if self._sess is None:
            self._sess = get_cached_onnx_session(
                self._env_var, self._filename, allow_cv2_fallback=True, prefer_cv2=True
            )
        return self._sess

    @property
    def available(self) -> bool:
        return self._ensure_loaded() is not None

    def extract_embedding(self, frame_rgb: np.ndarray, lm5: np.ndarray | None) -> np.ndarray | None:
        """Extract 512-d L2-normalized float32 ArcFace embedding from `frame_rgb` + 5-pt landmarks."""
        sess = self._ensure_loaded()
        if sess is None or frame_rgb is None or lm5 is None:
            return None
        warped = _warp_face_by_lm5(frame_rgb, lm5, TEMPLATE_ARCFACE_112_V2, 112)
        if warped is None:
            return None
        crop_rgb, _ = warped
        # Verified: arcface_w600k_r50 expects RGB (x / 127.5 - 1.0) in NCHW (1, 3, 112, 112)
        inp = (crop_rgb.astype(np.float32) * (1.0 / 127.5) - 1.0).transpose(2, 0, 1)[None, ...]
        outs = sess.run({"input": np.ascontiguousarray(inp, dtype=np.float32)}, ["output"])
        emb = outs[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if not math.isfinite(norm) or norm < 1e-8:
            return None
        return emb / norm

    @staticmethod
    def cosine_similarity(emb_a: np.ndarray | None, emb_b: np.ndarray | None) -> float:
        if emb_a is None or emb_b is None:
            return -1.0
        a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
        b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
        if a.shape != b.shape or a.size == 0:
            return -1.0
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-8 or nb < 1e-8:
            return -1.0
        return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))

    def _extract_pose_embedding(
        self,
        frame_rgb: np.ndarray,
        pose: Any,
        fbox: tuple[float, float, float, float] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        h, w = frame_rgb.shape[:2]
        lm5 = extract_lm5_from_pose(pose, w, h)
        if lm5 is None and fbox is not None:
            # Localized RetinaFace fallback inside padded face crop if DWPose missed 68-pt face
            x1, y1, x2, y2 = fbox
            fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rad = max(fw, fh) * 0.95
            rx1 = max(0, int(math.floor(cx - rad)))
            ry1 = max(0, int(math.floor(cy - rad)))
            rx2 = min(w, int(math.ceil(cx + rad)))
            ry2 = min(h, int(math.ceil(cy + rad)))
            if rx2 - rx1 >= 16 and ry2 - ry1 >= 16:
                sub_lm5 = detect_lm5_retinaface(frame_rgb[ry1:ry2, rx1:rx2], score_thresh=0.40)
                if sub_lm5 is not None:
                    lm5 = sub_lm5 + np.array([rx1, ry1], dtype=np.float32)
        emb = self.extract_embedding(frame_rgb, lm5) if lm5 is not None else None
        return emb, lm5

    def _cluster_dominant_identity(
        self,
        frames_rgb: Sequence[np.ndarray],
        all_poses_per_frame: Sequence[Sequence[Any]],
        shots: Sequence[tuple[int, int]],
        cluster_threshold: float = 0.42,
        max_samples: int = 40,
    ) -> tuple[np.ndarray | None, int]:
        """Sample up to ~40 frames across all shots, cluster faces, and return dominant centroid & cluster count."""
        sample_indices: list[int] = []
        n_shots = max(1, len(shots))
        per_shot = max(2, int(math.ceil(max_samples / float(n_shots))))
        for s, e in shots:
            valid_in_shot = [i for i in range(s, e) if all_poses_per_frame[i]]
            if not valid_in_shot:
                continue
            if len(valid_in_shot) <= per_shot:
                sample_indices.extend(valid_in_shot)
            else:
                idxs = np.linspace(0, len(valid_in_shot) - 1, per_shot).round().astype(int)
                sample_indices.extend(valid_in_shot[int(k)] for k in sorted(set(idxs.tolist())))

        if len(sample_indices) > max_samples:
            idxs = np.linspace(0, len(sample_indices) - 1, max_samples).round().astype(int)
            sample_indices = [sample_indices[int(k)] for k in sorted(set(idxs.tolist()))]

        # Clusters: list of {"sum": vec, "centroid": unit_vec, "count": int, "area_sum": float}
        clusters: list[dict[str, Any]] = []
        for fi in sample_indices:
            frame = frames_rgb[fi]
            h, w = frame.shape[:2]
            for pose in all_poses_per_frame[fi]:
                fbox = extract_face_box_from_pose(pose, w, h)
                emb, _ = self._extract_pose_embedding(frame, pose, fbox)
                if emb is None:
                    continue
                area = max(1.0, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1])) if fbox is not None else 1.0
                best_ci = -1
                best_sim = -1.0
                for ci, cl in enumerate(clusters):
                    sim = self.cosine_similarity(emb, cl["centroid"])
                    if sim > best_sim:
                        best_sim = sim
                        best_ci = ci
                if best_ci >= 0 and best_sim >= cluster_threshold:
                    cl = clusters[best_ci]
                    cl["sum"] = cl["sum"] + emb
                    cl["count"] += 1
                    cl["area_sum"] += math.sqrt(area)
                    c_norm = float(np.linalg.norm(cl["sum"]))
                    cl["centroid"] = cl["sum"] / max(c_norm, 1e-8)
                else:
                    clusters.append(
                        {
                            "sum": emb.copy(),
                            "centroid": emb.copy(),
                            "count": 1,
                            "area_sum": math.sqrt(area),
                        }
                    )

        if not clusters:
            return None, 0

        # Merge any clusters whose centroids drifted close after online updates
        merged = True
        while merged and len(clusters) > 1:
            merged = False
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    if self.cosine_similarity(clusters[i]["centroid"], clusters[j]["centroid"]) >= cluster_threshold:
                        clusters[i]["sum"] = clusters[i]["sum"] + clusters[j]["sum"]
                        clusters[i]["count"] += clusters[j]["count"]
                        clusters[i]["area_sum"] += clusters[j]["area_sum"]
                        c_norm = float(np.linalg.norm(clusters[i]["sum"]))
                        clusters[i]["centroid"] = clusters[i]["sum"] / max(c_norm, 1e-8)
                        del clusters[j]
                        merged = True
                        break
                if merged:
                    break

        clusters.sort(key=lambda c: (c["count"], c["area_sum"]), reverse=True)
        # Count substantial distinct identities (ignore lone 1-frame outlier if total samples >= 8)
        total_obs = sum(c["count"] for c in clusters)
        min_obs = 2 if total_obs >= 8 else 1
        meaningful = [c for c in clusters if c["count"] >= min_obs]
        cluster_count = max(1, len(meaningful))
        return clusters[0]["centroid"].astype(np.float32), cluster_count

    def track_target_person(
        self,
        frames_rgb: Sequence[np.ndarray],
        all_poses_per_frame: Sequence[Sequence[Any]],
        shots: Sequence[tuple[int, int]],
        target_person_rgb: np.ndarray | None = None,
        target_person_pose: Any | None = None,
        id_threshold: float = 0.32,
        auto_lock_identity: bool = True,
    ) -> tuple[list[Any], list[tuple[float, float, float, float] | None], list[float], np.ndarray | None, int]:
        """Track target person across shots with ArcFace identity lock and shot-boundary reset.

        Returns:
            (selected_poses, selected_boxes, selected_sims, target_emb, cluster_count)
        """
        n = len(frames_rgb)
        selected_poses: list[Any] = [None] * n
        selected_boxes: list[tuple[float, float, float, float] | None] = [None] * n
        selected_sims: list[float] = [-1.0] * n

        if n == 0:
            return selected_poses, selected_boxes, selected_sims, None, 0

        eff_shots = list(shots) if shots else [(0, n)]
        explicit_lock = target_person_rgb is not None
        target_emb: np.ndarray | None = None
        cluster_count = 0

        if explicit_lock:
            th, tw = target_person_rgb.shape[:2]
            t_lm5 = extract_lm5_from_pose(target_person_pose, tw, th) if target_person_pose is not None else None
            if t_lm5 is None:
                t_lm5 = detect_lm5_retinaface(target_person_rgb, score_thresh=0.40)
            if t_lm5 is not None:
                target_emb = self.extract_embedding(target_person_rgb, t_lm5)
            if target_emb is None:
                logging.warning(
                    "shot_identity: failed to extract ArcFace embedding from target_person_rgb; "
                    "falling back to auto identity lock."
                )
                explicit_lock = False

        if target_emb is None and auto_lock_identity and self.available:
            target_emb, cluster_count = self._cluster_dominant_identity(
                frames_rgb, all_poses_per_frame, eff_shots
            )
        elif explicit_lock and self.available:
            # Estimate cluster count lightly for reporting without overriding target_emb
            _, cluster_count = self._cluster_dominant_identity(
                frames_rgb, all_poses_per_frame, eff_shots, max_samples=24
            )

        reject_floor = float(id_threshold) - 0.12
        single_person_relaxed = (not explicit_lock) and (cluster_count <= 1)

        for s, e in eff_shots:
            # STRICT: reset spatial tracking state at EVERY shot boundary!
            prev_center: tuple[float, float] | None = None
            prev_scale: float | None = None
            bridge_streak = 0

            for i in range(max(0, s), min(n, e)):
                frame = frames_rgb[i]
                h, w = frame.shape[:2]
                diag = math.hypot(w, h)
                poses = list(all_poses_per_frame[i]) if i < len(all_poses_per_frame) and all_poses_per_frame[i] else []
                if not poses:
                    bridge_streak += 1
                    continue

                candidates = []
                for p in poses:
                    fbox = extract_face_box_from_pose(p, w, h)
                    if fbox is not None:
                        cx = 0.5 * (fbox[0] + fbox[2])
                        cy = 0.5 * (fbox[1] + fbox[3])
                        area = max(1.0, (fbox[2] - fbox[0]) * (fbox[3] - fbox[1]))
                    else:
                        bpts = [_kp_xy(kp, w, h) for kp in (p.body.keypoints or [])] if getattr(p, "body", None) else []
                        bpts = [xy for xy in bpts if xy is not None]
                        if not bpts:
                            continue
                        arr = np.asarray(bpts, dtype=np.float32)
                        cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                        area = max(
                            1.0,
                            float((arr[:, 0].max() - arr[:, 0].min()) * (arr[:, 1].max() - arr[:, 1].min())) * 0.1,
                        )
                    emb = None
                    sim = -1.0
                    if target_emb is not None:
                        emb, _ = self._extract_pose_embedding(frame, p, fbox)
                        if emb is not None:
                            sim = self.cosine_similarity(emb, target_emb)
                    candidates.append(
                        {
                            "pose": p,
                            "box": fbox,
                            "center": (cx, cy),
                            "scale": math.sqrt(area),
                            "has_emb": emb is not None,
                            "sim": sim,
                            "body_score": float(p.body.total_score) if getattr(p, "body", None) else 0.0,
                        }
                    )

                if not candidates:
                    bridge_streak += 1
                    continue

                chosen = None

                if target_emb is None:
                    # Fallback when ArcFace is disabled or unavailable
                    best_score = -1e18
                    for c in candidates:
                        sc = c["scale"] / max(diag, 1.0) + c["body_score"] * 0.05
                        if prev_center is not None:
                            dist = math.hypot(c["center"][0] - prev_center[0], c["center"][1] - prev_center[1]) / max(
                                diag, 1.0
                            )
                            sc -= dist * 2.5
                        if sc > best_score:
                            best_score = sc
                            chosen = c
                else:
                    # Primary ArcFace identity match (>= id_threshold)
                    matched = [c for c in candidates if c["has_emb"] and c["sim"] >= id_threshold]
                    if matched:
                        best_score = -1e18
                        for c in matched:
                            sc = c["sim"]
                            if prev_center is not None:
                                dist = math.hypot(
                                    c["center"][0] - prev_center[0], c["center"][1] - prev_center[1]
                                ) / max(diag, 1.0)
                                sc -= dist * 0.15
                            if sc > best_score:
                                best_score = sc
                                chosen = c
                        bridge_streak = 0
                    else:
                        # Spatial continuity bridge for temporary extreme-profile turns inside the SAME shot
                        if prev_center is not None and bridge_streak < 4:
                            max_dist = max(0.35 * (prev_scale or 0.0), 0.14 * diag)
                            bridge_cands = []
                            for c in candidates:
                                # NEVER bridge onto a clearly different person!
                                if c["has_emb"] and c["sim"] < reject_floor:
                                    continue
                                dist = math.hypot(c["center"][0] - prev_center[0], c["center"][1] - prev_center[1])
                                if dist <= max_dist:
                                    bridge_cands.append((dist, c))
                            if bridge_cands:
                                bridge_cands.sort(key=lambda t: t[0])
                                chosen = bridge_cands[0][1]
                                bridge_streak += 1
                        elif single_person_relaxed:
                            # Single-person video: allow extreme profile frames where ArcFace dips
                            relaxed = [
                                c
                                for c in candidates
                                if (not c["has_emb"]) or (c["sim"] >= id_threshold - 0.20)
                            ]
                            if relaxed:
                                relaxed.sort(key=lambda c: (c["sim"] if c["has_emb"] else -0.5, c["scale"]), reverse=True)
                                chosen = relaxed[0]
                                bridge_streak += 1

                        if chosen is None:
                            bridge_streak += 1

                if chosen is not None:
                    selected_poses[i] = chosen["pose"]
                    selected_boxes[i] = chosen["box"]
                    selected_sims[i] = float(chosen["sim"])
                    prev_center = chosen["center"]
                    prev_scale = chosen["scale"]

        return selected_poses, selected_boxes, selected_sims, target_emb, cluster_count


# =============================================================================
# Per-shot segment & best keyframe anchor selection
# =============================================================================


def _compute_frontality_score(lm5: np.ndarray | None) -> float:
    if lm5 is None:
        return 0.45
    le, re, nose, lm, rm = lm5[0], lm5[1], lm5[2], lm5[3], lm5[4]
    eye_vec = re - le
    eye_dist = float(np.linalg.norm(eye_vec))
    if eye_dist < 4.0:
        return 0.2
    u = eye_vec / eye_dist
    roll = abs(float(eye_vec[1])) / eye_dist
    level_score = max(0.0, 1.0 - roll * 2.0)

    nose_proj = float(np.dot(nose - le, u)) / eye_dist
    yaw_score = max(0.0, 1.0 - abs(nose_proj - 0.5) * 3.0)

    mouth_mid = 0.5 * (lm + rm)
    mouth_proj = float(np.dot(mouth_mid - le, u)) / eye_dist
    mouth_sym = max(0.0, 1.0 - abs(mouth_proj - 0.5) * 2.5)

    return float(0.55 * yaw_score + 0.25 * level_score + 0.20 * mouth_sym)


def _compute_face_sharpness(frame_rgb: np.ndarray, box: tuple[float, float, float, float] | None) -> float:
    h, w = frame_rgb.shape[:2]
    if box is not None:
        x1 = max(0, int(math.floor(box[0])))
        y1 = max(0, int(math.floor(box[1])))
        x2 = min(w, int(math.ceil(box[2])))
        y2 = min(h, int(math.ceil(box[3])))
    else:
        x1, y1, x2, y2 = 0, 0, w, h
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0
    crop = frame_rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap.var())


def build_shot_segments(
    frames_rgb: Sequence[np.ndarray],
    shots: Sequence[tuple[int, int]],
    selected_poses: Sequence[Any],
    selected_boxes: Sequence[tuple[float, float, float, float] | None],
    selected_sims: Sequence[float],
    extract_box_fn: Callable[[Any, int, int], tuple[float, float, float, float] | None] | None = None,
) -> list[ShotSegment]:
    """Build `ShotSegment` metadata and select the sharpest, most frontal anchor frame per shot."""
    box_fn = extract_box_fn or extract_face_box_from_pose
    segments: list[ShotSegment] = []

    for shot_idx, (s, e) in enumerate(shots):
        valid_idxs = [i for i in range(s, e) if i < len(selected_poses) and selected_poses[i] is not None]
        if not valid_idxs:
            segments.append(
                ShotSegment(
                    shot_index=shot_idx,
                    start=int(s),
                    end=int(e),
                    has_target=False,
                    anchor_frame=-1,
                    valid_frames=0,
                )
            )
            continue

        front_scores: dict[int, float] = {}
        lap_vars: dict[int, float] = {}
        sizes: dict[int, float] = {}
        id_scores: dict[int, float] = {}

        for i in valid_idxs:
            frame = frames_rgb[i]
            h, w = frame.shape[:2]
            pose = selected_poses[i]
            box = selected_boxes[i] if i < len(selected_boxes) and selected_boxes[i] is not None else box_fn(pose, w, h)
            lm5 = extract_lm5_from_pose(pose, w, h)
            front_scores[i] = _compute_frontality_score(lm5)
            lap_vars[i] = _compute_face_sharpness(frame, box)
            if box is not None:
                sizes[i] = math.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1])))
            else:
                sizes[i] = 1.0
            sim = float(selected_sims[i]) if i < len(selected_sims) else -1.0
            id_scores[i] = max(0.0, min(1.0, sim)) if sim >= 0.0 else 0.5

        max_lap = max(max(lap_vars.values()), 1e-3)
        max_size = max(max(sizes.values()), 1.0)

        best_frame = valid_idxs[0]
        best_total = -1e18
        for i in valid_idxs:
            lv = lap_vars[i]
            sharp_norm = 0.5 * (lv / (lv + 180.0)) + 0.5 * (lv / max_lap)
            size_norm = sizes[i] / max_size
            total = (
                0.35 * front_scores[i]
                + 0.30 * sharp_norm
                + 0.15 * size_norm
                + 0.20 * id_scores[i]
            )
            if total > best_total:
                best_total = total
                best_frame = i

        segments.append(
            ShotSegment(
                shot_index=shot_idx,
                start=int(s),
                end=int(e),
                has_target=True,
                anchor_frame=int(best_frame),
                valid_frames=len(valid_idxs),
            )
        )

    return segments


# =============================================================================
# Per-Shot Same-Source Keyframe Anchor Swapper (HyperSwap + GPEN-BFR + BiSeNet)
# =============================================================================


def _create_box_mask(size: int, blur_ratio: float = 0.28, pad_ratio: float = 0.03) -> np.ndarray:
    blur_amount = int(round(size * 0.5 * blur_ratio))
    border = max(blur_amount // 2, int(round(size * pad_ratio)), 1)
    mask = np.zeros((size, size), dtype=np.float32)
    mask[border : size - border, border : size - border] = 1.0
    if blur_amount > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, blur_amount * 0.25))
    return np.clip(mask, 0.0, 1.0)


def _paste_back_crop(
    base_rgb: np.ndarray,
    crop_rgb: np.ndarray,
    crop_mask: np.ndarray,
    fwd_affine: np.ndarray,
) -> np.ndarray:
    h, w = base_rgb.shape[:2]
    inv_m = cv2.invertAffineTransform(fwd_affine.astype(np.float32))
    warped_crop = cv2.warpAffine(
        crop_rgb,
        inv_m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_mask = cv2.warpAffine(
        crop_mask.astype(np.float32),
        inv_m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    a = np.clip(warped_mask, 0.0, 1.0)[..., None]
    out = base_rgb.astype(np.float32) * (1.0 - a) + warped_crop.astype(np.float32) * a
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _crop_square_with_coords(
    frame_rgb: np.ndarray,
    box: Sequence[float],
    out_size: int = 512,
    pad_scale: float = 1.75,
    cy_shift_ratio: float = -0.10,
) -> tuple[np.ndarray, tuple[int, int, int, int, int, int, int, int, int]]:
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2) + cy_shift_ratio * fh
    crop_side = max(16, int(round(max(fw, fh) * pad_scale)))
    half = crop_side * 0.5

    sx1 = int(round(cx - half))
    sy1 = int(round(cy - half))
    sx2 = sx1 + crop_side
    sy2 = sy1 + crop_side

    pad_l, pad_t = max(0, -sx1), max(0, -sy1)
    pad_r, pad_b = max(0, sx2 - w), max(0, sy2 - h)
    cx1, cy1, cx2, cy2 = max(0, sx1), max(0, sy1), min(w, sx2), min(h, sy2)

    if cx2 <= cx1 or cy2 <= cy1:
        resized = cv2.resize(frame_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
        return resized, (0, 0, max(w, h), 0, 0, 0, 0, w, h)

    crop = frame_rgb[cy1:cy2, cx1:cx2]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    interp = cv2.INTER_AREA if crop.shape[0] >= out_size else cv2.INTER_LANCZOS4
    resized = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return resized, (sx1, sy1, crop_side, pad_l, pad_t, cx1, cy1, cx2, cy2)


def _project_crop_to_frame(
    crop_map: np.ndarray,
    h: int,
    w: int,
    coords: tuple[int, int, int, int, int, int, int, int, int],
) -> np.ndarray:
    sx1, sy1, crop_side, _pad_l, _pad_t, cx1, cy1, cx2, cy2 = coords
    interp = cv2.INTER_AREA if crop_map.shape[0] >= crop_side else cv2.INTER_LINEAR
    scaled = cv2.resize(crop_map.astype(np.float32), (crop_side, crop_side), interpolation=interp)
    out = np.zeros((h, w), dtype=np.float32)
    ox1, oy1 = cx1 - sx1, cy1 - sy1
    ox2, oy2 = cx2 - sx1, cy2 - sy1
    if cx2 > cx1 and cy2 > cy1 and ox2 <= crop_side and oy2 <= crop_side and ox1 >= 0 and oy1 >= 0:
        out[cy1:cy2, cx1:cx2] = scaled[oy1:oy2, ox1:ox2]
    return out


def _filter_primary_face_components(fg_u8: np.ndarray, box: Sequence[float], h: int, w: int) -> np.ndarray:
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if num_labels <= 2:
        return fg_u8

    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    fw, fh = max(x2 - x1, 16.0), max(y2 - y1, 16.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 0.08 * fh
    scale = max(fw, fh)

    zx1 = max(0, int(math.floor(x1 - 0.18 * fw)))
    zy1 = max(0, int(math.floor(y1 - 0.42 * fh)))
    zx2 = min(w, int(math.ceil(x2 + 0.18 * fw)))
    zy2 = min(h, int(math.ceil(y2 + 0.12 * fh)))

    out = np.zeros((h, w), dtype=np.uint8)
    best_lbl = -1
    best_score = -1e18

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        comp_mask = labels == lbl
        in_zone = int(comp_mask[zy1:zy2, zx1:zx2].sum()) if (zx2 > zx1 and zy2 > zy1) else 0
        dist = math.hypot(float(centroids[lbl, 0]) - cx, float(centroids[lbl, 1]) - cy)
        score = in_zone - dist * 2.0
        if score > best_score:
            best_score = score
            best_lbl = lbl
        if in_zone > 0 and (in_zone >= 0.25 * area or dist <= 0.65 * scale):
            out[comp_mask] = 255

    if not out.any() and best_lbl > 0:
        out[labels == best_lbl] = 255
    return out


def _lab_color_transfer_masked(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    mask: np.ndarray,
    l_strength: float = 0.65,
    ab_strength: float = 0.85,
) -> np.ndarray:
    """Transfer lighting & white balance from `ref_rgb` onto `src_rgb` in CIE-LAB inside `mask`."""
    core = mask > 0.65
    if int(core.sum()) < 32:
        core = mask > 0.30
    if int(core.sum()) < 16:
        return src_rgb

    src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    strengths = (float(l_strength), float(ab_strength), float(ab_strength))
    for ch in range(3):
        st = strengths[ch]
        if st <= 1e-4:
            continue
        s_vals = src_lab[:, :, ch][core]
        r_vals = ref_lab[:, :, ch][core]
        s_mean, s_std = float(s_vals.mean()), max(float(s_vals.std()), 1.0)
        r_mean, r_std = float(r_vals.mean()), max(float(r_vals.std()), 1.0)
        scale = max(0.80, min(1.25, r_std / s_std))
        matched = (src_lab[:, :, ch] - s_mean) * scale + r_mean
        out_lab[:, :, ch] = np.clip(src_lab[:, :, ch] + st * (matched - src_lab[:, :, ch]), 0.0, 255.0)

    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _lm5_to_approx_box(lm5: np.ndarray, w: int, h: int) -> tuple[float, float, float, float]:
    le, re, _nose, lm, rm = lm5[0], lm5[1], lm5[2], lm5[3], lm5[4]
    eye_dist = max(float(np.linalg.norm(re - le)), 16.0)
    cx = float(lm5[:, 0].mean())
    cy = float(lm5[:, 1].mean())
    half_w = eye_dist * 1.15
    half_h = eye_dist * 1.35
    return (
        max(0.0, cx - half_w),
        max(0.0, cy - half_h * 0.95),
        min(float(w), cx + half_w),
        min(float(h), cy + half_h * 1.05),
    )


class PerShotAnchorSwapper:
    """Generates a per-shot same-source keyframe reference image on CPU (0 VRAM).

    Swaps facial identity from `source_ref_rgb` onto `anchor_rgb` using:
      1. `arcface_w600k_r50.onnx` -> 512-d L2-normalized source identity embedding
      2. `hyperswap_1a_256.onnx` (`arcface_128` 256x256, raw L2 embedding, RGB [-1, 1])
      3. `gpen_bfr_512.onnx` (`ffhq_512` 512x512, RGB [-1, 1], blended at `enhance_blend`)
      4. CIE-LAB skin-tone & white-balance transfer to match `anchor_rgb`
      5. `bisenet_resnet_34.onnx` face-interior mask strictly excluding hair/ears/neck/collar
         so hair, hairline wisps, ears, neck, clothes, lighting, and background remain 100.0%
         identical to `anchor_rgb`.
    """

    def __init__(self, arcface: ArcFaceMatcher | None = None):
        self.arcface = arcface or ArcFaceMatcher()
        self._hyperswap: Any | None = None
        self._gpen: Any | None = None
        self._bisenet: Any | None = None

    def _get_hyperswap(self) -> Any | None:
        if self._hyperswap is None:
            # HyperSwap 1a FP16 requires ORT (cv2.dnn 5.0 rejects FP16 Conv input)
            self._hyperswap = get_cached_onnx_session(
                "WAN_ANIMATE_HYPERSWAP_ONNX", "hyperswap_1a_256.onnx", allow_cv2_fallback=False
            )
        return self._hyperswap

    def _get_gpen(self) -> Any | None:
        if self._gpen is None:
            # GPEN-BFR 512 requires ORT (cv2.dnn 5.0 rejects 5D Pad in StyleGAN2)
            self._gpen = get_cached_onnx_session(
                "WAN_ANIMATE_GPEN_ONNX", "gpen_bfr_512.onnx", allow_cv2_fallback=False
            )
        return self._gpen

    def _get_bisenet(self) -> Any | None:
        if self._bisenet is None:
            self._bisenet = get_cached_onnx_session(
                "WAN_ANIMATE_BISENET_ONNX", "bisenet_resnet_34.onnx", allow_cv2_fallback=True, prefer_cv2=True
            )
        return self._bisenet

    def _compute_bisenet_face_and_keepout(
        self,
        anchor_rgb: np.ndarray,
        box: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        bisenet = self._get_bisenet()
        if bisenet is None:
            return None
        h, w = anchor_rgb.shape[:2]
        crop512, coords = _crop_square_with_coords(
            anchor_rgb, box, out_size=512, pad_scale=1.75, cy_shift_ratio=-0.10
        )
        inp = (crop512.astype(np.float32) * (1.0 / 255.0) - BISENET_MEAN) / BISENET_STD
        blob = np.ascontiguousarray(inp.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        outs = bisenet.run({"input": blob}, ["output"])
        cls_map = outs[0][0].argmax(axis=0).astype(np.uint8)

        fg_512 = np.isin(cls_map, BISENET_FACE_FG).astype(np.uint8)
        ko_512 = np.isin(cls_map, BISENET_KEEPOUT).astype(np.uint8)
        if fg_512.any():
            close_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            fg_512 = cv2.morphologyEx(fg_512, cv2.MORPH_CLOSE, close_ker)
            fg_512[ko_512 > 0] = 0

        fg_proj = _project_crop_to_frame(fg_512, h, w, coords)
        ko_proj = _project_crop_to_frame(ko_512, h, w, coords)
        fg_cand = (fg_proj >= 0.5).astype(np.uint8) * 255
        if int((fg_cand > 0).sum()) < 32:
            return None
        fg_u8 = _filter_primary_face_components(fg_cand, box, h, w)
        return (fg_u8 > 127).astype(np.float32), (ko_proj >= 0.5).astype(np.float32)

    def _resolve_anchor_landmarks_and_box(
        self,
        anchor_rgb: np.ndarray,
        anchor_pose: Any | None,
        anchor_box: Sequence[float] | None,
    ) -> tuple[np.ndarray | None, tuple[float, float, float, float] | None]:
        h, w = anchor_rgb.shape[:2]
        eff_box = (
            (float(anchor_box[0]), float(anchor_box[1]), float(anchor_box[2]), float(anchor_box[3]))
            if anchor_box is not None
            else extract_face_box_from_pose(anchor_pose, w, h)
        )
        lm5 = extract_lm5_from_pose(anchor_pose, w, h) if anchor_pose is not None else None
        if lm5 is None:
            dets = detect_faces_retinaface(anchor_rgb, score_thresh=0.35)
            if dets:
                if eff_box is not None:
                    tcx = 0.5 * (eff_box[0] + eff_box[2])
                    tcy = 0.5 * (eff_box[1] + eff_box[3])
                    dets.sort(
                        key=lambda d: math.hypot(
                            0.5 * (d["box"][0] + d["box"][2]) - tcx,
                            0.5 * (d["box"][1] + d["box"][3]) - tcy,
                        )
                    )
                lm5 = dets[0]["lm5"]
                if eff_box is None:
                    eff_box = dets[0]["box"]
        if eff_box is None and lm5 is not None:
            eff_box = _lm5_to_approx_box(lm5, w, h)
        return lm5, eff_box

    def swap_anchor_frame(
        self,
        anchor_rgb: np.ndarray,
        anchor_pose: Any | None,
        anchor_box: Sequence[float] | None,
        source_ref_rgb: np.ndarray,
        source_ref_pose: Any | None = None,
        enhance_blend: float = 0.72,
    ) -> np.ndarray:
        """Swap facial identity of `source_ref_rgb` onto `anchor_rgb`, preserving hair/neck/collar/bg 100%."""
        t0 = time.perf_counter()
        ah, aw = anchor_rgb.shape[:2]
        fallback = (
            cv2.resize(source_ref_rgb, (aw, ah), interpolation=cv2.INTER_LANCZOS4)
            if (source_ref_rgb.shape[0] != ah or source_ref_rgb.shape[1] != aw)
            else source_ref_rgb.copy()
        )

        hyperswap = self._get_hyperswap()
        if hyperswap is None or not self.arcface.available:
            logging.warning(
                "PerShotAnchorSwapper: hyperswap_1a_256.onnx or arcface_w600k_r50.onnx unavailable "
                "(requires onnxruntime / local onnxruntime.dll); falling back to source_ref_rgb."
            )
            return fallback

        # 1. Extract source ArcFace L2-normalized embedding
        sh, sw = source_ref_rgb.shape[:2]
        src_lm5 = extract_lm5_from_pose(source_ref_pose, sw, sh) if source_ref_pose is not None else None
        if src_lm5 is None:
            src_lm5 = detect_lm5_retinaface(source_ref_rgb, score_thresh=0.35)
        source_emb = self.arcface.extract_embedding(source_ref_rgb, src_lm5) if src_lm5 is not None else None
        if source_emb is None:
            logging.warning("PerShotAnchorSwapper: no face detected in source_ref_rgb; returning fallback ref.")
            return fallback

        # 2. Extract anchor 5-pt landmarks & face box
        anchor_lm5, eff_box = self._resolve_anchor_landmarks_and_box(anchor_rgb, anchor_pose, anchor_box)
        if anchor_lm5 is None or eff_box is None:
            logging.warning("PerShotAnchorSwapper: no face detected in anchor_rgb; returning fallback ref.")
            return fallback

        # 3. HyperSwap 1a 256 (template=arcface_128, RGB [-1, 1], raw L2-norm ArcFace embedding)
        warped_swap = _warp_face_by_lm5(anchor_rgb, anchor_lm5, TEMPLATE_ARCFACE_128, 256)
        if warped_swap is None:
            logging.warning("PerShotAnchorSwapper: failed to warp anchor face; returning fallback ref.")
            return fallback
        crop_256_rgb, M_swap = warped_swap

        target_blob = np.ascontiguousarray(
            (crop_256_rgb.astype(np.float32) * (1.0 / 127.5) - 1.0).transpose(2, 0, 1)[None, ...],
            dtype=np.float32,
        )
        source_blob = np.ascontiguousarray(source_emb.reshape(1, 512), dtype=np.float32)

        swap_out = hyperswap.run({"source": source_blob, "target": target_blob}, ["output"])[0][0]
        swapped_256_rgb = np.clip(swap_out.transpose(1, 2, 0) * 0.5 + 0.5, 0.0, 1.0) * 255.0
        swapped_256_rgb = np.round(swapped_256_rgb).astype(np.uint8)

        # Preliminary LAB match in 256x256 space so GPEN sees harmonious illumination across forehead/jaw
        swap_box_mask = _create_box_mask(256, blur_ratio=0.26, pad_ratio=0.04)
        swapped_256_matched = _lab_color_transfer_masked(
            swapped_256_rgb, crop_256_rgb, swap_box_mask, l_strength=0.45, ab_strength=0.65
        )
        temp_full_rgb = _paste_back_crop(anchor_rgb, swapped_256_matched, swap_box_mask, M_swap)

        # 4. GPEN-BFR 512 face enhancement (template=ffhq_512, RGB [-1, 1]) blended at enhance_blend
        eb = float(np.clip(enhance_blend, 0.0, 1.0))
        gpen = self._get_gpen() if eb > 1e-3 else None
        if gpen is not None:
            warped_gpen = _warp_face_by_lm5(temp_full_rgb, anchor_lm5, TEMPLATE_FFHQ_512, 512)
            if warped_gpen is not None:
                crop_512_rgb, M_gpen = warped_gpen
                gpen_blob = np.ascontiguousarray(
                    (crop_512_rgb.astype(np.float32) * (1.0 / 127.5) - 1.0).transpose(2, 0, 1)[None, ...],
                    dtype=np.float32,
                )
                enh_out = gpen.run({"input": gpen_blob}, ["output"])[0][0]
                enh_512_rgb = np.round((np.clip(enh_out, -1.0, 1.0).transpose(1, 2, 0) + 1.0) * 127.5).astype(np.uint8)
                blended_512 = np.clip(
                    eb * enh_512_rgb.astype(np.float32) + (1.0 - eb) * crop_512_rgb.astype(np.float32),
                    0.0,
                    255.0,
                ).astype(np.uint8)
                gpen_box_mask = _create_box_mask(512, blur_ratio=0.22, pad_ratio=0.04)
                temp_full_rgb = _paste_back_crop(temp_full_rgb, blended_512, gpen_box_mask, M_gpen)

        # 5. BiSeNet strict face-interior mask (strictly excludes hair/hairline/ears/neck/collar/bg)
        inv_M_swap = cv2.invertAffineTransform(M_swap)
        swap_footprint = cv2.warpAffine(
            _create_box_mask(256, blur_ratio=0.18, pad_ratio=0.03),
            inv_M_swap,
            (aw, ah),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

        face_scale = max(eff_box[2] - eff_box[0], eff_box[3] - eff_box[1], 16.0)
        bisenet_res = self._compute_bisenet_face_and_keepout(anchor_rgb, eff_box)
        if bisenet_res is not None:
            face_fg, keepout = bisenet_res
            # Keep blend strictly inside both BiSeNet face interior AND HyperSwap footprint
            raw_mask = face_fg * swap_footprint
            # Slight inward erosion before feathering prevents any blur halo onto hair/ears/collar
            erode_r = max(1, min(5, int(round(0.015 * face_scale))))
            eker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
            eroded = cv2.erode((raw_mask >= 0.5).astype(np.uint8) * 255, eker).astype(np.float32) * (1.0 / 255.0)
            feather_sigma = max(1.8, min(8.0, 0.025 * face_scale))
            alpha_mask = cv2.GaussianBlur(eroded, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
            # Zero out ALL keepout pixels (hair, hairline wisps, ears, neck, collar, hat) with 100% certainty
            # Also lightly dilate keepout by 1px so feathered edge stops cleanly BEFORE hair/collar boundary
            ko_guard = cv2.dilate((keepout >= 0.5).astype(np.uint8), np.ones((3, 3), np.uint8))
            alpha_mask[ko_guard > 0] = 0.0
            # Constrain to face_fg exterior as well so background pixels remain 100.0% untouched
            alpha_mask[face_fg < 0.5] = 0.0
            alpha_mask = np.clip(alpha_mask * swap_footprint, 0.0, 1.0)
        else:
            # Fallback if BiSeNet unavailable: smooth elliptical interior inside HyperSwap footprint
            alpha_mask = np.clip(swap_footprint, 0.0, 1.0)

        # 6. Final CIE-LAB skin-tone & white-balance transfer inside face mask
        final_cand_rgb = _lab_color_transfer_masked(
            temp_full_rgb, anchor_rgb, alpha_mask, l_strength=0.55, ab_strength=0.80
        )

        # 7. Exact pixel composite: outside face interior is 100.0% bit-identical to anchor_rgb!
        out_rgb = anchor_rgb.copy()
        active = alpha_mask > 1e-4
        if np.any(active):
            a = alpha_mask[active, None]
            blended = anchor_rgb[active].astype(np.float32) * (1.0 - a) + final_cand_rgb[active].astype(np.float32) * a
            out_rgb[active] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logging.info(
            "PerShotAnchorSwapper: generated same-source keyframe anchor (%dx%d) in %.1f ms (gpen=%s, blend=%.2f)",
            aw,
            ah,
            elapsed_ms,
            "on" if gpen is not None else "off",
            eb,
        )
        return out_rgb


__all__ = [
    "ShotSegment",
    "detect_shots",
    "extract_face_box_from_pose",
    "extract_lm5_from_pose",
    "detect_faces_retinaface",
    "detect_lm5_retinaface",
    "ArcFaceMatcher",
    "build_shot_segments",
    "PerShotAnchorSwapper",
    "find_model_file",
    "get_cached_onnx_session",
]
