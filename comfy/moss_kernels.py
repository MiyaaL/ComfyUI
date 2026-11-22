"""ctypes wrapper for the ported moss INT8 CUTLASS kernels (csrc/moss_int8.dll).

The DLL is built from the source under
``custom_nodes/moss_native/csrc`` and contains only the fused GEMM kernels:
no moss engine, planner, tensor or arena code is linked.
"""

import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_DLLS = [
    os.environ.get("MOSS_INT8_DLL", ""),
    os.path.join(_REPO, "custom_nodes", "moss_native", "csrc", "build", "moss_int8.dll"),
    os.path.join(_REPO, "custom_nodes", "moss_native", "csrc", "bin", "moss_int8.dll"),
]
_DLL = None
_ERR = ctypes.create_string_buffer(2048)


def _cuda_dirs():
    dirs = []
    dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    cuda = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3")
    dirs.append(os.path.join(cuda, "bin"))
    return dirs


def load():
    global _DLL
    if _DLL is not None:
        return _DLL
    path = next((p for p in _DLLS if p and os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError("moss_int8.dll not found; build custom_nodes/moss_native/csrc first")
    for d in _cuda_dirs():
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
    lib = ctypes.CDLL(path)
    ptr = ctypes.c_void_p
    i64 = ctypes.c_int64
    fptr = ctypes.POINTER(ctypes.c_float)
    err = ctypes.c_char_p
    size = ctypes.c_size_t
    for name, args in (
        ("moss_int8_gated_residual", [ptr, fptr, i64, ptr, fptr, i64, i64, ptr, ptr, ptr, i64, ctypes.c_int, ptr, err, size]),
        ("moss_int8_situ_glu", [ptr, fptr, i64, ptr, fptr, i64, i64, ptr, i64, ctypes.c_int, ptr, err, size]),
        ("moss_int8_plain", [ptr, fptr, i64, ptr, fptr, i64, i64, ptr, ptr, i64, ctypes.c_int, ptr, err, size]),
        ("moss_int8_rms_norm_quant", [ptr, i64, ptr, ptr, ptr, ptr, i64, fptr, i64, i64, ptr, err, size]),
        ("moss_int8_rotate_quant", [ptr, i64, ptr, i64, fptr, i64, i64, ctypes.c_int, ptr, err, size]),
    ):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ctypes.c_int
    _DLL = lib
    return lib


def available():
    try:
        load()
        return True
    except Exception:
        return False


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def _stream(stream):
    if stream is None:
        stream = torch.cuda.current_stream().cuda_stream
    return ctypes.c_void_p(int(stream))


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: {_ERR.value.decode('utf-8', 'replace')}")


def gated_residual(xq, x_scale, w, w_scale, bias, gate, residual, stream=None, tile=0):
    """residual += bf16(bf16(AB) * gate), in place; returns residual."""
    lib = load()
    m, k = xq.shape
    n = w.shape[0]
    b = _ptr(bias) if bias is not None else ctypes.c_void_p()
    rc = lib.moss_int8_gated_residual(
        _ptr(xq), ctypes.cast(x_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)), m,
        _ptr(w), ctypes.cast(w_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)), n, k,
        b, _ptr(gate), _ptr(residual), residual.stride(0), int(tile), _stream(stream), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "moss_int8_gated_residual")
    return residual


def situ_glu(xq, x_scale, w, w_scale, out, stream=None, tile=0):
    """out[M,F] = SiTU-GLU(bf16(AB)) for the stored [hidden | gate] weight w [2F,K]."""
    lib = load()
    m, k = xq.shape
    n = w.shape[0]
    rc = lib.moss_int8_situ_glu(
        _ptr(xq), ctypes.cast(x_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)), m,
        _ptr(w), ctypes.cast(w_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)), n, k,
        _ptr(out), out.stride(0), int(tile), _stream(stream), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "moss_int8_situ_glu")
    return out


def plain(xq, x_scale, w, w_scale, bias, out, stream=None, tile=0):
    """out[M,N] = bf16(AB) with the ported plain INT8 GEMM (debug/reference)."""
    lib = load()
    m, k = xq.shape
    n = w.shape[0]
    b = _ptr(bias) if bias is not None else ctypes.c_void_p()
    rc = lib.moss_int8_plain(
        _ptr(xq), ctypes.cast(x_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)), m,
        _ptr(w), ctypes.cast(w_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)), n, k,
        b, _ptr(out), out.stride(0), int(tile), _stream(stream), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "moss_int8_plain")
    return out


def rms_norm_quant(x, norm_weight, mod_scale, mod_shift, stream=None):
    """RMSNorm(x)*(1+scale)+shift -> (int8 q [M,K], fp32 row scales [M]) in one kernel."""
    lib = load()
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m,), dtype=torch.float32, device=x.device)
    rc = lib.moss_int8_rms_norm_quant(
        _ptr(x), x.stride(0), _ptr(norm_weight), _ptr(mod_scale), _ptr(mod_shift),
        _ptr(q), q.stride(0), ctypes.cast(s.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        m, k, _stream(stream), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "moss_int8_rms_norm_quant")
    return q, s


def rotate_quant(x, stream=None, ck_exact=False):
    """Standalone ConvRot H256 + per-row INT8 quantization."""
    lib = load()
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m,), dtype=torch.float32, device=x.device)
    rc = lib.moss_int8_rotate_quant(
        _ptr(x), x.stride(0), _ptr(q), q.stride(0),
        ctypes.cast(s.data_ptr(), ctypes.POINTER(ctypes.c_float)), m, k, int(ck_exact),
        _stream(stream), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "moss_int8_rotate_quant")
    return q, s

_WARMED = False


def warmup():
    """Load the CUDA modules/allocator pages outside the first denoise step."""
    global _WARMED
    if _WARMED or not torch.cuda.is_available():
        return
    try:
        x = torch.zeros((1, 256), dtype=torch.bfloat16, device=cuda)
        rotate_quant(x, ck_exact=True)
        torch.cuda.synchronize()
        _WARMED = True
    except Exception:
        pass

