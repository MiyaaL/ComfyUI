"""ctypes wrapper for the mossimage.cpp q8 (INT8 QK + FP16 PV) attention kernel."""

import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_DLLS = [
    os.environ.get("MOSS_Q8_DLL", ""),
    os.path.join(_REPO, "custom_nodes", "moss_native", "csrc", "build_q8", "moss_q8.dll"),
    os.path.join(_REPO, "custom_nodes", "moss_native", "csrc", "bin", "moss_q8.dll"),
]
_DLL = None
_ERR = ctypes.create_string_buffer(2048)


def _cuda_dirs():
    dirs = [os.path.join(os.path.dirname(torch.__file__), "lib")]
    cuda = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3")
    dirs.append(os.path.join(cuda, "bin"))
    return dirs


def load():
    global _DLL
    if _DLL is not None:
        return _DLL
    path = next((p for p in _DLLS if p and os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError("moss_q8.dll not found; build csrc/build_q8.bat first")
    for d in _cuda_dirs():
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
    lib = ctypes.CDLL(path)
    lib.moss_q8_workspace_bytes.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.moss_q8_workspace_bytes.restype = ctypes.c_size_t
    p = ctypes.c_void_p
    lib.moss_q8_attention.argtypes = [
        p, p, p, p, p, p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_float, ctypes.c_int, p, ctypes.c_size_t, p, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.moss_q8_attention.restype = ctypes.c_int
    _DLL = lib
    return lib


def available():
    try:
        load()
        return True
    except Exception:
        return False


def workspace_bytes(total_q, total_k, batch, max_seqlen, heads, kv_heads, variant=0):
    return int(load().moss_q8_workspace_bytes(total_q, total_k, batch, max_seqlen, heads, kv_heads, variant))


def attention(q, k, v, cu_q, cu_k, max_seqlen, scale, workspace, out=None, stream=None, variant=0):
    """q/k/v/out [total, heads, 128] bf16 (q and out have the query token count)."""
    lib = load()
    total_q, heads, _ = q.shape
    total_k, kv_heads, _ = k.shape
    if out is None:
        out = torch.empty_like(q)
    if stream is None:
        stream = torch.cuda.current_stream().cuda_stream
    rc = lib.moss_q8_attention(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
        cu_q.data_ptr(), cu_k.data_ptr(), int(cu_q.numel() - 1), heads, kv_heads,
        total_q, total_k, int(max_seqlen), float(scale), int(variant),
        workspace.data_ptr(), workspace.numel(), ctypes.c_void_p(int(stream)),
        _ERR, ctypes.sizeof(_ERR),
    )
    if rc != 0:
        raise RuntimeError("moss_q8_attention: " + _ERR.value.decode("utf-8", "replace"))
    return out
