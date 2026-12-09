"""ctypes wrapper for WanVAE fused CUDA kernels (wan_vae_ops.dll).

Built from ``custom_nodes/wan_animate_prep/csrc/wan_vae_ops.cu`` via
``build_vae.bat``. Provides single-pass NDHWC/NCDHW RMS_norm + SiLU +
CausalConv3d temporal cache/zero concat + spatial zero-pad + cache extraction,
and fused upsample3d temporal-interleave + 2x nearest-exact + spatial zero-pad.
"""

import ctypes
import os

import torch

import comfy.wan_kernel_build as wan_kernel_build

_DLL = None
_DLL_LOAD_FAILED = False
_ERR = ctypes.create_string_buffer(2048)

_DTYPE_CODES = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
}


def is_fused_enabled() -> bool:
    """Opt-out via COMFY_WAN_VAE_FUSED=0 restores exact stock WanVAE path."""
    return os.environ.get("COMFY_WAN_VAE_FUSED", "1") != "0"


def is_fp16_conv_enabled() -> bool:
    """Opt-out via COMFY_WAN_VAE_FP16_CONV=0 keeps native BF16 NDHWC cuDNN."""
    return is_fused_enabled() and os.environ.get("COMFY_WAN_VAE_FP16_CONV", "1") != "0"


def _dll_candidates():
    return (
        os.environ.get("WAN_VAE_OPS_DLL", ""),
        wan_kernel_build.kernel_binary_path("wan_vae_ops"),
    )


def _cuda_dirs():
    return wan_kernel_build.cuda_runtime_dirs()


def load():
    global _DLL, _DLL_LOAD_FAILED
    if _DLL is not None:
        return _DLL
    if _DLL_LOAD_FAILED:
        raise FileNotFoundError("wan_vae_ops shared library previously failed to load")
    override = os.environ.get("WAN_VAE_OPS_DLL", "")
    if override and os.path.isfile(override):
        path = override
    else:
        path = wan_kernel_build.ensure_kernel("wan_vae_ops")
        if path is None:
            path = next((p for p in _dll_candidates() if p and os.path.isfile(p)), None)
    if path is None:
        _DLL_LOAD_FAILED = True
        raise FileNotFoundError(
            "wan_vae_ops shared library not found; run `python -m comfy.wan_kernel_build --only wan_vae_ops`"
        )
    if hasattr(os, "add_dll_directory"):
        for d in _cuda_dirs():
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
    try:
        lib = ctypes.CDLL(path)
        ptr = ctypes.c_void_p
        i64 = ctypes.c_int64
        i32 = ctypes.c_int
        f32 = ctypes.c_float
        err = ctypes.c_char_p
        size = ctypes.c_size_t

        fn1 = lib.wan_rms_norm_silu_pad3d
        fn1.argtypes = [
            ptr, ptr, ptr, ptr, ptr, ptr,
            i64, i64, i64, i64, i64,
            i64, i64, i64, i64, i64, i64, i64,
            i64, i64,
            i32, i32, i32, i32, f32,
            ptr, err, size,
        ]
        fn1.restype = i32

        fn2 = lib.wan_upsample_pad2d_ndhwc
        fn2.argtypes = [
            ptr, ptr,
            i64, i64, i64, i64, i64,
            i64, i32, i32,
            i64, i64, i64, i64,
            i32, ptr, err, size,
        ]
        fn2.restype = i32
    except Exception:
        _DLL_LOAD_FAILED = True
        raise
    _DLL = lib
    return lib


def available() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        load()
        return True
    except Exception:
        return False


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr()) if t is not None else ctypes.c_void_p()


def _stream(stream, device):
    if stream is None:
        stream = torch.cuda.current_stream(device).cuda_stream
    return ctypes.c_void_p(int(stream))


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what}: {_ERR.value.decode('utf-8', 'replace')}")


def _ndhwc_b_stride(t: torch.Tensor):
    """Return element batch stride if t is NDHWC-packed per batch item, else None."""
    if t.ndim != 5:
        return None
    b, c, d, h, w = t.shape
    sb, sc, sd, sh, sw = t.stride()
    if (c > 1 and sc != 1) or (w > 1 and sw != c) or (h > 1 and sh != w * c) or (d > 1 and sd != h * w * c):
        return None
    if b == 1:
        return d * h * w * c
    return sb


def _ensure_ndhwc_slice(t: torch.Tensor):
    """Ensure t is NDHWC-packed per batch item (zero-copy for temporal slices) and return (t, b_stride)."""
    sb = _ndhwc_b_stride(t)
    if sb is not None:
        return t, sb
    t = t.contiguous(memory_format=torch.channels_last_3d)
    return t, t.shape[2] * t.shape[3] * t.shape[4] * t.shape[1]


def _nhwc_b_stride(t: torch.Tensor):
    if t.ndim != 4:
        return None
    b, c, h, w = t.shape
    sb, sc, sh, sw = t.stride()
    if (c > 1 and sc != 1) or (w > 1 and sw != c) or (h > 1 and sh != w * c):
        return None
    if b == 1:
        return h * w * c
    return sb


def rms_norm_silu_pad3d(
    x: torch.Tensor,
    gamma: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    cache_x: torch.Tensor | None = None,
    pad_front: int = 0,
    pad_hw: tuple[int, int, int, int] = (0, 0, 0, 0),
    save_cache_t: int = 0,
    apply_norm: bool = True,
    apply_silu: bool = True,
    eps: float = 1e-12,
    ndhwc: bool = True,
    stream=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused RMS_norm + SiLU + temporal cache/zero concat + spatial zero-pad + cache_out.

    Args:
        x: 5D CUDA tensor ``[B, C, T, H, W]``.
        gamma: Optional 1D/broadcastable weight tensor of length ``C``.
        bias: Optional 1D/broadcastable bias tensor of length ``C``.
        cache_x: Optional 5D cached frames ``[B, C, T_cache, H, W]`` (already post-norm/silu).
        pad_front: Leading zero frames along temporal dim ``T``.
        pad_hw: ``(pad_top, pad_bottom, pad_left, pad_right)`` spatial zero-padding.
        save_cache_t: If ``> 0``, extracts the last ``min(T, save_cache_t)`` post-norm/silu
            frames into ``cache_out`` in the same kernel pass.
        apply_norm: Apply WanVAE RMS_norm (``F.normalize * sqrt(C) * gamma + bias``).
        apply_silu: Apply SiLU activation.
        eps: Clamp floor for L2 norm (matches ``F.normalize`` default ``1e-12``).
        ndhwc: ``True`` for ``channels_last_3d`` (NDHWC), ``False`` for contiguous ``NCDHW``.
    Returns:
        ``(out, cache_out)`` where ``cache_out`` is ``None`` if ``save_cache_t == 0``.
    """
    lib = load()
    dtype_code = _DTYPE_CODES.get(x.dtype)
    if dtype_code is None or not x.is_cuda or x.ndim != 5:
        raise ValueError(f"Unsupported input tensor for wan_rms_norm_silu_pad3d: {x.shape}, {x.dtype}, {x.device}")

    b, c, t_in, h_in, w_in = x.shape
    pad_top, pad_bottom, pad_left, pad_right = pad_hw

    if ndhwc:
        x, x_b_stride = _ensure_ndhwc_slice(x)
        if cache_x is not None and cache_x.shape[2] > 0:
            if cache_x.device != x.device or cache_x.dtype != x.dtype:
                cache_x = cache_x.to(device=x.device, dtype=x.dtype)
            cache_x, cache_b_stride = _ensure_ndhwc_slice(cache_x)
            t_cache = cache_x.shape[2]
        else:
            cache_x = None
            cache_b_stride = 0
            t_cache = 0
        mem_fmt = torch.channels_last_3d
        layout = 0
    else:
        if not x.is_contiguous():
            x = x.contiguous()
        x_b_stride = c * t_in * h_in * w_in
        if cache_x is not None and cache_x.shape[2] > 0:
            if cache_x.device != x.device or cache_x.dtype != x.dtype:
                cache_x = cache_x.to(device=x.device, dtype=x.dtype)
            if not cache_x.is_contiguous():
                cache_x = cache_x.contiguous()
            t_cache = cache_x.shape[2]
            cache_b_stride = c * t_cache * h_in * w_in
        else:
            cache_x = None
            cache_b_stride = 0
            t_cache = 0
        mem_fmt = torch.contiguous_format
        layout = 1

    if apply_norm and gamma is not None:
        if gamma.device != x.device or gamma.dtype != x.dtype or gamma.ndim != 1 or not gamma.is_contiguous():
            gamma = gamma.to(device=x.device, dtype=x.dtype).reshape(-1).contiguous()
    else:
        gamma = None

    if apply_norm and bias is not None:
        if bias.device != x.device or bias.dtype != x.dtype or bias.ndim != 1 or not bias.is_contiguous():
            bias = bias.to(device=x.device, dtype=x.dtype).reshape(-1).contiguous()
    else:
        bias = None

    t_out = pad_front + t_cache + t_in
    h_out = h_in + pad_top + pad_bottom
    w_out = w_in + pad_left + pad_right
    out = torch.empty((b, c, t_out, h_out, w_out), dtype=x.dtype, device=x.device, memory_format=mem_fmt)

    t_cache_out = min(t_in, save_cache_t) if save_cache_t > 0 else 0
    cache_out = (
        torch.empty((b, c, t_cache_out, h_in, w_in), dtype=x.dtype, device=x.device, memory_format=mem_fmt)
        if t_cache_out > 0
        else None
    )

    rc = lib.wan_rms_norm_silu_pad3d(
        _ptr(x), _ptr(gamma), _ptr(bias), _ptr(cache_x), _ptr(out), _ptr(cache_out),
        b, c, t_in, h_in, w_in,
        t_cache, pad_front, pad_top, pad_bottom, pad_left, pad_right, t_cache_out,
        x_b_stride, cache_b_stride,
        dtype_code, layout, int(apply_norm), int(apply_silu), float(eps),
        _stream(stream, x.device), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "wan_rms_norm_silu_pad3d")
    return out, cache_out


def rms_norm_2d(
    x: torch.Tensor,
    gamma: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-12,
    nhwc: bool = True,
    stream=None,
) -> torch.Tensor:
    """Single-pass 2D RMS_norm for AttentionBlock / RMS_norm(images=True) on [N, C, H, W]."""
    lib = load()
    dtype_code = _DTYPE_CODES.get(x.dtype)
    if dtype_code is None or not x.is_cuda or x.ndim != 4:
        raise ValueError(f"Unsupported input tensor for rms_norm_2d: {x.shape}, {x.dtype}, {x.device}")

    n, c, h, w = x.shape
    if nhwc:
        sb = _nhwc_b_stride(x)
        if sb is None:
            x = x.contiguous(memory_format=torch.channels_last)
            sb = h * w * c
        out = torch.empty((n, c, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
        layout = 0
    else:
        if not x.is_contiguous():
            x = x.contiguous()
        sb = c * h * w
        out = torch.empty((n, c, h, w), dtype=x.dtype, device=x.device)
        layout = 1

    if gamma is not None:
        if gamma.device != x.device or gamma.dtype != x.dtype or gamma.ndim != 1 or not gamma.is_contiguous():
            gamma = gamma.to(device=x.device, dtype=x.dtype).reshape(-1).contiguous()
    if bias is not None:
        if bias.device != x.device or bias.dtype != x.dtype or bias.ndim != 1 or not bias.is_contiguous():
            bias = bias.to(device=x.device, dtype=x.dtype).reshape(-1).contiguous()

    rc = lib.wan_rms_norm_silu_pad3d(
        _ptr(x), _ptr(gamma), _ptr(bias), ctypes.c_void_p(), _ptr(out), ctypes.c_void_p(),
        n, c, 1, h, w,
        0, 0, 0, 0, 0, 0, 0,
        sb, 0,
        dtype_code, layout, 1, 0, float(eps),
        _stream(stream, x.device), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "wan_rms_norm_2d")
    return out


def upsample_pad2d_ndhwc(
    x: torch.Tensor,
    scale_hw: int = 2,
    interleave_t: bool = False,
    pad_hw: tuple[int, int, int, int] = (1, 1, 1, 1),
    stream=None,
) -> torch.Tensor:
    """Fused optional temporal channel-to-time interleave + nearest-exact upsample + spatial zero-pad in NDHWC.

    When ``interleave_t=True``, ``x`` has shape ``[B, 2*C, T, H, W]`` (output of ``upsample3d.time_conv``)
    and output has shape ``[B, C, 2*T, H*scale_hw + pad_top + pad_bottom, W*scale_hw + pad_left + pad_right]``.
    """
    lib = load()
    dtype_code = _DTYPE_CODES.get(x.dtype)
    if dtype_code is None or not x.is_cuda or x.ndim != 5:
        raise ValueError(f"Unsupported input tensor for upsample_pad2d_ndhwc: {x.shape}, {x.dtype}, {x.device}")

    x, x_b_stride = _ensure_ndhwc_slice(x)
    b, c_in, t_in, h_in, w_in = x.shape
    pad_top, pad_bottom, pad_left, pad_right = pad_hw
    if interleave_t:
        if c_in % 2 != 0:
            raise ValueError(f"interleave_t requires even channels, got {c_in}")
        c_out = c_in // 2
        t_out = t_in * 2
    else:
        c_out = c_in
        t_out = t_in

    h_out = h_in * scale_hw + pad_top + pad_bottom
    w_out = w_in * scale_hw + pad_left + pad_right
    out = torch.empty((b, c_out, t_out, h_out, w_out), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)

    rc = lib.wan_upsample_pad2d_ndhwc(
        _ptr(x), _ptr(out),
        b, c_out, t_in, h_in, w_in,
        x_b_stride, int(interleave_t), int(scale_hw),
        pad_top, pad_bottom, pad_left, pad_right,
        dtype_code, _stream(stream, x.device), _ERR, ctypes.sizeof(_ERR),
    )
    _check(rc, "wan_upsample_pad2d_ndhwc")
    return out
