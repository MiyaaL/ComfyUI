"""Fused CUDA ops and INT8 memory-bandwidth helpers for Wan 2.2 DiT blocks.

Provides three orthogonal optimizations (all disabled when COMFY_WAN_DIT_FUSED=0):
  4A. Shared-ConvRot activation quantization (and fused AdaLN/LayerNorm+ConvRot256)
      for QKV, Cross-Attention K/V, and FFN up-projection.
  4B. Fused RMSNorm(5120)+3D-RoPE+RHT-128/WHT-4+INT8 prequantization for Q and K
      plus coalesced tiled MMA-permuted INT8 quantization for V, producing an exact
      comfy_kitchen.PrequantizedInt8Attention without intermediate BF16 round-trips.
  4C. Fused residual epilogue via comfy.ops.linear_input_act / cutlass_int8_dequant_residual.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os

import torch
import torch.nn as nn

import comfy.model_management
import comfy.ops
from comfy.quant_ops import QuantizedTensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_DLL_CANDIDATES = (
    os.path.join(_REPO, "custom_nodes", "wan_animate_prep", "csrc", "build", "wan_fused_ops.dll"),
)

_DLL = None
_DLL_FAILED = False
_ERR = ctypes.create_string_buffer(2048)
_CK_CUDA = None
_SCRATCH: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
_ONES_CACHE: dict[tuple[str, int, torch.dtype, int], torch.Tensor] = {}

_DTYPE_TO_CODE = {
    torch.float16: 1,
    torch.bfloat16: 2,
}


def enabled() -> bool:
    """Return True when Wan DiT memory-bandwidth fusion is enabled."""
    return (
        os.environ.get("COMFY_WAN_DIT_FUSED", "1") != "0"
        and not comfy.model_management.in_training
    )


def _dll_paths() -> list[str]:
    override = os.environ.get("COMFY_WAN_FUSED_OPS_DLL", "")
    paths = [override] if override else []
    paths.extend(_DLL_CANDIDATES)
    return paths


def load():
    """Load wan_fused_ops.dll lazily, returning the CDLL handle or None."""
    global _DLL, _DLL_FAILED
    if _DLL is not None:
        return _DLL
    if _DLL_FAILED:
        return None

    path = next((p for p in _dll_paths() if p and os.path.isfile(p)), None)
    if path is None:
        _DLL_FAILED = True
        return None

    cuda_root = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3")
    for directory in (os.path.join(os.path.dirname(torch.__file__), "lib"), os.path.join(cuda_root, "bin")):
        if os.path.isdir(directory):
            try:
                os.add_dll_directory(directory)
            except Exception:
                pass

    try:
        lib = ctypes.CDLL(path)
        p = ctypes.c_void_p
        fp = ctypes.POINTER(ctypes.c_float)
        i32 = ctypes.c_int
        i64 = ctypes.c_int64
        f32 = ctypes.c_float
        err = ctypes.c_char_p

        lib.wan_adaln_convrot256_quant.argtypes = [
            p, p, p, f32, i32, p, fp, i32, i32, i32, p, err, i32,
        ]
        lib.wan_adaln_convrot256_quant.restype = i32

        lib.wan_q_rmsnorm_rope_int8_quant.argtypes = [
            p, p, f32, fp, i64, i64, p, fp, i32, i32, i32, i32, i32, p, err, i32,
        ]
        lib.wan_q_rmsnorm_rope_int8_quant.restype = i32

        lib.wan_k_rmsnorm_rope_int8_quant.argtypes = [
            p, p, f32, fp, i64, i64, fp, fp, p, fp, i32, i32, i32, i32, i32, i32, p, err, i32,
        ]
        lib.wan_k_rmsnorm_rope_int8_quant.restype = i32

        lib.wan_v_int8_quant.argtypes = [
            p, fp, p, fp, i32, i32, i32, i32, i32, p, err, i32,
        ]
        lib.wan_v_int8_quant.restype = i32
    except Exception as exc:
        logging.warning("[wan_fused_ops] failed to load %s: %r", path, exc)
        _DLL_FAILED = True
        return None

    _DLL = lib
    logging.info("[wan_fused_ops] loaded fused CUDA kernels: %s", path)
    return _DLL


def available() -> bool:
    """Return True when the fused CUDA DLL is loaded and CUDA is available."""
    return torch.cuda.is_available() and load() is not None


def _get_ck_cuda():
    global _CK_CUDA
    if _CK_CUDA is None:
        import comfy_kitchen.backends.cuda as ckcuda

        _CK_CUDA = ckcuda
    return _CK_CUDA


def _f32_ptr(tensor: torch.Tensor):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_float))


def _check_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op_name}: {_ERR.value.decode('utf-8', 'replace')}")


def _scratch_f32(device: torch.device, name: str, count: int) -> torch.Tensor:
    key = (device.type, device.index if device.index is not None else 0)
    bank = _SCRATCH.setdefault(key, {})
    buf = bank.get(name)
    if buf is None or buf.numel() < count:
        buf = torch.empty((count,), dtype=torch.float32, device=device)
        bank[name] = buf
    return buf


def cached_ones(device: torch.device, dtype: torch.dtype, size: int) -> torch.Tensor:
    """Return a cached 1D ones vector of shape [size] for unit-scale residual epilogues."""
    idx = device.index if device.index is not None else 0
    key = (device.type, idx, dtype, size)
    vec = _ONES_CACHE.get(key)
    if vec is None:
        vec = torch.ones((size,), dtype=dtype, device=device)
        _ONES_CACHE[key] = vec
    return vec


def is_convrot_int8_linear(linear: nn.Module, group_size: int = 256) -> bool:
    """Check whether a Linear module can safely use the shared ConvRot-256 INT8 GEMM path."""
    weight = getattr(linear, "weight", None)
    if not isinstance(weight, QuantizedTensor):
        return False
    if weight._layout_cls != "TensorWiseINT8Layout":
        return False
    params = weight._params
    if not getattr(params, "convrot", False):
        return False
    if getattr(params, "convrot_groupsize", 256) != group_size:
        return False
    if getattr(params, "transposed", False):
        return False
    if getattr(linear, "_full_precision_mm", False):
        return False
    if getattr(linear, "comfy_force_forward", False):
        return False
    if getattr(linear, "comfy_force_cast_weights", False):
        return False
    if getattr(linear, "pre_quant_scale", None) is not None:
        return False
    if getattr(linear, "weight_function", ()) or getattr(linear, "bias_function", ()):
        return False
    if getattr(linear, "weight_lowvram_function", None) is not None:
        return False
    if getattr(linear, "bias_lowvram_function", None) is not None:
        return False
    if getattr(linear, "_forward_hooks", None) or getattr(linear, "_forward_pre_hooks", None):
        return False
    if weight._qdata.ndim != 2 or (weight._qdata.shape[1] % group_size) != 0:
        return False
    return True


def quantize_convrot256(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize activation tensor x [..., K] once with comfy_kitchen ConvRot-256."""
    ckcuda = _get_ck_cuda()
    x_2d = x if x.ndim == 2 and x.is_contiguous() else x.reshape(-1, x.shape[-1]).contiguous()
    return ckcuda.quantize_int8_rowwise_convrot64(x_2d, 256)


def can_use_adaln_convrot256(x: torch.Tensor, scale: torch.Tensor | None, shift: torch.Tensor | None) -> bool:
    """Check whether x and optional 1D broadcast scale/shift qualify for fused AdaLN/LN + ConvRot-256."""
    if not enabled() or not available():
        return False
    if not x.is_cuda or x.requires_grad or x.dtype not in _DTYPE_TO_CODE:
        return False
    k = x.shape[-1]
    if k <= 0 or (k % 256) != 0 or k > 16384:
        return False
    if scale is not None and (scale.numel() != k or scale.requires_grad):
        return False
    if shift is not None and (shift.numel() != k or shift.requires_grad):
        return False
    return True


def adaln_convrot256_quant(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    shift: torch.Tensor | None,
    eps: float,
    add_one: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm/AdaLN + ConvRot H256 + per-row INT8 quantization.

    Computes ConvRot256_INT8(LayerNorm(x, eps) * ((1 + scale) if add_one else scale) + shift)
    in a single HBM pass without materializing the BF16/FP16 normalized tensor.
    """
    lib = load()
    if lib is None:
        raise RuntimeError("wan_fused_ops.dll is not available")
    x_2d = x if x.ndim == 2 and x.is_contiguous() else x.reshape(-1, x.shape[-1]).contiguous()
    if x_2d.data_ptr() % 16 != 0:
        x_2d = x_2d.clone()
    m, k = x_2d.shape

    def _prep_vec(v: torch.Tensor | None) -> torch.Tensor | None:
        if v is None:
            return None
        t = v.reshape(k)
        if t.device != x_2d.device or t.dtype != x_2d.dtype or not t.is_contiguous():
            t = t.to(device=x_2d.device, dtype=x_2d.dtype).contiguous()
        if t.data_ptr() % 16 != 0:
            t = t.clone()
        return t

    sc = _prep_vec(scale)
    sh = _prep_vec(shift)
    q_out = torch.empty((m, k), dtype=torch.int8, device=x_2d.device)
    s_out = torch.empty((m, 1), dtype=torch.float32, device=x_2d.device)

    stream_ptr = torch.cuda.current_stream(x_2d.device).cuda_stream
    rc = lib.wan_adaln_convrot256_quant(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(sc.data_ptr()) if sc is not None else ctypes.c_void_p(),
        ctypes.c_void_p(sh.data_ptr()) if sh is not None else ctypes.c_void_p(),
        float(eps),
        1 if add_one else 0,
        ctypes.c_void_p(q_out.data_ptr()),
        _f32_ptr(s_out),
        m,
        k,
        _DTYPE_TO_CODE[x_2d.dtype],
        ctypes.c_void_p(int(stream_ptr)),
        _ERR,
        ctypes.sizeof(_ERR),
    )
    _check_rc(rc, "wan_adaln_convrot256_quant")
    return q_out, s_out


def int8_linear_from_quantized(
    linear: nn.Module,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    orig_shape: tuple[int, ...],
    out_dtype: torch.dtype,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run ConvRot INT8 linear using pre-quantized (x_q, x_scale) with full CastBiasWeightContext safety."""
    comfy.ops.run_every_op()
    ckcuda = _get_ck_cuda()
    C = ckcuda._C
    wrap = ckcuda._wrap_for_dlpack

    m = x_q.shape[0]
    device = x_q.device
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    output_dtype_code = ckcuda.DTYPE_TO_CODE[out_dtype]

    with comfy.ops.CastBiasWeightContext(
        linear,
        input=None,
        dtype=linear.weight.dtype,
        device=device,
        bias_dtype=out_dtype,
        offloadable=True,
        compute_dtype=out_dtype,
        want_requant=True,
    ) as (weight, bias):
        if not isinstance(weight, QuantizedTensor):
            raise RuntimeError("int8_linear_from_quantized: cast weight is not QuantizedTensor")
        w_qdata = weight._qdata
        if not w_qdata.is_contiguous():
            w_qdata = w_qdata.contiguous()
        n = w_qdata.shape[0]
        w_scale = ckcuda._int8_weight_scale_arg(weight._params.scale, device)
        bias_arg = (
            ckcuda._gemm_vector_arg(bias, device, out_dtype)
            if bias is not None
            else ckcuda._empty_cuda_tensor(device, out_dtype)
        )

        out = torch.empty((m, n), dtype=out_dtype, device=device)
        fused_residual_done = False
        used_cutlass = False

        if (
            not ckcuda._DISABLE_CUTLASS_INT8
            and ckcuda._cuda_device_supports_cutlass_int8_dequant(x_q)
            and m > 2
        ):
            ws_cutlass = w_scale if w_scale.numel() == n else w_scale.expand(n).contiguous()
            resid_2d = None
            if (
                residual is not None
                and residual_scale is not None
                and residual.dtype == out_dtype
                and residual_scale.dtype == out_dtype
                and residual_scale.numel() == n
            ):
                resid_2d = residual.reshape(m, n).contiguous()
                if not ckcuda._aligned16(resid_2d):
                    resid_2d = None
            if resid_2d is not None:
                used_cutlass = C.cutlass_int8_dequant_residual(
                    wrap(x_q),
                    wrap(w_qdata),
                    wrap(x_scale),
                    wrap(ws_cutlass),
                    wrap(bias_arg),
                    wrap(ckcuda._gemm_vector_arg(residual_scale.reshape(n), device, out_dtype)),
                    wrap(resid_2d),
                    wrap(out),
                    output_dtype_code,
                    stream_ptr,
                )
                fused_residual_done = bool(used_cutlass)
            if not used_cutlass:
                used_cutlass = C.cutlass_int8_dequant(
                    wrap(x_q),
                    wrap(w_qdata),
                    wrap(x_scale),
                    wrap(ws_cutlass),
                    wrap(bias_arg),
                    wrap(out),
                    output_dtype_code,
                    stream_ptr,
                )

        if not used_cutlass:
            out_int32 = torch.empty((m, n), dtype=torch.int32, device=device)
            C.cublas_gemm_int8(
                wrap(x_q),
                wrap(w_qdata),
                wrap(out_int32),
                wrap(ckcuda.get_cublas_workspace()),
                stream_ptr,
            )
            C.dequantize_int8_linear(
                wrap(out_int32),
                wrap(x_scale),
                wrap(w_scale),
                wrap(bias_arg),
                wrap(out),
                output_dtype_code,
                stream_ptr,
            )

    if len(orig_shape) != 2:
        out = out.reshape(*orig_shape[:-1], n)
    if residual is not None and not fused_residual_done:
        out = torch.addcmul(residual, out, residual_scale)
    return out


def _is_plain_rmsnorm_or_identity(mod: nn.Module) -> bool:
    if isinstance(mod, nn.Identity):
        return True
    if not isinstance(mod, nn.RMSNorm):
        return False
    if getattr(mod, "comfy_force_forward", False):
        return False
    if getattr(mod, "weight_function", ()) or getattr(mod, "weight_lowvram_function", None) is not None:
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return True


def is_plain_layernorm(mod: nn.Module, affine: bool) -> bool:
    """Return True if mod is a plain LayerNorm without hooks/patches matching elementwise_affine."""
    if not isinstance(mod, nn.LayerNorm):
        return False
    if bool(mod.elementwise_affine) != affine:
        return False
    if getattr(mod, "comfy_force_forward", False):
        return False
    if getattr(mod, "weight_function", ()) or getattr(mod, "bias_function", ()):
        return False
    if getattr(mod, "weight_lowvram_function", None) is not None or getattr(mod, "bias_lowvram_function", None) is not None:
        return False
    if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
        return False
    return True


def layernorm_convrot256_quant(x: torch.Tensor, norm: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused affine LayerNorm + ConvRot-256 + rowwise INT8 quant with CastBiasWeightContext safety."""
    comfy.ops.run_every_op()
    eps = float(getattr(norm, "eps", 1e-6) or 1e-6)
    with _cast_norm_weight_ctx(norm, x) as (weight, bias):
        return adaln_convrot256_quant(x, weight, bias, eps, add_one=False)


def can_use_fused_qkv_prequant(
    x: torch.Tensor,
    freqs: torch.Tensor | None,
    norm_q: nn.Module,
    norm_k: nn.Module,
    num_heads: int,
    head_dim: int,
) -> bool:
    """Return True if WanSelfAttention can use the fused RMSNorm+RoPE+INT8-PreQuant kernels."""
    if not enabled() or not available():
        return False
    if not x.is_cuda or x.requires_grad or x.dtype not in _DTYPE_TO_CODE:
        return False
    if head_dim != 128 or num_heads <= 0 or num_heads > 128:
        return False
    if x.ndim != 3 or x.shape[-1] != num_heads * head_dim:
        return False
    if not _is_plain_rmsnorm_or_identity(norm_q) or not _is_plain_rmsnorm_or_identity(norm_k):
        return False
    if freqs is not None:
        if not freqs.is_cuda or freqs.dtype != torch.float32:
            return False
        if freqs.ndim != 6 or freqs.shape[2] != 1 or tuple(freqs.shape[3:]) != (64, 2, 2):
            return False
        if freqs.shape[0] not in (1, x.shape[0]) or freqs.shape[1] < x.shape[1]:
            return False
        if freqs.stride(3) != 4 or freqs.stride(4) != 2 or freqs.stride(5) != 1:
            return False
        if (freqs.stride(1) % 4) != 0 or (freqs.shape[0] > 1 and (freqs.stride(0) % 4) != 0):
            return False
    return True


@contextlib.contextmanager
def _cast_norm_weight_ctx(norm: nn.Module, ref: torch.Tensor):
    if isinstance(norm, nn.Identity) or getattr(norm, "weight", None) is None:
        yield None, None
        return
    if hasattr(norm, "cast_weight"):
        with norm.cast_weight(ref) as pair:
            yield pair
        return
    if isinstance(norm, comfy.ops.CastWeightBiasOp) and hasattr(norm, "bias"):
        with comfy.ops.CastBiasWeightContext(norm, ref, offloadable=True) as pair:
            yield pair
        return
    weight = comfy.model_management.cast_to(norm.weight, dtype=ref.dtype, device=ref.device)
    bias = getattr(norm, "bias", None)
    if bias is not None:
        bias = comfy.model_management.cast_to(bias, dtype=ref.dtype, device=ref.device)
    yield weight, bias


def fuse_q_rmsnorm_rope_int8(
    q_raw: torch.Tensor,
    norm_q: nn.Module,
    freqs: torch.Tensor | None,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass RMSNorm(C) + 3D RoPE + RHT-128/WHT-4 + per-thread INT8 quant for Q."""
    lib = load()
    if lib is None:
        raise RuntimeError("wan_fused_ops.dll is not available")
    q_c = q_raw if q_raw.is_contiguous() else q_raw.contiguous()
    b, s = q_c.shape[:2]
    num_q_blocks = (s + 127) // 128
    q_int8 = torch.empty((b, num_heads, s, 128), dtype=torch.int8, device=q_c.device)
    q_scale = torch.empty((b, num_heads, num_q_blocks * 32), dtype=torch.float32, device=q_c.device)

    use_rht128 = 1 if s >= 512 else 0
    freqs_ptr = _f32_ptr(freqs) if freqs is not None else ctypes.POINTER(ctypes.c_float)()
    freqs_sb = 0 if (freqs is None or freqs.shape[0] == 1) else freqs.stride(0)
    freqs_ss = 0 if freqs is None else freqs.stride(1)
    eps = float(getattr(norm_q, "eps", 1e-6) or 1e-6)
    stream_ptr = torch.cuda.current_stream(q_c.device).cuda_stream

    with _cast_norm_weight_ctx(norm_q, q_c) as (nw, _):
        if nw is not None and not nw.is_contiguous():
            nw = nw.contiguous()
        rc = lib.wan_q_rmsnorm_rope_int8_quant(
            ctypes.c_void_p(q_c.data_ptr()),
            ctypes.c_void_p(nw.data_ptr()) if nw is not None else ctypes.c_void_p(),
            eps,
            freqs_ptr,
            freqs_sb,
            freqs_ss,
            ctypes.c_void_p(q_int8.data_ptr()),
            _f32_ptr(q_scale),
            b,
            num_heads,
            s,
            use_rht128,
            _DTYPE_TO_CODE[q_c.dtype],
            ctypes.c_void_p(int(stream_ptr)),
            _ERR,
            ctypes.sizeof(_ERR),
        )
        _check_rc(rc, "wan_q_rmsnorm_rope_int8_quant")

    return q_int8, q_scale


def fuse_k_rmsnorm_rope_int8(
    k_raw: torch.Tensor,
    norm_k: nn.Module,
    freqs: torch.Tensor | None,
    num_heads: int,
    cta_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """2-stage RMSNorm(C) + 3D RoPE + K-mean sub + RHT-128/WHT-4 + per-thread INT8 quant for K."""
    lib = load()
    if lib is None:
        raise RuntimeError("wan_fused_ops.dll is not available")
    k_c = k_raw if k_raw.is_contiguous() else k_raw.contiguous()
    b, s = k_c.shape[:2]
    num_k_blocks = (s + cta_k - 1) // cta_k
    k_int8 = torch.empty((b, num_heads, s, 128), dtype=torch.int8, device=k_c.device)
    k_scale = torch.empty((b, num_heads, num_k_blocks * 4), dtype=torch.float32, device=k_c.device)

    rstd_buf = _scratch_f32(k_c.device, "k_rstd", b * s)

    use_rht128 = 1 if s >= 512 else 0
    freqs_ptr = _f32_ptr(freqs) if freqs is not None else ctypes.POINTER(ctypes.c_float)()
    freqs_sb = 0 if (freqs is None or freqs.shape[0] == 1) else freqs.stride(0)
    freqs_ss = 0 if freqs is None else freqs.stride(1)
    eps = float(getattr(norm_k, "eps", 1e-6) or 1e-6)
    stream_ptr = torch.cuda.current_stream(k_c.device).cuda_stream

    with _cast_norm_weight_ctx(norm_k, k_c) as (nw, _):
        if nw is not None and not nw.is_contiguous():
            nw = nw.contiguous()
        rc = lib.wan_k_rmsnorm_rope_int8_quant(
            ctypes.c_void_p(k_c.data_ptr()),
            ctypes.c_void_p(nw.data_ptr()) if nw is not None else ctypes.c_void_p(),
            eps,
            freqs_ptr,
            freqs_sb,
            freqs_ss,
            _f32_ptr(rstd_buf),
            ctypes.POINTER(ctypes.c_float)(),
            ctypes.c_void_p(k_int8.data_ptr()),
            _f32_ptr(k_scale),
            b,
            num_heads,
            s,
            cta_k,
            use_rht128,
            _DTYPE_TO_CODE[k_c.dtype],
            ctypes.c_void_p(int(stream_ptr)),
            _ERR,
            ctypes.sizeof(_ERR),
        )
        _check_rc(rc, "wan_k_rmsnorm_rope_int8_quant")

    return k_int8, k_scale


def fuse_v_int8(
    v_raw: torch.Tensor,
    num_heads: int,
    cta_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coalesced 2-stage per-channel V quantizer with 16-element MMA permutation."""
    lib = load()
    if lib is None:
        raise RuntimeError("wan_fused_ops.dll is not available")
    v_c = v_raw if v_raw.is_contiguous() else v_raw.contiguous()
    b, s, _ = v_c.shape
    padded_k = ((s + cta_k - 1) // cta_k) * cta_k
    v_int8 = torch.empty((b * num_heads * 128, padded_k), dtype=torch.int8, device=v_c.device)
    v_scale = torch.empty((b * num_heads * 128,), dtype=torch.float32, device=v_c.device)
    v_amax_buf = _scratch_f32(v_c.device, "v_amax", b * num_heads * 128)

    stream_ptr = torch.cuda.current_stream(v_c.device).cuda_stream
    rc = lib.wan_v_int8_quant(
        ctypes.c_void_p(v_c.data_ptr()),
        _f32_ptr(v_amax_buf),
        ctypes.c_void_p(v_int8.data_ptr()),
        _f32_ptr(v_scale),
        b,
        num_heads,
        s,
        padded_k,
        _DTYPE_TO_CODE[v_c.dtype],
        ctypes.c_void_p(int(stream_ptr)),
        _ERR,
        ctypes.sizeof(_ERR),
    )
    _check_rc(rc, "wan_v_int8_quant")
    return v_int8, v_scale


def select_cta_k(seq_len: int) -> int:
    """Match comfy_kitchen.sage_attention._select_cta_k(128, seq_len, has_mask=False)."""
    return 128 if seq_len > 1024 else 64


def build_prequantized_int8_attention(
    q_int8: torch.Tensor,
    q_scale: torch.Tensor,
    k_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_int8: torch.Tensor,
    v_scale: torch.Tensor,
    input_dtype: torch.dtype,
    cta_k: int,
    head_dim: int = 128,
):
    """Construct a comfy_kitchen.PrequantizedInt8Attention from fused prequantized buffers."""
    from comfy_kitchen.sage_attention import PrequantizedInt8Attention

    return PrequantizedInt8Attention(
        q=q_int8,
        k=k_int8,
        v=v_int8,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        original_head_dim=head_dim,
        input_dtype=input_dtype,
        attention_scale=head_dim ** -0.5,
        cta_k=cta_k,
        attn_mask=None,
    )


def run_prequantized_attention(preq, preq_fn, transformer_options):
    """Execute prequantized INT8 attention via custom preq_fn or comfy_kitchen dense INT8."""
    if preq_fn is not None:
        return preq_fn(preq, transformer_options=transformer_options)
    import comfy_kitchen

    return comfy_kitchen.int8_attention_from_prequantized(preq)


def can_fuse_residual(
    residual: torch.Tensor | None,
    residual_scale: torch.Tensor | None,
    out_features: int,
) -> bool:
    """Return True when residual + residual_scale can be fused into the linear epilogue."""
    return (
        enabled()
        and residual is not None
        and residual_scale is not None
        and residual.is_cuda
        and not residual.requires_grad
        and not residual_scale.requires_grad
        and residual.dtype in _DTYPE_TO_CODE
        and residual_scale.dtype == residual.dtype
        and residual_scale.numel() == out_features
    )
