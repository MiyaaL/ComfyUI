"""Block-Sparse INT8 3D Self-Attention for Wan 2.2 Animate (SM89 CUDA DLL).

Wraps ``custom_nodes/wan_animate_prep/csrc/build/wan_sparse_attn.dll`` and consumes
``comfy_kitchen.PrequantizedInt8Attention`` directly with zero redundant quantization.
Exposes ``wan_sparse_int8_attention`` (compatible with ``@wrap_attn``,
``.container_function``, and ``.prequantized_function``) and falls back cleanly to
dense ``comfy_kitchen.int8_attention`` whenever disabled, unsupported, or short-seq.
"""

from __future__ import annotations

import ctypes
import logging
import os

import comfy_kitchen
import torch
from comfy_kitchen.sage_attention import PrequantizedInt8Attention

from comfy.ldm.modules.attention import (
    _comfy_kitchen_int8_inputs,
    attention_comfy_kitchen_int8,
    attention_pytorch,
    wrap_attn,
)

_LOG2E = 1.4426950408889634
_DEFAULT_TOPK_DENSITY = 0.40
_DEFAULT_MIN_SEQ_LEN = 12000
_DEFAULT_TEMPORAL_RADIUS = 1

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_DLL = None
_DLL_FAILED = False
_ERR = ctypes.create_string_buffer(2048)


def _dll_candidates() -> list[str]:
    return [
        os.environ.get("WAN_SPARSE_ATTN_DLL", ""),
        os.path.join(
            _REPO,
            "custom_nodes",
            "wan_animate_prep",
            "csrc",
            "build",
            "wan_sparse_attn.dll",
        ),
    ]


def _cuda_dirs() -> list[str]:
    cuda = os.environ.get(
        "CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
    )
    return [
        os.path.join(os.path.dirname(torch.__file__), "lib"),
        os.path.join(cuda, "bin"),
    ]


def load():
    """Load ``wan_sparse_attn.dll`` lazily; return None if unavailable."""
    global _DLL, _DLL_FAILED
    if _DLL is not None:
        return _DLL
    if _DLL_FAILED:
        return None
    path = next((p for p in _dll_candidates() if p and os.path.isfile(p)), None)
    if path is None:
        _DLL_FAILED = True
        return None
    for d in _cuda_dirs():
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
    try:
        lib = ctypes.CDLL(path)
        ptr = ctypes.c_void_p
        i32 = ctypes.c_int
        f32 = ctypes.c_float
        err_p = ctypes.c_char_p

        lib.wan_sparse_pool_qkv_int8.argtypes = [
            ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
            i32, i32, i32, i32, i32, i32, i32,
            ptr, err_p, i32,
        ]
        lib.wan_sparse_pool_qkv_int8.restype = i32

        lib.wan_sparse_route_blocks.argtypes = [
            ptr, ptr, ptr, ptr, ptr, ptr,
            i32, i32, i32, i32,
            i32, i32, i32, i32, i32, i32,
            ptr, err_p, i32,
        ]
        lib.wan_sparse_route_blocks.restype = i32

        lib.wan_sparse_int8_attend.argtypes = [
            ptr, ptr, ptr, ptr,
            ptr, ptr, ptr,
            ptr, ptr,
            ptr, ptr, ptr,
            i32, i32, i32, i32, i32, i32, i32,
            f32, i32,
            ptr, err_p, i32,
        ]
        lib.wan_sparse_int8_attend.restype = i32
    except Exception as exc:
        logging.warning("wan_sparse_attn: failed to load %s: %r", path, exc)
        _DLL_FAILED = True
        return None

    _DLL = lib
    logging.info("wan_sparse_attn: loaded SM89 block-sparse INT8 kernel from %s", path)
    return _DLL


def is_available(device: torch.device | None = None) -> bool:
    """Return True if the SM89 sparse INT8 DLL is present and the GPU supports it."""
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    if not comfy_kitchen.int8_attention_is_available(device):
        return False
    try:
        if torch.cuda.get_device_capability(device) < (8, 9):
            return False
    except Exception:
        return False
    return load() is not None


def is_enabled(device: torch.device | None = None) -> bool:
    """Return True if Wan Animate block-sparse INT8 attention is enabled and available."""
    if os.environ.get("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1") == "0":
        return False
    return is_available(device)


def min_seq_len() -> int:
    """Return the active minimum sequence length threshold for sparse INT8 attention."""
    return _env_int("COMFY_WAN_ANIMATE_SPARSE_MIN_SEQ", _DEFAULT_MIN_SEQ_LEN, 0, 1_000_000)


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "")
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    if val != val:
        return default
    return max(lo, min(hi, val))


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(name, "")
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return max(lo, min(hi, val))


def _check_rc(rc: int, what: str) -> None:
    if rc != 0:
        msg = _ERR.value.decode("utf-8", "replace")
        raise RuntimeError(f"{what} failed (rc={rc}): {msg}")


def _extract_3d_geometry(
    nq: int,
    nk: int,
    transformer_options: dict | None,
) -> tuple[int, int, int]:
    """Return ``(frame_tokens, img_offset, sink_tokens)`` for 3D video self-attention."""
    if transformer_options:
        grid = transformer_options.get("wan_grid_sizes")
        if grid is None:
            grid = transformer_options.get("grid_sizes")
        img_offset = int(transformer_options.get("wan_img_offset", 0) or 0)
        if grid is not None and len(grid) == 3:
            t_p, h_p, w_p = int(grid[0]), int(grid[1]), int(grid[2])
            if t_p >= 1 and h_p >= 1 and w_p >= 1:
                frame_tokens = h_p * w_p
                if img_offset >= 0 and img_offset + t_p * frame_tokens == nk and nq == nk:
                    # Keep optional ref_conv prefix + all Frame 0 reference tokens exact.
                    sink_tokens = img_offset + frame_tokens
                    return frame_tokens, img_offset, sink_tokens
    # Unknown/non-3D layout: keep first ~5% tokens (up to 13 blocks) as sink + 1D local band.
    return 0, 0, min(nk, 1664)


def _can_run_sparse_prequantized(
    quantized: PrequantizedInt8Attention,
    min_seq_len: int,
) -> bool:
    if quantized.attn_mask is not None:
        return False
    if quantized.original_head_dim != 128 or quantized.cta_k != 128:
        return False
    q = quantized.q
    k = quantized.k
    v = quantized.v
    if not q.is_cuda or q.ndim != 4 or k.ndim != 4 or v.ndim != 2:
        return False
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype != torch.int8:
        return False
    if q.shape[3] != 128 or k.shape[3] != 128:
        return False
    batch, q_heads, nq, _ = q.shape
    k_batch, kv_heads, nk, _ = k.shape
    if batch != k_batch or q_heads % kv_heads != 0:
        return False
    if nq < min_seq_len or nk < min_seq_len:
        return False
    num_k_blk = (nk + 127) // 128
    if num_k_blk > 65535 or v.shape[1] < num_k_blk * 128:
        return False
    if quantized.input_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    return is_available(q.device)


def wan_sparse_int8_attention_from_prequantized(
    quantized: PrequantizedInt8Attention,
    transformer_options: dict | None = None,
    *,
    density: float | None = None,
    use_tail: bool | None = None,
    temporal_radius: int | None = None,
    min_seq_len: int | None = None,
) -> torch.Tensor:
    """Run SM89 block-sparse INT8 attention directly on ``PrequantizedInt8Attention``.

    Returns ``[B, H_q, Nq, original_head_dim]`` matching
    :func:`comfy_kitchen.int8_attention_from_prequantized`.
    """
    if not isinstance(quantized, PrequantizedInt8Attention):
        raise TypeError(
            "quantized must be a PrequantizedInt8Attention instance, got "
            f"{type(quantized).__name__}"
        )

    if min_seq_len is None:
        if os.environ.get("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1") == "0":
            return comfy_kitchen.int8_attention_from_prequantized(quantized)
        eff_min_seq = _env_int("COMFY_WAN_ANIMATE_SPARSE_MIN_SEQ", _DEFAULT_MIN_SEQ_LEN, 0, 1_000_000)
    else:
        eff_min_seq = max(0, int(min_seq_len))

    if not _can_run_sparse_prequantized(quantized, eff_min_seq):
        return comfy_kitchen.int8_attention_from_prequantized(quantized)

    lib = load()
    if lib is None:
        return comfy_kitchen.int8_attention_from_prequantized(quantized)

    q_i8 = quantized.q if quantized.q.is_contiguous() else quantized.q.contiguous()
    k_i8 = quantized.k if quantized.k.is_contiguous() else quantized.k.contiguous()
    v_i8 = quantized.v if quantized.v.is_contiguous() else quantized.v.contiguous()
    q_scale = quantized.q_scale if quantized.q_scale.is_contiguous() else quantized.q_scale.contiguous()
    k_scale = quantized.k_scale if quantized.k_scale.is_contiguous() else quantized.k_scale.contiguous()
    v_scale = quantized.v_scale if quantized.v_scale.is_contiguous() else quantized.v_scale.contiguous()

    batch, q_heads, nq, head_dim = q_i8.shape
    _, kv_heads, nk, _ = k_i8.shape
    padded_k = v_i8.shape[1]
    num_q_blk = (nq + 127) // 128
    num_k_blk = (nk + 127) // 128
    device = q_i8.device

    eff_density = (
        _env_float("COMFY_WAN_ANIMATE_SPARSE_TOPK", _DEFAULT_TOPK_DENSITY, 0.05, 1.0)
        if density is None
        else max(0.01, min(1.0, float(density)))
    )
    eff_use_tail = (
        os.environ.get("COMFY_WAN_ANIMATE_SPARSE_TAIL", "0") != "0"
        if use_tail is None
        else bool(use_tail)
    )
    eff_temporal_radius = (
        _env_int("COMFY_WAN_ANIMATE_SPARSE_TEMPORAL_RADIUS", _DEFAULT_TEMPORAL_RADIUS, 0, 16)
        if temporal_radius is None
        else max(0, int(temporal_radius))
    )

    target_k = num_k_blk if eff_density >= 1.0 else max(1, min(num_k_blk, int(round(eff_density * num_k_blk))))
    need_routing = target_k < num_k_blk
    need_tail = eff_use_tail and need_routing

    frame_tokens, img_offset, sink_tokens = _extract_3d_geometry(nq, nk, transformer_options)
    if frame_tokens == 0 and temporal_radius is None:
        eff_temporal_radius = max(eff_temporal_radius, 2)

    stream = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    out_dtype = torch.bfloat16 if quantized.input_dtype == torch.float32 else quantized.input_dtype
    out_code = 1 if out_dtype == torch.float16 else 0

    active_idx = torch.empty((batch, q_heads, num_q_blk, num_k_blk), dtype=torch.uint16, device=device)
    active_count = torch.empty((batch, q_heads, num_q_blk), dtype=torch.int32, device=device)

    if need_routing:
        q_mean = torch.empty((batch, q_heads, num_q_blk, head_dim), dtype=torch.float32, device=device)
        k_mean = torch.empty((batch, kv_heads, num_k_blk, head_dim), dtype=torch.float32, device=device)
        v_sum = (
            torch.empty((batch, kv_heads, num_k_blk, head_dim), dtype=torch.float32, device=device)
            if need_tail
            else None
        )
        rc = lib.wan_sparse_pool_qkv_int8(
            q_i8.data_ptr(),
            q_scale.data_ptr(),
            q_mean.data_ptr(),
            k_i8.data_ptr(),
            k_scale.data_ptr(),
            k_mean.data_ptr(),
            v_i8.data_ptr() if need_tail else 0,
            v_sum.data_ptr() if need_tail else 0,
            batch,
            q_heads,
            kv_heads,
            nq,
            nk,
            padded_k,
            int(need_tail),
            stream,
            _ERR,
            ctypes.sizeof(_ERR),
        )
        _check_rc(rc, "wan_sparse_pool_qkv_int8")

        km_for_bmm = (
            k_mean
            if q_heads == kv_heads
            else k_mean.repeat_interleave(q_heads // kv_heads, dim=1)
        )
        scores = torch.bmm(
            q_mean.reshape(batch * q_heads, num_q_blk, head_dim),
            km_for_bmm.reshape(batch * q_heads, num_k_blk, head_dim).transpose(1, 2),
        )
        scores.mul_(float(quantized.attention_scale) * _LOG2E)
        scores = scores.view(batch, q_heads, num_q_blk, num_k_blk)
        del q_mean, k_mean, km_for_bmm
    else:
        scores = torch.empty((1,), dtype=torch.float32, device=device)
        v_sum = None

    p_tail = (
        torch.empty((batch, q_heads, num_q_blk, num_k_blk), dtype=torch.float32, device=device)
        if need_tail
        else None
    )
    tail_m = (
        torch.empty((batch, q_heads, num_q_blk), dtype=torch.float32, device=device)
        if need_tail
        else None
    )
    tail_d = (
        torch.empty((batch, q_heads, num_q_blk), dtype=torch.float32, device=device)
        if need_tail
        else None
    )

    rc = lib.wan_sparse_route_blocks(
        scores.data_ptr(),
        active_idx.data_ptr(),
        active_count.data_ptr(),
        p_tail.data_ptr() if need_tail else 0,
        tail_m.data_ptr() if need_tail else 0,
        tail_d.data_ptr() if need_tail else 0,
        batch,
        q_heads,
        nq,
        nk,
        frame_tokens,
        img_offset,
        sink_tokens,
        eff_temporal_radius,
        target_k,
        int(need_tail),
        stream,
        _ERR,
        ctypes.sizeof(_ERR),
    )
    _check_rc(rc, "wan_sparse_route_blocks")
    del scores

    tail_o = None
    if need_tail:
        vs_for_bmm = (
            v_sum
            if q_heads == kv_heads
            else v_sum.repeat_interleave(q_heads // kv_heads, dim=1)
        )
        tail_o = torch.bmm(
            p_tail.reshape(batch * q_heads, num_q_blk, num_k_blk),
            vs_for_bmm.reshape(batch * q_heads, num_k_blk, head_dim),
        ).view(batch, q_heads, num_q_blk, head_dim)
        del p_tail, v_sum, vs_for_bmm

    out = torch.empty((batch, q_heads, nq, head_dim), dtype=out_dtype, device=device)
    rc = lib.wan_sparse_int8_attend(
        q_i8.data_ptr(),
        k_i8.data_ptr(),
        v_i8.data_ptr(),
        out.data_ptr(),
        q_scale.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        active_idx.data_ptr(),
        active_count.data_ptr(),
        tail_o.data_ptr() if tail_o is not None else 0,
        tail_m.data_ptr() if tail_m is not None else 0,
        tail_d.data_ptr() if tail_d is not None else 0,
        batch,
        q_heads,
        kv_heads,
        nq,
        nk,
        num_k_blk,
        padded_k,
        float(quantized.attention_scale),
        out_code,
        stream,
        _ERR,
        ctypes.sizeof(_ERR),
    )
    _check_rc(rc, "wan_sparse_int8_attend")

    out = out[..., : quantized.original_head_dim]
    return out.float() if quantized.input_dtype == torch.float32 else out


@wrap_attn
def wan_sparse_int8_attention(
    q,
    k,
    v,
    heads,
    mask=None,
    attn_precision=None,
    skip_reshape=False,
    skip_output_reshape=False,
    **kwargs,
):
    """Block-sparse INT8 self-attention with automatic fallback to dense INT8."""
    if kwargs.get("low_precision_attention", True) is False and q.dtype == torch.float32:
        return attention_pytorch(
            q, k, v, heads,
            mask=mask,
            attn_precision=attn_precision,
            skip_reshape=skip_reshape,
            skip_output_reshape=skip_output_reshape,
            **kwargs,
        )
    if mask is not None or not is_enabled(q.device):
        return attention_comfy_kitchen_int8(
            q, k, v, heads,
            mask=mask,
            attn_precision=attn_precision,
            skip_reshape=skip_reshape,
            skip_output_reshape=skip_output_reshape,
            **kwargs,
        )
    q_t, k_t, v_t, mask_t, b, dim_head = _comfy_kitchen_int8_inputs(
        q, k, v, heads, mask, skip_reshape, kwargs.get("enable_gqa", False)
    )
    quantized = comfy_kitchen.prequantize_int8_attention(
        q_t, k_t, v_t,
        scale=kwargs.get("scale", None),
        attn_mask=mask_t,
    )
    out = wan_sparse_int8_attention_from_prequantized(
        quantized,
        transformer_options=kwargs.get("transformer_options"),
    )
    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    return out


def _wan_sparse_int8_attention_containers(
    q,
    k,
    v,
    heads,
    mask=None,
    attn_precision=None,
    skip_reshape=False,
    skip_output_reshape=False,
    **kwargs,
):
    q = q.take()
    k = k.take()
    v = v.take()
    if kwargs.get("low_precision_attention", True) is False and q.dtype == torch.float32:
        return attention_pytorch(
            q, k, v, heads,
            mask=mask,
            attn_precision=attn_precision,
            skip_reshape=skip_reshape,
            skip_output_reshape=skip_output_reshape,
            **kwargs,
        )
    q_t, k_t, v_t, mask_t, b, dim_head = _comfy_kitchen_int8_inputs(
        q, k, v, heads, mask, skip_reshape, kwargs.get("enable_gqa", False)
    )
    del q, k, v
    quantized = comfy_kitchen.prequantize_int8_attention(
        q_t, k_t, v_t,
        scale=kwargs.get("scale", None),
        attn_mask=mask_t,
    )
    del q_t, k_t, v_t
    out = wan_sparse_int8_attention_from_prequantized(
        quantized,
        transformer_options=kwargs.get("transformer_options"),
    )
    if not skip_output_reshape:
        out = out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    return out


wan_sparse_int8_attention.container_function = _wan_sparse_int8_attention_containers
wan_sparse_int8_attention.prequantized_function = wan_sparse_int8_attention_from_prequantized
