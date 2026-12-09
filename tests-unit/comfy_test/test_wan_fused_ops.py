import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops
import comfy.wan_fused_ops as wfo
from comfy.ldm.flux.layers import EmbedND
from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.modules.attention import attention_comfy_kitchen_int8
from comfy.ldm.wan.model import WanAttentionBlock
from comfy.quant_ops import QuantizedTensor, TensorWiseINT8Layout

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for Wan DiT fused kernels",
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.reshape(-1).float(), b.reshape(-1).float(), dim=0).item()


def _make_freqs(b: int, t: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    emb = EmbedND(dim=128, theta=10000.0, axes_dim=[44, 42, 42]).to(device)
    ids = torch.zeros((t, h, w, 3), device=device, dtype=torch.float32)
    ids[..., 0] = torch.arange(t, device=device)[:, None, None]
    ids[..., 1] = torch.arange(h, device=device)[None, :, None]
    ids[..., 2] = torch.arange(w, device=device)[None, None, :]
    freqs = emb(ids.reshape(1, -1, 3)).movedim(1, 2).contiguous()
    if b > 1:
        freqs = freqs.expand(b, -1, -1, -1, -1, -1).contiguous()
    return freqs


def _quantize_linear_convrot256(linear: nn.Module, dtype: torch.dtype, device: torch.device) -> None:
    import comfy_kitchen.backends.cuda as ckcuda

    out_f, in_f = linear.out_features, linear.in_features
    w_fp = torch.randn(out_f, in_f, device="cuda", dtype=dtype) * 0.02
    qdata, scale = ckcuda.quantize_int8_convrot_weight(w_fp, 256)
    params = TensorWiseINT8Layout.Params(
        scale=scale.to(device=device),
        orig_dtype=dtype,
        orig_shape=(out_f, in_f),
        is_weight=True,
        convrot=True,
        convrot_groupsize=256,
    )
    linear.quant_format = "int8_tensorwise"
    linear.layout_type = "TensorWiseINT8Layout"
    linear.weight = nn.Parameter(
        QuantizedTensor(qdata.to(device=device), "TensorWiseINT8Layout", params),
        requires_grad=False,
    )
    if linear.bias is not None:
        linear.bias = nn.Parameter(
            (torch.randn(out_f, device="cuda", dtype=dtype) * 0.01).to(device=device),
            requires_grad=False,
        )


def _build_convrot_block(
    cross_attn_type: str = "i2v_cross_attn",
    dim: int = 1024,
    ffn_dim: int = 2048,
    num_heads: int = 8,
    dtype: torch.dtype = torch.bfloat16,
    weight_device: str = "cuda",
    enable_int8_self_attn: bool = True,
) -> WanAttentionBlock:
    ops = comfy.ops.mixed_precision_ops(compute_dtype=dtype)
    wdev = torch.device(weight_device)
    block = WanAttentionBlock(
        cross_attn_type=cross_attn_type,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        operation_settings={"operations": ops, "device": wdev, "dtype": dtype},
    )
    with torch.no_grad():
        for mod in block.modules():
            if isinstance(mod, ops.Linear):
                _quantize_linear_convrot256(mod, dtype, wdev)
            elif isinstance(mod, (ops.RMSNorm, ops.LayerNorm)):
                if mod.weight is not None:
                    mod.weight.copy_(torch.randn_like(mod.weight, device="cuda").mul(0.2).add(1.0).to(wdev))
                if getattr(mod, "bias", None) is not None:
                    mod.bias.copy_(torch.randn_like(mod.bias, device="cuda").mul(0.05).to(wdev))
        block.modulation.copy_(torch.randn_like(block.modulation, device="cuda").mul(0.05).to(wdev))
    if enable_int8_self_attn:
        block.self_attn.comfy_attention.function = attention_comfy_kitchen_int8
        block.self_attn.comfy_attention.method = "comfy_kitchen_int8"
    return block


def test_dll_loads_and_opt_out(monkeypatch):
    assert wfo.available(), "wan_fused_ops.dll must compile and load cleanly"
    monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
    assert wfo.enabled() is True
    monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
    assert wfo.enabled() is False


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("k", [512, 1024, 5120])
def test_adaln_and_layernorm_convrot256_parity(dtype, k):
    import comfy_kitchen as ck
    import comfy_kitchen.backends.cuda as ckcuda

    torch.manual_seed(11)
    device = torch.device("cuda")
    m = 640
    x = torch.randn(1, m, k, device=device, dtype=dtype) * 1.8 + 0.4
    scale = torch.randn(1, 1, k, device=device, dtype=dtype) * 0.25
    shift = torch.randn(1, 1, k, device=device, dtype=dtype) * 0.25
    w_q, w_s = ckcuda.quantize_int8_convrot_weight(torch.randn(512, k, device=device, dtype=dtype) * 0.02, 256)
    bias = torch.randn(512, device=device, dtype=dtype) * 0.01

    # Mode 1: AdaLN (add_one=True)
    x_mod_ref = ck.adaln(x, scale, shift, 1e-6)
    out_ref = ck.int8_linear(x_mod_ref, w_q, w_s, bias, dtype, convrot=True, convrot_groupsize=256)
    xq, xs = wfo.adaln_convrot256_quant(x, scale, shift, 1e-6, add_one=True)
    out_fused = torch.empty((m, 512), dtype=dtype, device=device)
    ok = ckcuda._C.cutlass_int8_dequant(
        ckcuda._wrap_for_dlpack(xq),
        ckcuda._wrap_for_dlpack(w_q),
        ckcuda._wrap_for_dlpack(xs),
        ckcuda._wrap_for_dlpack(w_s.reshape(-1).contiguous()),
        ckcuda._wrap_for_dlpack(bias),
        ckcuda._wrap_for_dlpack(out_fused),
        ckcuda.DTYPE_TO_CODE[dtype],
        torch.cuda.current_stream().cuda_stream,
    )
    assert ok
    assert _cos(out_ref, out_fused.unsqueeze(0)) > 0.9999

    # Mode 2: Affine LayerNorm (add_one=False)
    ln_w = (torch.randn(k, device=device, dtype=dtype) * 0.2 + 1.0).contiguous()
    ln_b = (torch.randn(k, device=device, dtype=dtype) * 0.1).contiguous()
    x_ln_ref = F.layer_norm(x, (k,), ln_w, ln_b, 1e-6)
    out_ln_ref = ck.int8_linear(x_ln_ref, w_q, w_s, bias, dtype, convrot=True, convrot_groupsize=256)
    xq_ln, xs_ln = wfo.adaln_convrot256_quant(x, ln_w, ln_b, 1e-6, add_one=False)
    out_ln_fused = torch.empty((m, 512), dtype=dtype, device=device)
    ok = ckcuda._C.cutlass_int8_dequant(
        ckcuda._wrap_for_dlpack(xq_ln),
        ckcuda._wrap_for_dlpack(w_q),
        ckcuda._wrap_for_dlpack(xs_ln),
        ckcuda._wrap_for_dlpack(w_s.reshape(-1).contiguous()),
        ckcuda._wrap_for_dlpack(bias),
        ckcuda._wrap_for_dlpack(out_ln_fused),
        ckcuda.DTYPE_TO_CODE[dtype],
        torch.cuda.current_stream().cuda_stream,
    )
    assert ok
    assert _cos(out_ln_ref, out_ln_fused.unsqueeze(0)) > 0.9999


@pytest.mark.parametrize(
    "b,s_grid,h,dtype,qk_norm,broadcast_freqs",
    [
        (1, (2, 8, 16), 8, torch.bfloat16, True, True),        # S=256 (WHT-4, cta_k=64)
        (1, (2, 11, 31), 12, torch.bfloat16, True, True),      # S=682 (RHT-128, cta_k=64, ragged)
        (1, (3, 13, 29), 40, torch.bfloat16, True, True),      # S=1131 (RHT-128, cta_k=128, H=40, ragged)
        (1, (2, 16, 32), 8, torch.float16, True, True),        # S=1024 FP16
        (2, (2, 17, 31), 8, torch.bfloat16, True, True),       # B=2, S=1054, broadcast freqs[1, S]
        (2, (2, 17, 31), 8, torch.bfloat16, False, False),     # B=2, qk_norm=False, batched freqs[B, S]
    ],
)
def test_fused_qkv_rmsnorm_rope_int8_prequant_parity(b, s_grid, h, dtype, qk_norm, broadcast_freqs):
    from comfy_kitchen.sage_attention import int8_attention_from_prequantized, prequantize_int8_attention

    torch.manual_seed(23)
    device = torch.device("cuda")
    t_len, h_len, w_len = s_grid
    s = t_len * h_len * w_len
    d = 128
    c = h * d

    q_raw = torch.randn(b, s, c, device=device, dtype=dtype) * 1.5 + 0.8
    k_raw = torch.randn(b, s, c, device=device, dtype=dtype) * 1.5 - 1.2
    v_raw = torch.randn(b, s, c, device=device, dtype=dtype) * 1.2 + 0.3
    norm_q = nn.RMSNorm(c, eps=1e-6, device=device, dtype=dtype) if qk_norm else nn.Identity()
    norm_k = nn.RMSNorm(c, eps=1e-6, device=device, dtype=dtype) if qk_norm else nn.Identity()
    if qk_norm:
        with torch.no_grad():
            norm_q.weight.copy_(torch.randn(c, device=device, dtype=dtype) * 0.25 + 1.0)
            norm_k.weight.copy_(torch.randn(c, device=device, dtype=dtype) * 0.25 + 1.0)

    freqs = _make_freqs(1 if broadcast_freqs else b, t_len, h_len, w_len, device)

    q_ref = apply_rope1(norm_q(q_raw).view(b, s, h, d), freqs).transpose(1, 2)
    k_ref = apply_rope1(norm_k(k_raw).view(b, s, h, d), freqs).transpose(1, 2)
    v_ref = v_raw.view(b, s, h, d).transpose(1, 2)
    p_stock = prequantize_int8_attention(q_ref, k_ref, v_ref)
    out_stock = int8_attention_from_prequantized(p_stock)

    cta_k = wfo.select_cta_k(s)
    qi, qs = wfo.fuse_q_rmsnorm_rope_int8(q_raw, norm_q, freqs, h)
    ki, ks = wfo.fuse_k_rmsnorm_rope_int8(k_raw, norm_k, freqs, h, cta_k)
    vi, vs = wfo.fuse_v_int8(v_raw, h, cta_k)
    p_fused = wfo.build_prequantized_int8_attention(qi, qs, ki, ks, vi, vs, dtype, cta_k, d)
    out_fused = int8_attention_from_prequantized(p_fused)

    assert p_fused.cta_k == p_stock.cta_k
    assert tuple(p_fused.q.shape) == tuple(p_stock.q.shape)
    assert tuple(p_fused.k.shape) == tuple(p_stock.k.shape)
    assert tuple(p_fused.v.shape) == tuple(p_stock.v.shape)
    assert tuple(p_fused.q_scale.shape) == tuple(p_stock.q_scale.shape)
    assert tuple(p_fused.k_scale.shape) == tuple(p_stock.k_scale.shape)
    assert tuple(p_fused.v_scale.shape) == tuple(p_stock.v_scale.shape)

    # V scale exactness and padded tail zeros
    assert ((p_stock.v_scale - p_fused.v_scale).abs() / p_stock.v_scale.clamp_min(1e-12)).max().item() < 1e-5
    s_blk16 = ((s + 15) // 16) * 16
    if s_blk16 < p_fused.v.shape[1]:
        assert p_fused.v[:, s_blk16:].abs().max().item() == 0

    assert _cos(out_stock, out_fused) > 0.9999


def test_fused_qkv_zero_inputs_no_nan():
    from comfy_kitchen.sage_attention import int8_attention_from_prequantized

    device = torch.device("cuda")
    b, s, h, d = 1, 1100, 8, 128
    z = torch.zeros(b, s, h * d, device=device, dtype=torch.bfloat16)
    norm_q = nn.RMSNorm(h * d, eps=1e-6, device=device, dtype=torch.bfloat16)
    norm_k = nn.RMSNorm(h * d, eps=1e-6, device=device, dtype=torch.bfloat16)
    freqs = _make_freqs(1, 2, 22, 25, device)
    cta_k = wfo.select_cta_k(s)
    qi, qs = wfo.fuse_q_rmsnorm_rope_int8(z, norm_q, freqs, h)
    ki, ks = wfo.fuse_k_rmsnorm_rope_int8(z, norm_k, freqs, h, cta_k)
    vi, vs = wfo.fuse_v_int8(z, h, cta_k)
    preq = wfo.build_prequantized_int8_attention(qi, qs, ki, ks, vi, vs, torch.bfloat16, cta_k, d)
    out = int8_attention_from_prequantized(preq)
    assert torch.isfinite(out).all()
    assert out.abs().max().item() == 0.0


@pytest.mark.parametrize("cross_attn_type", ["i2v_cross_attn", "t2v_cross_attn"])
@pytest.mark.parametrize("weight_device", ["cuda", "cpu"])
def test_wan_attention_block_full_parity_and_opt_out(monkeypatch, cross_attn_type, weight_device):
    torch.manual_seed(31)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, t_len, h_len, w_len = 1, 3, 14, 27  # S = 1134 (> 1024 -> cta_k=128, ragged)
    s = t_len * h_len * w_len
    dim, ffn_dim, heads = 1024, 2048, 8

    block = _build_convrot_block(
        cross_attn_type=cross_attn_type,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=heads,
        dtype=dtype,
        weight_device=weight_device,
        enable_int8_self_attn=True,
    )
    x = torch.randn(b, s, dim, device=device, dtype=dtype) * 0.8
    e = torch.randn(b, 6, dim, device=device, dtype=dtype) * 0.1
    freqs = _make_freqs(1, t_len, h_len, w_len, device)
    context_img_len = 32
    context = torch.randn(b, context_img_len + 64, dim, device=device, dtype=dtype) * 0.5

    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
        out_stock = block(x, e, freqs, context, context_img_len=context_img_len, transformer_options={})

        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_fused = block(x, e, freqs, context, context_img_len=context_img_len, transformer_options={})

    assert out_fused.shape == out_stock.shape
    assert out_fused.dtype == out_stock.dtype
    assert torch.isfinite(out_fused).all()
    assert _cos(out_stock, out_fused) > 0.9997


def test_opt_out_bypasses_all_fused_kernels(monkeypatch):
    torch.manual_seed(41)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, ffn_dim, heads = 1024, 2048, 8
    block = _build_convrot_block("i2v_cross_attn", dim, ffn_dim, heads, dtype, "cuda", True)
    x = torch.randn(1, 256, dim, device=device, dtype=dtype)
    e = torch.randn(1, 6, dim, device=device, dtype=dtype) * 0.1
    freqs = _make_freqs(1, 2, 8, 16, device)
    context = torch.randn(1, 48, dim, device=device, dtype=dtype)

    def _boom(*args, **kwargs):
        raise AssertionError("Fused kernel should not be invoked when COMFY_WAN_DIT_FUSED=0")

    monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
    monkeypatch.setattr(wfo, "adaln_convrot256_quant", _boom)
    monkeypatch.setattr(wfo, "quantize_convrot256", _boom)
    monkeypatch.setattr(wfo, "fuse_q_rmsnorm_rope_int8", _boom)
    monkeypatch.setattr(wfo, "fuse_k_rmsnorm_rope_int8", _boom)
    monkeypatch.setattr(wfo, "fuse_v_int8", _boom)

    with torch.no_grad():
        out = block(x, e, freqs, context, context_img_len=16, transformer_options={})
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_multiframe_modulation_and_patches_safety(monkeypatch):
    torch.manual_seed(53)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, ffn_dim, heads = 1024, 2048, 8
    t_len, h_len, w_len = 4, 8, 8  # S = 256
    s = t_len * h_len * w_len
    block = _build_convrot_block("i2v_cross_attn", dim, ffn_dim, heads, dtype, "cuda", True)

    x = torch.randn(1, s, dim, device=device, dtype=dtype) * 0.8
    # Per-frame 4D modulation: [B, T, 6, C] -> e[i] has shape [1, 4, C] (cannot broadcast 1D residual_scale)
    e_4d = torch.randn(1, t_len, 6, dim, device=device, dtype=dtype) * 0.1
    freqs = _make_freqs(1, t_len, h_len, w_len, device)
    context = torch.randn(1, 48, dim, device=device, dtype=dtype) * 0.5

    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
        out_stock_4d = block(x, e_4d, freqs, context, context_img_len=16, transformer_options={})
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_fused_4d = block(x, e_4d, freqs, context, context_img_len=16, transformer_options={})
    assert _cos(out_stock_4d, out_fused_4d) > 0.9998

    # attn1_patch must still receive q_patch/k_patch and modify x identically
    patch_calls = []

    def attn1_patch(args):
        patch_calls.append((tuple(args["q"].shape), tuple(args["k"].shape)))
        return args["x"] * 0.95

    e_3d = torch.randn(1, 6, dim, device=device, dtype=dtype) * 0.1
    opts = {"patches": {"attn1_patch": [attn1_patch]}}
    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
        out_stock_p = block(x, e_3d, freqs, context, context_img_len=16, transformer_options=opts)
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_fused_p = block(x, e_3d, freqs, context, context_img_len=16, transformer_options=opts)
    assert len(patch_calls) == 2
    assert patch_calls[0] == patch_calls[1] == ((1, s, heads, 128), (1, s, heads, 128))
    assert _cos(out_stock_p, out_fused_p) > 0.9998


def test_prequantized_function_contract_with_sparse_attn(monkeypatch):
    import comfy.wan_sparse_attn as wsa

    torch.manual_seed(61)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, ffn_dim, heads = 1024, 2048, 8
    t_len, h_len, w_len = 4, 16, 18  # S = 1152 (> 1024 -> cta_k=128)
    s = t_len * h_len * w_len

    block = _build_convrot_block("i2v_cross_attn", dim, ffn_dim, heads, dtype, "cuda", enable_int8_self_attn=False)

    preq_called = []
    orig_preq = wsa.wan_sparse_int8_attention.prequantized_function

    def spy_preq(preq, transformer_options=None):
        preq_called.append((preq.cta_k, tuple(preq.q.shape), tuple(preq.v.shape), transformer_options.get("wan_grid_sizes")))
        return orig_preq(preq, transformer_options=transformer_options)

    # Wire a wrapper exposing .prequantized_function exactly like wan_sparse_int8_attention
    block.self_attn.comfy_attention.function = wsa.wan_sparse_int8_attention
    monkeypatch.setattr(wsa.wan_sparse_int8_attention, "prequantized_function", spy_preq)

    x = torch.randn(1, s, dim, device=device, dtype=dtype) * 0.8
    e = torch.randn(1, 6, dim, device=device, dtype=dtype) * 0.1
    freqs = _make_freqs(1, t_len, h_len, w_len, device)
    context = torch.randn(1, 48, dim, device=device, dtype=dtype) * 0.5
    opts = {"wan_grid_sizes": (t_len, h_len, w_len), "wan_img_offset": 0}

    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
        out_stock = block(x, e, freqs, context, context_img_len=16, transformer_options=opts)

        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_fused = block(x, e, freqs, context, context_img_len=16, transformer_options=opts)

    assert len(preq_called) == 1
    assert preq_called[0][0] == 128
    assert preq_called[0][1] == (1, heads, s, 128)
    assert preq_called[0][3] == (t_len, h_len, w_len)
    assert _cos(out_stock, out_fused) > 0.9997


def test_batched_b2_and_weight_function_fallback(monkeypatch):
    torch.manual_seed(71)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, ffn_dim, heads = 1024, 2048, 8
    t_len, h_len, w_len = 2, 8, 16  # S = 256
    s = t_len * h_len * w_len
    block = _build_convrot_block("i2v_cross_attn", dim, ffn_dim, heads, dtype, "cuda", True)

    # Batch size 2 with different per-batch modulation e[0] != e[1]
    x = torch.randn(2, s, dim, device=device, dtype=dtype) * 0.8
    e = torch.randn(2, 6, dim, device=device, dtype=dtype) * 0.15
    freqs = _make_freqs(1, t_len, h_len, w_len, device)
    context = torch.randn(2, 48, dim, device=device, dtype=dtype) * 0.5

    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
        out_stock = block(x, e, freqs, context, context_img_len=16, transformer_options={})
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_fused = block(x, e, freqs, context, context_img_len=16, transformer_options={})
    assert _cos(out_stock, out_fused) > 0.9998

    # Weight function (LoRA patch) on self_attn.q forces graceful fallback for QKV
    block.self_attn.q.weight_function = [lambda w: w * 1.05]
    assert not wfo.is_convrot_int8_linear(block.self_attn.q)
    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "0")
        out_stock_wf = block(x[:1], e[:1], freqs, context[:1], context_img_len=16, transformer_options={})
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_fused_wf = block(x[:1], e[:1], freqs, context[:1], context_img_len=16, transformer_options={})
    assert _cos(out_stock_wf, out_fused_wf) > 0.9998


def test_optimized_attention_override_and_requires_grad(monkeypatch):
    torch.manual_seed(83)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, ffn_dim, heads = 1024, 2048, 8
    t_len, h_len, w_len = 2, 8, 16
    s = t_len * h_len * w_len
    block = _build_convrot_block("i2v_cross_attn", dim, ffn_dim, heads, dtype, "cuda", True)

    x = torch.randn(1, s, dim, device=device, dtype=dtype) * 0.8
    e = torch.randn(1, 6, dim, device=device, dtype=dtype) * 0.1
    freqs = _make_freqs(1, t_len, h_len, w_len, device)
    context = torch.randn(1, 48, dim, device=device, dtype=dtype) * 0.5

    override_calls = []

    def attn_override(func, *args, **kwargs):
        override_calls.append(len(args))
        return func(*args, **kwargs)

    opts = {"optimized_attention_override": attn_override}
    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_DIT_FUSED", "1")
        out_ov = block(x, e, freqs, context, context_img_len=16, transformer_options=opts)
    assert len(override_calls) >= 1
    assert out_ov.shape == x.shape and torch.isfinite(out_ov).all()

    # requires_grad=True must never run fused kernels (autograd safety)
    def _boom(*args, **kwargs):
        raise AssertionError("Fused kernel should not run when x.requires_grad=True")

    monkeypatch.setattr(wfo, "adaln_convrot256_quant", _boom)
    monkeypatch.setattr(wfo, "fuse_q_rmsnorm_rope_int8", _boom)
    x_grad = x.detach().clone().requires_grad_(True)
    out_grad = block(x_grad, e, freqs, context, context_img_len=16, transformer_options={})
    assert out_grad.shape == x.shape and torch.isfinite(out_grad).all()

