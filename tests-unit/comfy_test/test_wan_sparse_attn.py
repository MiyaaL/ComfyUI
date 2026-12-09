"""Unit tests for Wan 2.2 Animate Block-Sparse INT8 3D Self-Attention (SM89)."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace

import pytest
import torch
from comfy_kitchen.sage_attention import (
    int8_attention_from_prequantized,
    prequantize_int8_attention,
)

import comfy.wan_sparse_attn as wan_sparse_attn
from comfy.ldm.modules.attention import (
    AttentionTensorContainer,
    ComfyAttention,
    attention_comfy_kitchen_int8,
    optimized_attention,
)
from comfy.ldm.wan.model_animate import AnimateWanModel


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().reshape(-1), b.float().reshape(-1), dim=0
    ).item()


def _make_smooth_3d_qkv(
    batch: int,
    heads: int,
    grid_sizes: tuple[int, int, int],
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    seed: int = 123,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic smooth 3D post-RMSNorm Wan video attention Q/K/V."""
    gen = torch.Generator(device=device).manual_seed(seed)
    t_p, h_p, w_p = grid_sizes
    n_tok = t_p * h_p * w_p
    lr_h = max(2, h_p // 5)
    lr_w = max(2, w_p // 5)

    lr_q = torch.randn((batch * heads, head_dim, t_p, lr_h, lr_w), generator=gen, device=device, dtype=torch.float32)
    lr_k = lr_q * 0.8 + torch.randn((batch * heads, head_dim, t_p, lr_h, lr_w), generator=gen, device=device, dtype=torch.float32) * 0.6
    lr_v = torch.randn((batch * heads, head_dim, t_p, lr_h, lr_w), generator=gen, device=device, dtype=torch.float32)
    # Emphasize Frame 0 reference identity tokens.
    lr_q[:, :, 0] *= 1.5
    lr_k[:, :, 0] = lr_q[:, :, 0] * 0.9 + torch.randn(lr_q[:, :, 0].shape, generator=gen, device=device, dtype=torch.float32) * 0.4

    q = torch.nn.functional.interpolate(lr_q, size=(t_p, h_p, w_p), mode="trilinear", align_corners=False)
    k = torch.nn.functional.interpolate(lr_k, size=(t_p, h_p, w_p), mode="trilinear", align_corners=False)
    v = torch.nn.functional.interpolate(lr_v, size=(t_p, h_p, w_p), mode="trilinear", align_corners=False)

    q = (q + torch.randn(q.shape, generator=gen, device=device, dtype=torch.float32) * 0.25).permute(0, 2, 3, 4, 1).reshape(batch, heads, n_tok, head_dim)
    k = (k + torch.randn(k.shape, generator=gen, device=device, dtype=torch.float32) * 0.25).permute(0, 2, 3, 4, 1).reshape(batch, heads, n_tok, head_dim)
    v = (v + torch.randn(v.shape, generator=gen, device=device, dtype=torch.float32) * 0.25).permute(0, 2, 3, 4, 1).reshape(batch, heads, n_tok, head_dim)

    q = (q / q.pow(2).mean(dim=-1, keepdim=True).sqrt()).to(dtype).contiguous()
    k = (k / k.pow(2).mean(dim=-1, keepdim=True).sqrt()).to(dtype).contiguous()
    v = v.to(dtype).contiguous()
    return q, k, v


pytestmark = pytest.mark.skipif(
    not wan_sparse_attn.is_available(),
    reason="wan_sparse_attn SM89 CUDA DLL is not available on this device",
)


def test_dll_loaded_and_env_toggle(monkeypatch):
    assert wan_sparse_attn.load() is not None
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1")
    assert wan_sparse_attn.is_enabled(torch.device("cuda"))
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "0")
    assert not wan_sparse_attn.is_enabled(torch.device("cuda"))


@pytest.mark.parametrize(
    "batch,q_heads,kv_heads,nq,nk,dtype",
    [
        (1, 4, 4, 1300, 1300, torch.bfloat16),
        (1, 4, 4, 1300, 1300, torch.float16),
        (1, 4, 4, 2048, 2048, torch.bfloat16),
        (2, 4, 4, 1400, 1400, torch.bfloat16),
        (1, 8, 2, 1300, 1300, torch.bfloat16),
        (1, 4, 4, 1150, 1450, torch.bfloat16),
        (1, 2, 2, 1300, 1300, torch.float32),
    ],
)
def test_density_one_matches_dense_comfy_kitchen(batch, q_heads, kv_heads, nq, nk, dtype):
    torch.manual_seed(42)
    q = torch.randn((batch, q_heads, nq, 128), device="cuda", dtype=dtype)
    k = torch.randn((batch, kv_heads, nk, 128), device="cuda", dtype=dtype)
    v = torch.randn((batch, kv_heads, nk, 128), device="cuda", dtype=dtype)

    preq = prequantize_int8_attention(q, k, v)
    ref = int8_attention_from_prequantized(preq)
    out = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(
        preq, density=1.0, use_tail=False, min_seq_len=0
    )

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert torch.isfinite(out).all()
    assert _cosine_sim(out, ref) > 0.9999


def test_3d_mandatory_routing_and_pooled_tail_reference(monkeypatch):
    monkeypatch.delenv("COMFY_WAN_ANIMATE_SPARSE_TAIL", raising=False)
    torch.manual_seed(7)
    batch, heads, head_dim = 1, 2, 128
    grid_sizes = (6, 10, 26)  # frame_tokens = 260, N = 1560 -> 13 blocks
    t_p, h_p, w_p = grid_sizes
    frame_tokens = h_p * w_p
    n_tok = t_p * frame_tokens
    num_blk = (n_tok + 127) // 128

    q, k, v = _make_smooth_3d_qkv(batch, heads, grid_sizes, head_dim=head_dim, seed=7)
    preq = prequantize_int8_attention(q, k, v)
    lib = wan_sparse_attn.load()
    stream = ctypes.c_void_p(int(torch.cuda.current_stream().cuda_stream))
    err = ctypes.create_string_buffer(2048)

    q_mean = torch.empty((batch, heads, num_blk, head_dim), dtype=torch.float32, device="cuda")
    k_mean = torch.empty((batch, heads, num_blk, head_dim), dtype=torch.float32, device="cuda")
    v_sum = torch.empty((batch, heads, num_blk, head_dim), dtype=torch.float32, device="cuda")
    assert 0 == lib.wan_sparse_pool_qkv_int8(
        preq.q.data_ptr(), preq.q_scale.data_ptr(), q_mean.data_ptr(),
        preq.k.data_ptr(), preq.k_scale.data_ptr(), k_mean.data_ptr(),
        preq.v.data_ptr(), v_sum.data_ptr(),
        batch, heads, heads, n_tok, n_tok, preq.v.shape[1], 1,
        stream, err, ctypes.sizeof(err),
    )

    scores = torch.bmm(
        q_mean.view(batch * heads, num_blk, head_dim),
        k_mean.view(batch * heads, num_blk, head_dim).transpose(1, 2),
    ).mul_(float(preq.attention_scale) * wan_sparse_attn._LOG2E).view(batch, heads, num_blk, num_blk)

    active_idx = torch.empty((batch, heads, num_blk, num_blk), dtype=torch.uint16, device="cuda")
    active_cnt = torch.empty((batch, heads, num_blk), dtype=torch.int32, device="cuda")
    p_tail = torch.empty((batch, heads, num_blk, num_blk), dtype=torch.float32, device="cuda")
    tail_m = torch.empty((batch, heads, num_blk), dtype=torch.float32, device="cuda")
    tail_d = torch.empty((batch, heads, num_blk), dtype=torch.float32, device="cuda")

    target_k = max(1, int(round(0.55 * num_blk)))
    assert 0 == lib.wan_sparse_route_blocks(
        scores.data_ptr(), active_idx.data_ptr(), active_cnt.data_ptr(),
        p_tail.data_ptr(), tail_m.data_ptr(), tail_d.data_ptr(),
        batch, heads, n_tok, n_tok,
        frame_tokens, 0, frame_tokens, 1, target_k, 1,
        stream, err, ctypes.sizeof(err),
    )
    torch.cuda.synchronize()

    sink_blocks = set(range((frame_tokens + 127) // 128))
    for h in range(heads):
        for qb in range(num_blk):
            cnt = int(active_cnt[0, h, qb].item())
            chosen = active_idx[0, h, qb, :cnt].to(torch.int64).tolist()
            # Strictly sorted and unique.
            assert chosen == sorted(set(chosen))
            # Frame 0 reference sink blocks MUST always be present.
            assert sink_blocks.issubset(set(chosen))
            # Self block and temporal neighbors |t_q - t_k| <= 1 MUST always be present.
            assert qb in chosen
            tq_lo = (qb * 128) // frame_tokens
            tq_hi = min((qb * 128 + 127), n_tok - 1) // frame_tokens
            for kb in range(num_blk):
                tk_lo = (kb * 128) // frame_tokens
                tk_hi = min((kb * 128 + 127), n_tok - 1) // frame_tokens
                if tk_hi + 1 >= tq_lo and tk_lo <= tq_hi + 1:
                    assert kb in chosen

    # Verify default (TAIL=0) and opt-in pooled-tail (use_tail=True) match exact FP32 references.
    out_default = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(
        preq,
        transformer_options={"wan_grid_sizes": grid_sizes, "wan_img_offset": 0},
        density=0.55,
        min_seq_len=0,
    )
    out_tail = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(
        preq,
        transformer_options={"wan_grid_sizes": grid_sizes, "wan_img_offset": 0},
        density=0.55,
        use_tail=True,
        min_seq_len=0,
    )
    # Build exact FP32 references over the same active blocks (no-tail & pooled-tail).
    idx = torch.arange(n_tok, device="cuda")
    qs_idx = (idx // 128) * 32 + ((idx % 128) // 32) * 8 + (idx % 8)
    ks_idx = (idx // 128) * 4 + ((idx % 8) // 2)
    q_deq = preq.q.float() * preq.q_scale.gather(2, qs_idx.view(1, 1, n_tok).expand(batch, heads, n_tok)).unsqueeze(-1)
    k_deq = preq.k.float() * preq.k_scale.gather(2, ks_idx.view(1, 1, n_tok).expand(batch, heads, n_tok)).unsqueeze(-1)
    inv_p = torch.tensor([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15], device="cuda")
    v_i8 = preq.v.view(batch, heads, head_dim, -1, 16)[:, :, :, :, inv_p].reshape(batch, heads, head_dim, -1)[:, :, :, :n_tok].permute(0, 1, 3, 2).float()
    v_deq = v_i8 * preq.v_scale.view(batch, heads, 1, head_dim)

    exact_blk = torch.zeros((batch, heads, num_blk, num_blk), dtype=torch.bool, device="cuda")
    for h in range(heads):
        for qb in range(num_blk):
            c = int(active_cnt[0, h, qb].item())
            exact_blk[0, h, qb, active_idx[0, h, qb, :c].long()] = True
    qblk = idx // 128
    ex_tok_blk = exact_blk.gather(2, qblk.view(1, 1, n_tok, 1).expand(batch, heads, n_tok, num_blk))
    keep_tok = ex_tok_blk.repeat_interleave(128, dim=-1)[..., :n_tok]

    s_tok = torch.matmul(q_deq, k_deq.transpose(-1, -2)) * (float(preq.attention_scale) * wan_sparse_attn._LOG2E)
    s_tok = s_tok.masked_fill(~keep_tok, -1e9)
    p_ex = torch.exp2(s_tok - s_tok.amax(dim=-1, keepdim=True)).masked_fill(s_tok <= -1e8, 0.0)
    o_ref_notail = torch.matmul(p_ex, v_deq) / p_ex.sum(-1, keepdim=True)
    assert _cosine_sim(out_default, o_ref_notail) > 0.9995

    s_blk = scores.gather(2, qblk.view(1, 1, n_tok, 1).expand(batch, heads, n_tok, num_blk)).masked_fill(ex_tok_blk, -1e9)
    v_blk_sum_deq = v_sum * preq.v_scale.view(batch, heads, 1, head_dim)
    lengths = torch.full((num_blk,), 128.0, device="cuda")
    lengths[-1] = float(n_tok - (num_blk - 1) * 128)
    logits = torch.cat([s_tok, s_blk], dim=-1)
    p_all = torch.exp2(logits - logits.amax(dim=-1, keepdim=True)).masked_fill(logits <= -1e8, 0.0)
    num_ref = torch.matmul(p_all[..., :n_tok], v_deq) + torch.matmul(p_all[..., n_tok:], v_blk_sum_deq)
    den_ref = p_all[..., :n_tok].sum(-1) + (p_all[..., n_tok:] * lengths.view(1, 1, 1, num_blk)).sum(-1)
    o_ref_tail = num_ref / den_ref.unsqueeze(-1)
    assert _cosine_sim(out_tail, o_ref_tail) > 0.9995


def test_realistic_wan_33390_quality_and_speed(monkeypatch):
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1")
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_TOPK", "0.40")
    monkeypatch.delenv("COMFY_WAN_ANIMATE_SPARSE_TAIL", raising=False)

    grid_sizes = (21, 30, 53)  # N = 33,390 (848x480 @ 77f)
    t_opts = {"wan_grid_sizes": grid_sizes, "wan_img_offset": 0}

    # Quality check on realistic 3D smooth post-RMSNorm features (H=8 for fast test setup).
    # Wan 2.2 learned q_norm/k_norm affine weights produce ~1.5x RMS scale (sharp video attention).
    q8, k8, v8 = _make_smooth_3d_qkv(1, 8, grid_sizes, head_dim=128, seed=123)
    q8 = (q8 * 1.5).contiguous()
    k8 = (k8 * 1.5).contiguous()
    preq8 = prequantize_int8_attention(q8, k8, v8)
    o_dense8 = int8_attention_from_prequantized(preq8)

    # Default path (TAIL=0)
    o_sparse8 = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(
        preq8, transformer_options=t_opts
    )
    assert torch.isfinite(o_sparse8).all()
    cos_val = _cosine_sim(o_sparse8, o_dense8)
    assert cos_val > 0.995, f"Expected cos > 0.995 on 3D smooth Wan features (TAIL=0), got {cos_val:.6f}"

    # Opt-in pooled-tail path (COMFY_WAN_ANIMATE_SPARSE_TAIL=1)
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_TAIL", "1")
    o_sparse8_tail = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(
        preq8, transformer_options=t_opts
    )
    assert torch.isfinite(o_sparse8_tail).all()
    assert _cosine_sim(o_sparse8_tail, o_dense8) > 0.995
    monkeypatch.delenv("COMFY_WAN_ANIMATE_SPARSE_TAIL", raising=False)
    del q8, k8, v8, preq8, o_dense8, o_sparse8, o_sparse8_tail

    # Speed check at full Wan 2.2 14B shape (B=1, H=40, N=33390, D=128).
    q = torch.randn((1, 40, 33390, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 40, 33390, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 40, 33390, 128), device="cuda", dtype=torch.bfloat16)
    preq = prequantize_int8_attention(q, k, v)
    del q, k, v

    def _bench(fn, warmup=1, iters=3):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    t_dense = _bench(lambda: int8_attention_from_prequantized(preq))
    t_sparse = _bench(
        lambda: wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(
            preq, transformer_options=t_opts
        )
    )
    assert t_sparse * 1.5 < t_dense, (
        f"Expected >=1.5x speedup over dense INT8 at N=33390, "
        f"got sparse={t_sparse:.2f}ms vs dense={t_dense:.2f}ms"
    )


def test_interface_contract_wrap_attn_container_and_prequantized(monkeypatch):
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1")
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_MIN_SEQ", "0")
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_TOPK", "1.0")

    torch.manual_seed(9)
    batch, seq, heads, head_dim = 1, 1300, 4, 128
    q = torch.randn((batch, seq, heads * head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((batch, seq, heads * head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((batch, seq, heads * head_dim), device="cuda", dtype=torch.bfloat16)
    t_opts = {"wan_grid_sizes": (5, 10, 26), "wan_img_offset": 0}

    fn = wan_sparse_attn.wan_sparse_int8_attention
    assert hasattr(fn, "container_function") and callable(fn.container_function)
    assert hasattr(fn, "prequantized_function") and callable(fn.prequantized_function)

    # 1. Direct @wrap_attn call
    out_direct = fn(q, k, v, heads=heads, transformer_options=t_opts)
    assert out_direct.shape == (batch, seq, heads * head_dim)

    # 2. Container path via optimized_attention + preferred_attention
    ca = ComfyAttention()
    ca.function = fn
    ca.method = "wan_sparse_int8"
    out_container = optimized_attention(
        AttentionTensorContainer(q.clone()),
        AttentionTensorContainer(k.clone()),
        AttentionTensorContainer(v.clone()),
        heads=heads,
        preferred_attention=ca,
        transformer_options=t_opts,
    )
    assert out_container.shape == (batch, seq, heads * head_dim)
    assert _cosine_sim(out_direct, out_container) > 0.9999

    # 3. Direct prequantized_function (@dit-fusion contract)
    preq = prequantize_int8_attention(
        q.view(batch, seq, heads, head_dim).transpose(1, 2),
        k.view(batch, seq, heads, head_dim).transpose(1, 2),
        v.view(batch, seq, heads, head_dim).transpose(1, 2),
    )
    out_preq = fn.prequantized_function(preq, transformer_options=t_opts)
    assert out_preq.shape == (batch, heads, seq, head_dim)
    assert _cosine_sim(out_preq.transpose(1, 2).reshape(batch, seq, heads * head_dim), out_direct) > 0.9999


def test_fallbacks_opt_out_short_seq_mask_and_head_dim(monkeypatch):
    torch.manual_seed(11)
    # 1. Opt-out via COMFY_WAN_ANIMATE_SPARSE_ATTN=0 matches dense bit-for-bit.
    q = torch.randn((1, 4, 1300, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 4, 1300, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 4, 1300, 128), device="cuda", dtype=torch.bfloat16)
    preq = prequantize_int8_attention(q, k, v)
    dense = int8_attention_from_prequantized(preq)

    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "0")
    out_optout = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(preq)
    assert torch.equal(out_optout, dense)

    # 2. Short sequence (< default min_seq 12000) falls back to dense bit-for-bit.
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1")
    monkeypatch.delenv("COMFY_WAN_ANIMATE_SPARSE_MIN_SEQ", raising=False)
    out_short = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(preq)
    assert torch.equal(out_short, dense)

    # 3. Non-None mask falls back to dense.
    mask = torch.ones((1, 1, 1, 1300), device="cuda", dtype=torch.bool)
    out_masked = wan_sparse_attn.wan_sparse_int8_attention(
        q, k, v, heads=4, mask=mask, skip_reshape=True, skip_output_reshape=True
    )
    ref_masked = attention_comfy_kitchen_int8(
        q, k, v, heads=4, mask=mask, skip_reshape=True, skip_output_reshape=True
    )
    assert torch.equal(out_masked, ref_masked)

    # 4. head_dim != 128 falls back to dense.
    q64 = torch.randn((1, 4, 1300, 64), device="cuda", dtype=torch.bfloat16)
    k64 = torch.randn((1, 4, 1300, 64), device="cuda", dtype=torch.bfloat16)
    v64 = torch.randn((1, 4, 1300, 64), device="cuda", dtype=torch.bfloat16)
    preq64 = prequantize_int8_attention(q64, k64, v64)
    out64 = wan_sparse_attn.wan_sparse_int8_attention_from_prequantized(preq64, min_seq_len=0)
    ref64 = int8_attention_from_prequantized(preq64)
    assert torch.equal(out64, ref64)


def test_animate_wan_model_configure_self_attention(monkeypatch):
    # Lightweight stub exercising AnimateWanModel._configure_self_attention directly.
    b0_self = SimpleNamespace(comfy_attention=ComfyAttention())
    b0_cross = SimpleNamespace(comfy_attention=ComfyAttention())
    b1_self = SimpleNamespace(comfy_attention=ComfyAttention())
    b1_self.comfy_attention.config = {"attention": "comfy_kitchen_int8"}
    b1_self.comfy_attention.function = attention_comfy_kitchen_int8
    b1_self.comfy_attention.method = "comfy_kitchen_int8"

    stub = SimpleNamespace(
        dim=5120,
        num_heads=40,
        blocks=[
            SimpleNamespace(self_attn=b0_self, cross_attn=b0_cross),
            SimpleNamespace(self_attn=b1_self, cross_attn=SimpleNamespace(comfy_attention=ComfyAttention())),
        ],
    )
    dev = torch.device("cuda")

    monkeypatch.setenv("COMFY_WAN_ANIMATE_INT8_ATTN", "1")
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "1")
    monkeypatch.delenv("COMFY_WAN_ANIMATE_SPARSE_MIN_SEQ", raising=False)
    # Without seq_len or below min_seq_len, uses dense comfy_kitchen INT8 directly.
    AnimateWanModel._configure_self_attention(stub, dev)
    assert b0_self.comfy_attention.function is attention_comfy_kitchen_int8
    assert b0_self.comfy_attention.method == "comfy_kitchen_int8"

    AnimateWanModel._configure_self_attention(stub, dev, seq_len=2048)
    assert b0_self.comfy_attention.function is attention_comfy_kitchen_int8

    # Long video sequence (N=33390 >= 12000) enables block-sparse INT8.
    AnimateWanModel._configure_self_attention(stub, dev, seq_len=33390)
    assert b0_self.comfy_attention.function is wan_sparse_attn.wan_sparse_int8_attention
    assert b0_self.comfy_attention.method == "wan_sparse_int8"
    assert b0_cross.comfy_attention.function is None
    # Explicit config block untouched.
    assert b1_self.comfy_attention.function is attention_comfy_kitchen_int8

    # Runtime opt-out of sparse switches cleanly to dense INT8.
    monkeypatch.setenv("COMFY_WAN_ANIMATE_SPARSE_ATTN", "0")
    AnimateWanModel._configure_self_attention(stub, dev, seq_len=33390)
    assert b0_self.comfy_attention.function is attention_comfy_kitchen_int8
    assert b0_self.comfy_attention.method == "comfy_kitchen_int8"

    # Runtime opt-out of INT8 clears function back to None.
    monkeypatch.setenv("COMFY_WAN_ANIMATE_INT8_ATTN", "0")
    AnimateWanModel._configure_self_attention(stub, dev, seq_len=33390)
    assert b0_self.comfy_attention.function is None
    assert b0_self.comfy_attention.method is None
    assert b1_self.comfy_attention.function is attention_comfy_kitchen_int8
