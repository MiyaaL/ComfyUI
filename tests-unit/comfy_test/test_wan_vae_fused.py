import os
import pytest
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sd
import comfy.wan_vae_kernels as wan_vae_kernels
from comfy.ldm.wan.vae import WanVAE, _use_fused_vae
from comfy_extras.nodes_wan import WanAnimateToVideo


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA NVIDIA GPU required for WanVAE fused CUDA kernel tests",
)


def _cosine_f64(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(dtype=torch.float64).reshape(-1)
    bf = b.detach().to(dtype=torch.float64).reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0
    return float(torch.dot(af, bf).item() / denom.item())


def _make_small_wan_vae(dtype: torch.dtype, device: torch.device, seed: int = 123) -> WanVAE:
    torch.manual_seed(seed)
    vae = WanVAE(
        dim=32,
        z_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        image_channels=3,
        conv_out_channels=3,
        dropout=0.0,
    )
    for p in vae.parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.04)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
        p.requires_grad_(False)
    for m in vae.modules():
        if hasattr(m, "gamma") and isinstance(m.gamma, torch.nn.Parameter):
            torch.nn.init.uniform_(m.gamma, 0.7, 1.3)
            m.gamma.requires_grad_(False)
    return vae.to(device=device, dtype=dtype).eval()


def test_dll_available():
    assert wan_vae_kernels.available(), "wan_vae_ops.dll must be built and loadable"


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 4e-3), (torch.bfloat16, 3.5e-2)])
@pytest.mark.parametrize("ndhwc", [True, False])
@pytest.mark.parametrize("channels", [3, 96, 128, 192, 384, 512])
def test_rms_norm_silu_pad3d_parity(dtype, tol, ndhwc, channels):
    device = torch.device("cuda")
    torch.manual_seed(42 + channels)
    b, t, h, w = 2, 2, 10, 12
    for use_bias in (False, True):
        for t_cache, pad_front in ((0, 2), (1, 1), (2, 0), (0, 0)):
            x_full = torch.randn(b, channels, 5, h, w, device=device, dtype=dtype)
            if ndhwc:
                x_full = x_full.contiguous(memory_format=torch.channels_last_3d)
            x = x_full[:, :, 1:1 + t]
            gamma = torch.randn(channels, device=device, dtype=dtype)
            bias = torch.randn(channels, device=device, dtype=dtype) if use_bias else None
            cache_x = (
                torch.randn(b, channels, t_cache, h, w, device=device, dtype=dtype)
                if t_cache > 0
                else None
            )
            if cache_x is not None and ndhwc:
                cache_x = cache_x.contiguous(memory_format=torch.channels_last_3d)
            pad_hw = (1, 1, 1, 1)

            xf = x.float()
            gf = gamma.float().view(1, channels, 1, 1, 1)
            bf = bias.float().view(1, channels, 1, 1, 1) if bias is not None else 0.0
            act = F.silu(F.normalize(xf, dim=1) * (channels ** 0.5) * gf + bf)
            ref_cache = act[:, :, -min(t, 2):].to(dtype)
            parts = []
            if pad_front > 0:
                parts.append(torch.zeros((b, channels, pad_front, h, w), device=device, dtype=torch.float32))
            if cache_x is not None:
                parts.append(cache_x.float())
            parts.append(act)
            ref_out = F.pad(torch.cat(parts, dim=2), (pad_hw[2], pad_hw[3], pad_hw[0], pad_hw[1])).to(dtype)

            out, co = wan_vae_kernels.rms_norm_silu_pad3d(
                x,
                gamma=gamma,
                bias=bias,
                cache_x=cache_x,
                pad_front=pad_front,
                pad_hw=pad_hw,
                save_cache_t=2,
                apply_norm=True,
                apply_silu=True,
                ndhwc=ndhwc,
            )
            assert out.shape == ref_out.shape
            assert co.shape == ref_cache.shape
            assert torch.allclose(out.float(), ref_out.float(), rtol=tol, atol=tol)
            assert torch.allclose(co.float(), ref_cache.float(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 4e-3), (torch.bfloat16, 3.5e-2)])
@pytest.mark.parametrize("nhwc", [True, False])
def test_rms_norm_2d_parity(dtype, tol, nhwc):
    device = torch.device("cuda")
    torch.manual_seed(7)
    n, c, h, w = 4, 384, 16, 20
    x = torch.randn(n, c, h, w, device=device, dtype=dtype)
    if nhwc:
        x = x.contiguous(memory_format=torch.channels_last)
    gamma = torch.randn(c, device=device, dtype=dtype)
    bias = torch.randn(c, device=device, dtype=dtype)
    out = wan_vae_kernels.rms_norm_2d(x, gamma, bias, nhwc=nhwc)
    ref = (
        F.normalize(x.float(), dim=1) * (c ** 0.5) * gamma.float().view(1, c, 1, 1)
        + bias.float().view(1, c, 1, 1)
    ).to(dtype)
    assert torch.allclose(out.float(), ref.float(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("interleave_t", [False, True])
@pytest.mark.parametrize("scale_hw,pad_hw", [(2, (1, 1, 1, 1)), (2, (0, 0, 0, 0)), (1, (0, 1, 0, 1))])
def test_upsample_pad2d_ndhwc_bit_exact(dtype, interleave_t, scale_hw, pad_hw):
    device = torch.device("cuda")
    torch.manual_seed(11)
    b, c_out, t, h, w = 2, 192, 2, 12, 16
    c_in = c_out * 2 if interleave_t else c_out
    x = torch.randn(b, c_in, t, h, w, device=device, dtype=dtype).contiguous(memory_format=torch.channels_last_3d)
    out = wan_vae_kernels.upsample_pad2d_ndhwc(x, scale_hw=scale_hw, interleave_t=interleave_t, pad_hw=pad_hw)

    r = x
    if interleave_t:
        r = r.reshape(b, 2, c_out, t, h, w)
        r = torch.stack((r[:, 0], r[:, 1]), dim=3).reshape(b, c_out, t * 2, h, w)
    t2 = r.shape[2]
    r2d = r.permute(0, 2, 1, 3, 4).reshape(b * t2, c_out, h, w)
    if scale_hw > 1:
        r2d = F.interpolate(r2d, scale_factor=(float(scale_hw), float(scale_hw)), mode="nearest-exact")
    r2d = F.pad(r2d, (pad_hw[2], pad_hw[3], pad_hw[0], pad_hw[1]))
    ref = r2d.reshape(b, t2, c_out, h * scale_hw + pad_hw[0] + pad_hw[1], w * scale_hw + pad_hw[2] + pad_hw[3]).permute(0, 2, 1, 3, 4)

    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(out.contiguous(), ref.contiguous())


@pytest.mark.parametrize("num_frames", [1, 5, 9, 13])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_wan_vae_encode_decode_multiframe_parity(monkeypatch, num_frames, dtype):
    device = torch.device("cuda")
    vae_f32 = _make_small_wan_vae(torch.float32, device, seed=101)
    vae = _make_small_wan_vae(dtype, device, seed=101)

    torch.manual_seed(999 + num_frames)
    x_f32 = torch.randn(2, 3, num_frames, 32, 32, device=device, dtype=torch.float32).clamp(-1.0, 1.0)
    x = x_f32.to(dtype)

    with torch.no_grad():
        z_f32 = vae_f32.encode(x_f32)
        y_f32 = vae_f32.decode(z_f32)

        monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "0")
        z_stock = vae.encode(x)
        y_stock = vae.decode(z_stock)

        monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "1")
        monkeypatch.setenv("COMFY_WAN_VAE_FP16_CONV", "0")
        z_fused_ndhwc = vae.encode(x)
        y_fused_ndhwc = vae.decode(z_fused_ndhwc)

        monkeypatch.setenv("COMFY_WAN_VAE_FP16_CONV", "1")
        z_fused_ck = vae.encode(x)
        y_fused_ck = vae.decode(z_fused_ck)
        z_b1_0 = vae.encode(x[:1])
        z_b1_1 = vae.encode(x[1:2])

    for name, z, y in (
        ("fused_ndhwc", z_fused_ndhwc, y_fused_ndhwc),
        ("fused_ck", z_fused_ck, y_fused_ck),
    ):
        assert z.shape == z_stock.shape and z.dtype == dtype and z.is_contiguous(), name
        assert y.shape == y_stock.shape and y.dtype == dtype and y.is_contiguous(), name
        assert torch.isfinite(z).all() and torch.isfinite(y).all(), name
        assert _cosine_f64(z, z_f32) > 0.999, f"{name} enc cos={_cosine_f64(z, z_f32)}"
        assert _cosine_f64(y, y_f32) > 0.999, f"{name} dec cos={_cosine_f64(y, y_f32)}"
        assert _cosine_f64(z, z_stock) > 0.999, f"{name} vs stock enc cos={_cosine_f64(z, z_stock)}"
        assert _cosine_f64(y, y_stock) > 0.999, f"{name} vs stock dec cos={_cosine_f64(y, y_stock)}"

    # Batch independence: B=2 must match 2x B=1
    assert _cosine_f64(z_fused_ck[:1], z_b1_0) > 0.9999
    assert _cosine_f64(z_fused_ck[1:2], z_b1_1) > 0.9999


def test_wan_vae_2frame_latent_decode_edge_case(monkeypatch):
    device = torch.device("cuda")
    vae = _make_small_wan_vae(torch.bfloat16, device, seed=202)
    torch.manual_seed(203)
    for t_lat in (1, 2, 3):
        z = torch.randn(1, 16, t_lat, 8, 8, device=device, dtype=torch.bfloat16) * 0.5
        with torch.no_grad():
            monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "0")
            y_stock = vae.decode(z)
            monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "1")
            monkeypatch.setenv("COMFY_WAN_VAE_FP16_CONV", "1")
            y_fused = vae.decode(z)
        assert y_fused.shape == y_stock.shape
        assert _cosine_f64(y_fused, y_stock) > 0.999


def test_wan_vae_opt_out_and_dynamic_vram_cast(monkeypatch):
    device = torch.device("cuda")
    vae = _make_small_wan_vae(torch.bfloat16, device, seed=303)
    torch.manual_seed(304)
    x = torch.randn(1, 3, 5, 32, 32, device=device, dtype=torch.bfloat16).clamp(-1.0, 1.0)

    monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "0")
    assert not wan_vae_kernels.is_fused_enabled()
    assert not _use_fused_vae(x, vae)
    with torch.no_grad():
        z_optout = vae.encode(x)
        y_optout = vae.decode(z_optout)

    # Enable comfy_cast_weights=True to exercise CastBiasWeightContext path
    for m in vae.modules():
        if isinstance(m, (torch.nn.Conv3d, torch.nn.Conv2d)):
            m.comfy_cast_weights = True
    monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "1")
    monkeypatch.setenv("COMFY_WAN_VAE_FP16_CONV", "1")
    assert _use_fused_vae(x, vae)
    with torch.no_grad():
        z_dyn = vae.encode(x)
        y_dyn = vae.decode(z_dyn)
    assert _cosine_f64(z_dyn, z_optout) > 0.999
    assert _cosine_f64(y_dyn, y_optout) > 0.999


def test_wan_animate_to_video_batched_encode_parity_and_oom_fallback(monkeypatch):
    device = torch.device("cuda")
    small = _make_small_wan_vae(torch.bfloat16, device, seed=404)
    # Construct a lightweight comfy.sd.VAE wrapper directly around small WanVAE
    vae_wrap = comfy.sd.VAE(no_init=True)
    vae_wrap.first_stage_model = small
    vae_wrap.device = device
    vae_wrap.vae_dtype = torch.bfloat16
    vae_wrap.output_device = torch.device("cpu")
    vae_wrap.patcher = comfy.model_patcher.ModelPatcher(small, load_device=device, offload_device=torch.device("cpu"))
    vae_wrap.memory_used_encode = lambda shape, dtype: (1500 if shape[2] <= 4 else 6000) * shape[3] * shape[4] * 2
    vae_wrap.memory_used_decode = lambda shape, dtype: 2200 * shape[3] * shape[4] * 64 * 2
    vae_wrap.downscale_ratio = (lambda a: max(0, (a + 3) // 4), 8, 8)
    vae_wrap.upscale_ratio = (lambda a: max(0, a * 4 - 3), 8, 8)
    vae_wrap.downscale_index_formula = (4, 8, 8)
    vae_wrap.upscale_index_formula = (4, 8, 8)
    vae_wrap.latent_dim = 3
    vae_wrap.latent_channels = 16
    vae_wrap.output_channels = 3
    vae_wrap.pad_channel_value = 1.0
    vae_wrap.process_input = lambda image: image * 2.0 - 1.0
    vae_wrap.process_output = lambda image: torch.clamp((image + 1.0) / 2.0, min=0.0, max=1.0)
    vae_wrap.working_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    vae_wrap.disable_offload = True
    vae_wrap.not_video = False
    vae_wrap.crop_input = True
    vae_wrap.handles_tiling = False
    vae_wrap.format_encoded = None
    vae_wrap.extra_1d_channel = None

    torch.manual_seed(405)
    length, h, w = 9, 64, 64
    ref_img = torch.rand(1, h, w, 3)
    pose_vid = torch.rand(length, h, w, 3)
    bg_vid = torch.rand(length, h, w, 3)
    char_mask = torch.ones(length, h, w)
    pos_in = [[torch.zeros(1, 4, 8), {}]]
    neg_in = [[torch.zeros(1, 4, 8), {}]]

    # Stock path (COMFY_WAN_VAE_FUSED=0)
    monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "0")
    out_stock = WanAnimateToVideo.execute(
        positive=pos_in,
        negative=neg_in,
        vae=vae_wrap,
        width=w,
        height=h,
        length=length,
        batch_size=1,
        continue_motion_max_frames=1,
        video_frame_offset=0,
        reference_image=ref_img,
        pose_video=pose_vid,
        background_video=bg_vid,
        character_mask=char_mask,
    )

    # Fused batched B=2 path (COMFY_WAN_VAE_FUSED=1)
    monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "1")
    monkeypatch.setenv("COMFY_WAN_VAE_FP16_CONV", "1")
    seen_batches = []
    orig_encode = small.encode

    def spy_encode(x):
        seen_batches.append(x.shape[0])
        return orig_encode(x)

    monkeypatch.setattr(small, "encode", spy_encode)
    out_fused = WanAnimateToVideo.execute(
        positive=pos_in,
        negative=neg_in,
        vae=vae_wrap,
        width=w,
        height=h,
        length=length,
        batch_size=1,
        continue_motion_max_frames=1,
        video_frame_offset=0,
        reference_image=ref_img,
        pose_video=pose_vid,
        background_video=bg_vid,
        character_mask=char_mask,
    )
    assert 2 in seen_batches, f"Expected B=2 batched encode call, saw batch sizes {seen_batches}"

    pose_stock = out_stock[0][0][1]["pose_video_latent"]
    pose_fused = out_fused[0][0][1]["pose_video_latent"]
    concat_stock = out_stock[0][0][1]["concat_latent_image"]
    concat_fused = out_fused[0][0][1]["concat_latent_image"]

    assert pose_fused.shape == pose_stock.shape
    assert concat_fused.shape == concat_stock.shape
    assert _cosine_f64(pose_fused, pose_stock) > 0.999
    assert _cosine_f64(concat_fused, concat_stock) > 0.999

    # Verify OOM fallback from B=2 to sequential vae.encode
    oom_calls = [0]

    def oom_on_b2(x):
        if x.shape[0] == 2:
            oom_calls[0] += 1
            raise comfy.model_management.OOM_EXCEPTION("simulated OOM on B=2")
        return orig_encode(x)

    monkeypatch.setattr(small, "encode", oom_on_b2)
    out_fallback = WanAnimateToVideo.execute(
        positive=pos_in,
        negative=neg_in,
        vae=vae_wrap,
        width=w,
        height=h,
        length=length,
        batch_size=1,
        continue_motion_max_frames=1,
        video_frame_offset=0,
        reference_image=ref_img,
        pose_video=pose_vid,
        background_video=bg_vid,
        character_mask=char_mask,
    )
    assert oom_calls[0] == 1
    assert _cosine_f64(out_fallback[0][0][1]["pose_video_latent"], pose_fused) > 0.9999
    assert _cosine_f64(out_fallback[0][0][1]["concat_latent_image"], concat_fused) > 0.9999


def test_wan_vae_real_weights_accuracy(monkeypatch):
    vae_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "models",
        "vae",
        "wan_2.1_vae.safetensors",
    )
    if not os.path.isfile(vae_path):
        pytest.skip("wan_2.1_vae.safetensors not present")

    import safetensors.torch as st

    device = torch.device("cuda")
    sd = st.load_file(vae_path)
    dim = sd["decoder.head.0.gamma"].shape[0]
    cfg = dict(
        dim=dim,
        z_dim=16,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        image_channels=3,
        conv_out_channels=3,
        dropout=0.0,
    )
    vae_f32 = WanVAE(**cfg)
    vae_f32.load_state_dict(sd, strict=True)
    vae_f32 = vae_f32.to(device=device, dtype=torch.float32).eval()

    torch.manual_seed(77)
    base = F.interpolate(
        torch.randn(1, 3, 9, 32, 32, device=device),
        size=(9, 256, 256),
        mode="trilinear",
        align_corners=False,
    )
    x_f32 = (base * 0.5).clamp(-1.0, 1.0)

    with torch.no_grad():
        z_f32 = vae_f32.encode(x_f32)
        y_f32 = vae_f32.decode(z_f32)
    del vae_f32
    torch.cuda.empty_cache()

    vae_bf = WanVAE(**cfg)
    vae_bf.load_state_dict(sd, strict=True)
    vae_bf = vae_bf.to(device=device, dtype=torch.bfloat16).eval()
    x_bf = x_f32.bfloat16()

    with torch.no_grad():
        monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "0")
        z_stock = vae_bf.encode(x_bf)
        y_stock = vae_bf.decode(z_stock)

        monkeypatch.setenv("COMFY_WAN_VAE_FUSED", "1")
        monkeypatch.setenv("COMFY_WAN_VAE_FP16_CONV", "1")
        z_fused = vae_bf.encode(x_bf)
        y_fused = vae_bf.decode(z_fused)

    mse_stock_enc = float(((z_stock.float() - z_f32) ** 2).mean().item())
    mse_fused_enc = float(((z_fused.float() - z_f32) ** 2).mean().item())
    mse_stock_dec = float(((y_stock.float() - y_f32) ** 2).mean().item())
    mse_fused_dec = float(((y_fused.float() - y_f32) ** 2).mean().item())

    assert _cosine_f64(z_fused, z_f32) > 0.9999
    assert _cosine_f64(y_fused, y_f32) > 0.9999
    assert mse_fused_enc < mse_stock_enc, f"Expected fused FP16 MSE ({mse_fused_enc}) < stock BF16 MSE ({mse_stock_enc})"
    assert mse_fused_dec < mse_stock_dec, f"Expected fused FP16 MSE ({mse_fused_dec}) < stock BF16 MSE ({mse_stock_dec})"
