# original version: https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/vae.py
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from comfy.ldm.modules.diffusionmodules.model import vae_attention, torch_cat_if_needed

import comfy.model_management
import comfy.ops
import comfy.quant_ops
import comfy.wan_vae_kernels as wan_vae_kernels
ops = comfy.ops.disable_weight_init

CACHE_T = 2


def _use_fused_vae(x: torch.Tensor, module: nn.Module | None = None) -> bool:
    if (
        not x.is_cuda
        or x.requires_grad
        or comfy.model_management.in_training
        or torch.version.hip is not None
        or x.dtype not in (torch.float16, torch.bfloat16)
        or not wan_vae_kernels.is_fused_enabled()
        or not wan_vae_kernels.available()
    ):
        return False
    if module is not None:
        if module.training:
            return False
        if torch.is_grad_enabled():
            for p in module.parameters():
                if p.requires_grad:
                    return False
                break
    return True


def _use_fp16_conv(x: torch.Tensor) -> bool:
    if not wan_vae_kernels.is_fp16_conv_enabled():
        return False
    ck = getattr(comfy.quant_ops, "ck", None)
    if ck is None or not hasattr(ck, "fp16_conv3d"):
        return False
    if not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] < 8:
        return False
    return x.dtype in (torch.float16, torch.bfloat16)


def _ndhwc_to_nhwc_view(x: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x.shape
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        x = x.contiguous(memory_format=torch.channels_last_3d)
    return x.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, c).permute(0, 3, 1, 2)


def _nhwc_to_ndhwc_view(x: torch.Tensor, b: int, t: int) -> torch.Tensor:
    _, c, h, w = x.shape
    if not x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous(memory_format=torch.channels_last)
    return x.permute(0, 2, 3, 1).reshape(b, t, h, w, c).permute(0, 4, 1, 2, 3)


def _is_resident_static(mod: nn.Module) -> bool:
    return (
        not getattr(mod, "comfy_cast_weights", False)
        and not getattr(mod, "weight_function", ())
        and not getattr(mod, "bias_function", ())
        and mod.weight is not None
        and mod.weight.is_cuda
    )


class _FusedVaeContext:
    """Per-encode/decode execution context caching converted weights for resident layers.

    Dynamic VRAM / AIMDO layers (``comfy_cast_weights=True``) always go through
    ``comfy.ops.CastBiasWeightContext`` and are never retained across calls.
    """

    def __init__(self, use_fp16_conv: bool, work_dtype: torch.dtype):
        self.use_fp16_conv = use_fp16_conv
        self.work_dtype = work_dtype
        self._conv3d_wb: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        self._conv2d_wb: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        self._conv2d_3d_wb: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        self._norm_gb: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}

    def clear(self):
        self._conv3d_wb.clear()
        self._conv2d_wb.clear()
        self._conv2d_3d_wb.clear()
        self._norm_gb.clear()

    def can_use_fp16_conv3d(self, conv: nn.Conv3d) -> bool:
        if not self.use_fp16_conv:
            return False
        return (
            conv.groups == 1
            and conv.dilation == (1, 1, 1)
            and conv.stride[0] == 1
            and conv.in_channels >= 8
            and (conv.in_channels % 8) == 0
            and (conv.out_channels % 8) == 0
        )

    def can_use_fp16_conv2d_as_3d(self, conv: nn.Conv2d) -> bool:
        if not self.use_fp16_conv:
            return False
        return (
            conv.groups == 1
            and conv.dilation == (1, 1)
            and conv.in_channels >= 8
            and (conv.in_channels % 8) == 0
            and (conv.out_channels % 8) == 0
        )

    def get_norm_gb(self, norm: "RMS_norm", device: torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
        key = id(norm)
        cached = self._norm_gb.get(key)
        if cached is not None:
            return cached
        gamma = norm.gamma.to(device=device, dtype=self.work_dtype).reshape(-1).contiguous()
        bias = norm.bias.to(device=device, dtype=self.work_dtype).reshape(-1).contiguous() if norm.bias is not None else None
        res = (gamma, bias)
        self._norm_gb[key] = res
        return res

    def _run_conv3d_with_wb(
        self,
        conv: nn.Conv3d,
        x_in: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        autopad: str | None,
        pre_padded_hw: bool,
        residual: torch.Tensor | None,
    ) -> torch.Tensor:
        if autopad == "causal_zero":
            weight = weight[:, :, -x_in.shape[2]:, :, :]
        weight_cl = weight.contiguous(memory_format=torch.channels_last_3d)
        if bias is not None and not bias.is_contiguous():
            bias = bias.contiguous()

        use_ck = self.can_use_fp16_conv3d(conv) and x_in.dtype == torch.float16
        if use_ck:
            _, p_h, p_w = conv.padding
            if not pre_padded_hw and (p_h or p_w):
                x_in, _ = wan_vae_kernels.rms_norm_silu_pad3d(
                    x_in,
                    pad_hw=(p_h, p_h, p_w, p_w),
                    apply_norm=False,
                    apply_silu=False,
                    ndhwc=True,
                )
            if not x_in.is_contiguous(memory_format=torch.channels_last_3d):
                x_in = x_in.contiguous(memory_format=torch.channels_last_3d)
            if residual is not None and not residual.is_contiguous(memory_format=torch.channels_last_3d):
                residual = residual.contiguous(memory_format=torch.channels_last_3d)
            return comfy.quant_ops.ck.fp16_conv3d(x_in, weight_cl, bias, residual, list(conv.stride))

        conv_pad = (0, 0, 0) if pre_padded_hw else conv.padding
        out = F.conv3d(x_in, weight_cl, bias, stride=conv.stride, padding=conv_pad, dilation=conv.dilation, groups=conv.groups)
        if residual is not None:
            out.add_(residual)
        return out

    def conv3d(
        self,
        conv: nn.Conv3d,
        x_in: torch.Tensor,
        autopad: str | None = None,
        pre_padded_hw: bool = False,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        comfy.ops.run_every_op()
        if _is_resident_static(conv):
            key = id(conv)
            wb = self._conv3d_wb.get(key)
            if wb is None:
                w = conv.weight.to(dtype=self.work_dtype).contiguous(memory_format=torch.channels_last_3d)
                b = conv.bias.to(dtype=self.work_dtype).contiguous() if conv.bias is not None else None
                wb = (w, b)
                self._conv3d_wb[key] = wb
            return self._run_conv3d_with_wb(conv, x_in, wb[0], wb[1], autopad, pre_padded_hw, residual)

        with comfy.ops.CastBiasWeightContext(conv, x_in, offloadable=True) as (weight, bias):
            return self._run_conv3d_with_wb(conv, x_in, weight, bias, autopad, pre_padded_hw, residual)

    def conv2d_nhwc(self, conv: nn.Conv2d, x_in: torch.Tensor, padding=None) -> torch.Tensor:
        comfy.ops.run_every_op()
        pad = conv.padding if padding is None else padding
        if _is_resident_static(conv):
            key = id(conv)
            wb = self._conv2d_wb.get(key)
            if wb is None:
                w = conv.weight.to(dtype=self.work_dtype).contiguous(memory_format=torch.channels_last)
                b = conv.bias.to(dtype=self.work_dtype).contiguous() if conv.bias is not None else None
                wb = (w, b)
                self._conv2d_wb[key] = wb
            return F.conv2d(x_in, wb[0], wb[1], stride=conv.stride, padding=pad, dilation=conv.dilation, groups=conv.groups)

        with comfy.ops.CastBiasWeightContext(conv, x_in, offloadable=True) as (weight, bias):
            w_cl = weight.contiguous(memory_format=torch.channels_last)
            return F.conv2d(x_in, w_cl, bias, stride=conv.stride, padding=pad, dilation=conv.dilation, groups=conv.groups)

    def conv2d_as_fp16_3d(self, conv: nn.Conv2d, x_pad_ndhwc: torch.Tensor) -> torch.Tensor:
        """Run a 2D Conv2d as a 1xKxK fp16_conv3d on a spatially pre-padded NDHWC 5D tensor."""
        comfy.ops.run_every_op()
        stride3d = [1, conv.stride[0], conv.stride[1]]
        if _is_resident_static(conv):
            key = id(conv)
            wb = self._conv2d_3d_wb.get(key)
            if wb is None:
                w = conv.weight.to(dtype=self.work_dtype).unsqueeze(2).contiguous(memory_format=torch.channels_last_3d)
                b = conv.bias.to(dtype=self.work_dtype).contiguous() if conv.bias is not None else None
                wb = (w, b)
                self._conv2d_3d_wb[key] = wb
            return comfy.quant_ops.ck.fp16_conv3d(x_pad_ndhwc, wb[0], wb[1], None, stride3d)

        with comfy.ops.CastBiasWeightContext(conv, x_pad_ndhwc, offloadable=True) as (weight, bias):
            w_cl = weight.unsqueeze(2).contiguous(memory_format=torch.channels_last_3d)
            if bias is not None and not bias.is_contiguous():
                bias = bias.contiguous()
            return comfy.quant_ops.ck.fp16_conv3d(x_pad_ndhwc, w_cl, bias, None, stride3d)


def _fused_causal_conv3d_step(
    ctx: _FusedVaeContext,
    conv: "CausalConv3d",
    x: torch.Tensor,
    norm: "RMS_norm | None" = None,
    apply_silu: bool = False,
    feat_cache: list | None = None,
    feat_idx: list[int] | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass norm+silu+temporal-pad/cache+spatial-pad+cache_out followed by Conv3d."""
    prev_cache = None
    idx = None
    save_cache_t = 0
    if feat_cache is not None and feat_idx is not None:
        idx = feat_idx[0]
        prev_cache = feat_cache[idx]
        feat_cache[idx] = None
        save_cache_t = CACHE_T

    causal_zero = prev_cache is None and x.shape[2] == 1 and conv._padding > 0
    if causal_zero:
        pad_front = 0
        autopad = "causal_zero"
    elif conv._padding > 0:
        cache_t = prev_cache.shape[2] if prev_cache is not None else 0
        pad_front = max(0, conv._padding - cache_t)
        autopad = None
    else:
        pad_front = 0
        autopad = None

    use_ck = ctx.can_use_fp16_conv3d(conv) and x.dtype == torch.float16
    p_h, p_w = conv.padding[1], conv.padding[2]
    pad_hw = (p_h, p_h, p_w, p_w) if (use_ck and (p_h or p_w)) else (0, 0, 0, 0)

    gamma, bias = ctx.get_norm_gb(norm, x.device) if norm is not None else (None, None)
    needs_kernel = (
        norm is not None
        or apply_silu
        or pad_front > 0
        or prev_cache is not None
        or any(pad_hw)
        or save_cache_t > 0
    )
    if needs_kernel:
        x_in, new_cache = wan_vae_kernels.rms_norm_silu_pad3d(
            x,
            gamma=gamma,
            bias=bias,
            cache_x=prev_cache,
            pad_front=pad_front,
            pad_hw=pad_hw,
            save_cache_t=save_cache_t,
            apply_norm=(norm is not None),
            apply_silu=apply_silu,
            ndhwc=True,
        )
        del prev_cache
        if feat_cache is not None and idx is not None:
            feat_cache[idx] = new_cache
            feat_idx[0] += 1
    else:
        x_in = x

    return ctx.conv3d(conv, x_in, autopad=autopad, pre_padded_hw=any(pad_hw), residual=residual)


class CausalConv3d(ops.Conv3d):
    """
    Causal 3d convolusion.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = 2 * self.padding[0]
        self.padding = (0, self.padding[1], self.padding[2])

    def forward(self, x, cache_x=None, cache_list=None, cache_idx=None):
        if cache_list is not None:
            cache_x = cache_list[cache_idx]
            cache_list[cache_idx] = None

        if cache_x is None and x.shape[2] == 1:
            #Fast path - the op will pad for use by truncating the weight
            #and save math on a pile of zeros.
            return super().forward(x, autopad="causal_zero")

        if self._padding > 0:
            padding_needed = self._padding
            if cache_x is not None:
                cache_x = cache_x.to(x.device)
                padding_needed = max(0, padding_needed - cache_x.shape[2])
            padding_shape = list(x.shape)
            padding_shape[2] = padding_needed
            padding = torch.zeros(padding_shape, device=x.device, dtype=x.dtype)
            x = torch_cat_if_needed([padding, cache_x, x], dim=2)
            del cache_x

        return super().forward(x)


class RMS_norm(nn.Module):

    def __init__(self, dim, channel_first=True, images=True, bias=False):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else None

    def forward(self, x):
        if (
            self.channel_first
            and x.ndim in (4, 5)
            and _use_fused_vae(x, self)
        ):
            with torch.no_grad():
                if x.ndim == 4:
                    nhwc = x.is_contiguous(memory_format=torch.channels_last)
                    return wan_vae_kernels.rms_norm_2d(x, self.gamma, self.bias, nhwc=nhwc)
                ndhwc = x.is_contiguous(memory_format=torch.channels_last_3d)
                out, _ = wan_vae_kernels.rms_norm_silu_pad3d(
                    x, self.gamma, self.bias, apply_norm=True, apply_silu=False, ndhwc=ndhwc,
                )
                return out
        return F.normalize(
            x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma.to(x) + (self.bias.to(x) if self.bias is not None else 0)


class Resample(nn.Module):

    def __init__(self, dim, mode):
        assert mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d',
                        'downsample3d')
        super().__init__()
        self.dim = dim
        self.mode = mode

        # layers
        if mode == 'upsample2d':
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
                ops.Conv2d(dim, dim // 2, 3, padding=1))
        elif mode == 'upsample3d':
            self.resample = nn.Sequential(
                nn.Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
                ops.Conv2d(dim, dim // 2, 3, padding=1))
            self.time_conv = CausalConv3d(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))

        elif mode == 'downsample2d':
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                ops.Conv2d(dim, dim, 3, stride=(2, 2)))
        elif mode == 'downsample3d':
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)),
                ops.Conv2d(dim, dim, 3, stride=(2, 2)))
            self.time_conv = CausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

        else:
            self.resample = nn.Identity()

    def _forward_fused(self, x, ctx: _FusedVaeContext, feat_cache=None, feat_idx=[0], final=False):
        b = x.shape[0]
        interleave_t = False
        if self.mode == 'upsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = 'Rep'
                    feat_idx[0] += 1
                else:
                    prev = None if feat_cache[idx] == 'Rep' else feat_cache[idx]
                    feat_cache[idx] = None
                    causal_zero = prev is None and x.shape[2] == 1
                    pad_front = 0 if causal_zero else max(0, self.time_conv._padding - (prev.shape[2] if prev is not None else 0))
                    x_tc, new_cache = wan_vae_kernels.rms_norm_silu_pad3d(
                        x,
                        cache_x=prev,
                        pad_front=pad_front,
                        pad_hw=(0, 0, 0, 0),
                        save_cache_t=CACHE_T,
                        apply_norm=False,
                        apply_silu=False,
                        ndhwc=True,
                    )
                    del prev
                    feat_cache[idx] = new_cache
                    feat_idx[0] += 1
                    x = ctx.conv3d(self.time_conv, x_tc, autopad=("causal_zero" if causal_zero else None))
                    interleave_t = True

        if self.mode in ('upsample2d', 'upsample3d'):
            conv2d = self.resample[1]
            if ctx.can_use_fp16_conv2d_as_3d(conv2d) and x.dtype == torch.float16:
                x_up = wan_vae_kernels.upsample_pad2d_ndhwc(x, scale_hw=2, interleave_t=interleave_t, pad_hw=(1, 1, 1, 1))
                x = ctx.conv2d_as_fp16_3d(conv2d, x_up)
            else:
                x_up = wan_vae_kernels.upsample_pad2d_ndhwc(x, scale_hw=2, interleave_t=interleave_t, pad_hw=(0, 0, 0, 0))
                t_up = x_up.shape[2]
                x_2d = _ndhwc_to_nhwc_view(x_up)
                x_2d = ctx.conv2d_nhwc(conv2d, x_2d)
                x = _nhwc_to_ndhwc_view(x_2d, b, t_up)
        elif self.mode in ('downsample2d', 'downsample3d'):
            conv2d = self.resample[1]
            x_pad = wan_vae_kernels.upsample_pad2d_ndhwc(x, scale_hw=1, interleave_t=False, pad_hw=(0, 1, 0, 1))
            if ctx.can_use_fp16_conv2d_as_3d(conv2d) and x.dtype == torch.float16:
                x = ctx.conv2d_as_fp16_3d(conv2d, x_pad)
            else:
                t_dn = x_pad.shape[2]
                x_2d = _ndhwc_to_nhwc_view(x_pad)
                x_2d = ctx.conv2d_nhwc(conv2d, x_2d)
                x = _nhwc_to_ndhwc_view(x_2d, b, t_dn)

        if self.mode == 'downsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x
                else:
                    prev = feat_cache[idx][:, :, -1:, :, :]
                    feat_cache[idx] = None
                    x_cat, new_cache = wan_vae_kernels.rms_norm_silu_pad3d(
                        x,
                        cache_x=prev,
                        pad_front=0,
                        pad_hw=(0, 0, 0, 0),
                        save_cache_t=1,
                        apply_norm=False,
                        apply_silu=False,
                        ndhwc=True,
                    )
                    del prev
                    feat_cache[idx] = new_cache
                    x = ctx.conv3d(self.time_conv, x_cat)

                    deferred_x = feat_cache[idx + 1]
                    if deferred_x is not None:
                        x, _ = wan_vae_kernels.rms_norm_silu_pad3d(
                            x,
                            cache_x=deferred_x,
                            pad_front=0,
                            pad_hw=(0, 0, 0, 0),
                            save_cache_t=0,
                            apply_norm=False,
                            apply_silu=False,
                            ndhwc=True,
                        )
                        feat_cache[idx + 1] = None

                    if x.shape[2] == 1 and not final:
                        feat_cache[idx + 1] = x
                        x = None

                feat_idx[0] += 2
        return x

    def forward(self, x, feat_cache=None, feat_idx=[0], final=False, _fused_ctx=None):
        if _fused_ctx is not None:
            return self._forward_fused(x, _fused_ctx, feat_cache=feat_cache, feat_idx=feat_idx, final=final)

        b, c, t, h, w = x.size()
        if self.mode == 'upsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = 'Rep'
                    feat_idx[0] += 1
                else:

                    cache_x = x[:, :, -CACHE_T:, :, :]
                    if feat_cache[idx] == 'Rep':
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]),
                                    3)
                    x = x.reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.resample(x)
        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)

        if self.mode == 'downsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x
                else:

                    cache_x = x[:, :, -1:, :, :]
                    x = self.time_conv(
                        torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x

                    deferred_x = feat_cache[idx + 1]
                    if deferred_x is not None:
                        x = torch.cat([deferred_x, x], 2)
                        feat_cache[idx + 1] = None

                    if x.shape[2] == 1 and not final:
                        feat_cache[idx + 1] = x
                        x = None

                feat_idx[0] += 2
        return x


class ResidualBlock(nn.Module):

    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # layers
        self.residual = nn.Sequential(
            RMS_norm(in_dim, images=False), nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMS_norm(out_dim, images=False), nn.SiLU(), nn.Dropout(dropout),
            CausalConv3d(out_dim, out_dim, 3, padding=1))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) \
            if in_dim != out_dim else nn.Identity()

    def _forward_fused(self, x, ctx: _FusedVaeContext, feat_cache=None, feat_idx=[0]):
        norm0 = self.residual[0]
        conv1 = self.residual[2]
        norm1 = self.residual[3]
        conv2 = self.residual[6]

        h = _fused_causal_conv3d_step(
            ctx, conv1, x, norm=norm0, apply_silu=True, feat_cache=feat_cache, feat_idx=feat_idx,
        )
        if isinstance(self.shortcut, nn.Identity):
            shortcut = x
        else:
            shortcut = ctx.conv3d(self.shortcut, x)
        return _fused_causal_conv3d_step(
            ctx, conv2, h, norm=norm1, apply_silu=True, feat_cache=feat_cache, feat_idx=feat_idx, residual=shortcut,
        )

    def forward(self, x, feat_cache=None, feat_idx=[0], final=False, _fused_ctx=None):
        if _fused_ctx is not None and (not self.training or self.residual[5].p == 0.0):
            return self._forward_fused(x, _fused_ctx, feat_cache=feat_cache, feat_idx=feat_idx)

        old_x = x
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :]
                x = layer(x, cache_list=feat_cache, cache_idx=idx)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + self.shortcut(old_x)


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = ops.Conv2d(dim, dim * 3, 1)
        self.proj = ops.Conv2d(dim, dim, 1)
        self.optimized_attention = vae_attention()

    def _forward_fused(self, x, ctx: _FusedVaeContext):
        identity = x
        b, _, t, _, _ = x.shape
        x_2d = _ndhwc_to_nhwc_view(x)
        gamma, bias = ctx.get_norm_gb(self.norm, x.device)
        x_2d = wan_vae_kernels.rms_norm_2d(x_2d, gamma, bias, nhwc=True)
        q, k, v = ctx.conv2d_nhwc(self.to_qkv, x_2d).chunk(3, dim=1)
        x_2d = self.optimized_attention(q, k, v)
        x_2d = ctx.conv2d_nhwc(self.proj, x_2d)
        out = _nhwc_to_ndhwc_view(x_2d, b, t)
        return out + identity

    def forward(self, x, feat_cache=None, feat_idx=[0], final=False, _fused_ctx=None):
        if _fused_ctx is not None:
            return self._forward_fused(x, _fused_ctx)

        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.norm(x)
        # compute query, key, value

        q, k, v = self.to_qkv(x).chunk(3, dim=1)
        x = self.optimized_attention(q, k, v)

        # output
        x = self.proj(x)
        x = rearrange(x, '(b t) c h w-> b c t h w', t=t)
        return x + identity


class Encoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 input_channels=3,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # init block
        self.conv1 = CausalConv3d(input_channels, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            for _ in range(num_res_blocks):
                downsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # downsample block
            if i != len(dim_mult) - 1:
                mode = 'downsample3d' if temperal_downsample[
                    i] else 'downsample2d'
                downsamples.append(Resample(out_dim, mode=mode))
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(out_dim, out_dim, dropout), AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim, dropout))

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1))

    def forward(self, x, feat_cache=None, feat_idx=[0], final=False, _fused_ctx=None):
        if _fused_ctx is not None:
            x = _fused_causal_conv3d_step(
                _fused_ctx, self.conv1, x, feat_cache=feat_cache, feat_idx=feat_idx,
            )
            for layer in self.downsamples:
                x = layer(x, feat_cache, feat_idx, final=final, _fused_ctx=_fused_ctx)
                if x is None:
                    return None
            for layer in self.middle:
                x = layer(x, feat_cache, feat_idx, final=final, _fused_ctx=_fused_ctx)
            return _fused_causal_conv3d_step(
                _fused_ctx, self.head[2], x, norm=self.head[0], apply_silu=True,
                feat_cache=feat_cache, feat_idx=feat_idx,
            )

        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :]
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        ## downsamples
        for layer in self.downsamples:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, final=final)
                if x is None:
                    return None
            else:
                x = layer(x)

        ## middle
        for layer in self.middle:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, final=final)
            else:
                x = layer(x)

        ## head
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :]
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class Decoder3d(nn.Module):

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 output_channels=3,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_upsample=[False, True, True],
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_upsample = temperal_upsample

        # dimensions
        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
        scale = 1.0 / 2**(len(dim_mult) - 2)

        # init block
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(dims[0], dims[0], dropout), AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout))

        # upsample blocks
        upsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if i == 1 or i == 2 or i == 3:
                in_dim = in_dim // 2
            for _ in range(num_res_blocks + 1):
                upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                if scale in attn_scales:
                    upsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # upsample block
            if i != len(dim_mult) - 1:
                mode = 'upsample3d' if temperal_upsample[i] else 'upsample2d'
                upsamples.append(Resample(out_dim, mode=mode))
                scale *= 2.0
        self.upsamples = nn.Sequential(*upsamples)
        self._has_upsample3d_after = [
            any(isinstance(m, Resample) and m.mode == 'upsample3d' for m in self.upsamples[i + 1:])
            for i in range(len(self.upsamples))
        ]

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            CausalConv3d(out_dim, output_channels, 3, padding=1))

    def run_up(self, layer_idx, x_ref, feat_cache, feat_idx, out_chunks, _fused_ctx=None):
        x = x_ref[0]
        x_ref[0] = None
        if layer_idx >= len(self.upsamples):
            if _fused_ctx is not None:
                x = _fused_causal_conv3d_step(
                    _fused_ctx, self.head[2], x, norm=self.head[0], apply_silu=True,
                    feat_cache=feat_cache, feat_idx=feat_idx,
                )
                out_chunks.append(x)
                return
            for layer in self.head:
                if isinstance(layer, CausalConv3d) and feat_cache is not None:
                    cache_x = x[:, :, -CACHE_T:, :, :]
                    x = layer(x, feat_cache[feat_idx[0]])
                    feat_cache[feat_idx[0]] = cache_x
                    feat_idx[0] += 1
                else:
                    x = layer(x)
            out_chunks.append(x)
            return

        layer = self.upsamples[layer_idx]
        if _fused_ctx is not None:
            x = layer(x, feat_cache, feat_idx, _fused_ctx=_fused_ctx)
        elif feat_cache is not None:
            x = layer(x, feat_cache, feat_idx)
        else:
            x = layer(x)

        if isinstance(layer, Resample) and layer.mode == 'upsample3d':
            max_t = 2
            if (
                _fused_ctx is not None
                and not self._has_upsample3d_after[layer_idx]
                and x.shape[0] * x.shape[3] * x.shape[4] <= 500_000
            ):
                max_t = 4
            if x.shape[2] > max_t:
                for frame_idx in range(0, x.shape[2], max_t):
                    self.run_up(
                        layer_idx + 1,
                        [x[:, :, frame_idx:frame_idx + max_t, :, :]],
                        feat_cache,
                        feat_idx.copy(),
                        out_chunks,
                        _fused_ctx=_fused_ctx,
                    )
                del x
                return

        next_x_ref = [x]
        del x
        self.run_up(layer_idx + 1, next_x_ref, feat_cache, feat_idx, out_chunks, _fused_ctx=_fused_ctx)

    def forward(self, x, feat_cache=None, feat_idx=[0], _fused_ctx=None):
        if _fused_ctx is not None:
            x = _fused_causal_conv3d_step(
                _fused_ctx, self.conv1, x, feat_cache=feat_cache, feat_idx=feat_idx,
            )
            for layer in self.middle:
                x = layer(x, feat_cache, feat_idx, _fused_ctx=_fused_ctx)
            out_chunks = []
            self.run_up(0, [x], feat_cache, feat_idx, out_chunks, _fused_ctx=_fused_ctx)
            return out_chunks

        ## conv1
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :]
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        ## middle
        for layer in self.middle:
            if feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        out_chunks = []

        self.run_up(0, [x], feat_cache, feat_idx, out_chunks)
        return out_chunks


def count_cache_layers(model):
    count = 0
    for m in model.modules():
        if isinstance(m, CausalConv3d) or (isinstance(m, Resample) and m.mode == 'downsample3d'):
            count += 1
    return count


class WanVAE(nn.Module):
    block_stream_family = "wan2.2_animate"

    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 image_channels=3,
                 conv_out_channels=3,
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.temperal_upsample = temperal_downsample[::-1]

        # modules
        self.encoder = Encoder3d(dim, z_dim * 2, image_channels, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_downsample, dropout)
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(dim, z_dim, conv_out_channels, dim_mult, num_res_blocks,
                                 attn_scales, self.temperal_upsample, dropout)

    def encode(self, x):
        if _use_fused_vae(x, self):
            orig_dtype = x.dtype
            use_fp16 = _use_fp16_conv(x)
            work_dtype = torch.float16 if use_fp16 else orig_dtype
            ctx = _FusedVaeContext(use_fp16_conv=use_fp16, work_dtype=work_dtype)
            try:
                with torch.no_grad():
                    x_work = x.to(dtype=work_dtype).contiguous(memory_format=torch.channels_last_3d)
                    b, _, _, h, w = x_work.shape
                    t = 1 + ((x_work.shape[2] - 1) // 4) * 4
                    feat_map = [None] * count_cache_layers(self.encoder) if t > 1 else None
                    out_chunks = []
                    out_ = self.encoder(
                        x_work[:, :, :1, :, :],
                        feat_cache=feat_map,
                        feat_idx=[0],
                        _fused_ctx=ctx,
                    )
                    if out_ is not None:
                        out_chunks.append(out_)
                    chunk_t = 4 if (b * h * w <= 500_000) else 2
                    pos = 1
                    while pos < t:
                        end = min(pos + chunk_t, t)
                        out_ = self.encoder(
                            x_work[:, :, pos:end, :, :],
                            feat_cache=feat_map,
                            feat_idx=[0],
                            final=(end == t),
                            _fused_ctx=ctx,
                        )
                        if out_ is not None:
                            out_chunks.append(out_)
                        pos = end
                    out = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=2)
                    mu, _ = ctx.conv3d(self.conv1, out).chunk(2, dim=1)
                    return mu.to(dtype=orig_dtype).contiguous()
            finally:
                ctx.clear()

        conv_idx = [0]
        ## cache
        t = x.shape[2]
        t = 1 + ((t - 1) // 4) * 4
        iter_ = 1 + (t - 1) // 2
        feat_map = None
        if iter_ > 1:
            feat_map = [None] * count_cache_layers(self.encoder)
        ## 对encode输入的x，按时间拆分为1、2、2、2....(总帧数先按4N+1向下取整)
        for i in range(iter_):
            conv_idx = [0]
            if i == 0:
                out = self.encoder(
                    x[:, :, :1, :, :],
                    feat_cache=feat_map,
                    feat_idx=conv_idx)
            else:
                out_ = self.encoder(
                    x[:, :, 1 + 2 * (i - 1):1 + 2 * i, :, :],
                    feat_cache=feat_map,
                    feat_idx=conv_idx,
                    final=(i == (iter_ - 1)))
                if out_ is None:
                    continue
                out = torch.cat([out, out_], 2)

        mu, log_var = self.conv1(out).chunk(2, dim=1)
        return mu

    def decode(self, z):
        if _use_fused_vae(z, self):
            orig_dtype = z.dtype
            use_fp16 = _use_fp16_conv(z)
            work_dtype = torch.float16 if use_fp16 else orig_dtype
            ctx = _FusedVaeContext(use_fp16_conv=use_fp16, work_dtype=work_dtype)
            try:
                with torch.no_grad():
                    z_work = z.to(dtype=work_dtype).contiguous(memory_format=torch.channels_last_3d)
                    iter_ = 1 + z_work.shape[2] // 2
                    feat_map = [None] * count_cache_layers(self.decoder) if iter_ > 1 else None
                    x = ctx.conv3d(self.conv2, z_work)
                    out = []
                    for i in range(iter_):
                        conv_idx = [0]
                        if i == 0:
                            out_ = self.decoder(
                                x[:, :, i:i + 1, :, :],
                                feat_cache=feat_map,
                                feat_idx=conv_idx,
                                _fused_ctx=ctx,
                            )
                        else:
                            out_ = self.decoder(
                                x[:, :, 1 + 2 * (i - 1):1 + 2 * i, :, :],
                                feat_cache=feat_map,
                                feat_idx=conv_idx,
                                _fused_ctx=ctx,
                            )
                        out += out_
                    res = out[0] if len(out) == 1 else torch.cat(out, dim=2)
                    return res.to(dtype=orig_dtype).contiguous()
            finally:
                ctx.clear()

        # z: [b,c,t,h,w]
        iter_ = 1 + z.shape[2] // 2
        feat_map = None
        if iter_ > 1:
            feat_map = [None] * count_cache_layers(self.decoder)
        x = self.conv2(z)
        for i in range(iter_):
            conv_idx = [0]
            if i == 0:
                out = self.decoder(
                    x[:, :, i:i + 1, :, :],
                    feat_cache=feat_map,
                    feat_idx=conv_idx)
            else:
                out_ = self.decoder(
                    x[:, :, 1 + 2 * (i - 1):1 + 2 * i, :, :],
                    feat_cache=feat_map,
                    feat_idx=conv_idx)
                out += out_
        return torch.cat(out, 2)
