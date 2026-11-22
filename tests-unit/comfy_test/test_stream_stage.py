import os
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import sd, stream_stage  # noqa: E402
from comfy.block_stream import configure_vae_residency  # noqa: E402
from comfy.ldm.minimax.audio_vae import MiniMaxH3AudioVAE  # noqa: E402
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # noqa: E402


def make_stage():
    model = torch.nn.Module()
    model.block_stream_family = "minimax_h3"
    device = torch.device("cuda:0")
    vbar = Mock()
    vbar.loaded_size.return_value = 64 * 1024 ** 2
    vbar.free_memory.side_effect = lambda size: size
    patcher = Mock(model=model, load_device=device, offload_device=torch.device("cpu"))
    patcher.is_dynamic.return_value = True
    patcher._vbar_get.return_value = vbar
    return SimpleNamespace(patcher=patcher), vbar


@pytest.mark.parametrize("vae_type,weight_mib", [(MiniMaxH3VideoVAE, 2677), (MiniMaxH3AudioVAE, 576)])
def test_h3_vae_residency_defaults_and_override(monkeypatch, vae_type, weight_mib):
    wrapper, _ = make_stage()
    patcher = wrapper.patcher
    patcher.model = vae_type
    monkeypatch.setenv("COMFY_BLOCK_STREAM_SLOTS", "2")
    monkeypatch.setenv("COMFY_BLOCK_STREAM_TE_MIB", "0")
    monkeypatch.delenv("COMFY_BLOCK_STREAM_VAE_MIB", raising=False)
    configure_vae_residency(patcher, weight_mib << 20)
    patcher.set_attachments.assert_called_once_with("vbar_residency_limit_bytes", 768 << 20)
    patcher.set_attachments.reset_mock()
    monkeypatch.setenv("COMFY_BLOCK_STREAM_VAE_MIB", "384")
    configure_vae_residency(patcher, weight_mib << 20)
    patcher.set_attachments.assert_called_once_with("vbar_residency_limit_bytes", 384 << 20)
    patcher.set_attachments.reset_mock()
    monkeypatch.setenv("COMFY_BLOCK_STREAM_VAE_MIB", "0")
    configure_vae_residency(patcher, weight_mib << 20)
    patcher.set_attachments.assert_not_called()


def test_small_moss_vae_and_unsupported_paths_keep_native_residency(monkeypatch):
    wrapper, _ = make_stage()
    patcher = wrapper.patcher
    monkeypatch.setenv("COMFY_BLOCK_STREAM_SLOTS", "2")
    monkeypatch.setenv("COMFY_BLOCK_STREAM_VAE_MIB", "768")
    patcher.model.block_stream_family = "moss_image"
    configure_vae_residency(patcher, 240 << 20)
    patcher.set_attachments.assert_not_called()
    monkeypatch.setenv("COMFY_BLOCK_STREAM_VAE_MIB", "128")
    configure_vae_residency(patcher, 240 << 20)
    patcher.set_attachments.assert_called_once_with("vbar_residency_limit_bytes", 128 << 20)
    patcher.set_attachments.reset_mock()
    del patcher.model.block_stream_family
    configure_vae_residency(patcher, 2600 << 20)
    patcher.model.block_stream_family = "minimax_h3"
    monkeypatch.setenv("COMFY_BLOCK_STREAM_SLOTS", "0")
    configure_vae_residency(patcher, 2600 << 20)
    monkeypatch.setenv("COMFY_BLOCK_STREAM_SLOTS", "2")
    patcher.is_dynamic.return_value = False
    configure_vae_residency(patcher, 2600 << 20)
    patcher.is_dynamic.return_value = True
    patcher.load_device = torch.device("cpu")
    configure_vae_residency(patcher, 2600 << 20)
    patcher.set_attachments.assert_not_called()


def test_fences_and_releases_once_per_outer_stage_without_detaching():
    wrapper, vbar = make_stage()
    trace = Mock()
    trace.attach_mock(Mock(), "compute")
    trace.attach_mock(vbar, "vbar")
    transfer = object()
    device = wrapper.patcher.load_device

    @stream_stage.release_after
    def encode(owner, value):
        trace.work()
        return value

    @stream_stage.release_after
    def scheduled(owner, value):
        return encode(owner, value)

    cached = object()
    with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="2"), \
         patch.object(torch.cuda, "current_stream", return_value=trace.compute), \
         patch.dict(stream_stage.model_management.STREAMS, {device: [transfer]}):
        assert scheduled(wrapper, cached) is cached
        assert scheduled(wrapper, cached) is cached
    phase = [call.work(), call.vbar.loaded_size(), call.compute.wait_stream(transfer),
             call.compute.synchronize(), call.vbar.set_watermark_limit(0),
             call.vbar.free_memory(64 * 1024 ** 2), call.vbar.loaded_size()]
    assert trace.mock_calls == phase * 2
    wrapper.patcher.detach.assert_not_called()


def test_slots_disabled_unrelated_models_and_cpu_leave_residency_unchanged():
    wrapper, vbar = make_stage()
    operation = stream_stage.release_after(lambda owner: 1)
    with patch.object(torch.cuda, "current_stream") as cuda:
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="0"):
            assert operation(wrapper) == 1
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="2"):
            wrapper.patcher.model.block_stream_family = "flux"
            assert operation(wrapper) == 1
            wrapper.patcher.model.block_stream_family = "moss_image"
            wrapper.patcher.load_device = torch.device("cpu")
            assert operation(wrapper) == 1
        cuda.assert_not_called()
    vbar.free_memory.assert_not_called()


def test_interruption_keeps_original_error_and_next_call_can_release():
    wrapper, vbar = make_stage()
    vbar.free_memory.side_effect = [RuntimeError("unavailable"), 0]

    @stream_stage.release_after
    def interrupted(owner):
        raise ValueError("cancelled")

    with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="1"), patch.object(torch.cuda, "current_stream"):
        with pytest.raises(ValueError, match="cancelled") as error:
            interrupted(wrapper)
        assert any("unavailable" in note for note in error.value.__notes__)
        stream_stage.release_after(lambda owner: None)(wrapper)
        assert vbar.free_memory.call_count == 2


def test_classic_removes_only_own_loaded_wrapper():
    wrapper, _ = make_stage()
    wrapper.patcher.is_dynamic.return_value = False
    wrapper.patcher.loaded_size.return_value = 2048
    owner = Mock(model=wrapper.patcher)
    neighbor = Mock(model=Mock())
    loaded = [owner, neighbor]
    with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="1"), patch.object(torch.cuda, "current_stream"), \
         patch.object(stream_stage.model_management, "current_loaded_models", loaded):
        stream_stage.release_after(lambda w: None)(wrapper)
        assert loaded == [neighbor]
        owner.model_unload.assert_called_once_with()
        neighbor.model_unload.assert_not_called()


def test_private_cast_buffers_are_released_even_with_no_resident_vbar_pages():
    wrapper, vbar = make_stage()
    vbar.loaded_size.return_value = 0
    mgmt = stream_stage.model_management
    device = wrapper.patcher.load_device
    previous = Mock()
    shared_stream, owned_stream = object(), object()
    shared = {shared_stream: previous}
    private = Mock()
    private.size.return_value = 16 << 20
    created = None

    @stream_stage.release_after
    def encode(owner):
        nonlocal created
        created = mgmt.STAGE_AIMDO_CAST_BUFFERS.get()[1]
        assert mgmt.get_aimdo_cast_buffer(shared_stream, device) is previous
        assert mgmt.get_aimdo_cast_buffer(owned_stream, device) is private
        assert mgmt.get_aimdo_cast_buffer(owned_stream, device) is private
        assert created == {owned_stream: private}

    with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="2"), patch.object(mgmt, "STREAM_AIMDO_CAST_BUFFERS", shared), \
         patch.object(torch.cuda, "current_stream") as current, \
         patch.object(mgmt.comfy_aimdo.vram_buffer, "VRAMBuffer", return_value=private) as allocate:
        encode(wrapper)
        assert created == {}
        assert shared == {shared_stream: previous}
        assert mgmt.STAGE_AIMDO_CAST_BUFFERS.get() is None
        allocate.assert_called_once()
        current.return_value.wait_stream.assert_called_once_with(owned_stream)
        current.return_value.synchronize.assert_called_once()
        vbar.free_memory.assert_not_called()


def test_public_endpoints_include_tiled_and_scheduled_paths():
    for function in (sd.CLIP.encode_from_tokens, sd.CLIP.encode_from_tokens_scheduled,
                     sd.VAE.encode, sd.VAE.encode_tiled, sd.VAE.decode, sd.VAE.decode_tiled):
        assert function.__wrapped__.__name__ == function.__name__
