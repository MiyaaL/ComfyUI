"""Release one streamed workflow's encoder weights after its complete operation."""
import logging
import threading
import weakref
from functools import wraps

import torch

from comfy import block_stream, model_management


class _Stage:
    def __init__(self):
        self.lock = threading.RLock()
        self.active = False


_stages = weakref.WeakKeyDictionary()
_stages_lock = threading.Lock()


def _release(patcher, cast_buffers):
    scratch = sum(buffer.size() for buffer in cast_buffers.values())
    device = patcher.load_device
    name = type(patcher.model).__name__
    if patcher.is_dynamic():
        vbar = patcher._vbar_get()
        resident = vbar.loaded_size() if vbar is not None else 0
        if not resident and not scratch:
            logging.info("Block streaming: %s stage ended with 0 MiB of resident VBAR and private cast buffers", name)
            return
    else:
        # Keep the Comfy model/node objects. Its normal load path reattaches
        # this owner the next time it actually needs to execute.
        owner = next((m for m in model_management.current_loaded_models if m.model is patcher), None)
        if owner is None or not patcher.loaded_size():
            return

    stream = torch.cuda.current_stream(device)
    transfers = set(model_management.STREAMS.get(device, ())).union(cast_buffers)
    for transfer in transfers:
        stream.wait_stream(transfer)
    stream.synchronize()
    cast_buffers.clear()

    if patcher.is_dynamic():
        remaining = 0
        if resident:
            # AIMDO 0.6.0 only frees while watermark > watermark_limit.
            # The next ModelPatcherDynamic.load prioritizes this VBAR again.
            vbar.set_watermark_limit(0)
            vbar.free_memory(resident)
            remaining = vbar.loaded_size()
        logging.info("Block streaming: %s stage ended, resident VBAR %.1f -> %.1f MiB, released %.1f MiB of private cast buffers",
                     name, resident / 1024 ** 2, remaining / 1024 ** 2, scratch / 1024 ** 2)
    else:
        freed = patcher.loaded_size()
        owner.model_unload()
        model_management.current_loaded_models.remove(owner)
        logging.info("Block streaming: released %.1f MiB of %s weights after encoding/decoding", freed / 1024 ** 2, name)


def release_after(operation):
    """Run once for the outermost CLIP/VAE operation, including tiled batches and schedules."""
    @wraps(operation)
    def wrapped(wrapper, *args, **kwargs):
        patcher = getattr(wrapper, "patcher", None)
        family = getattr(patcher.model, "block_stream_family", None) if patcher is not None else None
        if (not family or getattr(wrapper, "disable_offload", False) or getattr(patcher.model, "disable_offload", False)
                or not block_stream.slot_count(family, patcher.load_device, patcher.offload_device)):
            return operation(wrapper, *args, **kwargs)

        # Clones sharing one model must finish using its pages before a
        # release. Independent models and devices retain their own state.
        with _stages_lock:
            devices = _stages.setdefault(patcher.model, {})
            stage = devices.setdefault(patcher.load_device, _Stage())
        with stage.lock:
            if stage.active:
                return operation(wrapper, *args, **kwargs)
            stage.active = True
            cast_buffers = {}
            token = model_management.STAGE_AIMDO_CAST_BUFFERS.set((patcher.load_device, cast_buffers))
            try:
                output = operation(wrapper, *args, **kwargs)
            except BaseException as error:
                try:
                    _release(patcher, cast_buffers)
                except Exception as cleanup_error:
                    error.add_note(f"Encoder weight release also failed: {cleanup_error}")
                raise
            else:
                _release(patcher, cast_buffers)
                return output
            finally:
                model_management.STAGE_AIMDO_CAST_BUFFERS.reset(token)
                stage.active = False

    return wrapped
