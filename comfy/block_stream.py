"""Bounded, read-only transformer block streaming for CUDA inference."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import ContextVar
import ctypes
from ctypes import wintypes
import dataclasses
import json
import logging
import os
import threading

import torch

from comfy import memory_management as memory
from comfy import model_management, model_prefetch
from comfy.cli_args import args
from comfy.utils import safetensors_header


_current_stage = ContextVar("block_stream_stage", default=None)


_AUTO_MAX_VRAM = {
    "moss_image": 8 * 1024 ** 3,
    "minimax_h3": 12 * 1024 ** 3,
    "minimax_h3_image": 12 * 1024 ** 3,
    "wan2.2_animate": 12 * 1024 ** 3,
}


def model_family(unet_config):
    if not unet_config:
        return None
    image_model = unet_config.get("image_model")
    if image_model == "wan2.1" and unet_config.get("model_type") == "animate":
        return "wan2.2_animate"
    return image_model


def slot_count(image_model, device, offload_device):
    max_auto_vram = _AUTO_MAX_VRAM.get(image_model)
    if (max_auto_vram is None
            or device.type != "cuda" or offload_device.type != "cpu"
            or model_management.in_training):
        return 0
    setting = os.environ.get("COMFY_BLOCK_STREAM_SLOTS", "auto")
    if setting == "auto":
        return 2 if model_management.get_total_memory(device) <= max_auto_vram else 0
    if setting not in ("0", "1", "2"):
        raise ValueError("COMFY_BLOCK_STREAM_SLOTS must be auto, 0, 1 or 2")
    return int(setting)


def _residency_limit(model, device, offload_device, setting, default_mib):
    if not slot_count(getattr(model, "block_stream_family", None), device, offload_device):
        return 0
    mib = int(os.environ.get(setting, default_mib))
    if mib < 0:
        raise ValueError(f"{setting} must be a nonnegative MiB count")
    return mib * 1024 ** 2


def text_encoder_residency_limit(encoder, device, offload_device):
    return _residency_limit(encoder, device, offload_device, "COMFY_BLOCK_STREAM_TE_MIB", 512)


def configure_vae_residency(patcher, model_size):
    if not patcher.is_dynamic():
        return
    model = patcher.model
    limit = _residency_limit(model, patcher.load_device, patcher.offload_device, "COMFY_BLOCK_STREAM_VAE_MIB", 768)
    if not limit or (model.block_stream_family in ("moss_image", "wan2.2_animate") and model_size <= limit):
        return
    patcher.set_attachments("vbar_residency_limit_bytes", limit)
    logging.info("%s VAE VBAR residency limit: %d MiB", type(model).__name__, limit // 1024 ** 2)


def configure(model, slots):
    dm = model.diffusion_model
    # assign=True can bind even small, non-block parameters directly to a
    # PAGE_READONLY mapping. Hooks must replace these at the owning module.
    for module in dm.modules():
        readonly = set()
        for name, weight in (*module._parameters.items(), *module._buffers.items()):
            if weight is None:
                continue
            parts = (getattr(weight, attr) for attr in weight.__tensor_flatten__()[0]) if isinstance(weight, memory.QuantizedTensor) else (weight,)
            if any(t.device.type == "cpu" and t.layout == torch.strided
                   and hasattr(t.untyped_storage(), "_comfy_tensor_mmap_refs") for t in parts):
                readonly.add(name)
        if readonly:
            module._stream_readonly_weights = readonly
    blocks = getattr(dm, dm.streamed_block_container)
    blocks.stream_slots = slots
    blocks.stream_lock = threading.Lock()
    capacity = 0
    for block in blocks:
        group = [value for _, _, value in _bindings(block)]
        capacity = max(capacity, memory.vram_aligned_size(group))
        for value in group:
            raw = getattr(value, "_qdata", value)
            storage = raw.untyped_storage()
            if hasattr(storage, "_comfy_stream_file_version") and not raw.is_inference():
                # QuantizedTensor may detach its codes while constructing the
                # Parameter. Track the version of the actual loaded view.
                storage._comfy_stream_file_version = raw._version
    blocks.stream_weight_reserve = capacity * min(len(blocks), slots)
    logging.info("Block weight streaming: %s, %d blocks, %d slot(s), %.2f MiB/slot",
                 type(dm).__name__, len(blocks), slots, capacity / 1024 ** 2)


def index_file_weights(path, state, block_prefix, file_prefix):
    """Let the worker read large, untouched safetensors ranges into its host slot."""
    if not path or not path.lower().endswith((".safetensors", ".sft")) or args.disable_mmap:
        return
    header = safetensors_header(path)
    if header is None:
        return
    index = json.loads(header)
    base = 8 + len(header)
    real_path = os.path.realpath(path)
    lock = threading.Lock()
    file = None
    count = 0
    for key, value in state.items():
        if not key.startswith(block_prefix) or value.nbytes < 1024 * 1024:
            continue
        entry = index.get(file_prefix + key)
        storage = value.untyped_storage()
        if (entry is None or getattr(storage, "_comfy_source_path", None) != real_path
                or value.device.type != "cpu" or not value.is_contiguous() or value.storage_offset()
                or storage.nbytes() != value.nbytes or list(value.shape) != entry["shape"]):
            continue
        start, end = entry["data_offsets"]
        if end - start != value.nbytes:
            continue
        if value.is_inference():
            # Keep a version counter on the canonical view even when Comfy loads
            # the checkpoint inside inference_mode. The payload stays mapped.
            with torch.inference_mode(False):
                value = torch.empty(0, dtype=value.dtype, device="cpu").set_(storage, 0, value.shape, value.stride())
            state[key] = value
        if file is None:
            file = open(path, "rb", buffering=0)
        storage._comfy_tensor_file_slice = memory.TensorFileSlice(file, lock, base + start, end - start)
        storage._comfy_stream_file_version = value._version
        count += 1
    logging.info("Block weight streaming: %d disk-backed tensor ranges", count)


def weight_staging():
    """How a staged tensor reaches the pinned host slot.

    ``mapped`` copies straight out of the read-only safetensors mapping, which
    skips the read syscall that ``file`` needs per tensor. A tensor without a
    live mapping always falls back to the file range, so mixed checkpoints are
    safe. ``COMFY_BLOCK_STREAM_STAGING`` selects ``auto`` (default), ``file``
    or ``mapped``.
    """
    setting = os.environ.get("COMFY_BLOCK_STREAM_STAGING", "auto")
    if setting not in ("auto", "file", "mapped"):
        raise ValueError("COMFY_BLOCK_STREAM_STAGING must be auto, file or mapped")
    if setting == "mapped" or setting == "auto":
        return "mapped"
    return "file"


def _mapped_slice(raw, storage):
    """The file slice of a CPU tensor that is exactly one clean mapping range."""
    info = getattr(storage, "_comfy_tensor_file_slice", None)
    if (info is None or not getattr(storage, "_comfy_tensor_mmap_refs", None)
            or raw.device.type != "cpu" or raw.storage_offset() or not raw.is_contiguous()
            or raw.nbytes != info.size or storage.nbytes() != info.size):
        return None
    return info


def _copy_mapped(source, raw, destination, storage):
    """Copy a mapped tensor's bytes into the staged view; False means fall back."""
    info = _mapped_slice(raw, storage)
    if info is None:
        return False
    quantized = isinstance(source, memory.QuantizedTensor)
    if quantized and (not isinstance(destination, memory.QuantizedTensor)
                      or source._layout_cls != destination._layout_cls):
        return False
    raw_dest = destination._qdata if quantized else destination
    if (raw_dest.device.type != "cpu" or not raw_dest.is_contiguous()
            or raw.dtype != raw_dest.dtype or raw.shape != raw_dest.shape):
        return False
    # Share the writer's lock so a checkpoint save cannot change the bytes mid-copy.
    with info.lock:
        ctypes.memmove(raw_dest.data_ptr(), raw.data_ptr(), info.size)
    if quantized:
        orig_dtype = destination._params.orig_dtype
        destination._params.copy_from(source._params, non_blocking=False)
        destination._params = dataclasses.replace(destination._params, orig_dtype=orig_dtype)
    return True


class _MemoryRange(ctypes.Structure):
    _fields_ = (("address", ctypes.c_void_p), ("byte_count", ctypes.c_size_t))


class _MappedReadAhead:
    """Warm the next block's mapping while the current block is being staged."""

    @classmethod
    def create(cls, groups):
        if os.name != "nt" or not groups:
            return None
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        prefetch = getattr(kernel, "PrefetchVirtualMemory", None)
        if prefetch is None:
            return None
        get_process = kernel.GetCurrentProcess
        get_process.argtypes = ()
        get_process.restype = wintypes.HANDLE
        prefetch.argtypes = (wintypes.HANDLE, ctypes.c_size_t, ctypes.POINTER(_MemoryRange), wintypes.ULONG)
        prefetch.restype = wintypes.BOOL
        return cls(groups, prefetch, get_process())

    def __init__(self, groups, prefetch, process):
        self._groups = groups
        self._prefetch = prefetch
        self._process = process
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="block-read-ahead")
        self._pending = self._worker.submit(self._read, groups[0])

    def _read(self, group):
        regions = []
        for source in group:
            raw = getattr(source, "_qdata", source)
            storage = raw.untyped_storage()
            if raw.is_inference() or raw._version != getattr(storage, "_comfy_stream_file_version", None):
                continue
            info = _mapped_slice(raw, storage)
            if info is not None:
                regions.append((raw.data_ptr(), info.size))
        if not regions:
            return
        ranges = (_MemoryRange * len(regions))(*(_MemoryRange(*value) for value in regions))
        self._prefetch(self._process, len(ranges), ranges, 0)

    def advance(self, index):
        """Join the read-ahead for ``index``, then queue ``index + 1``."""
        self._pending.result()
        if index + 1 < len(self._groups):
            self._pending = self._worker.submit(self._read, self._groups[index + 1])

    def close(self):
        self._worker.shutdown(wait=True, cancel_futures=True)


def _bindings(block):
    # Keep the module identities used by LoRAs, hooks and replacement forwards.
    bindings = []
    for mod in block.modules():
        for table in (mod._parameters, mod._buffers):
            bindings.extend((table, name, tensor) for name, tensor in table.items() if tensor is not None)
        for weights in getattr(mod, "_streamed_bypass_weights", {}).values():
            bindings.extend((weights, i, w) for i, w in enumerate(weights) if isinstance(w, torch.Tensor))
    return bindings


def refresh_weight_reserve(blocks):
    """Account for adapters attached to or detached from repeated blocks."""
    capacity = max((memory.vram_aligned_size([v for _, _, v in _bindings(block)])
                    for block in blocks), default=0)
    blocks.stream_weight_reserve = capacity * min(blocks.stream_slots, len(blocks))


class _Slot:
    def __init__(self, capacity, device, transfer):
        self.host = torch.empty(capacity, dtype=torch.uint8, pin_memory=not args.disable_pinned_memory)
        # The caching allocator orders reuse on the allocation stream. The first
        # write to this storage is the H2D copy queued on the transfer stream.
        with torch.cuda.stream(transfer):
            self.gpu = torch.empty(capacity, dtype=torch.uint8, device=device)
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.used = False

    @torch.inference_mode()
    def fill(self, tensors, size, transfer, file_reads, staging="file", skip_file_reads=()):
        if self.used:
            # The CPU may refill the host slot as soon as its previous DMA ends.
            self.ready.synchronize()
        views = memory.interpret_gathered_like(tensors, self.host)
        for idx, (source, dest) in enumerate(zip(tensors, views)):
            raw = getattr(source, "_qdata", source)
            if file_reads and idx not in skip_file_reads and not raw.is_inference():
                storage = raw.untyped_storage()
                version = getattr(storage, "_comfy_stream_file_version", None)
                if version == raw._version:
                    if staging == "mapped" and _copy_mapped(source, raw, dest, storage):
                        continue
                    if memory.read_tensor_file_slice_into(source, dest):
                        continue
            dest.copy_(source)
        with torch.cuda.stream(transfer):
            if self.used:
                transfer.wait_event(self.consumed)
            self.gpu[:size].copy_(self.host[:size], non_blocking=not args.disable_pinned_memory)
            self.ready.record(transfer)
        self.used = True
        return memory.interpret_gathered_like(tensors, self.gpu)


class _StagingRing:
    """Own transfer resources for a sampling stage. The CPU parameters stay on their modules."""

    def __init__(self, device):
        self.device = device
        self.transfer = torch.cuda.Stream(device=device)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="block-prefetch")
        self.slots = []
        self.capacity = 0
        self.requested = 0

    def _release_slots(self):
        if self.slots:
            self.transfer.synchronize()
            for slot in self.slots:
                if slot.used:
                    slot.consumed.synchronize()
            self.slots.clear()

    def reserve(self, capacity, slots):
        if self.slots and self.capacity >= capacity and self.requested == slots:
            return
        self._release_slots()
        self.capacity = capacity
        self.requested = slots
        self.slots.append(_Slot(capacity, self.device, self.transfer))
        if slots > 1:
            try:
                self.slots.append(_Slot(capacity, self.device, self.transfer))
            except torch.OutOfMemoryError:
                logging.warning("Block weight streaming: using one slot (%.1f MiB) under memory pressure", capacity / 1024 ** 2)
        logging.debug("Block weight streaming: allocated %d slot(s) of %.2f MiB including active adapters",
                      len(self.slots), capacity / 1024 ** 2)

    def close(self):
        self.pool.shutdown(wait=True)
        self._release_slots()


class _SamplingStage(ExitStack):
    def __init__(self):
        super().__init__()
        self.rings = {}

    def ring(self, blocks, device):
        key = (blocks, device)
        if key not in self.rings:
            ring = _StagingRing(device)
            self.callback(ring.close)
            self.rings[key] = ring
        return self.rings[key]


def pending_reserve(blocks, device):
    reserve = blocks.stream_weight_reserve
    stage = _current_stage.get()
    if stage is not None:
        ring = stage.rings.get((blocks, device))
        if ring is not None:
            # The allocator already counts the slots after the first forward.
            reserve -= ring.capacity * len(ring.slots)
    return max(0, reserve)


@contextmanager
def sampling_stage(model_patcher, model_options):
    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    blocks = getattr(dm, getattr(dm, "streamed_block_container", ""), None)
    if not getattr(blocks, "stream_slots", 0):
        yield
        return
    options = model_options.setdefault("transformer_options", {})
    with _SamplingStage() as stage:
        previous = options.get("block_stream_stage")
        options["block_stream_stage"] = stage
        token = _current_stage.set(stage)
        try:
            yield
        finally:
            _current_stage.reset(token)
            if previous is None:
                options.pop("block_stream_stage")
            else:
                options["block_stream_stage"] = previous


def _stream(blocks, device, slots, ring):
    # Hooks or LoRAs may change between passes. Always collect the current bindings.
    bindings = [_bindings(block) for block in blocks]
    tensors = [[t for _, _, t in items] for items in bindings]
    sizes = [memory.vram_aligned_size(group) for group in tensors]
    compute = torch.cuda.current_stream(device)
    ring.reserve(max(sizes), min(slots, len(blocks)))
    count = len(ring.slots)
    file_reads = getattr(blocks, "stream_file_reads", True)
    live_copy_keys = getattr(blocks, "stream_live_copy_keys", ())
    if live_copy_keys:
        skip_indices = [
            frozenset(idx for idx, (table, name, _) in enumerate(items) if (id(table), name) in live_copy_keys)
            for items in bindings
        ]
    else:
        skip_indices = [() for _ in bindings]
    staging = weight_staging() if file_reads else "file"
    staging_sig = (count, staging, len(live_copy_keys))
    if getattr(blocks, "stream_staging_logged", None) != staging_sig:
        blocks.stream_staging_logged = staging_sig
        if live_copy_keys:
            logging.info("Block weight streaming: %d block(s), %d slot(s), staging=%s (%d live-copy tensor(s))",
                         len(blocks), count, staging, len(live_copy_keys))
        else:
            logging.info("Block weight streaming: %d block(s), %d slot(s), staging=%s",
                         len(blocks), count, staging)
    blocks.stream_weight_reserve = ring.capacity * count
    if staging == "mapped":
        read_ahead_groups = (
            [[t for idx, t in enumerate(group) if idx not in skip] for group, skip in zip(tensors, skip_indices)]
            if live_copy_keys else tensors
        )
        read_ahead = _MappedReadAhead.create(read_ahead_groups)
    else:
        read_ahead = None

    def stage(i):
        if read_ahead is not None:
            read_ahead.advance(i)
        return ring.slots[i % count].fill(
            tensors[i], sizes[i], ring.transfer, file_reads, staging, skip_file_reads=skip_indices[i],
        )

    def submit(i):
        return ring.pool.submit(stage, i)

    pending = submit(0)
    try:
        for i, block in enumerate(blocks):
            slot = ring.slots[i % count]
            views = pending.result()
            compute.wait_event(slot.ready)
            if count > 1 and i + 1 < len(blocks):
                pending = submit(i + 1)
            try:
                for (table, key, _), view in zip(bindings[i], views):
                    table[key] = view
                yield i, block
            finally:
                try:
                    slot.consumed.record(compute)
                finally:
                    for table, key, original in bindings[i]:
                        table[key] = original
            if count == 1 and i + 1 < len(blocks):
                pending = submit(i + 1)
    finally:
        # Join the producer on interruption, too. Slot events protect pending DMA
        # across diffusion steps, even if the next forward changes compute stream.
        try:
            pending.result()
        finally:
            if read_ahead is not None:
                read_ahead.close()


@contextmanager
def block_sequence(blocks, device, transformer_options, dtype=None, malloc_scope=None, malloc_graph=False):
    slots = getattr(blocks, "stream_slots", 0)
    if slots and blocks and device.type == "cuda" and not model_management.in_training:
        stage = transformer_options.get("block_stream_stage")
        with getattr(blocks, "stream_lock", nullcontext()), (nullcontext(stage) if stage is not None else _SamplingStage()) as active:
            with closing(_stream(blocks, device, slots, active.ring(blocks, device))) as sequence:
                yield sequence
        return

    queue = model_prefetch.make_prefetch_queue(list(blocks), device, transformer_options)

    def ordinary():
        for i, block in enumerate(blocks):
            model_prefetch.prefetch_queue_pop(queue, device, block, dtype, malloc_scope=malloc_scope)
            yield i, block
        model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope=malloc_scope)

    with model_prefetch.malloc_graph_scope(device) if malloc_graph else nullcontext():
        yield ordinary()
