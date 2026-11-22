import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load, save_file

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import block_stream, model_patcher, model_prefetch, ops, sd, storage  # noqa: E402
from comfy.ldm.moss_image import model as moss  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy.text_encoders import minimax, moss_image  # noqa: E402
from comfy.weight_adapter import BypassInjectionManager, LoRAAdapter  # noqa: E402


class BlockStreamTests(unittest.TestCase):
    def test_encoder_limit_only_selects_streaming_models_and_devices(self):
        cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
        moss_encoder = moss_image.te()
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="auto", COMFY_BLOCK_STREAM_TE_MIB="1536"):
            with patch.object(block_stream.model_management, "get_total_memory", return_value=8 << 30):
                for encoder in (moss_encoder, minimax.te(), minimax.te(te_model=minimax.PH3ImageTEModel)):
                    self.assertEqual(block_stream.text_encoder_residency_limit(encoder, cuda, cpu), 1536 << 20)
                self.assertEqual(block_stream.text_encoder_residency_limit(torch.nn.Module, cuda, cpu), 0)
                self.assertEqual(block_stream.text_encoder_residency_limit(moss_encoder, cpu, cpu), 0)
            with patch.object(block_stream.model_management, "get_total_memory", return_value=16 << 30):
                self.assertEqual(block_stream.text_encoder_residency_limit(moss_encoder, cuda, cpu), 0)
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="0"):
            self.assertEqual(block_stream.text_encoder_residency_limit(moss_encoder, cuda, cpu), 0)
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="2", COMFY_BLOCK_STREAM_TE_MIB="0"):
            self.assertEqual(block_stream.text_encoder_residency_limit(moss_encoder, cuda, cpu), 0)

    def test_clip_clone_reapplies_its_own_vbar_limit(self):
        class Encoder(torch.nn.Module):
            block_stream_family = "moss_image"
            dtypes = ()

            def __init__(self, device, **kwargs):
                super().__init__()
                self.device = device

        cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
        target = SimpleNamespace(clip=Encoder, params={}, tokenizer=Mock())
        with (
            patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="2", COMFY_BLOCK_STREAM_TE_MIB="1024"),
            patch.object(model_patcher, "CoreModelPatcher", model_patcher.ModelPatcherDynamic),
            patch("comfy_aimdo.host_buffer.HostBuffer"),
        ):
            clip = sd.CLIP(target=target, model_options={"load_device": cuda, "offload_device": cpu})
            self.assertEqual(clip.cond_stage_model.device, cpu)
            vbar = Mock(max_size=12 << 30)
            vbar.get_watermark.return_value = 96
            for owner in (clip.patcher, clip.clone().patcher, clip.patcher):
                self.assertEqual(owner.get_attachment("vbar_residency_limit_bytes"), 1 << 30)
                owner._prioritize_vbar(vbar)
            self.assertEqual(vbar.prioritize.call_count, 3)
            self.assertEqual([c.args for c in vbar.set_watermark_limit.call_args_list], [(1 << 30,)] * 3)
            self.assertEqual([c.args for c in vbar.set_watermark.call_args_list], [(1 << 30,)] * 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_sampling_reuses_slots_across_steps_and_releases_on_error(self):
        device = torch.device("cuda", torch.cuda.current_device())
        blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(5)])
        blocks.stream_slots = 2
        blocks.stream_weight_reserve = 2048
        dm = SimpleNamespace(streamed_block_container="blocks", blocks=blocks)
        patcher = SimpleNamespace(model=SimpleNamespace(diffusion_model=dm))
        model_options = {"transformer_options": {}}
        options = model_options["transformer_options"]
        streams = [torch.cuda.Stream(device=device) for _ in range(2)]
        originals = [block.weight for block in blocks]
        with self.assertRaisesRegex(RuntimeError, "abort"), block_stream.sampling_stage(patcher, model_options):
            stage = options["block_stream_stage"]
            for step, stream in enumerate(streams):
                with torch.cuda.stream(stream), block_stream.block_sequence(blocks, device, options.copy()) as sequence:
                    seen = []
                    for i, block in sequence:
                        torch.testing.assert_close(block.weight.cpu(), originals[i])
                        seen.append(block.weight.data_ptr())
                if step == 0:
                    first = seen
                    with torch.no_grad():
                        originals[2].add_(1)
                else:
                    self.assertEqual(first, seen)
            self.assertEqual(block_stream.pending_reserve(blocks, device), 0)
            ring = stage.ring(blocks, device)
            self.assertEqual(len(ring.slots), 2)
            raise RuntimeError("abort")
        self.assertFalse(ring.slots)
        self.assertNotIn("block_stream_stage", options)
        self.assertTrue(all(block.weight is weight for block, weight in zip(blocks, originals)))
        self.assertEqual(block_stream.pending_reserve(blocks, device), blocks.stream_weight_reserve)

    def test_moss_projection_bypass_and_side_hooks_run(self):
        block = moss.Block(16, 32, 1, fused_qkv=True, operations=torch.nn)
        block.proj["o"].comfy_force_forward = True
        calls = []
        block.proj["ffn_down"].register_forward_hook(lambda *args: calls.append("down"))
        x = torch.randn(1, 4, 16)
        mod = [torch.ones(1, 1, 16) for _ in range(6)]
        # Exercise the linear and hook routing independently of the attention backend.
        with (
            patch.object(moss, "attention", side_effect=lambda q, k, v, *args: v),
            patch.object(moss, "modulate", side_effect=lambda x, *args: x),
            patch.object(block, "_fused_qkv") as native_qkv,
            patch.object(block, "_fused_tail") as native_tail,
            patch.object(moss.comfy.ops, "linear_input_act") as fused_down,
        ):
            self.assertEqual(block(x, mod, None).shape, x.shape)
        native_qkv.assert_not_called()
        native_tail.assert_not_called()
        fused_down.assert_not_called()
        self.assertEqual(calls, ["down"])

    def test_stacked_bypass_weights_follow_block_bindings(self):
        model = torch.nn.Module()
        dm = model.diffusion_model = torch.nn.Module()
        dm.streamed_block_container = "blocks"
        block = torch.nn.Linear(8, 8)
        dm.blocks = torch.nn.ModuleList([block])
        dm.blocks.stream_slots = 2
        weights = (torch.randn(8, 2, dtype=torch.float16), torch.randn(2, 8, dtype=torch.float16),
                   None, None, None, None)
        adapter = LoRAAdapter(set(), weights)
        hooks = []
        for strength in (1., .5):
            manager = BypassInjectionManager()
            manager.add_adapter("diffusion_model.blocks.0.weight", adapter, strength)
            manager.create_injections(model)
            hooks.extend(manager.hooks)

        x = torch.randn(1, 8)
        base = block(x)
        delta = (x @ weights[1].float().T) @ weights[0].float().T
        for _ in range(2):
            for hook in hooks:
                hook.inject()
            bindings = block_stream._bindings(block)
            self.assertEqual(sum(isinstance(table, list) for table, _, _ in bindings), 4)
            torch.testing.assert_close(block(x), base + 1.5 * delta)
            hooks[0].eject()
            torch.testing.assert_close(block(x), base + .5 * delta)
            hooks[1].eject()
            torch.testing.assert_close(block(x), base)
            self.assertFalse(hasattr(block, "_streamed_bypass_weights"))
            self.assertIs(hooks[0].adapter.weights, weights)
            self.assertIs(adapter.weights, weights)

    def test_cpu_uses_existing_prefetch(self):
        device = torch.device("cpu")
        blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
        blocks.stream_slots = 2
        weights = [b.weight for b in blocks]
        with patch.object(model_prefetch, "prefetch_queue_pop", wraps=model_prefetch.prefetch_queue_pop) as pop:
            with block_stream.block_sequence(blocks, device, {}, dtype=torch.float32) as sequence:
                self.assertEqual(list(sequence), list(enumerate(blocks)))
            self.assertEqual([call.args[2] for call in pop.call_args_list], [*blocks, None])
        for block, weight in zip(blocks, weights):
            self.assertIs(block.weight, weight)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_gpu_slot_is_allocated_on_its_first_writer_stream(self):
        device = torch.device("cuda", torch.cuda.current_device())
        transfer = torch.cuda.Stream(device=device)
        caller = torch.cuda.current_stream(device)
        self.assertNotEqual(transfer, caller)
        empty = torch.empty
        allocations = []

        def track_empty(*args, **kwargs):
            value = empty(*args, **kwargs)
            if value.is_cuda:
                allocations.append((value.data_ptr(), torch.cuda.current_stream(value.device)))
            return value

        with patch.object(torch, "empty", side_effect=track_empty):
            slot = block_stream._Slot(1024, device, transfer)
        self.assertEqual(allocations, [(slot.gpu.data_ptr(), transfer)])
        self.assertEqual(torch.cuda.current_stream(device), caller)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_reuses_bounded_slots_on_current_compute_stream(self):
        device = torch.device("cuda", torch.cuda.current_device())
        for slots in (1, 2):
            with self.subTest(slots=slots), torch.cuda.stream(torch.cuda.Stream(device=device)):
                blocks = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(7)])
                blocks.stream_slots = slots
                for index, block in enumerate(blocks):
                    block.register_buffer("offset", torch.full((64,), index / 64))
                originals = [(b.weight, b.bias, b.offset) for b in blocks]
                x = torch.randn(16, 64, device=device)
                reference = x
                for w, bias, offset in originals:
                    reference = torch.nn.functional.linear(reference, w.to(device), bias.to(device)) + offset.to(device)
                slot_pointers = set()
                with block_stream.block_sequence(blocks, device, {}, dtype=x.dtype) as sequence:
                    for i, block in sequence:
                        self.assertIs(block, blocks[i])
                        self.assertEqual(block.weight.device, device)
                        slot_pointers.add(block.weight.data_ptr())
                        x = block(x) + block.offset
                torch.testing.assert_close(x, reference, atol=0, rtol=0)
                self.assertLessEqual(len(slot_pointers), slots)
                for b, (weight, bias, offset) in zip(blocks, originals):
                    self.assertIs(b.weight, weight)
                    self.assertIs(b.bias, bias)
                    self.assertIs(b.offset, offset)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_file_ranges_and_host_fallback(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "model.safetensors")
        # The leading tensor makes both target offsets nonzero within the data section.
        tensors = {"a": torch.zeros(32)}
        for i in range(3):
            tensors[f"model.layers.{i}.weight"] = torch.full((512, 512), i + 1.0)
        save_file(tensors, path)
        with open(path, "rb") as f:
            regular = load(f.read())
        with torch.inference_mode():
            state = {key.removeprefix("model."): value.clone() for key, value in regular.items()}
            state["layers.2.weight"].fill_(99)
        storage.annotate_state_dict(state, path)
        storage.annotate_state_dict({"weight": state["layers.2.weight"]}, os.path.join(directory.name, "other.safetensors"))
        block_stream.index_file_weights(path, state, "layers.", "model.")
        weights = [state[f"layers.{i}.weight"] for i in range(3)]
        first, second = [t.untyped_storage()._comfy_tensor_file_slice for t in weights[:2]]
        self.addCleanup(first.file_ref.close)
        self.assertIs(first.file_ref, second.file_ref)
        self.assertGreater(first.offset, 8 + len(block_stream.safetensors_header(path)))
        self.assertEqual(first.offset + weights[0].nbytes, second.offset)
        self.assertFalse(hasattr(weights[2].untyped_storage(), "_comfy_tensor_file_slice"))

        blocks = torch.nn.ModuleList([torch.nn.Module() for _ in weights])
        blocks.stream_slots = 2
        device = torch.device("cuda", torch.cuda.current_device())
        for block, weight in zip(blocks, weights):
            block.register_buffer("weight", weight)
        for file_reads, modified, read_indices in ((True, False, [0, 1]), (False, False, []), (True, True, [1])):
            blocks.stream_file_reads = file_reads
            if modified:
                weights[0].fill_(10)
            with self.subTest(file_reads=file_reads, modified=modified):
                with patch.object(block_stream.memory, "read_tensor_file_slice_into", wraps=block_stream.memory.read_tensor_file_slice_into) as read:
                    with block_stream.block_sequence(blocks, device, {}) as sequence:
                        for i, block in sequence:
                            self.assertEqual(block.weight.device, device)
                            expected = regular[f"model.layers.{i}.weight"] if i < 2 and not modified else weights[i]
                            torch.testing.assert_close(block.weight.cpu(), expected, atol=0, rtol=0)
                    self.assertEqual(read.call_count, len(read_indices))
                    for call, i in zip(read.call_args_list, read_indices):
                        self.assertIs(call.args[0], weights[i])

    def test_weight_staging_setting(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COMFY_BLOCK_STREAM_STAGING", None)
            self.assertEqual(block_stream.weight_staging(), "mapped")
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_STAGING="file"):
            self.assertEqual(block_stream.weight_staging(), "file")
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_STAGING="mapped"):
            self.assertEqual(block_stream.weight_staging(), "mapped")
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_STAGING="tensor"):
            with self.assertRaises(ValueError):
                block_stream.weight_staging()

    def test_mapped_read_ahead_prefetches_the_next_group(self):
        tensors = [torch.zeros(16), torch.zeros(32)]
        for tensor in tensors:
            storage = tensor.untyped_storage()
            storage._comfy_tensor_file_slice = block_stream.memory.TensorFileSlice(
                None, threading.Lock(), 0, tensor.nbytes)
            storage._comfy_tensor_mmap_refs = (object(), None)
            storage._comfy_stream_file_version = tensor._version
        groups = [[tensors[0]], [tensors[1]]]
        calls = []
        read_ahead = block_stream._MappedReadAhead(groups, lambda *args: calls.append(args) or 1, None)
        try:
            read_ahead.advance(0)
            read_ahead.advance(1)
        finally:
            read_ahead.close()
        self.assertEqual([len(args[2]) for args in calls], [1, 1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_mapped_staging_matches_file_reads(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "model.safetensors")
        tensors = {f"model.layers.{i}.weight": torch.full((512, 512), i + 1.0) for i in range(3)}
        save_file(tensors, path)
        with open(path, "rb") as f:
            regular = load(f.read())
        state = {key.removeprefix("model."): value.clone() for key, value in regular.items()}
        storage.annotate_state_dict(state, path)
        block_stream.index_file_weights(path, state, "layers.", "model.")
        self.addCleanup(state["layers.0.weight"].untyped_storage()._comfy_tensor_file_slice.file_ref.close)
        # Mark the ranges as live mappings so the direct copy path qualifies.
        for value in state.values():
            value.untyped_storage()._comfy_tensor_mmap_refs = (object(), None)

        blocks = torch.nn.ModuleList([torch.nn.Module() for _ in state])
        blocks.stream_slots = 2
        device = torch.device("cuda", torch.cuda.current_device())
        weights = [state[f"layers.{i}.weight"] for i in range(3)]
        for block, weight in zip(blocks, weights):
            block.register_buffer("weight", weight)
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_STAGING="mapped"):
            with patch.object(block_stream._MappedReadAhead, "create", return_value=None), \
                    patch.object(block_stream, "_copy_mapped", wraps=block_stream._copy_mapped) as copied:
                with block_stream.block_sequence(blocks, device, {}) as sequence:
                    for i, block in sequence:
                        torch.testing.assert_close(block.weight.cpu(), regular[f"model.layers.{i}.weight"],
                                                   atol=0, rtol=0)
        self.assertEqual([call.args[0] for call in copied.call_args_list], weights)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_convrot_int8_and_cleanup_after_interruption(self):
        device = torch.device("cuda", torch.cuda.current_device())
        blocks = torch.nn.ModuleList([torch.nn.Linear(512, 32, bias=False) for _ in range(4)])
        blocks.stream_slots = 2
        for block in blocks:
            weight = QuantizedTensor.from_float(torch.randn(32, 512), "TensorWiseINT8Layout",
                                                per_channel=True, convrot=True, convrot_groupsize=256)
            block.weight = torch.nn.Parameter(weight, requires_grad=False)
        originals = [b.weight for b in blocks]
        with self.assertRaisesRegex(RuntimeError, "cancelled forward"):
            with block_stream.block_sequence(blocks, device, {}, dtype=torch.float32) as sequence:
                for i, block in sequence:
                    block.weight._qdata.clone()
                    if i == 1:
                        raise RuntimeError("cancelled forward")
        for block, weight in zip(blocks, originals):
            self.assertIs(block.weight, weight)

        copies = []
        with block_stream.block_sequence(blocks, device, {}, dtype=torch.float32) as sequence:
            for i, block in sequence:
                staged = block.weight
                self.assertIsInstance(staged, QuantizedTensor)
                self.assertEqual(staged.layout_cls, originals[i].layout_cls)
                self.assertEqual(staged._qdata.device, device)
                self.assertEqual(staged.params.scale.device, device)
                copies.append((staged._qdata.clone(), staged.params.scale.clone()))
        for (codes, scale), weight in zip(copies, originals):
            torch.testing.assert_close(codes.cpu(), weight._qdata, atol=0, rtol=0)
            torch.testing.assert_close(scale.cpu(), weight.params.scale, atol=0, rtol=0)

    @torch.inference_mode()
    def test_loaded_convrot_codes_keep_the_disk_range(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "convrot.safetensors")
        config = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
        weights = {
            "layers.0.comfy_quant": torch.tensor(list(config), dtype=torch.uint8),
            "layers.0.weight": torch.randint(-127, 128, (1024, 1024), dtype=torch.int8),
            "layers.0.weight_scale": torch.rand(1024, 1),
        }
        save_file(weights, path)
        with open(path, "rb") as f:
            state = load(f.read())
        storage.annotate_state_dict(state, path)
        block_stream.index_file_weights(path, state, "layers.", "")
        self.addCleanup(state["layers.0.weight"].untyped_storage()._comfy_tensor_file_slice.file_ref.close)
        linear = ops.mixed_precision_ops().Linear(1024, 1024, bias=False, device=torch.device("cpu"))
        model = torch.nn.Module()
        dm = model.diffusion_model = torch.nn.Module()
        dm.streamed_block_container = "layers"
        dm.layers = torch.nn.ModuleList([linear])
        dm.load_state_dict(state, assign=True)
        block_stream.configure(model, 2)
        codes = linear.weight._qdata
        self.assertEqual(codes._version, codes.untyped_storage()._comfy_stream_file_version)
        host = torch.empty(block_stream.memory.vram_aligned_size([linear.weight]), dtype=torch.uint8)
        staged, = block_stream.memory.interpret_gathered_like([linear.weight], host)
        self.assertTrue(block_stream.memory.read_tensor_file_slice_into(linear.weight, staged))
        torch.testing.assert_close(staged._qdata, weights["layers.0.weight"], atol=0, rtol=0)
        torch.testing.assert_close(staged.params.scale, weights["layers.0.weight_scale"], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
