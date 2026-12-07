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
from comfy.ldm.qwen_image21 import model as qwen_image21  # noqa: E402
from comfy.ldm.wan import model_animate as wan_animate  # noqa: E402
from comfy.ldm.wan import vae as wan_vae  # noqa: E402
from comfy.ldm.modules import attention as ldm_attention  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy.text_encoders import minimax, moss_image, wan as wan_te  # noqa: E402
from comfy.weight_adapter import BypassForwardHook, BypassInjectionManager, LoRAAdapter  # noqa: E402
from comfy.weight_adapter.base import WeightAdapterBase  # noqa: E402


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

    def test_wan22_animate_family_and_12gb_auto_threshold(self):
        cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
        self.assertEqual(
            block_stream.model_family({"image_model": "wan2.1", "model_type": "animate"}),
            "wan2.2_animate",
        )
        self.assertEqual(
            block_stream.model_family({"image_model": "wan2.1", "model_type": "relayvsr"}),
            "wan2.1",
        )
        self.assertEqual(
            block_stream.model_family({"image_model": "wan2.1", "model_type": "i2v"}),
            "wan2.1",
        )
        self.assertEqual(wan_animate.AnimateWanModel.streamed_block_container, "blocks")
        self.assertEqual(wan_te.WanT5Model.block_stream_family, "wan2.2_animate")
        self.assertEqual(wan_vae.WanVAE.block_stream_family, "wan2.2_animate")
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_SLOTS="auto", COMFY_BLOCK_STREAM_TE_MIB="512"):
            with patch.object(block_stream.model_management, "get_total_memory", return_value=12 << 30):
                self.assertEqual(block_stream.slot_count("wan2.2_animate", cuda, cpu), 2)
                self.assertEqual(block_stream.slot_count("minimax_h3", cuda, cpu), 2)
                self.assertEqual(block_stream.slot_count("moss_image", cuda, cpu), 0)
                self.assertEqual(block_stream.slot_count("wan2.1", cuda, cpu), 0)
                self.assertEqual(block_stream.text_encoder_residency_limit(wan_te.te(), cuda, cpu), 512 << 20)
            with patch.object(block_stream.model_management, "get_total_memory", return_value=16 << 30):
                self.assertEqual(block_stream.slot_count("wan2.2_animate", cuda, cpu), 0)

    def test_wan_animate_int8_self_attention_config(self):
        model = wan_animate.AnimateWanModel(
            dim=128, ffn_dim=256, num_heads=2, num_layers=2,
            operations=ops.disable_weight_init,
        )
        cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
        with (
            patch.object(wan_animate, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True),
            patch.object(wan_animate.comfy_kitchen, "int8_attention_is_available",
                         side_effect=lambda dev=None: dev is not None and dev.type == "cuda"),
            patch.dict(os.environ, COMFY_WAN_ANIMATE_INT8_ATTN="1"),
        ):
            model._configure_self_attention(cuda)
            for block in model.blocks:
                self.assertIs(block.self_attn.comfy_attention.function, ldm_attention.attention_comfy_kitchen_int8)
                self.assertIsNone(block.cross_attn.comfy_attention.function)
            for fuser in model.face_adapter.fuser_blocks:
                self.assertIsNone(fuser.comfy_attention.function)

            # Simulate ComfyAttention._load_from_state_dict resetting function when config is absent.
            model.blocks[0].self_attn.comfy_attention.load_state_dict({}, strict=False)
            self.assertIsNone(model.blocks[0].self_attn.comfy_attention.function)
            model._configure_self_attention(cuda)
            self.assertIs(model.blocks[0].self_attn.comfy_attention.function, ldm_attention.attention_comfy_kitchen_int8)

            # Respect explicit config on block 0.
            sentinel = object()
            model.blocks[0].self_attn.comfy_attention.config = {"attention": "custom"}
            model.blocks[0].self_attn.comfy_attention.function = sentinel
            model._configure_self_attention(cuda)
            self.assertIs(model.blocks[0].self_attn.comfy_attention.function, sentinel)

            # Opt-out env var clears auto-attached int8 without touching explicit config.
            with patch.dict(os.environ, COMFY_WAN_ANIMATE_INT8_ATTN="0"):
                model._configure_self_attention(cuda)
            self.assertIs(model.blocks[0].self_attn.comfy_attention.function, sentinel)
            self.assertIsNone(model.blocks[1].self_attn.comfy_attention.function)

            # Re-enable, then verify CPU device and in_training both disable auto int8.
            model._configure_self_attention(cuda)
            self.assertIs(model.blocks[1].self_attn.comfy_attention.function, ldm_attention.attention_comfy_kitchen_int8)
            model._configure_self_attention(cpu)
            self.assertIsNone(model.blocks[1].self_attn.comfy_attention.function)

            model._configure_self_attention(cuda)
            with patch.object(wan_animate.comfy.model_management, "in_training", True):
                model._configure_self_attention(cuda)
            self.assertIsNone(model.blocks[1].self_attn.comfy_attention.function)

    def test_qwen_image21_int8_self_attention_and_mask_guard(self):
        class _StubAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.comfy_attention = ldm_attention.ComfyAttention()

        class _StubBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = _StubAttn()

        model = object.__new__(qwen_image21.QwenImage21Transformer2DModel)
        torch.nn.Module.__init__(model)
        model.attention_head_dim = 128
        model.transformer_blocks = torch.nn.ModuleList([_StubBlock() for _ in range(2)])
        cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
        with (
            patch.object(qwen_image21, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True),
            patch.object(qwen_image21.comfy_kitchen, "int8_attention_is_available",
                         side_effect=lambda dev=None: dev is not None and dev.type == "cuda"),
            patch.dict(os.environ, COMFY_QWEN21_INT8_ATTN="1"),
        ):
            model._configure_self_attention(cuda)
            for block in model.transformer_blocks:
                self.assertIs(block.attn.comfy_attention.function, ldm_attention.attention_comfy_kitchen_int8)

            # Respect explicit checkpoint/object-patched config on block 0.
            sentinel = object()
            model.transformer_blocks[0].attn.comfy_attention.config = {"attention": "custom"}
            model.transformer_blocks[0].attn.comfy_attention.function = sentinel
            model._configure_self_attention(cuda)
            self.assertIs(model.transformer_blocks[0].attn.comfy_attention.function, sentinel)

            # Opt-out env var clears auto-attached int8 without touching explicit config.
            with patch.dict(os.environ, COMFY_QWEN21_INT8_ATTN="0"):
                model._configure_self_attention(cuda)
            self.assertIs(model.transformer_blocks[0].attn.comfy_attention.function, sentinel)
            self.assertIsNone(model.transformer_blocks[1].attn.comfy_attention.function)

            # Re-enable, then verify CPU device clears auto int8.
            model._configure_self_attention(cuda)
            self.assertIs(model.transformer_blocks[1].attn.comfy_attention.function, ldm_attention.attention_comfy_kitchen_int8)
            model._configure_self_attention(cpu)
            self.assertIsNone(model.transformer_blocks[1].attn.comfy_attention.function)

        # Verify block_causal_attention strips preferred_attention when an explicit mask is passed.
        seen_preferred = []
        attn_pref = ldm_attention.ComfyAttention()
        attn_pref.function = ldm_attention.attention_comfy_kitchen_int8

        def _fake_opt_attn(q, k, v, heads, mask=None, transformer_options=None, preferred_attention=None):
            seen_preferred.append((mask is not None, preferred_attention))
            return q.tensor.clone()

        q = ldm_attention.AttentionTensorContainer(torch.randn(1, 6, 2, 8))
        k = ldm_attention.AttentionTensorContainer(torch.randn(1, 6, 2, 8))
        v = ldm_attention.AttentionTensorContainer(torch.randn(1, 6, 2, 8))
        seg_mask = torch.ones(1, 1, 2, 6, dtype=torch.bool)
        with patch.object(qwen_image21, "optimized_attention", side_effect=_fake_opt_attn):
            fn = qwen_image21.block_causal_attention([(0, 4, None), (4, 6, seg_mask)])
            out = fn(q, k, v, heads=2, preferred_attention=attn_pref)
        self.assertEqual(out.shape, (1, 6, 16))
        self.assertEqual(seen_preferred, [(False, attn_pref), (True, None)])

    @unittest.skipUnless(
        torch.cuda.is_available() and ldm_attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE,
        "CUDA INT8 attention requires a supported GPU",
    )
    def test_wan_animate_int8_self_attention_container_dispatch(self):
        device = torch.device("cuda", torch.cuda.current_device())
        if not wan_animate.comfy_kitchen.int8_attention_is_available(device):
            self.skipTest("INT8 attention unavailable on current device")
        model = wan_animate.AnimateWanModel(
            dim=256, ffn_dim=512, num_heads=2, num_layers=1,
            operations=ops.disable_weight_init,
        )
        with patch.dict(os.environ, COMFY_WAN_ANIMATE_INT8_ATTN="1"):
            model._configure_self_attention(device)
        attn = model.blocks[0].self_attn.comfy_attention
        self.assertIs(attn.function, ldm_attention.attention_comfy_kitchen_int8)

        q = torch.randn(1, 256, 256, device=device, dtype=torch.float16)
        k = torch.randn(1, 256, 256, device=device, dtype=torch.float16)
        v = torch.randn(1, 256, 256, device=device, dtype=torch.float16)
        ref = ldm_attention.attention_pytorch(q, k, v, heads=2)
        with (
            patch.object(ldm_attention.comfy_kitchen, "prequantize_int8_attention",
                         wraps=ldm_attention.comfy_kitchen.prequantize_int8_attention) as prequant,
            patch.object(ldm_attention.comfy_kitchen, "int8_attention_from_prequantized",
                         wraps=ldm_attention.comfy_kitchen.int8_attention_from_prequantized) as from_prequant,
        ):
            out = ldm_attention.optimized_attention(
                ldm_attention.AttentionTensorContainer(q.clone()),
                ldm_attention.AttentionTensorContainer(k.clone()),
                ldm_attention.AttentionTensorContainer(v.clone()),
                heads=2,
                preferred_attention=attn,
            )
        self.assertEqual(prequant.call_count, 1)
        self.assertEqual(from_prequant.call_count, 1)
        self.assertEqual(out.shape, ref.shape)
        self.assertTrue(torch.isfinite(out).all())
        cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA staging requires a GPU")
    def test_block_stream_bias_and_norm_patches_keep_mapped_streaming(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "patched_block.safetensors")
        device = torch.device("cuda", torch.cuda.current_device())
        cpu = torch.device("cpu")

        # Two >= 1 MiB weights plus small bias and norm parameters.
        torch.manual_seed(0)
        w_keep = torch.randn(512, 512, dtype=torch.float32)
        w_patch = torch.randn(512, 512, dtype=torch.float32)
        bias_orig = torch.randn(512, dtype=torch.float32)
        norm_orig = torch.ones(512, dtype=torch.float32)
        save_file({
            "blocks.0.proj.weight": w_keep,
            "blocks.0.proj.bias": bias_orig,
            "blocks.0.extra.weight": w_patch,
            "blocks.0.norm.weight": norm_orig,
        }, path)
        with open(path, "rb") as f:
            state = load(f.read())
        storage.annotate_state_dict(state, path)
        block_stream.index_file_weights(path, state, "blocks.", "")
        self.addCleanup(state["blocks.0.proj.weight"].untyped_storage()._comfy_tensor_file_slice.file_ref.close)
        for k in ("blocks.0.proj.weight", "blocks.0.extra.weight"):
            state[k].untyped_storage()._comfy_tensor_mmap_refs = (object(), None)

        class TinyBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = ops.manual_cast.Linear(512, 512, bias=True, device=cpu, dtype=torch.float32)
                self.extra = ops.manual_cast.Linear(512, 512, bias=False, device=cpu, dtype=torch.float32)
                self.norm = ops.manual_cast.RMSNorm(512, eps=1e-6, elementwise_affine=True, device=cpu, dtype=torch.float32)

            def forward(self, x):
                return self.proj(self.norm(x)) + self.extra(x)

        model = torch.nn.Module()
        model.model_lowvram = False
        model.lowvram_patch_counter = 0
        model.model_loaded_weight_memory = 0
        model.model_offload_buffer_memory = 0
        model.current_weight_patches_uuid = None
        dm = model.diffusion_model = torch.nn.Module()
        dm.streamed_block_container = "blocks"
        dm.blocks = torch.nn.ModuleList([TinyBlock()])
        dm.load_state_dict(state, assign=True)
        block_stream.configure(model, 2)

        patcher = model_patcher.BlockStreamPatcher(model, load_device=device, offload_device=cpu)
        bias_diff = torch.full((512,), 0.25, dtype=torch.float32)
        norm_diff = torch.full((512,), 0.5, dtype=torch.float32)
        patcher.add_patches({
            "diffusion_model.blocks.0.proj.bias": ("diff", (bias_diff,)),
            "diffusion_model.blocks.0.norm.weight": ("diff", (norm_diff,)),
        })
        patcher.load(device_to=device)
        self.assertTrue(dm.blocks.stream_file_reads)

        x = torch.randn(4, 512, device=device, dtype=torch.float32)
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_STAGING="mapped"):
            with (
                patch.object(block_stream._MappedReadAhead, "create", return_value=None),
                patch.object(block_stream, "_copy_mapped", wraps=block_stream._copy_mapped) as copied,
            ):
                with block_stream.block_sequence(dm.blocks, device, {}) as sequence:
                    for _, block in sequence:
                        out = block(x)
        # Both unpatched large weights must still stream via mapped copy.
        copied_ids = [id(c.args[0]) for c in copied.call_args_list]
        self.assertIn(id(dm.blocks[0].proj.weight), copied_ids)
        self.assertIn(id(dm.blocks[0].extra.weight), copied_ids)
        self.assertNotIn(id(dm.blocks[0].proj.bias), copied_ids)
        self.assertNotIn(id(dm.blocks[0].norm.weight), copied_ids)

        # Output must match exact patched bias & norm values.
        rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (norm_orig + norm_diff).to(device)
        expected = torch.nn.functional.linear(rms, w_keep.to(device), (bias_orig + bias_diff).to(device))
        expected = expected + torch.nn.functional.linear(x, w_patch.to(device))
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

        # Now also force-patch a large >= 1 MiB weight in-place on CPU and verify:
        # unpatched proj.weight STILL uses mapped copy, while patched extra.weight stages exact patched bytes!
        extra_diff = torch.full((512, 512), 0.125, dtype=torch.float32)
        patcher.unpatch_model(cpu, unpatch_weights=True)
        patcher.add_patches({"diffusion_model.blocks.0.extra.weight": ("diff", (extra_diff,))})
        patcher.load(device_to=device, force_patch_weights=True)
        with patch.dict(os.environ, COMFY_BLOCK_STREAM_STAGING="mapped"):
            with (
                patch.object(block_stream._MappedReadAhead, "create", return_value=None),
                patch.object(block_stream, "_copy_mapped", wraps=block_stream._copy_mapped) as copied2,
                patch.object(block_stream.memory, "read_tensor_file_slice_into",
                             wraps=block_stream.memory.read_tensor_file_slice_into) as file_read2,
            ):
                with block_stream.block_sequence(dm.blocks, device, {}) as sequence:
                    for _, block in sequence:
                        out2 = block(x)
        self.assertEqual([id(c.args[0]) for c in copied2.call_args_list], [id(dm.blocks[0].proj.weight)])
        self.assertEqual(file_read2.call_count, 0)
        # Verify staged live patched CPU weights produce exact output (and differ from unpatched).
        self.assertGreater((dm.blocks[0].extra.weight - w_patch).abs().mean().item(), 0.1)
        rms2 = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * dm.blocks[0].norm.weight.to(device)
        expected2 = torch.nn.functional.linear(rms2, dm.blocks[0].proj.weight.to(device), dm.blocks[0].proj.bias.to(device))
        expected2 = expected2 + torch.nn.functional.linear(x, dm.blocks[0].extra.weight.to(device))
        torch.testing.assert_close(out2, expected2, atol=1e-4, rtol=1e-4)
        patcher.unpatch_model(cpu, unpatch_weights=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA quantized linear_input_act requires a GPU")
    def test_linear_input_act_fused_bypass_lora_equivalence_and_fallback(self):
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(42)
        in_features, out_features = 1024, 512
        linear = ops.mixed_precision_ops(compute_dtype=torch.float16).Linear(
            in_features, out_features, bias=True, device=device, dtype=torch.float16
        )
        raw_w = torch.randn(out_features, in_features, device=device, dtype=torch.float16) * 0.05
        q_w = QuantizedTensor.from_float(
            raw_w, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256,
        )
        linear.weight = torch.nn.Parameter(q_w, requires_grad=False)
        linear.bias = torch.nn.Parameter(torch.randn(out_features, device=device, dtype=torch.float16) * 0.05, requires_grad=False)
        linear.quant_format = "int8_tensorwise"
        linear.layout_type = "TensorWiseINT8Layout"
        bias_diff = torch.randn(out_features, device=device, dtype=torch.float16) * 0.02
        linear.bias_function = [lambda b: b + bias_diff]

        # Two stacked Bypass LoRAs: one with Python float alpha, one with 0-D CUDA tensor alpha.
        up1 = torch.randn(out_features, 32, device=device, dtype=torch.float16) * 0.05
        down1 = torch.randn(32, in_features, device=device, dtype=torch.float16) * 0.05
        up2 = torch.randn(out_features, 16, device=device, dtype=torch.float16) * 0.05
        down2 = torch.randn(16, in_features, device=device, dtype=torch.float16) * 0.05
        hook1 = BypassForwardHook(linear, LoRAAdapter(set(), (up1, down1, 32.0, None, None, None)), multiplier=0.8)
        hook2 = BypassForwardHook(linear, LoRAAdapter(set(), (up2, down2, torch.tensor(8.0, device=device), None, None, None)), multiplier=0.5)
        hook1.inject(device)
        hook2.inject(device)
        try:
            # 5000 rows > 4096 chunk size to exercise multi-chunk accumulation.
            x = torch.randn(1, 5000, in_features, device=device, dtype=torch.float16)
            unfused = linear(torch.nn.functional.gelu(x, approximate="tanh"))

            gelu_rows = []
            orig_gelu = torch.nn.functional.gelu

            def spy_gelu(inp, *a, **kw):
                gelu_rows.append(inp.shape[0] if inp.ndim == 2 else inp.numel() // inp.shape[-1])
                return orig_gelu(inp, *a, **kw)

            with (
                patch.object(ops, "_try_quantized_linear_input_act", wraps=ops._try_quantized_linear_input_act) as q_lia,
                patch.dict(ops.INPUT_ACT_EAGER, gelu_tanh=lambda t: spy_gelu(t, approximate="tanh")),
            ):
                fused = ops.linear_input_act(linear, x, "gelu_tanh")

            self.assertEqual(q_lia.call_count, 1)
            self.assertEqual(gelu_rows, [4096, 904])
            # Compare chunked LoRA delta directly against unfused LoRA delta (isolating base int8 quant jitter).
            patched_bias = linear.bias + bias_diff
            base_fused = q_w.linear_input_act(x, patched_bias, input_act="gelu_tanh")
            base_unfused = torch.nn.functional.linear(torch.nn.functional.gelu(x, approximate="tanh"), q_w, patched_bias)
            lora_delta_fused = fused - base_fused
            lora_delta_unfused = unfused - base_unfused
            self.assertLess((lora_delta_fused - lora_delta_unfused).abs().max().item(), 5e-3)
            base_jitter = (base_fused - base_unfused).abs().max().item()
            self.assertLess((fused - unfused).abs().max().item(), base_jitter + 5e-3)
            rel_err = (fused - unfused).float().norm().item() / unfused.float().norm().item()
            self.assertLess(rel_err, 5e-3)

            # Residual + residual_scale equivalence.
            res = torch.randn_like(unfused)
            res_scale = torch.randn(1, 1, out_features, device=device, dtype=torch.float16) * 0.5
            fused_res = ops.linear_input_act(linear, x, "gelu_tanh", residual=res, residual_scale=res_scale)
            expected_res = torch.addcmul(res, fused, res_scale)
            torch.testing.assert_close(fused_res, expected_res, atol=1e-3, rtol=1e-3)

            # PyTorch forward hook on linear must fall back to eager path and invoke the hook.
            hook_calls = []
            handle = linear.register_forward_hook(lambda *a: hook_calls.append(1))
            try:
                with patch.object(ops, "_try_quantized_linear_input_act", wraps=ops._try_quantized_linear_input_act) as q_lia_hook:
                    out_hook = ops.linear_input_act(linear, x[:, :64], "gelu_tanh")
                self.assertEqual(q_lia_hook.call_count, 0)
                self.assertEqual(hook_calls, [1])
                torch.testing.assert_close(out_hook, unfused[:, :64], atol=1e-3, rtol=1e-3)
            finally:
                handle.remove()
        finally:
            hook2.eject()
            hook1.eject()

        # Non-bypass comfy_force_forward must fall back safely to custom forward.
        custom_calls = []
        orig_forward = linear.forward

        def custom_forward(inp):
            custom_calls.append(inp.shape)
            return orig_forward(inp) + 1.0

        linear.forward = custom_forward
        linear.comfy_force_forward = True
        try:
            x_small = torch.randn(1, 32, in_features, device=device, dtype=torch.float16)
            with patch.object(ops, "_try_quantized_linear_input_act", wraps=ops._try_quantized_linear_input_act) as q_lia_custom:
                out_custom = ops.linear_input_act(linear, x_small, "gelu_tanh")
            self.assertEqual(q_lia_custom.call_count, 0)
            self.assertEqual(custom_calls, [(1, 32, in_features)])
            expected_custom = orig_forward(torch.nn.functional.gelu(x_small, approximate="tanh")) + 1.0
            torch.testing.assert_close(out_custom, expected_custom, atol=1e-3, rtol=1e-3)
        finally:
            linear.forward = orig_forward
            linear.comfy_force_forward = False

        # Non-identity g() adapter (like OFT) must fall back safely to eager path.
        class CustomGAdapter(WeightAdapterBase):
            def g(self, y):
                return y * 2.0

        g_hook = BypassForwardHook(linear, CustomGAdapter(), multiplier=1.0)
        g_hook.inject(device)
        try:
            x_small = torch.randn(1, 32, in_features, device=device, dtype=torch.float16)
            with patch.object(ops, "_try_quantized_linear_input_act", wraps=ops._try_quantized_linear_input_act) as q_lia_g:
                out_g = ops.linear_input_act(linear, x_small, "gelu_tanh")
            self.assertEqual(q_lia_g.call_count, 0)
            expected_g = linear(torch.nn.functional.gelu(x_small, approximate="tanh"))
            torch.testing.assert_close(out_g, expected_g, atol=1e-3, rtol=1e-3)
        finally:
            g_hook.eject()

    def test_load_bypass_lora_stacks_multiple_adapters(self):
        import types
        import comfy.sd
        from comfy.model_patcher import ModelPatcher

        class _ToyDiffusion(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(16, 12, bias=True)

            def forward(self, x):
                return self.proj(x)

        class _ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.diffusion_model = _ToyDiffusion()
                self.model_config = types.SimpleNamespace(unet_config={})

            def forward(self, x):
                return self.diffusion_model(x)

        torch.manual_seed(123)
        model = _ToyModel().eval()
        base_patcher = ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
        x = torch.randn(2, 4, 16)
        with torch.no_grad():
            base_out = model(x).clone()

        up1 = torch.randn(12, 4) * 0.1
        down1 = torch.randn(4, 16) * 0.1
        lora1 = {
            "diffusion_model.proj.lora_up.weight": up1,
            "diffusion_model.proj.lora_down.weight": down1,
            "diffusion_model.proj.alpha": torch.tensor(8.0),
        }
        up2 = torch.randn(12, 3) * 0.1
        down2 = torch.randn(3, 16) * 0.1
        lora2 = {
            "diffusion_model.proj.lora_up.weight": up2,
            "diffusion_model.proj.lora_down.weight": down2,
            "diffusion_model.proj.alpha": torch.tensor(3.0),
        }

        patcher1, _ = comfy.sd.load_bypass_lora_for_models(base_patcher, None, lora1, 0.75, 0.0)
        patcher2, _ = comfy.sd.load_bypass_lora_for_models(patcher1, None, lora2, 0.5, 0.0)

        self.assertIsNone(base_patcher.get_injections("bypass_lora"))
        self.assertEqual(len(patcher1.get_injections("bypass_lora")), 1)
        self.assertEqual(len(patcher2.get_injections("bypass_lora")), 2)

        orig_forward = model.diffusion_model.proj.forward
        with patch.object(comfy.model_management, "get_torch_device", return_value=torch.device("cpu")):
            patcher2.inject_model()
        try:
            with torch.no_grad():
                stacked_out = model(x)
            delta1 = torch.nn.functional.linear(torch.nn.functional.linear(x, down1), up1) * ((8.0 / 4) * 0.75)
            delta2 = torch.nn.functional.linear(torch.nn.functional.linear(x, down2), up2) * ((3.0 / 3) * 0.5)
            torch.testing.assert_close(stacked_out, base_out + delta1 + delta2, atol=1e-5, rtol=1e-5)
        finally:
            patcher2.eject_model()

        # Insertion-order ejection must cleanly restore the original forward on non-streamed modules too.
        self.assertEqual(model.diffusion_model.proj.forward, orig_forward)
        with torch.no_grad():
            restored_out = model(x)
        torch.testing.assert_close(restored_out, base_out, atol=0.0, rtol=0.0)

    def test_bypass_forward_inplace_addmm_equivalence_and_fallbacks(self):
        torch.manual_seed(7)
        linear = torch.nn.Linear(24, 18, bias=True).eval()
        up1 = torch.randn(18, 4) * 0.1
        down1 = torch.randn(4, 24) * 0.1
        up2 = torch.randn(18, 6) * 0.1
        down2 = torch.randn(6, 24) * 0.1
        adapter1 = LoRAAdapter(set(), (up1, down1, 8.0, None, None, None))
        adapter2 = LoRAAdapter(set(), (up2, down2, torch.tensor(3.0), None, None, None))
        hook1 = BypassForwardHook(linear, adapter1, multiplier=0.8)
        hook2 = BypassForwardHook(linear, adapter2, multiplier=0.5)
        hook1.inject(torch.device("cpu"))
        hook2.inject(torch.device("cpu"))
        try:
            x = torch.randn(2, 5, 24)
            with torch.no_grad():
                ref = (
                    torch.nn.functional.linear(x, linear.weight, linear.bias)
                    + adapter1.h(x, None)
                    + adapter2.h(x, None)
                )
            with (
                patch.object(adapter1, "h", side_effect=AssertionError("fast path should bypass h()")),
                patch.object(adapter2, "h", side_effect=AssertionError("fast path should bypass h()")),
                torch.inference_mode(),
            ):
                fast = linear(x)
            torch.testing.assert_close(fast, ref, atol=1e-5, rtol=1e-5)

            # Autograd inputs must fall back cleanly to adapter.h() instead of in-place addmm_.
            x_grad = x.clone().requires_grad_(True)
            with patch.object(adapter1, "h", wraps=adapter1.h) as spy_h1:
                out_grad = linear(x_grad)
                out_grad.sum().backward()
            self.assertEqual(spy_h1.call_count, 1)
            self.assertIsNotNone(x_grad.grad)
            torch.testing.assert_close(out_grad.detach(), ref, atol=1e-5, rtol=1e-5)
        finally:
            hook1.eject()
            hook2.eject()

    def test_animate_wan_motion_encoder_cache(self):
        import collections
        from comfy.ldm.wan.model_animate import AnimateWanModel

        model = object.__new__(AnimateWanModel)
        torch.nn.Module.__init__(model)
        model._motion_vec_cache = collections.OrderedDict()

        class _StubMotionEnc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))
                self.calls = 0

            def get_motion(self, imgs):
                self.calls += 1
                # Deterministic summary per frame: [BT, 8]
                return imgs.mean(dim=(2, 3)).repeat(1, 3)[:, :8] * self.w

        class _StubFaceEnc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(1))
                self.calls = 0

            def forward(self, m):
                self.calls += 1
                # [B, T, 8] -> [B, T, 2, 8]
                return torch.stack([m, m * 2.0], dim=2) * self.w

        model.motion_encoder = _StubMotionEnc()
        model.face_encoder = _StubFaceEnc()

        x = torch.zeros(1, 16, 6, 4, 4)
        face = torch.randn(1, 3, 5, 16, 16)

        with torch.inference_mode():
            _, mv1 = model.after_patch_embedding(x, None, face)
            # Cloned tensor (simulating per-step CONDRegular.to(device)) must hit cache bit-exact.
            _, mv2 = model.after_patch_embedding(x, None, face.clone())
        self.assertEqual(model.motion_encoder.calls, 1)
        self.assertEqual(model.face_encoder.calls, 1)
        torch.testing.assert_close(mv1, mv2, atol=0.0, rtol=0.0)

        # Changing 1 pixel must invalidate cache and recompute.
        face_mod = face.clone()
        face_mod[0, 1, 2, 7, 9] += 0.5
        with torch.inference_mode():
            _, mv3 = model.after_patch_embedding(x, None, face_mod)
        self.assertEqual(model.motion_encoder.calls, 2)
        self.assertEqual(model.face_encoder.calls, 2)
        self.assertGreater((mv3 - mv1).abs().max().item(), 1e-4)

        # Opt-out env var bypasses cache.
        with patch.dict(os.environ, COMFY_WAN_ANIMATE_MOTION_CACHE="0"), torch.inference_mode():
            _, mv4 = model.after_patch_embedding(x, None, face_mod)
        self.assertEqual(model.motion_encoder.calls, 3)
        torch.testing.assert_close(mv4, mv3, atol=0.0, rtol=0.0)

        # Inference-mode parameters (as created by ModelPatcherDynamic) must not touch ._version.
        with torch.inference_mode():
            model.motion_encoder.w = torch.nn.Parameter(torch.ones(1), requires_grad=False)
            model.face_encoder.w = torch.nn.Parameter(torch.ones(1), requires_grad=False)
            self.assertTrue(model.motion_encoder.w.is_inference())
            _, mv5 = model.after_patch_embedding(x, None, face_mod)
            _, mv6 = model.after_patch_embedding(x, None, face_mod.clone())
        self.assertEqual(model.motion_encoder.calls, 4)
        torch.testing.assert_close(mv5, mv6, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
