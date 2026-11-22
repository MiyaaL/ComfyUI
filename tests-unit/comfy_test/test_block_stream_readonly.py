import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings


class ReadonlyBlockStreamTests(unittest.TestCase):
    def test_hook_writes_to_private_weights(self):
        # A write through torch.frombuffer can terminate the process instead of
        # raising a Python exception. Exercise an actual read-only file mapping.
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(root))
        subprocess.run([sys.executable, __file__], env=env, cwd=root, check=True)


def exercise_hooks():
    import torch
    from comfy.cli_args import args
    args.cpu = True
    from comfy import block_stream, hooks, model_patcher, ops, utils

    original = bytes([2]) * 64 + struct.pack("<f", 1.0)
    with tempfile.TemporaryFile() as f:
        f.write(original)
        f.flush()
        mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given buffer is not writable")
            codes = torch.frombuffer(mapping, dtype=torch.int8, count=64).view(8, 8)
            scalar = torch.frombuffer(mapping, dtype=torch.float32, offset=64)
        for t in (codes, scalar):
            t.untyped_storage()._comfy_tensor_mmap_refs = (mapping,)
        model = torch.nn.Module()
        dm = model.diffusion_model = torch.nn.Module()
        dm.streamed_block_container = "blocks"
        op = ops.mixed_precision_ops(compute_dtype=torch.float32).Linear(8, 8, bias=False, device=torch.device("cpu"))
        dm.blocks = torch.nn.ModuleList([op])
        dm.register_buffer("side", scalar, persistent=False)
        dm.side_param = torch.nn.Parameter(scalar, requires_grad=False)
        op.load_state_dict({"weight": codes, "weight_scale": scalar,
                            "comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8)}, assign=True)
        block_stream.configure(model, 2)
        for name in ("side", "side_param"):
            utils.copy_to_param(dm, name, torch.tensor([3], dtype=torch.int64))
            assert getattr(dm, name).item() == 3 and getattr(dm, name).dtype == torch.float32
        assert "side" in dm._non_persistent_buffers_set and "side_param" in dm._parameters
        key = "diffusion_model.blocks.0.weight"
        patcher = model_patcher.BlockStreamPatcher(model, torch.device("cpu"), torch.device("cpu"))
        patcher.hook_mode = hooks.EnumHookMode.MaxSpeed
        counter = model_patcher.MemoryCounter(1024**2, 0)
        hook = hooks.HookGroup()
        before = op.weight.dequantize().clone()
        diff = torch.full_like(before, 5)
        patches = {key: [(1.0, ("diff", (diff,)), 1.0, None, None)]}
        patcher.patch_hook_weight_to_device(hook, patches, key, {key: None}, counter)
        torch.testing.assert_close(op.weight.dequantize(), before + diff, atol=.1, rtol=0)
        packed = op.weight._qdata.clone()
        scale = op.weight.params.scale.clone()
        patcher.unpatch_hooks()
        torch.testing.assert_close(op.weight.dequantize(), before)
        patcher.patch_cached_hook_weights(patcher.cached_hook_patches[hook], key, counter)
        torch.testing.assert_close(op.weight._qdata, packed)
        torch.testing.assert_close(op.weight.params.scale, scale)
        patcher.unpatch_hooks()
        torch.testing.assert_close(op.weight.dequantize(), before)
        patcher.add_patches({key: ("diff", (diff,))})
        patcher.patch_weight_to_device(key, inplace_update=True)
        torch.testing.assert_close(op.weight.dequantize(), before + diff, atol=.1, rtol=0)
        patcher.unpatch_model()
        torch.testing.assert_close(op.weight.dequantize(), before)

        # The API loads weights under inference_mode but handles /free outside
        # it. The mixed-precision Linear's normal _apply clones in this case.
        with torch.inference_mode():
            op.load_state_dict({"weight": codes, "weight_scale": scalar,
                                "comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8)},
                               assign=True)
        canonical = op.weight
        assert canonical.is_inference() and canonical._qdata.data_ptr() == codes.data_ptr()
        buffer = dm.side
        patcher.detach(unpatch_all=True)
        assert op.weight is canonical and dm.side is buffer
        assert op.weight._qdata.data_ptr() == codes.data_ptr()
        patcher.detach(unpatch_all=True)
        torch.testing.assert_close(op.weight.dequantize(), before)
        assert mapping[:] == original

        # Exercise the remaining resident weights without needing a CUDA device.
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            resident = torch.nn.Parameter(torch.empty(2, device="cuda"))
            resident.grad = torch.ones_like(resident)
            dm.register_parameter("resident", resident)
            dm.register_parameter("tied", resident)
            dm.register_buffer("scratch", torch.empty(4, device="cuda"), persistent=False)
            patcher.detach(unpatch_all=True)
            assert dm.resident is dm.tied and dm.resident.device.type == "cpu"
            assert dm.resident.requires_grad and dm.resident.grad.device.type == "cpu"
            assert dm.scratch.device.type == "cpu" and "scratch" in dm._non_persistent_buffers_set
            assert op.weight is canonical


if __name__ == "__main__":
    exercise_hooks()
