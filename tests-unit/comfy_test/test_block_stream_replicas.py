from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.samplers import _run_pooled_batches
from comfy.weight_adapter import BypassInjectionManager, LoRAAdapter


@pytest.mark.parametrize("submission_failure", [False, True])
def test_failed_batch_waits_for_other_submitted_devices(submission_failure):
    failure = RuntimeError("failure")
    waiting = threading.Event()
    release = threading.Event()
    pool = Mock()

    def submit(device, worker, *args):
        if device == "bad" and submission_failure:
            raise failure

    def get_result(device):
        if device == "bad":
            return None, failure
        waiting.set()
        assert release.wait(10)
        return ["slow-result"], None

    pool.submit.side_effect = submit
    pool.get_result.side_effect = get_result
    devices = ["slow", "bad"] if submission_failure else ["bad", "slow"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        job = executor.submit(_run_pooled_batches, pool, dict.fromkeys(devices), Mock())
        try:
            assert waiting.wait(10)
            assert not job.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError) as error:
            job.result(timeout=10)
    assert error.value is failure


def test_pooled_batch_results_remain_in_submission_order():
    pool = Mock()
    pool.get_result.side_effect = lambda device: ([f"{device}-1", f"{device}-2"], None)
    assert _run_pooled_batches(pool, {"B": 0, "A": 1}, Mock()) == ["B-1", "B-2", "A-1", "A-2"]


def test_bypass_injection_binds_each_streaming_replica_and_ejects_independently():
    def replica():
        model = torch.nn.Module()
        dm = model.diffusion_model = torch.nn.Module()
        dm.streamed_block_container = "blocks"
        dm.blocks = torch.nn.ModuleList([torch.nn.Linear(3, 3, bias=False)])
        dm.blocks.stream_slots = 2
        return SimpleNamespace(model=model, load_device=torch.device("cpu")), dm.blocks[0]

    first, a = replica()
    second, b = replica()
    up = torch.tensor([[1.], [2.], [-3.]])
    down = torch.tensor([[2., -1., 4.]])
    manager = BypassInjectionManager()
    manager.add_adapter("diffusion_model.blocks.0.weight", LoRAAdapter(set(), (up, down, None, None, None, None)), 1)
    injection, = manager.create_injections(first.model)
    x = torch.tensor([[1., 2., 3.]])
    base_a, base_b = a(x), b(x)
    delta = (x @ down.T) @ up.T
    injection.inject(first)
    injection.inject(second)
    torch.testing.assert_close(a(x), base_a + delta)
    torch.testing.assert_close(b(x), base_b + delta)
    a_weights, = a._streamed_bypass_weights.values()
    b_weights, = b._streamed_bypass_weights.values()
    assert a_weights is not b_weights
    injection.eject(first)
    torch.testing.assert_close(a(x), base_a)
    torch.testing.assert_close(b(x), base_b + delta)
    assert not hasattr(a, "_streamed_bypass_weights")
    injection.eject(second)
    torch.testing.assert_close(b(x), base_b)
    assert not hasattr(b, "_streamed_bypass_weights")
