"""Per-denoise-step CUDA graph for the MOSS diffusion model.

Enable with MOSS_STEP_GRAPH=1. The graph captures one model call (the
expensive part of a denoise step); the sampler update stays outside. Capture
happens on the first call of a shape, then every later step copies x/timestep
into static buffers and replays.

ComfyUI's per-block CUDA graphs must be disabled for this to work (nested
graph capture is illegal); run with --disable-cuda-graphs.
"""

import os

import torch


def enabled():
    return os.environ.get("MOSS_STEP_GRAPH") == "1"


class StepGraph:
    def __init__(self, fn, x, timestep):
        self.fn = fn
        self.static_x = torch.empty_like(x)
        self.static_x.copy_(x)
        self.static_t = timestep.clone()
        self.graph = torch.cuda.CUDAGraph()
        self.out = None

        # Warm up lazy allocations/weight staging outside the capture.
        with torch.no_grad():
            self.fn(self.static_x, self.static_t)
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph, capture_error_mode="relaxed"):
            self.out = self.fn(self.static_x, self.static_t)
        torch.cuda.synchronize()

    def run(self, x, timestep):
        self.static_x.copy_(x)
        self.static_t.copy_(timestep)
        self.graph.replay()
        return self.out.clone()
