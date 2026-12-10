"""Optional torch.profiler capture of one MOSS denoise-step model call.

MOSS_PROFILE=1 starts the profiler; MOSS_PROFILE_CALL selects which
predict_noise call is captured (default 2, so the first step can warm up).
Outputs go to D:\\dev\\aigc\\prof\\moss-torch-profile.{json,txt}.
"""

import os

import torch


def enabled():
    return os.environ.get("MOSS_PROFILE") == "1"


def target_call():
    return int(os.environ.get("MOSS_PROFILE_CALL", "2"))


def output_base():
    return os.environ.get("MOSS_PROFILE_PATH", r"D:\dev\aigc\prof\moss-torch-profile")


def run(fn):
    base = output_base()
    os.makedirs(os.path.dirname(base), exist_ok=True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_modules=True,
    ) as prof:
        with torch.profiler.record_function("MOSS_denoise_step"):
            out = fn()
    torch.cuda.synchronize()
    prof.export_chrome_trace(base + ".json")
    table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=80)
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write(table)
    print(table)
    return out
