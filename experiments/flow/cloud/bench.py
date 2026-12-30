"""Seconds a training step, for some ways to run it: python experiments/flow/cloud/bench.py [DEVICE] [DATA_DIR].  From the project folder."""
import os
import sys
import time

import torch

sys.path.insert(0, "experiments")
from flow import data, train
from flow.model import FlowJump

device = sys.argv[1] if len(sys.argv) > 1 else "cuda"
frames, times = data.load("val", *sys.argv[2:3])
frames, times = frames.to(device), times.to(device, torch.float32)
gpu = device.startswith("cuda")


def step_time(width, batch, amp=False, channels_last=False, matmul="highest", steps=int(os.environ.get("BENCH_STEPS", 30))):
    torch.set_float32_matmul_precision(matmul)
    op = FlowJump.fresh(width, frames.shape[-1]).to(device)
    op.net.train()
    if channels_last:
        op.net.to(memory_format=torch.channels_last)
    if gpu:
        op.net.compile()
    runs = torch.arange(batch, device=device) % len(frames)
    w, t = [data.unpack(frames[runs, k]) for k in (0, 3, 7)], [times[runs, k] for k in (0, 3, 7)]
    warm = min(10, steps)
    for i in range(warm + steps):
        if i == warm:
            if gpu:
                torch.cuda.synchronize()
            began = time.perf_counter()
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=amp):
            now = train.loss(op, w, t, 1.0)
        now.backward()
    if gpu:
        torch.cuda.synchronize()
    return (time.perf_counter() - began) / steps, float(now)


for name, how in (("as it is", {}), ("matmul high", {"matmul": "high"}), ("16-bit", {"amp": True}), ("16-bit, channels last", {"amp": True, "channels_last": True}),
                  ("width 96", {"width": 96})):
    try:
        seconds, last = step_time(**{"width": 64, "batch": 32, **how})
        print(f"BENCH {name:24s} {1000 * seconds:6.1f} ms a step   (loss {last:.4f})", flush=True)
    except Exception as e:
        print(f"BENCH {name:24s} failed: {e!r}"[:200], flush=True)
