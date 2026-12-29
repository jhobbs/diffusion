"""The README's picture: the solver, the network and their difference, on a held-out sheet of letters.

    .venv/bin/python experiments/flow/picture.py WEIGHTS --data DIR [--kind letters] [--device xpu]

It shows the run whose average error (the worst over the times shown) is the middle one of its kind, not a chosen one."""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flow import data
from flow.model import FlowJump

SHOWN, MAGNIFIED = (6, 60, 600), 100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "images", "flow_operator.png")

parser = argparse.ArgumentParser()
parser.add_argument("weights")
parser.add_argument("--data", default="experiments/flow/data")
parser.add_argument("--kind", default="letters")
parser.add_argument("--device", default="xpu")
a = parser.parse_args()

op = FlowJump.load(a.weights, a.device)
frames, times = data.load("odd", a.data)
of_kind = torch.tensor([k == a.kind for k in data.kinds("odd", len(frames), op.N)])
frames = data.unpack(frames[of_kind])
at = [int((times[0] - t).abs().argmin()) for t in SHOWN]
true = frames[:, at]
guess = torch.stack([torch.cat([op(w, float(t)).cpu() for w in frames[:, 0].split(10)]) for t in SHOWN], dim=1)
off = guess - true
order = off.abs().mean(dim=(2, 3)).amax(dim=1).argsort()
i = int(order[len(order) // 2])
print(f"{a.kind}: run {i} of {len(order)}; average", off[i].abs().mean(dim=(1, 2)).tolist(), "largest", off[i].abs().amax(dim=1).amax(dim=1).tolist())

fig, axes = plt.subplots(3, 4, figsize=(8.6, 6.6), layout="constrained")
for row, (name, pictures) in enumerate((("solver", true[i]), ("network", guess[i]), (f"network − solver,\n{MAGNIFIED} × magnified", off[i] * MAGNIFIED))):
    pictures = [frames[i, 0] if row < 2 else None, *pictures]
    for column, (ax, w) in enumerate(zip(axes[row], pictures)):
        ax.set(xticks=[], yticks=[])
        if w is None:
            ax.axis("off")
            ax.text(1.0, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=11)
            continue
        shown = ax.imshow(w, origin="upper", cmap="Blues" if row < 2 else "RdBu_r", vmin=0 if row < 2 else -1, vmax=1)
        if row == 0:
            ax.set_title("start" if column == 0 else f"{SHOWN[column - 1]} s", fontsize=11)
        if column == 0:
            ax.set_ylabel(name, fontsize=11)
    if row == 0:
        water = shown
fig.colorbar(water, ax=axes[:2], label="water (1 = saturated)", shrink=0.8)
bar = fig.colorbar(shown, ax=axes[2], shrink=0.9, ticks=[-1, 0, 1])
bar.ax.set_yticklabels([f"−{1 / MAGNIFIED:g}", "0", f"{1 / MAGNIFIED:g}"])
fig.savefig(OUT, dpi=130)
