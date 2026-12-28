"""Scores the flow operator against the solver's runs: its errors, how far two jumps in a row are from one, and its speed.

    .venv/bin/python experiments/flow/score.py WEIGHTS [--split val] [--device xpu]

Errors are in units of w (1 = saturated paper): "average" over the sheet, "largest" at the worst point.  The targets are for
95% of the runs, at every jump."""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import make_stepper
from flow import data, fields
from flow.model import FlowJump
from power_jump import physics

AVERAGE, LARGEST, FASTER = 5e-4, 1e-2, 20
SPLITS = ((0.1, 0.9), (6, 6), (30, 30), (100, 200), (300, 300), (6, 594), (594, 6))       # s: two jumps, against one of their sum
HERE = os.path.dirname(os.path.abspath(__file__))


def _in_parts(flow, w0, t, batch=25):
    """The answers for many fields and one time, back on the processor in double precision."""
    return torch.cat([torch.as_tensor(flow(w, torch.full((len(w),), float(t), dtype=torch.float64))).detach().cpu().double() for w in w0.split(batch)])


def _row(off, **what):
    average, largest = physics.average(off), off.abs().amax(dim=(1, 2))
    share = lambda v, q: float(torch.quantile(v, q))
    return {**what, "average_median": share(average, 0.5), "average_95": share(average, 0.95), "average_worst": float(average.max()),
            "largest_median": share(largest, 0.5), "largest_95": share(largest, 0.95), "largest_worst": float(largest.max())}


def score(flow, frames, times):
    """A row for every jump of data.JUMPS, from the start and from 100 s into the run."""
    at = {round(float(t), 2): k for k, t in enumerate(times[0])}
    rows = []
    for begin in (0, 100):
        for jump in data.JUMPS:
            if begin + jump in at:
                w0, w1 = (data.unpack(frames[:, at[s]]).double() for s in (begin, begin + jump))
                rows.append(_row(_in_parts(flow, w0, jump) - w1, begin=begin, jump=jump))
    return rows


def semigroup(flow, frames, times):
    """A row for every pair of SPLITS, from the start: two jumps in a row less one long one."""
    w0 = data.unpack(frames[:, 0]).double()
    return [_row(_in_parts(flow, _in_parts(flow, w0, s), t) - _in_parts(flow, w0, s + t), first=s, then=t) for s, t in SPLITS]


def speed(op, frames, count=8, repeats=5):
    """Seconds for a jump of 600 s, one field at a time on this machine: the median over fields."""
    network, solver = [], []
    for w in data.unpack(frames[:count, 0]).double():
        best = lambda f, n: min((lambda s: (f(), time.perf_counter() - s)[1])(time.perf_counter()) for _ in range(n))
        network.append(best(lambda: op(w, 600.0).cpu(), repeats))
        solver.append(best(lambda: make_stepper(op.N, 600.0, data.PAPER, data.SHEET, tol=data.TOL)({"w": w}), 2))
    middle = lambda v: sorted(v)[len(v) // 2]
    return {"network": middle(network), "solver": middle(solver)}


def verdict(rows, splits, seconds=None):
    """The worst rows against the targets, which are for jumps from 6 s up."""
    rows, splits = [r for r in rows if r["jump"] >= 6], [r for r in splits if r["first"] >= 6]
    v = {"average": max(r["average_95"] for r in rows), "largest": max(r["largest_95"] for r in rows),
         "split_average": max(r["average_95"] for r in splits), "split_largest": max(r["largest_95"] for r in splits)}
    v["met"] = max(v["average"], v["split_average"]) <= AVERAGE and max(v["largest"], v["split_largest"]) <= LARGEST
    if seconds:
        v["faster"] = seconds["solver"] / seconds["network"]
        v["met"] = v["met"] and v["faster"] >= FASTER
    return v


def show(rows, splits, name=""):
    for r in rows + splits:
        what = f"from {r['begin']:3d} s, jump {r['jump']:5g} s" if "jump" in r else f"{r['first']} s + {r['then']} s against one"
        print(f"{name}{what:28s} average {r['average_median']:.5f} (95%: {r['average_95']:.5f}, worst {r['average_worst']:.5f})   "
              f"largest {r['largest_median']:.4f} (95%: {r['largest_95']:.4f}, worst {r['largest_worst']:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Score the flow operator against the solver.")
    parser.add_argument("weights")
    parser.add_argument("--split", default="val", choices=("val", "test", "odd"))
    parser.add_argument("--data", default="experiments/flow/data")
    parser.add_argument("--device", default="xpu")
    a = parser.parse_args()
    op = FlowJump.load(a.weights, a.device)
    frames, times = data.load(a.split, a.data)
    seconds, kinds, parts = speed(op, frames), data.kinds(a.split, len(frames), op.N), {}
    print("seconds for 600 s:", seconds)
    for part, wanted in (("soft", [not fields.is_hard(k) for k in kinds]), ("hard", [fields.is_hard(k) for k in kinds]), *((k, [k == other for other in kinds]) for k in sorted(set(kinds)))):
        some = torch.tensor(wanted)
        if some.any():
            rows, splits = score(op, frames[some], times), semigroup(op, frames[some], times)
            if part in ("soft", "hard"):
                show(rows, splits, f"{part}: ")
            parts[part] = {"runs": int(some.sum()), "verdict": verdict(rows, splits, seconds), "rows": rows, "splits": splits}
            print(part, parts[part]["runs"], "runs", {k: round(x, 5) for k, x in parts[part]["verdict"].items()}, flush=True)
    with open(os.path.join(HERE, f"results_{os.path.basename(os.path.dirname(os.path.abspath(a.weights)))}_{a.split}.json"), "w") as f:
        json.dump({"weights": a.weights, "runs": len(frames), "seconds": seconds, **parts}, f, indent=1)


if __name__ == "__main__":
    main()
