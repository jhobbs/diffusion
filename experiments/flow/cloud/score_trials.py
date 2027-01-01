"""On the machine, from the project folder: python score_trials.py WEIGHTS.pt ...: each network on the validation runs, soft and hard starts apart."""
import os
import sys
import torch
sys.path.insert(0, "experiments")
from flow import data, fields, score
from flow.model import FlowJump

device = os.environ.get("DEVICE", "cuda")                   # DATA: the folder with the validation runs, if not the usual one
frames, times = data.load("val", *filter(None, [os.environ.get("DATA")]))
hard = torch.tensor([fields.is_hard(k) for k in data.kinds("val", len(frames))])
for path in sys.argv[1:]:
    op = FlowJump.load(path, device)
    for part, some in (("soft", ~hard), ("hard", hard)):
        rows, splits = score.score(op, frames[some], times), score.semigroup(op, frames[some], times)
        print(f"== {path} {part} ({int(some.sum())})", {k: round(float(v), 5) for k, v in score.verdict(rows, splits).items()})
        print("   from the start, average / largest:", "  ".join(f"{r['jump']:g} s {r['average_95']:.5f} / {r['largest_95']:.4f}" for r in rows if r["begin"] == 0), flush=True)
