"""Polishing a trained flow operator with L-BFGS, on one fixed set of examples.

    python experiments/flow/polish.py WEIGHTS NAME [--examples 1024] [--rounds 8] [--data_dir ...] [--device cuda]

L-BFGS builds a picture of the loss's curvature from its last gradients, so it needs the same examples at every step: they are drawn
once, as train.py draws them, and the loss and its gradient are summed over them in chunks.  After every round of `steps` L-BFGS
steps the network is judged on the validation runs and on runs it was trained on; best.pt holds the weights best on the
validation runs, the starting ones if no round bettered them.  Writes runs/NAME/log.txt and best.pt."""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flow import data, train
from flow.model import FlowJump


def polish(weights, name, data_dir="experiments/flow/data", examples=1024, rounds=8, steps=10, chunk=32, split=1.0, device="cuda",
           out_dir="experiments/flow/runs", seed=0):
    torch.manual_seed(seed)
    frames, times = data.load("train", data_dir)
    val, seen = data.load("val", data_dir), data.load("seen", data_dir)
    w, t = train.examples(frames.to(device), times.to(device, torch.float32), examples)
    op = FlowJump.load(weights).to(device)
    if device.startswith("cuda"):
        op.net.compile()
    optimiser = torch.optim.LBFGS(op.net.parameters(), lr=1.0, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    log, best_path, t0 = open(os.path.join(folder, "log.txt"), "a"), os.path.join(folder, "best.pt"), time.perf_counter()

    def say(text):
        print(text, flush=True); log.write(text + "\n"); log.flush()

    def whole():
        """The loss over all the examples; its gradient is left in the weights."""
        optimiser.zero_grad()
        total = 0.0
        for i in range(0, examples, chunk):
            part = train.loss(op, [x[i:i + chunk] for x in w], [x[i:i + chunk] for x in t], split) * (len(w[0][i:i + chunk]) / examples)
            part.backward()
            total += float(part)
        return torch.tensor(total)

    say(f"--- {name}: {weights} polished on {examples} examples of {len(frames)} runs, {rounds} rounds of {steps} L-BFGS steps, split {split:g}, seed {seed}, on {device}")
    first_loss = last_loss = float(whole())
    first_val = best = train.validation(op, *val)
    say(f"round   0  {0:5.0f} s  loss {first_loss:.4e}  VAL {first_val:.4e}  TRAINED ON {train.validation(op, *seen):.4e}  best")
    op.save(best_path)
    for r in range(1, rounds + 1):
        optimiser.step(whole)
        last_loss, now = float(whole()), train.validation(op, *val)
        say(f"round {r:3d}  {time.perf_counter() - t0:5.0f} s  loss {last_loss:.4e}  VAL {now:.4e}  TRAINED ON {train.validation(op, *seen):.4e}" + ("  best" if now < best else ""))
        if now < best:
            best = now
            op.save(best_path)
    return {"first_loss": first_loss, "last_loss": last_loss, "first_val": first_val, "best_val": best, "best_path": best_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("name")
    for option, kind, default in (("data_dir", str, "experiments/flow/data"), ("examples", int, 1024), ("rounds", int, 8), ("steps", int, 10), ("chunk", int, 32),
                                  ("split", float, 1.0), ("device", str, "cuda"), ("out_dir", str, "experiments/flow/runs"), ("seed", int, 0)):
        parser.add_argument("--" + option, type=kind, default=default)
    print(polish(**vars(parser.parse_args())))
