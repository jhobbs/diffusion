"""Training the equation jump: from the equation alone.

    .venv/bin/python experiments/equation_jump/train.py NAME [--hours h] [--steps n] [--width 16] [--init weights.pt] ...

Every step draws fresh random starting fields and random times, and lowers how far the network's answers are from
obeying dw/dtau = laplacian(w) there (physics.residual).  In training the rate of change is taken between two answers a
small step in time apart, which costs about half of the exact derivative; the validation number uses the exact one.  No answer is ever shown to it: no solver is run, and no exact
solution is used.  Writes experiments/equation_jump/runs/NAME/log.txt, best.pt (lowest validation number so far) and
last.pt.  The validation number is the same residual on fields and times that are never trained on."""
import argparse
import copy
import functools
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from equation_jump import fields, physics
from equation_jump.model import EquationJump

WARM_UP = 1000                                        # steps
VALIDATE_EVERY = 500
TIME_STEP = 5e-4                                      # of the log scale of time: the rate of change in training is a difference this far each way
VALIDATION_SEEDS = range(900000, 900032)              # (training's seeds start at a million)
VALIDATION_PLACES = (0.125, 0.375, 0.625, 0.875)      # on the log scale of time (physics.place)


@functools.lru_cache(maxsize=4)
def validation_fields(N):
    return torch.stack([fields.random_field(seed, N)[0] for seed in VALIDATION_SEEDS])


def validation(op):
    """The root mean square of the scaled residual over 32 fixed fields at four fixed times each."""
    weight = next(op.net.parameters())
    starts = validation_fields(op.N).to(weight.device, weight.dtype)
    squares = []
    with torch.no_grad():
        for s in VALIDATION_PLACES:
            for w0 in starts.split(16):
                tau = physics.time_at(torch.full((len(w0),), s, device=weight.device, dtype=weight.dtype), op.N)
                squares.append(physics.rms(op.residual(w0, tau)[1])**2)
    return float(torch.cat(squares).mean().sqrt())


def _batches(batch, N, seed, random_field):
    """Endless batches of fresh starting fields (batch, N, N), each made while the one before is in use."""
    make = lambda step: torch.stack([random_field(10**6 + seed * 10**9 + step * batch + i, N)[0] for i in range(batch)])
    with ThreadPoolExecutor(1) as maker:
        step, ahead = 0, maker.submit(make, 0)
        while True:
            step += 1
            ready, ahead = ahead, maker.submit(make, step)
            yield ready.result()


def _loss(op, w0, tau):
    """The mean square of the scaled residual, each field's as a share of how far its answer is from level (but at least
    a tenth of how far its start was).  Without that share, small patterns and long times, where little is left of the
    start, would hardly count."""
    w, scaled = op.residual(w0, tau, step=TIME_STEP)
    size = lambda v: physics.rms(v - physics.mean(v)).detach()
    share = scaled / (torch.maximum(size(w), 0.1 * size(w0)) + 1e-3)[:, None, None]
    return (share**2).mean()


def train(name, hours=None, steps=None, width=16, batch=16, lr=1e-3, N=129, device="xpu",
          out_dir="experiments/equation_jump/runs", init=None, seed=0):
    """Train for `hours` or `steps`, whichever ends first.  Returns first_loss and last_loss (over ten steps each),
    best_val and best_path, the path of the best weights."""
    op = EquationJump.load(init) if init else EquationJump.fresh(width, N, seed)
    return fit(op, name, hours, steps, batch, lr, device, out_dir, seed, init=init)


def fit(op, name, hours, steps, batch, lr, device, out_dir, seed, loss_of=_loss, validate=validation, make_optimiser=torch.optim.AdamW,
        random_field=fields.random_field, init=None):
    """The training loop, for any network with EquationJump's methods."""
    if not hours and not steps:
        raise ValueError("say how long to train: hours, steps, or both")
    torch.manual_seed(seed)
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    op.to(device).net.train()
    N = op.N
    average = type(op)(copy.deepcopy(op.net).eval().requires_grad_(False), N)     # of the weights: what is judged and kept
    weights, averaged = list(op.net.parameters()), list(average.net.parameters())
    optimiser = make_optimiser(weights, lr=lr, weight_decay=1e-4)
    log = open(os.path.join(folder, "log.txt"), "a")

    def say(text):
        print(text, flush=True); log.write(text + "\n"); log.flush()

    def judge(best):
        number = validate(average)
        say(f"step {step:7d}  VAL {number:.4e}" + ("  best" if number < best else ""))
        if number < best:
            average.save(best_path)
        return min(best, number)

    say(f"--- {name}: {sum(p.numel() for p in weights)} weights, width {op.net.width}, N {N}, batch {batch}, lr {lr:g}, "
        f"init {init}, seed {seed}, on {device}")
    best, best_path, losses = math.inf, os.path.join(folder, "best.pt"), []
    t0, step, validated = time.perf_counter(), 0, -1
    batches = _batches(batch, N, seed, random_field)
    while True:
        done = max((time.perf_counter() - t0) / (3600 * hours) if hours else 0.0, step / steps if steps else 0.0)   # share of the run
        if done >= 1:
            break
        warm = min(1.0, max((step + 1) / WARM_UP, done / 0.1))
        for group in optimiser.param_groups:
            group["lr"] = lr * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        w0 = next(batches).to(device, weights[0].dtype)
        tau = physics.time_at(torch.rand(batch, device=device, dtype=w0.dtype), N)
        loss = loss_of(op, w0, tau)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimiser.step()
        with torch.no_grad():                         # (or every step's average would remember the one before it)
            torch._foreach_lerp_(averaged, weights, 1 - min(0.999, (1 + step) / (10 + step)))
        losses.append(loss.detach())
        step += 1
        if step % 200 == 0:                           # (reading a loss waits for the GPU: not every step)
            recent = float(torch.stack(losses[-200:]).mean())
            if not math.isfinite(recent):
                raise RuntimeError(f"the loss is {recent} at step {step}")
            losses[10:-10] = []                       # only the first and the last ten are asked for in the end
            say(f"step {step:7d}  {time.perf_counter() - t0:7.0f} s  loss {recent:.3e}")
        if step % VALIDATE_EVERY == 0:
            validated, best = step, judge(best)
    if validated != step:
        best = judge(best)
    average.save(os.path.join(folder, "last.pt"))
    batches.close(); log.close()
    mean = lambda some: float(torch.stack(some).mean())
    return {"first_loss": mean(losses[:10]), "last_loss": mean(losses[-10:]), "best_val": best, "best_path": best_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the equation jump.")
    parser.add_argument("name")
    for option, kind, default in (("hours", float, None), ("steps", int, None), ("width", int, 16), ("batch", int, 16), ("lr", float, 1e-3),
                                  ("device", str, "xpu"), ("init", str, None), ("seed", int, 0)):
        parser.add_argument("--" + option, type=kind, default=default)
    print(train(**vars(parser.parse_args())))
