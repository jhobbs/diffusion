"""Train the jump network on the solver's runs.

    .venv/bin/python experiments/jump/train.py NAME [--hours 6] [--steps n] [--width 32] [--init weights.pt] ...

writes experiments/jump/runs/NAME/log.txt, best.pt (lowest validation number so far) and last.pt.  The validation number is the
mean over the six scored jumps of the median largest error on the val runs from t = 0."""
import argparse
import copy
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common, data, metrics, physics
from jump.model import JumpNet, JumpOperator

VALIDATE_EVERY = 2000                                 # steps
WARM_UP = 1000                                        # steps
BLOCK = 500                                           # batches whose examples are drawn together


def _loss(guess, true):
    """The mean absolute error, and that of the square root, which counts the thin water at the wet edge for more."""
    return (guess - true).abs().mean() + 0.3 * (torch.sqrt(guess + 1e-4) - torch.sqrt(true + 1e-4)).abs().mean()


def _turned(w, symmetry):
    """One of the eight symmetries of the square, 0 ... 7."""
    if symmetry & 1:
        w = w.flip(1)
    if symmetry & 2:
        w = w.flip(2)
    return w.transpose(1, 2) if symmetry & 4 else w


def _batches(frames, batch, seed):
    """Endless training batches (start, end, steps), read one ahead of their use."""
    def read(i, a, m, symmetry):
        start, end = (torch.tensor(np.stack([frames[k, s] for k, s in zip(i, when)])) for when in (a, a + m))
        return _turned(start, symmetry).contiguous(), _turned(end, symmetry).contiguous(), torch.tensor(m)

    def jobs():
        block = 0
        while True:
            i, a, m = (v.reshape(BLOCK, batch) for v in data.pairs(len(frames), BLOCK * batch, seed=[seed, block]))
            symmetry = np.random.default_rng([seed, block, 1]).integers(0, 8, BLOCK)
            for k in range(BLOCK):
                yield i[k], a[k], m[k], int(symmetry[k])
            block += 1

    todo = jobs()
    with ThreadPoolExecutor(1) as reader:
        ahead = reader.submit(read, *next(todo))
        while True:
            ready, ahead = ahead, reader.submit(read, *next(todo))
            yield ready.result()


def _step_loss(op, w0, w1, m, semigroup, residual):
    dt = m * common.DT
    if residual > 0:                                  # the answer and its derivative by dt, in one pass
        guess, rate = torch.func.jvp(lambda t: op.raw(w0, t), (dt,), (torch.ones_like(dt),))
        off = dt[:, None, None] * (rate - physics.space_operator(guess, floor=1e-4))
        loss = _loss(guess, w1) + residual * off.abs().mean()
    else:
        guess = op.raw(w0, dt)
        loss = _loss(guess, w1)
    if semigroup > 0:                                 # the same jump in two: only those of two frames or more can be split
        first = 1 + torch.floor(torch.rand_like(dt) * (m - 1).clamp(min=1)).clamp(max=(m - 2).clamp(min=0))
        second = (m - first).clamp(min=1)
        twice = op.raw(op.raw(w0, first * common.DT), second * common.DT)
        gap = (twice - guess).abs().mean(dim=(1, 2))
        loss = loss + semigroup * (gap * (m > 1)).mean()
    return loss


def train(name, hours=6.0, steps=None, width=32, batch=32, lr=3e-4, device="xpu", data_dir="experiments/jump/data",
          out_dir="experiments/jump/runs", init=None, semigroup=0.0, residual=0.0, seed=0):
    """Train for `hours` or `steps`, whichever ends first.  Returns first_loss and last_loss (over ten steps each),
    best_val and the path of the best weights."""
    torch.manual_seed(seed)
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    frames = data.load("train", data_dir)[0]
    val = np.array(data.load("val", data_dir)[0][:, (0,) + common.EVAL_STEPS])        # only the frames it needs
    net = JumpOperator.load(init).net if init else JumpNet(width)
    op = JumpOperator(net.to(device).train())
    average = JumpOperator(copy.deepcopy(net).eval().requires_grad_(False))           # of the weights: what is judged and kept
    weights, averaged = list(net.parameters()), list(average.net.parameters())
    optimiser = torch.optim.AdamW(weights, lr=lr, weight_decay=1e-4)
    log = open(os.path.join(folder, "log.txt"), "a")

    def say(text):
        print(text, flush=True); log.write(text + "\n"); log.flush()

    def validate():
        starts = torch.tensor(val[:, 0])
        errs = []
        for k, m in enumerate(common.EVAL_STEPS, 1):
            guess = torch.cat([average(w, m * common.DT).cpu() for w in starts.split(50)])
            errs.append(float(metrics.errors(guess, torch.tensor(val[:, k]))["max"].median()))
        return errs

    say(f"--- {name}: {sum(p.numel() for p in weights)} weights, width {net.width}, batch {batch}, lr {lr:g}, "
        f"semigroup {semigroup:g}, residual {residual:g}, init {init}, seed {seed}, on {device}")
    best, best_path, losses = math.inf, os.path.join(folder, "best.pt"), []
    t0, step, validated = time.perf_counter(), 0, -1
    batches = _batches(frames, batch, seed)
    while True:
        done = max((time.perf_counter() - t0) / (3600 * hours), step / steps if steps else 0.0)      # share of the run
        if done >= 1:
            break
        warm = min(1.0, max((step + 1) / WARM_UP, done / 0.1))
        for group in optimiser.param_groups:
            group["lr"] = lr * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        w0, w1, m = (v.to(device) for v in next(batches))
        loss = _step_loss(op, w0, w1, m.float(), semigroup, residual)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimiser.step()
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
            validated = step
            best = _judge(validate(), step, average, best, best_path, say)
    if validated != step:
        best = _judge(validate(), step, average, best, best_path, say)
    average.save(os.path.join(folder, "last.pt"))
    batches.close(); log.close()
    mean = lambda some: float(torch.stack(some).mean())
    return {"first_loss": mean(losses[:10]), "last_loss": mean(losses[-10:]), "best_val": best, "path": best_path}


def _judge(errs, step, average, best, path, say):
    number = float(np.mean(errs))
    say(f"step {step:7d}  VAL {number:.4e}  per jump " + " ".join(f"{e:.2e}" for e in errs) + ("  best" if number < best else ""))
    if number < best:
        average.save(path)
    return min(best, number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the jump network.")
    parser.add_argument("name")
    for option, kind, default in (("hours", float, 6.0), ("steps", int, None), ("width", int, 32), ("batch", int, 32), ("lr", float, 3e-4),
                                  ("device", str, "xpu"), ("init", str, None), ("semigroup", float, 0.0), ("residual", float, 0.0), ("seed", int, 0)):
        parser.add_argument("--" + option, type=kind, default=default)
    print(train(**vars(parser.parse_args())))
