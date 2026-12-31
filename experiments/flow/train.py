"""Training the flow operator on solver runs (data.py), on single jumps and on two in a row.

    python experiments/flow/train.py NAME [--hours h] [--steps n] [--width 64] [--batch 32] [--lr 1e-3] [--split 1.0] [--device cuda] ...

Every example is three frames of a run, at random times a < b < c; in a share `fresh` of them a is the run's start, where
the edges are sharpest and the errors largest.  The network jumps a -> b and a -> c, and goes on from
its own answer at b to c.  The loss is the error of all three against the solver, and `split` times the difference
between the two ways to c.  Muon, averaged weights, a cosine schedule.

To try things (experiments/NOTES.md has what they gave): --optimiser adamw or soap (needs the package pytorch-optimizer), --clip (0: none), --weight_decay, --peak (the share of the largest error in
the loss), --early (the share of examples taken from a run's first moments), --amp (16-bit arithmetic).  The log has the gradient's size before clipping,
how often it was clipped, and at every check the error of the weights as they are (RAW) beside that of the averaged ones (VAL).

Every check_every steps the averaged weights are judged on the validation runs and, the same way, on some of the runs they
learn from, at the same times (data.py, seen): a growing gap between the two is overtraining.  best.pt holds the weights best on the validation runs, and a run
that has not bettered them for `patience` checks stops.
Every check also writes state.pt, all that is needed to go on: --resume with the same settings picks a run that died up from there.  Writes runs/NAME/log.txt, best.pt, last.pt."""
import argparse
import copy
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flow import data
from flow.model import SOON, FlowJump, finish
from power_jump import physics
from power_jump.muon import Muon

WARM_UP, PEAK, EARLY = 500, 0.02, 9                   # steps; the share of the largest error in `size`; the frames that count as a run's first moments


def size(off, peak=PEAK):
    """What is lowered: each field's rms error, plus a little of its largest."""
    return (physics.rms(off) + peak * off.abs().amax(dim=(1, 2))).mean()


def loss(op, w, t, split, peak=PEAK):
    """w = (a, b, c), fields (B, N, N) each; t = (a, b, c), seconds (B,)."""
    ab, ac = op.raw(torch.cat([w[0], w[0]]), torch.cat([t[1] - t[0], t[2] - t[0]])).chunk(2)
    abc = op.raw(finish(ab, w[0]), t[2] - t[1])
    return (size(ab - w[1], peak) + size(ac - w[2], peak) + size(abc - w[2], peak)) / 3 + split * size(abc - ac, peak)


def examples(frames, times, batch, fresh=0.5, early=0.0):
    """Three frames a < b < c of `batch` runs drawn at random, and their times: (a, b, c), (ta, tb, tc)."""
    device = frames.device
    runs = torch.randint(len(frames), (batch,), device=device)
    when = torch.rand(batch, frames.shape[1], device=device)
    when[:, EARLY:] += torch.rand(batch, 1, device=device) < early           # (those examples take their three frames from the first EARLY)
    when = when.argsort(dim=1)[:, :3].sort(dim=1).values
    when[:, 0] *= torch.rand(batch, device=device) >= fresh
    return [data.unpack(frames[runs, when[:, k]]) for k in range(3)], [times[runs, when[:, k]] for k in range(3)]


@torch.no_grad()
def validation(op, frames, times, batch=25):
    """The mean of `size` over the validation runs, for the jumps from the start to every later kept time."""
    weight, sizes = next(op.net.parameters()), []
    for k in range(1, frames.shape[1]):
        for i in range(0, len(frames), batch):
            w0, w1 = (data.unpack(frames[i:i + batch, j].to(weight.device)).to(weight.dtype) for j in (0, k))
            off = op.jump(w0, times[i:i + batch, k].to(weight.device, weight.dtype)) - w1
            sizes.append(float(size(off)) * len(w0))
    return sum(sizes) / len(frames) / (frames.shape[1] - 1)


def train(name, data_dir="experiments/flow/data", hours=None, steps=None, width=64, batch=32, lr=1e-3, split=1.0, device="cuda",
          out_dir="experiments/flow/runs", init=None, seed=0,
          check_every=1000, patience=12, fresh=0.5, resume=False,
          optimiser="muon", clip=1.0, weight_decay=1e-4, early=0.0, peak=PEAK, amp=False):
    if not hours and not steps:
        raise ValueError("say how long to train: hours, steps, or both")
    if optimiser not in ("muon", "adamw", "soap"):
        raise ValueError(f'the optimiser is "muon", "adamw" or "soap", not {optimiser!r}')
    torch.manual_seed(seed)
    frames, times = data.load("train", data_dir)
    val = data.load("val", data_dir)
    seen = data.load("seen", data_dir)
    frames, times = frames.to(device), times.to(device, torch.float32)
    op = (FlowJump.load(init, soon=SOON) if init else FlowJump.fresh(width, frames.shape[-1], seed)).to(device)
    op.net.train()
    average = copy.copy(op)
    average.net = copy.deepcopy(op.net).eval().requires_grad_(False)
    if device.startswith("cuda"):
        op.net.compile()                              # half as long again per step without it
    weights, averaged = list(op.net.parameters()), list(average.net.parameters())
    how = (optimiser, clip, weight_decay, early, peak, amp)
    if optimiser == "soap":
        from pytorch_optimizer import SOAP             # Adam in the directions of Shampoo's preconditioner (Vyas et al. 2024)
    optimiser = {"muon": Muon, "adamw": torch.optim.AdamW}.get(optimiser) or SOAP
    optimiser = optimiser(weights, lr=lr, weight_decay=weight_decay)
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    log = open(os.path.join(folder, "log.txt"), "a")

    def say(text):
        print(text, flush=True); log.write(text + "\n"); log.flush()

    def judge(best):
        number = validation(average, *val)
        say(f"step {step:7d}  VAL {number:.4e}  TRAINED ON {validation(average, *seen):.4e}  RAW {validation(op, *val):.4e}" + ("  best" if number < best else ""))
        if number < best:
            average.save(best_path)
        return min(best, number)

    say(f"--- {name}: {sum(p.numel() for p in weights)} weights, width {op.net.width}, {len(frames)} runs, batch {batch}, lr {lr:g}, "
        f"split {split:g}, fresh {fresh:g}, init {init}, seed {seed}, on {device}; {how[0]}, clip {clip:g}, weight decay {weight_decay:g}, early {early:g}, peak {peak:g}, amp {amp}")
    stale, best, best_path, losses, sizes = 0, math.inf, os.path.join(folder, "best.pt"), [], []
    t0, step, validated = time.perf_counter(), 0, -1
    state_path, on_gpu = os.path.join(folder, "state.pt"), device.startswith("cuda")
    settings = {"hours": hours, "steps": steps, "width": op.net.width, "batch": batch, "lr": lr, "split": split, "fresh": fresh, "seed": seed, "runs": len(frames), "how": how}

    def keep():
        torch.save({"settings": settings, "net": op.net.state_dict(), "average": average.net.state_dict(), "optimiser": optimiser.state_dict(),
                    "step": step, "seconds": time.perf_counter() - t0, "best": best, "stale": stale, "losses": losses[:10] + losses[-10:],
                    "random": torch.get_rng_state(), "random_gpu": torch.cuda.get_rng_state() if on_gpu else None}, state_path + ".new")
        os.replace(state_path + ".new", state_path)   # (a run that dies here still has the one before)

    if resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu")
        if state["settings"] != settings:
            raise ValueError(f"that run had other settings: {state['settings']}, not {settings}")
        op.net.load_state_dict(state["net"])
        average.net.load_state_dict(state["average"])
        optimiser.load_state_dict(state["optimiser"])
        step, t0, best, stale = state["step"], time.perf_counter() - state["seconds"], state["best"], state["stale"]
        losses = [v.to(device) for v in state["losses"]]
        torch.set_rng_state(state["random"])
        if on_gpu:
            torch.cuda.set_rng_state(state["random_gpu"])
        say(f"goes on from step {step}")
    while True:
        done = max((time.perf_counter() - t0) / (3600 * hours) if hours else 0.0, step / steps if steps else 0.0)
        if done >= 1:
            break
        warm = min(1.0, max((step + 1) / WARM_UP, done / 0.05))
        for group in optimiser.param_groups:
            group["lr"] = lr * warm * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
        w, t = examples(frames, times, batch, fresh, early)
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=amp):
            now = loss(op, w, t, split, peak)
        optimiser.zero_grad()
        now.backward()
        sizes.append(torch.nn.utils.clip_grad_norm_(weights, clip or math.inf))
        optimiser.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, weights, 1 - min(0.999, (1 + step) / (10 + step)))
        losses.append(now.detach())
        step += 1
        if step % 200 == 0:
            recent = float(torch.stack(losses[-200:]).mean())
            if not math.isfinite(recent):
                raise RuntimeError(f"the loss is {recent} at step {step}")
            losses[10:-10] = []
            gradient = torch.stack(sizes)
            say(f"step {step:7d}  {time.perf_counter() - t0:7.0f} s  loss {recent:.3e}  grad {float(gradient.mean()):.2e}  clipped {float((gradient > (clip or math.inf)).float().mean()):.0%}")
            sizes.clear()
        if step % check_every == 0:
            before, validated, best = best, step, judge(best)
            stale = 0 if best < before else stale + 1
            keep()
            if stale >= patience:
                say(f"stopped at step {step}: no better for {patience} checks")
                break
    if validated != step:
        best = judge(best)
    average.save(os.path.join(folder, "last.pt"))
    log.close()
    mean = lambda some: float(torch.stack(some).mean())
    return {"first_loss": mean(losses[:10]), "last_loss": mean(losses[-10:]), "best_val": best, "best_path": best_path, "steps": step}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the flow operator.")
    parser.add_argument("name")
    for option, kind, default in (("data_dir", str, "experiments/flow/data"), ("hours", float, None), ("steps", int, None), ("width", int, 64), ("batch", int, 32),
                                  ("lr", float, 1e-3), ("split", float, 1.0), ("device", str, "cuda"), ("init", str, None), ("seed", int, 0),
                                  ("check_every", int, 1000), ("patience", int, 12), ("fresh", float, 0.5),
                                  ("optimiser", str, "muon"), ("clip", float, 1.0), ("weight_decay", float, 1e-4), ("early", float, 0.0), ("peak", float, PEAK)):
        parser.add_argument("--" + option, type=kind, default=default)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--amp", action="store_true")
    print(train(**vars(parser.parse_args())))
