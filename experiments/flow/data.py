"""Solver runs for the flow operator: random starts (fields.py) on a 5 cm sheet with LETd, followed for
600 s.

    .venv/bin/python experiments/flow/data.py SPLIT COUNT [--workers n] [--out dir]

writes dir/SPLIT.npy, (runs, times, N, N) as 16-bit whole numbers (steps of 1.5e-5 in w), and dir/SPLIT_times.npy, seconds.
Training runs are kept at their start and 25 random times each; the others at the fixed times TIMES.  Run i of a split
starts from a seed of its own, so any run can be made again."""
import argparse
import multiprocessing
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import Diffusivity, make_stepper
from flow import fields
from power_jump import physics

SHEET, T_MAX, TOL, EVEN = 0.05, 600.0, 1e-4, 1e-5      # m, s, the solver's tolerance, the spread of w called even
FIRST_SEED = {"train": 50_000_000, "seen": 50_000_000, "val": 60_000_000, "test": 110_000_000, "odd": 120_000_000}
# seen: the first training runs again, but at the times of the others, to compare errors fairly; odd: kinds never trained on
KEPT, T_MIN = 26, 0.1                                 # frames of a training run; s, the shortest jump
JUMPS = (0.1, 1, 6, 30, 60, 120, 300, 600)                    # s: what is scored
TIMES = tuple(sorted({0, *JUMPS, 100, *(100 + j for j in JUMPS[2:-1])}))      # from the start, and from 100 s in
PAPER = Diffusivity("LETd")


def pack(w):
    return (w.clamp(0, 1) * 65535 - 32768).round().to(torch.int16)


def unpack(kept):
    return (kept.float() + 32768) / 65535


def follow(w, times):
    """The solver's fields (len(times), N, N) at the times (s, the first 0) after the start w.  Once a sheet is even to within EVEN it stays
    so and is not solved further: for nearly saturated paper that is within seconds, and the rest would take the solver a minute."""
    frames = [w]
    for before, after in zip(times, times[1:]):
        if float(w.max() - w.min()) < EVEN:
            w = physics.mean(w[None])[0].expand_as(w)
        else:
            w = make_stepper(len(w), float(after - before), PAPER, SHEET, tol=TOL)({"w": w})["w"]
        frames.append(w)
    return torch.stack(frames)


def run(seed, times, N=129, odd=False):
    """follow() from the random start of this seed."""
    return follow((fields.odd_field if odd else fields.random_field)(seed, N)[0], times)


def _times(split, seed):
    if split != "train":
        return np.array(TIMES, dtype=np.float64)
    rng = np.random.default_rng([seed, 5])
    late = T_MAX - 1.01 * T_MIN * KEPT                # room to push times apart: no two closer than the shortest jump
    some = np.concatenate([np.exp(rng.uniform(np.log(T_MIN), np.log(late), 17)), rng.uniform(5.0, late, KEPT - 18)])
    return np.concatenate([[0.0], np.maximum.accumulate(np.sort(some) - 1.01 * T_MIN * np.arange(KEPT - 1)) + 1.01 * T_MIN * np.arange(KEPT - 1)])


def kinds(split, count, N=129):
    """The kind of start of each run of a split."""
    return [(fields.odd_field if split == "odd" else fields.random_field)(FIRST_SEED[split] + i, N)[1] for i in range(count)]


def _job(job):
    split, i, N = job
    torch.set_num_threads(1); warnings.simplefilter("ignore")
    seed = FIRST_SEED[split] + i
    times = _times(split, seed)
    return i, times, pack(run(seed, times, N, split == "odd")).numpy()


def build(split, count, out_dir="experiments/flow/data", workers=6, N=129):
    os.makedirs(out_dir, exist_ok=True)
    n = KEPT if split == "train" else len(TIMES)
    kept = np.lib.format.open_memmap(os.path.join(out_dir, split + ".npy"), "w+", np.int16, (count, n, N, N))
    all_times = np.zeros((count, n))
    jobs = [(split, i, N) for i in range(count)]
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    for done, (i, times, frames) in enumerate(pool.imap_unordered(_job, jobs, chunksize=4) if pool else map(_job, jobs), 1):
        kept[i], all_times[i] = frames, times
        if done % 500 == 0:
            print(f"{split}: {done} of {count}", flush=True)
    if pool:
        pool.close()
    kept.flush()
    np.save(os.path.join(out_dir, split + "_times.npy"), all_times)


def load(split, out_dir="experiments/flow/data"):
    """(frames (runs, times, N, N), packed; times (runs, times), s)."""
    return (torch.from_numpy(np.load(os.path.join(out_dir, split + ".npy"))), torch.from_numpy(np.load(os.path.join(out_dir, split + "_times.npy"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solver runs for the flow operator.")
    parser.add_argument("split", choices=FIRST_SEED)
    parser.add_argument("count", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="experiments/flow/data")
    a = parser.parse_args()
    build(a.split, a.count, a.out, a.workers)
