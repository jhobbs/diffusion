"""Starting fields and the solver's runs from them: what every method in experiments/jump/ is fitted to and scored on.

    .venv/bin/python experiments/jump/data.py SPLIT [--count n] [--workers 6]        SPLIT: train, val, test or ood

writes experiments/jump/data/SPLIT.npy, (runs, 101, N, N) in float32, and SPLIT.json, which says what each run started from.
Run i of a split starts from the field of seed FIRST_SEED[split] + i, so any run can be made again."""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import dome, make_grid, make_stepper
from jump import common

SIZES = {"train": 1600, "val": 100, "test": 200, "ood": 40}
FIRST_SEED = {"train": 1000, "val": 200000, "test": 300000, "ood": 400000}
LEAST_WATER = 0.002                                   # of a random start: a single faint small drop holds less

_, H, _X, _Y = make_grid(common.N)
X, Y = torch.tensor(_X), torch.tensor(_Y)


# --- starting fields ----------------------------------------------------------------------------------------------

def _drops(rng, count=(1, 6), radius=(0.04, 0.2)):
    w = torch.zeros_like(X)
    for _ in range(rng.integers(count[0], count[1] + 1)):
        x0, y0 = rng.uniform(0.1, 0.9, 2)
        w = w + dome(X, Y, x0, y0, rng.uniform(*radius), rng.uniform(0.3, 1.0))
    return w.clamp(max=1.0)


def _soft(distance):
    """1 inside a shape, 0 outside, from the signed distance to its outline: a ramp two grid spacings wide."""
    return (0.5 - distance / (2 * H)).clamp(0.0, 1.0)


def _shapes(rng):
    w = torch.zeros_like(X)
    for _ in range(rng.integers(1, 4)):
        x0, y0 = rng.uniform(0.1, 0.9, 2)
        level = rng.uniform(0.3, 1.0)
        if rng.random() < 0.5:                        # a bar
            angle = rng.uniform(0, math.pi)
            a, b = rng.uniform(0.02, 0.3, 2)
            along = (X - x0) * math.cos(angle) + (Y - y0) * math.sin(angle)
            across = -(X - x0) * math.sin(angle) + (Y - y0) * math.cos(angle)
            distance = torch.maximum(along.abs() - a, across.abs() - b)
        else:                                         # a ring
            r, thickness = rng.uniform(0.1, 0.3), rng.uniform(0.02, 0.08)
            distance = (torch.sqrt((X - x0)**2 + (Y - y0)**2) - r).abs() - thickness / 2
        w = w + level * _soft(distance)
    return w.clamp(max=1.0)


def _noise(rng):
    k = torch.arange(9, dtype=torch.float64)
    c = torch.tensor(rng.standard_normal((9, 9))) / torch.sqrt(1 + k[:, None]**2 + k[None, :]**2)
    waves = torch.cos(math.pi * k[:, None] * X[:, 0])                     # (9, N): cos(p pi x)
    g = waves.T @ c @ waves
    g = (g - g.mean()) / g.std()
    a, b = rng.uniform(0.3, 1.5), rng.uniform(0.0, 1.5)
    return (a * (g - b)).clamp(0.0, 1.0)


def drops_field(seed):
    """One to six drops, added up and capped at saturated, as in 'water drop.ipynb'."""
    return _drops(np.random.default_rng(seed))


def shapes_field(seed):
    """One to three bars and rings with nearly sharp edges."""
    return _shapes(np.random.default_rng(seed))


def noise_field(seed):
    """A random smooth landscape, wet where it stands above a random level."""
    return _noise(np.random.default_rng(seed))


def random_field(seed):
    """(a starting field, its kind): "drops" six times in ten, "shapes" or "noise" two in ten each."""
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(["drops", "shapes", "noise"], p=[0.6, 0.2, 0.2]))
    draw = {"drops": _drops, "shapes": _shapes, "noise": _noise}[kind]
    while True:
        w = draw(rng)
        if float(common.water(w[None])) >= LEAST_WATER:
            return w, kind


def ood_fields():
    """Ten fields unlike anything random_field makes: {name: field}."""
    on = lambda where, level=1.0: level * where.double()
    ten = torch.zeros_like(X)
    for x0, y0 in np.random.default_rng(FIRST_SEED["ood"]).uniform(0.1, 0.9, (10, 2)):
        ten = ten + dome(X, Y, x0, y0, 0.03)
    square = lambda V: (4 * V).floor().clamp(max=3)
    nearest_edge = torch.minimum(torch.minimum(X, 1 - X), torch.minimum(Y, 1 - Y))
    return {
        "half sheet": on(X < 0.4, 0.8),
        "big drop": dome(X, Y, 0.5, 0.5, 0.35),
        "ten small drops": ten.clamp(max=1.0),
        "checkerboard": on((square(X) + square(Y)) % 2 == 0, 0.6),
        "letter L": on(((X > 0.3) & (X < 0.4) & (Y > 0.2) & (Y < 0.8)) | ((X > 0.3) & (X < 0.7) & (Y > 0.2) & (Y < 0.3))),
        "corner drop": dome(X, Y, 0.0, 0.0, 0.3),
        "edge stripe": on(Y < 0.05),
        "damp sheet with a drop": (0.05 + dome(X, Y, 0.5, 0.5, 0.15)).clamp(max=1.0),
        "wet frame": on(nearest_edge < 0.08),
        "ramp": 0.5 * X,
    }


def ood_field(i):
    """(field, name) for i = 0 ... 39: the ten named ones, then drops larger, or smaller and more, than in training."""
    named = ood_fields()
    if i < len(named):
        name = list(named)[i]
        return named[name], name
    rng = np.random.default_rng(FIRST_SEED["ood"] + i)
    if rng.random() < 0.5:
        return _drops(rng, radius=(0.2, 0.35)), "large drops"
    return _drops(rng, count=(8, 12), radius=(0.02, 0.04)), "many small drops"


# --- the solver's runs --------------------------------------------------------------------------------------------

def trajectory(w0):
    """The solver's frames at t = 0, 6, ..., 600 s from the field w0: (101, N, N) in float32."""
    step = make_stepper(common.N, common.DT, common.PAPER, common.SHEET, tol=common.TOL)
    fields = {"w": torch.as_tensor(w0, dtype=torch.float64)}
    frames = torch.empty(common.FRAMES, common.N, common.N, dtype=torch.float32)
    frames[0] = fields["w"]
    for k in range(1, common.FRAMES):
        fields = step(fields)
        frames[k] = fields["w"]
    return frames


def _start(split, i):
    return ood_field(i) if split == "ood" else random_field(FIRST_SEED[split] + i)


def _write(job):
    """Make run i and put it in the file, its first frame last: a run whose first frame is there is complete."""
    path, split, i = job
    out = np.load(path, mmap_mode="r+")
    if not out[i, 0].any():
        frames = trajectory(_start(split, i)[0]).numpy()
        out[i, 1:] = frames[1:]
        out[i, 0] = frames[0]
        out.flush()
    return i


def build(split, count=None, out_dir="experiments/jump/data", workers=6):
    """Make (or finish making) the runs of a split.  Runs that are already in the file are left alone."""
    count = SIZES[split] if count is None else count
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{split}.npy")
    shape = (count, common.FRAMES, common.N, common.N)
    if os.path.exists(path):
        found = np.load(path, mmap_mode="r").shape
        if found != shape:                            # another size: not ours to overwrite
            raise ValueError(f"{path} holds {found[0]} runs, not {count}: delete it first to build another size")
    else:
        np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape).flush()
    first = FIRST_SEED[split]
    meta = {"split": split, "seeds": [first + i for i in range(count)], "kinds": [_start(split, i)[1] for i in range(count)]}
    with open(os.path.join(out_dir, f"{split}.json"), "w") as f:
        json.dump(meta, f)
    jobs, t0 = [(path, split, i) for i in range(count)], time.perf_counter()

    def follow(done):
        for n, _ in enumerate(done, 1):
            if n % 100 == 0:
                print(f"{split}: {n}/{count} runs, {time.perf_counter() - t0:.0f} s", flush=True)

    if workers == 1:
        follow(map(_write, jobs))
    else:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            follow(pool.imap_unordered(_write, jobs))


def load(split, out_dir="experiments/jump/data"):
    """(the runs of a split, (runs, 101, N, N), read from the file as they are used; what each started from)."""
    with open(os.path.join(out_dir, f"{split}.json")) as f:
        meta = json.load(f)
    return np.load(os.path.join(out_dir, f"{split}.npy"), mmap_mode="r"), meta


def pairs(n_traj, count, seed, fresh=0.5):
    """Random training examples, as three arrays: the run, the frame to start from, and how many frames to jump.
    A share `fresh` starts at t = 0; short jumps are as likely as long ones (log-uniform)."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n_traj, count)
    a = np.where(rng.random(count) < fresh, 0, rng.integers(0, common.FRAMES - 1, count))
    longest = common.FRAMES - 1 - a
    m = np.exp(rng.random(count) * np.log(longest + 1)).astype(int).clip(1, longest)
    return i, a, m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build one split of the dataset.")
    parser.add_argument("split", choices=list(SIZES))
    parser.add_argument("--count", type=int)
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    t0 = time.perf_counter()
    build(options.split, options.count, workers=options.workers)
    print(f"{options.split}: done in {time.perf_counter() - t0:.0f} s")
