"""Random starting fields for training: drops, shapes with nearly sharp edges, and smooth landscapes, on a grid of any
size.  The recipes are those of experiments/jump/data.py.  No solver is run: a starting field is all training needs."""
import functools
import math

import numpy as np
import torch

from diffusion import cell_areas, dome, make_grid

LEAST_WATER = 0.002                                   # of the sheet: a single faint small drop holds less


@functools.lru_cache(maxsize=8)
def _grid(N):
    x, h, X, Y = make_grid(N)
    return h, torch.tensor(X), torch.tensor(Y), cell_areas(N)


def _drops(rng, N, count=(1, 6), radius=(0.04, 0.2)):
    h, X, Y, _ = _grid(N)
    w = torch.zeros_like(X)
    for _ in range(rng.integers(count[0], count[1] + 1)):
        x0, y0 = rng.uniform(0.1, 0.9, 2)
        w = w + dome(X, Y, x0, y0, rng.uniform(*radius), rng.uniform(0.3, 1.0))
    return w.clamp(max=1.0)


def _shapes(rng, N):
    h, X, Y, _ = _grid(N)
    soft = lambda distance: (0.5 - distance / (2 * h)).clamp(0.0, 1.0)     # 1 inside, 0 outside, a ramp two spacings wide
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
        w = w + level * soft(distance)
    return w.clamp(max=1.0)


def _noise(rng, N):
    h, X, Y, _ = _grid(N)
    k = torch.arange(9, dtype=torch.float64)
    c = torch.tensor(rng.standard_normal((9, 9))) / torch.sqrt(1 + k[:, None]**2 + k[None, :]**2)
    waves = torch.cos(math.pi * k[:, None] * X[:, 0])                     # (9, N): cos(p pi x)
    g = waves.T @ c @ waves
    g = (g - g.mean()) / g.std()
    a, b = rng.uniform(0.3, 1.5), rng.uniform(0.0, 1.5)
    return (a * (g - b)).clamp(0.0, 1.0)


def random_field(seed, N):
    """(a starting field (N, N), its kind): "drops" six times in ten, "shapes" or "noise" two in ten each."""
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(["drops", "shapes", "noise"], p=[0.6, 0.2, 0.2]))
    draw = {"drops": _drops, "shapes": _shapes, "noise": _noise}[kind]
    while True:
        w = draw(rng, N)
        if float((_grid(N)[3] * w).sum()) >= LEAST_WATER:
            return w, kind
