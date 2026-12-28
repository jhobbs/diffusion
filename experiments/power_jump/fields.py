"""Random starting fields for training: those of constant D (drops, shapes, noise), and three times in ten long bands that
run from wall to wall at any angle, which the others lack."""
import math

import numpy as np
import torch

from equation_jump import fields as others
from diffusion import make_grid


def random_field(seed, N):
    """(a starting field (N, N), its kind)."""
    rng = np.random.default_rng([seed, 11])
    if rng.random() > 0.3:
        return others.random_field(seed, N)
    x, h, X, Y = make_grid(N)
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    w = torch.zeros_like(X)
    for _ in range(rng.integers(1, 4)):
        angle = rng.uniform(0, math.pi) if rng.random() < 0.5 else rng.choice([0, math.pi / 2])
        x0, y0 = rng.uniform(0.1, 0.9, 2)
        across = ((X - x0) * math.cos(angle) + (Y - y0) * math.sin(angle)) / rng.uniform(0.05, 0.3)
        w = w + rng.uniform(0.3, 1) * (1 - across**2).clamp(min=0)
    return w.clamp(max=1.0), "bands"
