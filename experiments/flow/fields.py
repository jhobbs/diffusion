"""Starting fields for the flow operator.

random_field(seed, N): what it is trained on.  A third are the power-law jump's (soft drops, shapes, noise, bands); the rest are
harder: sharp edges, saturated paper, thin and tiny things.  (Rings are among the soft shapes, so they are no held-out kind.)
odd_field(seed, N): kinds that are never trained on (letters, spirals, stars, checkerboards), to see how it does on a start
it has seen nothing like.  Both give (field (N, N), its kind)."""
import math

import numpy as np
import torch

from power_jump import fields as softer

LETTERS = {"A": "01110 10001 10001 11111 10001 10001 10001", "E": "11111 10000 10000 11110 10000 10000 11111", "H": "10001 10001 10001 11111 10001 10001 10001",
           "K": "10001 10010 10100 11000 10100 10010 10001", "R": "11110 10001 10001 11110 10100 10010 10001", "S": "01111 10000 10000 01110 00001 00001 11110",
           "X": "10001 10001 01010 00100 01010 10001 10001", "8": "01110 10001 10001 01110 10001 10001 01110"}


def _sheet(N):
    g = torch.linspace(0, 1, N, dtype=torch.float64)
    return torch.meshgrid(g, g, indexing="ij")


def _level(rng):
    """How wet a shape is: saturated half of the time."""
    return 1.0 if rng.random() < 0.5 else rng.uniform(0.2, 1.0)


def _turned(rng, x, y):
    a, x0, y0 = rng.uniform(0, 2 * math.pi), *rng.uniform(0.05, 0.95, 2)
    return (x - x0) * math.cos(a) + (y - y0) * math.sin(a), (y - y0) * math.cos(a) - (x - x0) * math.sin(a)


def _log(rng, low, high):
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _solids(rng, x, y):
    """Sharp discs, ellipses, boxes and polygons, some of them cut out of what is there."""
    w = torch.zeros_like(x)
    for _ in range(rng.integers(1, 7)):
        u, v = _turned(rng, x, y)
        a, b = _log(rng, 0.02, 0.5), _log(rng, 0.02, 0.5)
        kind = rng.integers(3)
        if kind == 0:
            inside = (u / a)**2 + (v / (b if rng.random() < 0.5 else a))**2 < 1
        elif kind == 1:
            inside = (u.abs() < a) & (v.abs() < b)
        else:
            inside = torch.ones_like(x, dtype=torch.bool)
            sides = rng.integers(3, 7)
            for k in range(sides):
                turn = 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / sides
                inside &= u * math.cos(turn) + v * math.sin(turn) < a
        w = torch.where(inside, 0.0 if rng.random() < 0.2 else _level(rng), w)
    return w


def _strokes(rng, x, y):
    """Thin straight lines, a point to a few points wide."""
    w = torch.zeros_like(x)
    for _ in range(rng.integers(1, 9)):
        u, v = _turned(rng, x, y)
        inside = (v.abs() < _log(rng, 0.004, 0.03)) & (u.abs() < rng.uniform(0.05, 0.8))
        w = torch.where(inside, _level(rng), w)
    return w


def _stripes(rng, x, y):
    """Sharp parallel stripes over the whole sheet."""
    u, _ = _turned(rng, x, y)
    if rng.random() < 0.4:
        u = x if rng.random() < 0.5 else y
    period = _log(rng, 0.03, 1.0)
    return torch.where((u / period + rng.random()).remainder(1.0) < rng.uniform(0.15, 0.85), _level(rng), 0.0 if rng.random() < 0.6 else rng.uniform(0, 0.5))


def _specks(rng, x, y):
    """Single wet points and tiny dots; or dry ones in wet paper."""
    w = torch.zeros_like(x)
    N = len(x)
    for _ in range(rng.integers(1, 30)):
        i, j, size = *rng.integers(0, N, 2), rng.integers(1, 5)
        w[i:i + size, j:j + size] = _level(rng)
    return 1 - w if rng.random() < 0.25 else w


def _blots(rng, x, y):
    """Smooth noise cut at a level: sharp blobs of any outline and size."""
    noise = torch.zeros_like(x)
    scale = _log(rng, 1.0, 14.0)
    for _ in range(24):
        a, size = rng.uniform(0, 2 * math.pi), scale * rng.uniform(0.4, 1.0)
        noise += torch.cos(2 * math.pi * size * (x * math.cos(a) + y * math.sin(a)) + rng.uniform(0, 2 * math.pi))
    share = float(torch.quantile(noise.flatten()[::7], rng.uniform(0.15, 0.9)))
    return torch.where(noise > share, _level(rng), 0.0 if rng.random() < 0.6 else rng.uniform(0, 0.5))


def _ramps(rng, x, y):
    """Smooth slopes that reach saturation."""
    u, _ = _turned(rng, x, y)
    return (0.5 + u * rng.uniform(0.3, 6.0)).clamp(0, 1) * _level(rng)


HARDER = {"solids": _solids, "strokes": _strokes, "sharp stripes": _stripes, "specks": _specks, "blots": _blots, "ramps": _ramps}


def _letters(rng, x, y):
    w, N = torch.zeros_like(x), len(x)
    for _ in range(rng.integers(1, 4)):
        size = int(rng.integers(max(1, N // 40), max(2, N // 9)))
        mask = torch.tensor([[int(c) for c in row] for row in LETTERS[rng.choice(list(LETTERS))].split()]).repeat_interleave(size, 0).repeat_interleave(size, 1)
        i, j = (int(rng.integers(0, max(1, N - n))) for n in mask.shape)
        here = w[i:i + mask.shape[0], j:j + mask.shape[1]]
        here[mask[:here.shape[0], :here.shape[1]] > 0] = _level(rng)
    return w


def _spirals(rng, x, y):
    u, v = x - rng.uniform(0.35, 0.65), y - rng.uniform(0.35, 0.65)
    r, gap = (u**2 + v**2).sqrt(), rng.uniform(0.08, 0.2)
    turn = torch.atan2(v, u) / (2 * math.pi) * (1 if rng.random() < 0.5 else -1)
    return torch.where(((r / gap - turn).remainder(1.0) < rng.uniform(0.2, 0.6)) & (r < rng.uniform(0.25, 0.5)), _level(rng), 0.0)


def _stars(rng, x, y):
    """Sharp stars of 4 to 8 thin points."""
    w = torch.zeros_like(x)
    for _ in range(rng.integers(1, 4)):
        u, v = _turned(rng, x, y)
        points, r = int(rng.integers(4, 9)), (u**2 + v**2).sqrt()
        spoke = (torch.atan2(v, u) * points / (2 * math.pi)).remainder(1.0) - 0.5      # -0.5 to 0.5 from one notch to the next
        w = torch.where(r < rng.uniform(0.1, 0.4) * (1 - 2 * spoke.abs() * rng.uniform(0.5, 0.85)), _level(rng), w)
    return w


def _checkers(rng, x, y):
    n = rng.integers(2, 13)
    return torch.where(((x * n).floor().clamp(max=n - 1) + (y * n).floor().clamp(max=n - 1)).remainder(2) > 0, _level(rng), 0.0)


ODD = {"letters": _letters, "spirals": _spirals, "stars": _stars, "checkers": _checkers}


def _one_of(kinds, rng, N):
    kind = list(kinds)[rng.integers(len(kinds))]
    while True:                                       # (a small shape can miss the sheet's points)
        w = kinds[kind](rng, *_sheet(N))
        if float(w.max()) > 0.2:
            return w, kind


def random_field(seed, N):
    rng = np.random.default_rng([seed, 23])
    return _one_of(HARDER, rng, N) if rng.random() < 0.67 else softer.random_field(seed, N)


def is_hard(kind):
    return kind in HARDER or kind in ODD


def odd_field(seed, N):
    return _one_of(ODD, np.random.default_rng([seed, 29]), N)
