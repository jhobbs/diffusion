"""The equation on the grid, for D = D0 w^p:  dw/dtau = laplacian(F(w)),  F(w) = w^(p + 1) / (p + 1),  on the unit square
with no-flux walls, tau = D0 t / side^2.  The time scale and the grid's Laplacian are those of constant D
(equation_jump.physics), which is the case p = 0."""
import functools
import math

import torch

from equation_jump.physics import TAU_MAX, laplacian, mean, place, rms, spacing2, time_at      # (offered from here too)
from equation_jump.physics import _span


def potential(w, p):
    """F(w).  Below 0, where no water can be but a network's answer may stray a little, it is 0 (for p > 0)."""
    return w * w.clamp(min=0)**p / (p + 1)


def average(v):
    """The average size of each field over the sheet: (B,)."""
    return mean(v.abs())[..., 0, 0]


def residual(jump, w0, tau, p, step=None):
    """(w, scaled): the jump's answer, and scaled = (tau + h^2) (dw/dtau - laplacian(F(w))).  The derivative is exact, or
    with `step` the difference of two answers that far apart on the log scale of time, as in equation_jump.physics."""
    N = w0.shape[-1]
    scale = (tau + spacing2(N))[:, None, None]
    if step is None:
        w, rate = torch.func.jvp(lambda t: jump(w0, t), (tau,), (torch.ones_like(tau),))
        return w, scale * (rate - laplacian(potential(w, p)))
    s = place(tau, N)
    after, before = jump(torch.cat([w0, w0]), torch.cat([time_at(s + step, N), time_at(s - step, N)])).chunk(2)
    w = (after + before) / 2
    return w, (after - before) / (2 * step * _span(N)) - scale * laplacian(potential(w, p))


@functools.lru_cache(maxsize=16)
def _patterns(N, dtype, device):
    """(C, rates): C turns a field v into the amplitudes C v C' of the grid's cosine patterns, scaled so that the squares
    add up to rms(v)^2; and how fast each fades in one direction, for a diffusivity of 1."""
    k = torch.arange(N, dtype=torch.float64)
    C = torch.cos(math.pi * k[:, None] * k[None, :] / (N - 1))
    owns = torch.ones(N, dtype=torch.float64)
    owns[0] = owns[-1] = 0.5
    owns = owns / owns.sum()
    C = C / torch.sqrt((C**2 * owns).sum(dim=1, keepdim=True))
    return (C * owns).to(device, dtype), (4 * (N - 1)**2 * torch.sin(math.pi * k / 2 / (N - 1))**2).to(device, dtype)


def lasting(scaled, tau, diffusivity=0.2):
    """The size (B,) of a scaled residual, counting each wavelength by how long the error it causes lasts: a pattern that
    fades at the rate r counts 1 / (1 + diffusivity r tau).  A rough error is soon diffused away and a smooth one stays,
    but a plain rms counts them alike.  (The diffusivity stands for a typical one: only a weight, not part of the
    equation.)"""
    C, rates = _patterns(scaled.shape[-1], scaled.dtype, scaled.device)
    left = C @ scaled @ C.T / (1 + diffusivity * tau[:, None, None] * (rates[:, None] + rates))
    return torch.sqrt((left**2).sum(dim=(1, 2)))


def bound(jump, w0, tau, p, steps=16):
    """An upper bound (B,) on the average error of jump(w0, tau) against the grid's exact answer, found without it.  The
    equation never makes the average difference between two fields larger, because F never decreases; so the error is at
    most the residual's average size added up over time (midpoint rule on the log scale, `steps` points)."""
    N = w0.shape[-1]
    end = place(tau, N)
    total = torch.zeros_like(end)
    for k in range(steps):
        total = total + average(residual(jump, w0, time_at((k + 0.5) / steps * end, N), p)[1]).detach()
    return _span(N) * end / steps * total
