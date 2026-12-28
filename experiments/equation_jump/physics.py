"""The equation on the grid, for constant D:  dw/dtau = laplacian(w)  on the unit square with no-flux walls, where
tau = D t / side^2 is the only time there is.  The Laplacian is the solver's: what leaves one point arrives at its
neighbour, and a point on an edge owns half a cell.  Fields are (B, N, N) and times (B,); everything is computed in the
precision and on the device of what it is given.

The times of interest span a wide range: the grid's fastest pattern fades within h^2, and the sheet's slowest by about
TAU_MAX.  So time is placed on a log scale, s = place(tau), and the residual is scaled by tau + h^2, which makes it the
error fed in per unit of s (times a constant)."""
import functools
import math
import warnings

import torch

from diffusion import cell_areas

# (PyTorch warns about its own internals the first time a derivative is carried forward on Python 3.14)
warnings.filterwarnings("ignore", "`torch.jit.script` is not supported", FutureWarning)

TAU_MAX = 0.05                                        # the longest jump: a single half wave across the sheet has faded to 0.6


def spacing2(N):
    """h^2: the grid spacing squared, on the unit square."""
    return 1.0 / (N - 1)**2


def _span(N):
    return math.log1p(TAU_MAX / spacing2(N))


def place(tau, N):
    """The time on a log scale: 0 at tau = 0, 1 at TAU_MAX, and linear in tau below h^2."""
    return torch.log1p(torch.as_tensor(tau) / spacing2(N)) / _span(N)


def time_at(s, N):
    """tau at the place s: the inverse of place."""
    return spacing2(N) * torch.expm1(torch.as_tensor(s) * _span(N))


def _along(flow, dim):
    """The change of w from water moved along one direction: flow[i] goes from point i to point i + 1."""
    none = torch.zeros_like(flow.narrow(dim, 0, 1))
    change = torch.cat([none, flow], dim) - torch.cat([flow, none], dim)       # what arrives, less what leaves
    owns = torch.ones(change.shape[dim], dtype=flow.dtype, device=flow.device)
    owns[0] = owns[-1] = 0.5                          # an edge point owns half a cell
    return change / (owns[:, None] if dim == 1 else owns)


def moved(across, up):
    """The change of w (B, N, N) when across (B, N - 1, N) is the water moved from each point to its neighbour in x, and
    up (B, N, N - 1) in y, in units of what a whole cell holds.  Nothing crosses the walls: there is no face there."""
    return _along(across, 1) + _along(up, 2)


def laplacian(w):
    """laplacian(w) per unit of tau: water moves to a neighbour in proportion to how much less it holds."""
    N = w.shape[-1]
    return moved(w[:, :-1, :] - w[:, 1:, :], w[:, :, :-1] - w[:, :, 1:]) / spacing2(N)


@functools.lru_cache(maxsize=16)
def _areas(N, dtype, device):
    areas = cell_areas(N).to(device, dtype)
    return areas / areas.sum()


def mean(v):
    """The mean level of each field over the sheet, which on the unit square is its water: (B, 1, 1)."""
    return (_areas(v.shape[-1], v.dtype, v.device) * v).sum(dim=(-2, -1), keepdim=True)


def rms(v):
    """The root mean square of each field over the sheet (edge points count for the half cells they own): (B,).
    Its gradient at a field of zeros is taken as 0, not infinite."""
    square = (_areas(v.shape[-1], v.dtype, v.device) * v**2).sum(dim=(-2, -1))
    some = square > 0
    return torch.sqrt(torch.where(some, square, torch.ones_like(square))) * some


def residual(jump, w0, tau, step=None):
    """(w, scaled) for a jump, any differentiable function (w0, tau) -> w:  its answer, and how far that is from obeying
    the equation, scaled = (tau + h^2) (dw/dtau - laplacian(w)).

    Without `step` the derivative is exact, carried forward through the jump in the same pass.  With it (a small share
    of the log scale of time, say 5e-4) the derivative is the difference between the answers that far after and before,
    and w their mean: nearly the same number, at about half the cost when gradients are wanted (for training)."""
    N = w0.shape[-1]
    scale = (tau + spacing2(N))[:, None, None]
    if step is None:
        w, rate = torch.func.jvp(lambda t: jump(w0, t), (tau,), (torch.ones_like(tau),))
        return w, scale * (rate - laplacian(w))
    s = place(tau, N)
    after, before = jump(torch.cat([w0, w0]), torch.cat([time_at(s + step, N), time_at(s - step, N)])).chunk(2)
    w = (after + before) / 2
    return w, (after - before) / (2 * step * _span(N)) - scale * laplacian(w)      # (tau + h^2) d/dtau = d/ds / span


def bound(jump, w0, tau, steps=16):
    """An upper bound (B,) on the root-mean-square error of jump(w0, tau) against the grid's exact answer, found without
    that answer.  The error obeys the same equation with the residual as its source, and diffusion never makes a
    difference larger, so the error is at most the residual's rms added up over time: the integral of rms(scaled)
    over the log-scale time, here by the midpoint rule with `steps` points."""
    N = w0.shape[-1]
    end = place(tau, N)
    total = torch.zeros_like(end)
    for k in range(steps):
        total = total + rms(residual(jump, w0, time_at((k + 0.5) / steps * end, N))[1]).detach()
    return _span(N) * end / steps * total
