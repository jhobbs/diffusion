"""The right-hand side of the equation on the grid, div(D grad w), as the solver discretises it, for whole batches:
flux form, D on a face the mean of its two points, mirrored ends.  What leaves one point arrives at the next."""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common


def frozen_operator(D, v):
    """div(D grad v) in 1/s for fields v and diffusivities D (m^2/s), both (B, N, N)."""
    h = common.SHEET / (v.shape[-1] - 1)
    out = torch.zeros_like(v)
    for dim in (1, 2):
        n = v.shape[dim]
        lower, upper = lambda f: f.narrow(dim, 0, n - 1), lambda f: f.narrow(dim, 1, n - 1)
        flow = 0.5 * (lower(D) + upper(D)) * (upper(v) - lower(v)) / h**2           # through the faces, towards the lower point
        none = torch.zeros_like(v.narrow(dim, 0, 1))
        rate = torch.cat([flow, none], dim) - torch.cat([none, flow], dim)
        owns = torch.ones(n, dtype=v.dtype, device=v.device)
        owns[0] = owns[-1] = 0.5                      # an edge point owns half a cell
        out = out + rate / (owns[:, None] if dim == 1 else owns)
    return out


def space_operator(w, floor=0.0, diffusivity=common.PAPER):
    """div(D(w) grad w) in 1/s.  floor > 0 evaluates D at sqrt(w^2 + floor^2): LETd's w^L has an infinite slope at
    dry paper, which a loss made from this must not be asked to follow."""
    D = diffusivity(torch.sqrt(w**2 + floor**2) if floor > 0 else w)
    return frozen_operator(D, w)
