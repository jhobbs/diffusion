"""What everything in experiments/jump/ shares: the fixed grid, sheet, paper and times, the total water, the last step of every
approximate method (stay within [0, 1], keep the water) and the checking of what a user hands in.

A jump method is anything with a name that is called as method(w0, dt): w0 fields (B, N, N), dt seconds, and back
come the fields dt later."""
import functools
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import Diffusivity, cell_areas

N = 128                                               # grid points per side, edges included
SHEET = 0.05                                          # m
PAPER = Diffusivity("LETd")
DT = 6.0                                              # s between the kept frames
FRAMES = 101                                          # t = 0, 6, ..., 600 s
T_MAX = 600.0                                         # s, the longest jump
TOL = 1e-4                                            # the solver's, for the truth
EVAL_STEPS = (1, 5, 10, 20, 50, 100)                  # the jumps that are scored, in frames
MID_CASES = ((10, 10), (10, 50), (50, 10), (50, 50))  # the same from the middle of a run: (start frame, frames)


@functools.lru_cache(maxsize=16)
def areas(n, dtype, device):
    """diffusion.cell_areas in the precision and on the device of the fields it multiplies."""
    return cell_areas(n).to(device, dtype)


def water(w):
    """The total water of each field (B, N, N), in units of the sheet's area: (B,)."""
    return (areas(w.shape[-1], w.dtype, w.device) * w).sum(dim=(-2, -1))


def finish(w, w0):
    """What an approximate method makes of its raw answer w to the start w0: nothing below dry or above saturated,
    then all of it scaled so that it holds w0's water.  An answer with no water left to scale is replaced by w0."""
    w = w.clamp(0.0, 1.0)
    held, wanted = water(w), water(w0)
    empty = held < 1e-12
    scale = wanted / torch.where(empty, torch.ones_like(held), held)      # (never a division by 0, nor its gradient)
    return torch.where(empty[:, None, None], w0, w * scale[:, None, None])


def as_batch(w, device, dtype):
    """(fields (B, N, N), was it a single field) from an array or a tensor, (N, N) or (B, N, N)."""
    w = torch.as_tensor(w)
    single = w.ndim == 2
    if single:
        w = w[None]
    if w.ndim != 3 or tuple(w.shape[1:]) != (N, N):
        raise ValueError(f"the jump works on the {N} x {N} grid it was made for (fields (N, N) or (B, N, N)), "
                         f"not on shape {tuple(w.shape[1:] if single else w.shape)}")
    if not bool(torch.isfinite(w).all()):
        raise ValueError("the field has NaN or infinite values")
    return w.to(device, dtype).clamp(0.0, 1.0), single        # rounding just outside [0, 1] is not an error


def check_dt(dt):
    """dt as a number, if it is a jump that is supported."""
    dt = float(dt)
    if not DT <= dt <= T_MAX:                         # (written so that NaN fails too)
        raise ValueError(f"the jump must be between {DT:g} and {T_MAX:g} s, not {dt:g} s")
    return dt
