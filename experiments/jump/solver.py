"""The solver of diffusion as a jump method: the truth at times between the stored frames, the thing whose time the
others are measured against, and, with a coarser grid or tol, the cheaper classical ways to the same answer."""
import multiprocessing
import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common
from diffusion import make_stepper


def _resample(w, n):
    """Fields (B, m, m) on the n x n grid over the same sheet (both grids include the edges)."""
    return F.interpolate(w[:, None], size=(n, n), mode="bicubic", align_corners=True)[:, 0]


def _run(job):
    w, n, dt, tol, device, precision = job
    step = make_stepper(n, dt, common.PAPER, common.SHEET, tol=tol, device=device, precision=precision)
    return step({"w": w})["w"].to("cpu", torch.float64).numpy()


class SolverJump:
    """One run of the solver per field, in a single call that adapts its own steps.  On another grid than the
    fields' the start is resampled to it and the answer back.  workers > 1 shares the fields out over that many
    processes: the same answers, sooner (not for timing it)."""

    def __init__(self, n=128, tol=1e-4, device="cpu", precision="float64", workers=1):
        self.n, self.tol, self.device, self.precision, self.workers = n, tol, device, precision, workers
        self.name = f"solver N={n} tol={tol:g}"
        self._pool = None

    def __call__(self, w0, dt):
        w0 = w0.to("cpu", torch.float64)
        other_grid = self.n != w0.shape[-1]
        start = _resample(w0, self.n).clamp(0.0, 1.0) if other_grid else w0
        jobs = [(w.numpy(), self.n, float(dt), self.tol, self.device, self.precision) for w in start]
        if self.workers > 1 and self._pool is None:   # kept for the next call: starting it takes seconds
            self._pool = multiprocessing.get_context("spawn").Pool(self.workers)
        done = self._pool.map(_run, jobs, chunksize=1) if self._pool else map(_run, jobs)
        out = torch.stack([torch.tensor(w) for w in done])
        return common.finish(_resample(out, w0.shape[-1]), w0) if other_grid else out
