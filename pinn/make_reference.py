"""Reference solutions of the water-drop problem from the numerical solver (paper.make_stepper), on fine grids,
to measure the PINN (and the solver's own everyday settings) against.  Never used for training.

    python pinn/make_reference.py N tol        ->  pinn/ref/ref_N{N}_tol{tol}.npz

Kept: w at TIMES on the points the grid shares with the 128-point grid (N = 128, 255, 509 nest), the full-
resolution line y = 0.5, and the whole grid at FULL_TIMES (as float32).  The run is a chain of steppers with frame spacings 0.001 ... 6 s, each with adaptive steps.
"""
import os, sys, warnings
from time import perf_counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import make_grid
from paper import Diffusivity, make_stepper, dome

SHEET, T = 0.05, 600.0
DROPS = [(0.5, 0.5, 0.1)]
SEGMENTS = [(0.001, 10), (0.01, 9), (0.1, 9), (1.0, 5), (6.0, 99)]           # (frame spacing, frames): ends at 600 s
EARLY = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
TIMES = np.array(EARLY + tuple(6.0 * k for k in range(1, 101)))
FULL_TIMES = (0.01, 0.1, 1.0, 6.0, 30.0, 60.0, 120.0, 300.0, 600.0)


def start(N):
    x, h, X, Y = make_grid(N)
    return np.minimum(sum(dome(X, Y, *d) for d in DROPS), 1.0)


def solve(N, tol, times=TIMES, log=print):
    """w at each of times (which must be frame times of SEGMENTS), shape (len(times), N, N), and the seconds taken."""
    D_w = Diffusivity("LETd")
    f, t, out, steps = {"w": start(N)}, 0.0, {}, 0
    t0 = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for dt, n in SEGMENTS:
            step = make_stepper(N, dt, D_w, SHEET, tol=tol)
            for _ in range(n):
                f = step(f); t += dt
                hit = np.flatnonzero(np.isclose(times, t, rtol=1e-9))
                if hit.size:
                    out[int(hit[0])] = f["w"].numpy().copy()
            steps += step.info["substeps"]
            log(f"  N={N} tol={tol:g}: t = {t:g} s after {perf_counter() - t0:.0f} s, {steps} steps", flush=True)
    return np.array([out[k] for k in range(len(times))]), perf_counter() - t0


if __name__ == "__main__":
    N, tol = int(sys.argv[1]), float(sys.argv[2])
    W, seconds = solve(N, tol)
    s = (N - 1) // 127
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref", f"ref_N{N}_tol{tol:g}.npz"),
                        times=TIMES, w128=W[:, ::s, ::s], line=W[:, :, (N - 1) // 2], x=np.linspace(0, 1, N),
                        full_times=np.array(FULL_TIMES), N=N, tol=tol, seconds=seconds,
                        full=np.array([W[int(np.argmin(np.abs(TIMES - t)))] for t in FULL_TIMES], dtype=np.float32))
    print(f"done N={N} tol={tol:g} in {seconds:.0f} s")
