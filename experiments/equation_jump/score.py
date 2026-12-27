"""Scores a jump against exact solutions of dw/dtau = laplacian(w), and gives the verdict against the targets.

    .venv/bin/python experiments/equation_jump/score.py WEIGHTS [--device xpu]

A jump is anything called as jump(w0, tau), fields (B, N, N) and times (B,), that gives the fields a time tau later.
The scored cases all have exact answers (diffusion.exact): Gaussians while they are clear of the walls, cosine
patterns, sums of cosine patterns, and an evenly wet sheet.  The solver is scored beside the network: for constant D it
is exact in time, so its error is the grid's, which no method on this grid can beat.

Errors are shares of the answer's peak: "largest" at the worst point, "average" over the sheet.  The targets are for
the worst scored case."""
import argparse
import json
import math
import os
import sys
import time
import warnings
from collections import namedtuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import exact, make_grid, make_stepper
from equation_jump import physics
from equation_jump.model import EquationJump

LARGEST, AVERAGE = 0.01, 0.001                        # the targets: the largest and the average error, of the peak
TIMES = (0.0005, 0.002, 0.005, 0.02, 0.05)
ROUNDING = 1e-6                                       # of single precision: an evenly wet sheet has a bound of 0
BOUND_SLACK = 1.02                                    # the bound is a sum over 16 times: allowed to be this much too small
FAMILIES = ("gaussian", "cosine", "sums", "flat")
HERE = os.path.dirname(os.path.abspath(__file__))

Case = namedtuple("Case", "family name start tau answer")


def _sum_of_patterns(seed):
    """Six different cosine patterns with random amplitudes that fall off with their wave numbers and add up to 0.4."""
    rng = np.random.default_rng(seed)
    modes = set()
    while len(modes) < 6:
        k, l = (int(v) for v in rng.integers(0, 9, 2))
        if k + l:
            modes.add((k, l))
    modes = sorted(modes)
    a = np.array([rng.standard_normal() / math.sqrt(1 + k * k + l * l) for k, l in modes])
    return dict(zip(modes, (0.4 * a / np.abs(a).sum()).tolist()))


def cases(N=129):
    """Every scored case: Case(family, name, start, tau, answer), fields (N, N) in float64."""
    x, h, X, Y = make_grid(N)
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    out = []

    def add(family, name, solution, times):
        out.extend(Case(family, f"{name}, tau {tau:g}", solution(0.0), tau, solution(tau)) for tau in times)

    for width in (0.03, 0.05, 0.08):
        for at in ((0.5, 0.5), (0.4, 0.6)):
            wall = min(at[0], 1 - at[0], at[1], 1 - at[1])
            clear = [tau for tau in TIMES[:3] if 4.5 * math.sqrt(width**2 + 2 * tau) <= wall]      # the formula knows no walls
            add("gaussian", f"width {width:g} at {at}", lambda t: exact.gaussian(X, Y, t, 1.0, at, width), clear)
    for modes in ((1, 0), (1, 2), (3, 2), (5, 4)):
        add("cosine", f"modes {modes}", lambda t: exact.cosine(X, Y, t, 1.0, modes), TIMES)
    for seed in range(8):
        amplitudes = _sum_of_patterns(seed)
        add("sums", f"sum {seed}", lambda t: exact.cosines(X, Y, t, 1.0, amplitudes), TIMES)
    add("flat", "0.7 everywhere", lambda t: torch.full((N, N), 0.7, dtype=torch.float64), (0.0005, 0.005, 0.05))
    return out


def solver_jump(w0, tau):
    """The solver as a jump: one step per field, which is exact in time for constant D."""
    N = w0.shape[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.stack([make_stepper(N, float(t), lambda w: 1.0 + 0 * w)({"w": w})["w"] for w, t in zip(w0, tau)])


def score(jump, N=129, bound=None):
    """One row per case: family, name, tau; largest and average (errors as shares of the answer's peak); rms (absolute);
    lowest and highest (of the jump's answer); and bound, if a bound(w0, tau) is given."""
    cs = cases(N)
    home = lambda v: torch.as_tensor(v).detach().to("cpu", torch.float64)
    rows = []
    for k in range(0, len(cs), 25):
        some = cs[k:k + 25]
        w0, tau = torch.stack([c.start for c in some]), torch.tensor([c.tau for c in some], dtype=torch.float64)
        got = home(jump(w0, tau))
        bounds = home(bound(w0, tau)) if bound else None
        for i, c in enumerate(some):
            off, peak = got[i] - c.answer, float(c.answer.abs().max())
            row = {"family": c.family, "name": c.name, "tau": c.tau, "largest": float(off.abs().max()) / peak,
                   "average": float(physics.rms(off.abs().sqrt()[None])**2) / peak, "rms": float(physics.rms(off[None])),
                   "lowest": float(got[i].min()), "highest": float(got[i].max())}
            if bound:
                row["bound"] = float(bounds[i])
            rows.append(row)
    return rows


def verdict(rows, solver_rows=None):
    """The worst largest and average error, whether the bound held everywhere (None if there is nothing to test it
    with), and whether the targets are met.  The bound is on the error against the grid's exact answer, and the solver's
    error is the grid's own, so the test is  rms <= 1.02 (bound + the solver's rms): 2% for the bound's sampling in time
    (16 points; measured on a trained network, that sum is within 1% of one with 256 points), and 1e-6 for rounding."""
    largest, average = max(r["largest"] for r in rows), max(r["average"] for r in rows)
    holds = None
    if solver_rows is not None and all("bound" in r for r in rows):
        holds = all(r["rms"] <= BOUND_SLACK * (r["bound"] + s["rms"]) + ROUNDING for r, s in zip(rows, solver_rows))
    return {"largest": largest, "average": average, "bound_holds": holds,
            "met": largest <= LARGEST and average <= AVERAGE and holds is not False}


def _seconds(f, repeats=3):
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter(); f(); best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser(description="Score the equation jump against exact solutions.")
    parser.add_argument("weights")
    parser.add_argument("--device", default="xpu")
    a = parser.parse_args()
    op = EquationJump.load(a.weights, a.device)
    N = op.N
    solver = score(solver_jump, N)
    network = score(op, N, bound=op.bound)
    nothing = verdict(score(lambda w0, tau: w0, N))
    v = verdict(network, solver)
    worst = lambda rows, family, key: max((r[key] for r in rows if r["family"] == family), default=float("nan"))
    print(f"{'':10s} {'network: largest':>17s} {'average':>9s} {'solver: largest':>17s} {'average':>9s} {'bound / error':>16s}")
    for family in FAMILIES:
        ratios = [r["bound"] / r["rms"] for r in network if r["family"] == family and r["rms"] > 0]
        print(f"{family:10s} {worst(network, family, 'largest'):17.3%} {worst(network, family, 'average'):9.4%} "
              f"{worst(solver, family, 'largest'):17.3%} {worst(solver, family, 'average'):9.4%} "
              f"{min(ratios, default=float('nan')):7.1f} to {max(ratios, default=float('nan')):.1f}")
    hardest = max(network, key=lambda r: r["largest"])
    dry = float(op(torch.zeros(N, N), physics.TAU_MAX).abs().max())
    one = cases(N)[0].start
    seconds = {"network": _seconds(lambda: op(one, 0.002).cpu()), "solver": _seconds(lambda: solver_jump(one[None], [0.002]))}
    print(f"worst case: {hardest['family']}, {hardest['name']}: largest {hardest['largest']:.3%}")
    print(f"values from {min(r['lowest'] for r in network):.4f} to {max(r['highest'] for r in network):.4f}; "
          f"a dry sheet after tau = {physics.TAU_MAX:g}: at most {dry:.1e}")
    print(f"a jump that does nothing: largest {nothing['largest']:.1%}, average {nothing['average']:.2%}")
    print(f"one jump: network {1000 * seconds['network']:.0f} ms on {a.device}, solver {1000 * seconds['solver']:.0f} ms")
    print(f"verdict: largest {v['largest']:.3%} (target {LARGEST:.0%}), average {v['average']:.4%} (target {AVERAGE:.1%}), "
          f"bound holds: {v['bound_holds']}, targets met: {v['met']}")
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump({"weights": a.weights, "device": a.device, "verdict": v, "nothing": nothing, "dry": dry, "seconds": seconds,
                   "network": network, "solver": solver}, f, indent=1)


if __name__ == "__main__":
    main()
