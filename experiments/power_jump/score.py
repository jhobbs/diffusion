"""Scores a jump for D = D0 w^p against exact solutions, and gives the verdict against the targets.

    .venv/bin/python experiments/power_jump/score.py WEIGHTS [--device xpu] [--unseen SEED]

The exact cases (diffusion.exact), all while clear of the walls: drops, stripes, pairs of drops until they touch (dry
paper between them keeps them apart, so their sum is exact), and evenly wet sheets.  None has water reaching a wall or
drops merging.  The solver is scored beside the network.  Errors are shares of the answer's peak.  --unseen scores
random cases drawn with the seed given; a seed whose scores have led to a change is used up."""
import argparse
import json
import math
import os
import sys
import warnings
from collections import namedtuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion import exact, make_grid, make_stepper
from power_jump import physics
from power_jump.model import PowerJump

LARGEST, AVERAGE = 0.03, 0.002                        # the targets, of the peak; for p > 1 only the average is judged
BOUND_SLACK, ROUNDING = 1.02, 1e-6                    # as in equation_jump/score.py
TIMES = (0.0005, 0.002, 0.005, 0.02, 0.05)
FAMILIES = ("drop", "stripe", "pair", "flat")
STEP = 1e-4                                           # the solver's: a quarter of it changes no error's third digit
HERE = os.path.dirname(os.path.abspath(__file__))

Case = namedtuple("Case", "family name start tau answer")


def _reach(kind, tau, p, radius, peak):
    """How far from its middle a drop or a stripe reaches at tau."""
    n = 1 if kind == "stripe" else 2
    age = p * radius**2 / (2 * (n * p + 2) * peak**p)
    return radius * (1 + tau / age)**(1 / (n * p + 2))


def _drop(X, Y, p, at, radius, peak, tau):
    return exact.barenblatt(X, Y, tau, p, 1.0, at, radius, peak)


def _collect(some, p, N):
    """Cases from (family, parameters, times), leaving out the times at which the solution is no longer exact."""
    x, h, X, Y = make_grid(N)
    X, Y = torch.as_tensor(X), torch.as_tensor(Y)
    out = []
    for family, given, times in some:
        for tau in times:
            if family == "flat":
                f, clear = (lambda t: torch.full((N, N), given, dtype=torch.float64)), True
            elif family == "stripe":
                at, radius, peak = given
                f = lambda t: exact.stripe(X, t, p, 1.0, at, radius, peak)
                clear = min(at, 1 - at) >= _reach("stripe", tau, p, radius, peak) + 2 * h
            else:
                reaches = [_reach("drop", tau, p, radius, peak) for at, radius, peak in given]
                f = lambda t: sum(_drop(X, Y, p, *one, t) for one in given)
                clear = all(min(*at, 1 - at[0], 1 - at[1]) >= r + 2 * h for (at, _, _), r in zip(given, reaches))
                if family == "pair":
                    clear = clear and math.dist(given[0][0], given[1][0]) >= sum(reaches) + 2 * h
            if clear:
                out.append(Case(family, f"{given}, tau {tau:.3g}", f(0.0), tau, f(tau)))
    return out


def cases(p, N=129):
    some = [("drop", [(at, r, peak)], TIMES) for r in (0.1, 0.15, 0.2) for peak in (1.0, 0.5) for at in ((0.5, 0.5), (0.4, 0.6))]
    some += [("stripe", (at, r, peak), TIMES) for r in (0.1, 0.15, 0.2) for peak in (1.0, 0.5) for at in (0.5, 0.4)]
    some += [("pair", pair, TIMES) for pair in ([((0.27, 0.3), 0.12, 1.0), ((0.73, 0.7), 0.12, 0.6)],
                                                [((0.3, 0.5), 0.1, 0.8), ((0.7, 0.5), 0.15, 0.4)],
                                                [((0.25, 0.7), 0.08, 1.0), ((0.65, 0.35), 0.18, 0.7)])]
    some += [("flat", level, (0.0005, 0.005, 0.05)) for level in (0.3, 0.7)]
    return _collect(some, p, N)


def unseen(p, N=129, each=40, seed=2027):
    """`each` random drops, stripes and pairs, every one at a random time."""
    rng = np.random.default_rng(seed)
    some_drop = lambda: ((float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8))), float(rng.uniform(0.07, 0.25)), float(rng.uniform(0.3, 1.0)))
    out = []
    for family in ("drop", "stripe", "pair"):
        found = []
        while len(found) < each:
            given = {"drop": lambda: [some_drop()], "pair": lambda: [some_drop(), some_drop()],
                     "stripe": lambda: (float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.07, 0.25)), float(rng.uniform(0.3, 1.0)))}[family]()
            found += _collect([(family, given, [float(np.exp(rng.uniform(math.log(2e-4), math.log(0.05))))])], p, N)
        out += found
    return out


def solver_jump(w0, tau, p):
    """The solver as a jump, in steps of about STEP.  Neighbouring fields that start alike share their run."""
    N, out, before, now = w0.shape[-1], [], None, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for start, end in zip(w0, tau.tolist()):
            if before is None or not torch.equal(start, before) or end < now:
                w, now, before = start, 0.0, start
            steps = max(1, math.ceil((end - now) / STEP - 1e-6))
            if end > now:
                step = make_stepper(N, (end - now) / steps, lambda w: w.clamp(min=0)**p)
                for _ in range(steps):
                    w = step({"w": w})["w"]
            now = end
            out.append(w)
    return torch.stack(out)


def score(jump, p, N=129, bound=None, some=None):
    """One row per case, as equation_jump/score.py gives them, with "error" (the average error, absolute) for the bound."""
    cs = cases(p, N) if some is None else some
    home = lambda v: torch.as_tensor(v).detach().to("cpu", torch.float64)
    rows = []
    for k in range(0, len(cs), 25):
        part = cs[k:k + 25]
        w0, tau = torch.stack([c.start for c in part]), torch.tensor([c.tau for c in part], dtype=torch.float64)
        got, bounds = home(jump(w0, tau)), home(bound(w0, tau)) if bound else None
        for i, c in enumerate(part):
            off, peak = got[i] - c.answer, float(c.answer.max())
            error = float(physics.average(off[None]))
            row = {"family": c.family, "name": c.name, "tau": c.tau, "largest": float(off.abs().max()) / peak, "average": error / peak,
                   "error": error, "lowest": float(got[i].min()), "highest": float(got[i].max())}
            if bound:
                row["bound"] = float(bounds[i])
            rows.append(row)
    return rows


def verdict(rows, p, solver_rows=None):
    """The worst errors, whether the bound held in every case (None without bounds), and whether the targets are met."""
    largest, average = max(r["largest"] for r in rows), max(r["average"] for r in rows)
    holds = None
    if solver_rows is not None and all("bound" in r for r in rows):
        if [r["name"] for r in rows] != [s["name"] for s in solver_rows]:
            raise ValueError("the solver's rows are for other cases")
        holds = all(r["error"] <= BOUND_SLACK * (r["bound"] + s["error"]) + ROUNDING for r, s in zip(rows, solver_rows))
    return {"largest": largest, "average": average, "bound_holds": holds,
            "met": average <= AVERAGE and (p > 1 or largest <= LARGEST) and holds is not False}


def main():
    parser = argparse.ArgumentParser(description="Score the power-law jump against exact solutions.")
    parser.add_argument("weights")
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--unseen", type=int, metavar="SEED", help="score random cases drawn with this seed instead")
    a = parser.parse_args()
    op = PowerJump.load(a.weights, a.device)
    p, N = op.p, op.N
    some = cases(p, N) if a.unseen is None else unseen(p, N, seed=a.unseen)
    solver = score(lambda w0, tau: solver_jump(w0, tau, p), p, N, some=some)
    network = score(op, p, N, bound=op.bound, some=some)
    v = verdict(network, p, solver)
    print(f"p = {p:g}, {len(some)} {'scored' if a.unseen is None else 'unseen'} cases; worst largest / average error, network then solver:")
    for family in FAMILIES:
        worst = lambda rows, key: max((r[key] for r in rows if r["family"] == family), default=float("nan"))
        print(f"{family:8s} {worst(network, 'largest'):8.2%} / {worst(network, 'average'):7.3%}    {worst(solver, 'largest'):8.2%} / {worst(solver, 'average'):7.3%}")
    for tau in sorted({r["tau"] for r in network}) if a.unseen is None else ():
        now = [r for r in network if r["tau"] == tau]
        print(f"tau {tau:<7g} {max(r['largest'] for r in now):8.2%} / {max(r['average'] for r in now):7.3%}")
    ratios = [r["bound"] / r["error"] for r in network if r["family"] != "flat"]
    print(f"bound / error: {min(ratios):.1f} to {max(ratios):.1f}; values from {min(r['lowest'] for r in network):.4f} to {max(r['highest'] for r in network):.4f}")
    print("verdict:", v)
    with open(os.path.join(HERE, f"results_p{p:g}{'' if a.unseen is None else f'_unseen{a.unseen}'}.json"), "w") as f:
        json.dump({"weights": a.weights, "verdict": v, "network": network, "solver": solver}, f, indent=1)


if __name__ == "__main__":
    main()
