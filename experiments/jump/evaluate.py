"""Score every method in the same way, against the solver.

    .venv/bin/python experiments/jump/evaluate.py val                      all methods on the validation runs
    .venv/bin/python experiments/jump/evaluate.py test --final             on the test runs (ood: the unusual fields)
    .venv/bin/python experiments/jump/evaluate.py timing                   seconds per jump, on the CPU and the GPU
    .venv/bin/python experiments/jump/evaluate.py verdict                  the criteria C1 to C4 of the plan, from the files above

Results go to experiments/jump/results/.  The test and ood runs are for the end, once: they are refused without --final, and
every look at them is recorded in experiments/jump/results/final_runs.log."""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common, data, metrics
from jump.dmd import DMD, LinearMap
from jump.linear import LinearJump
from jump.model import JumpOperator
from jump.pod import R_VALUES, PODBasis, PODProjection
from jump.solver import SolverJump

RESULTS, FITTED, WEIGHTS = "experiments/jump/results", "experiments/jump/fitted", "experiments/jump/jump_net.pt"
OFF_GRID = (9.0, 45.0, 100.0, 450.0)                  # s: jumps between the stored frames
SPLITS_IN_TWO = ((6.0, 6.0), (60.0, 60.0), (300.0, 300.0), (6.0, 594.0))
BATCH = 50


def _open(split, data_dir, final):
    if split in ("test", "ood"):
        if not final:
            raise ValueError(f"the {split} runs are opened once, at the end: pass final=True (--final) if this is it")
        os.makedirs(RESULTS, exist_ok=True)
        weights = "none"
        if os.path.exists(WEIGHTS):
            with open(WEIGHTS, "rb") as f:
                weights = hashlib.sha256(f.read()).hexdigest()[:16]
        with open(os.path.join(RESULTS, "final_runs.log"), "a") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {split}  weights {weights}\n")
    return data.load(split, data_dir)[0]


def _answers(method, w0, dt):
    return torch.cat([method(w, dt).to("cpu", torch.float64) for w in w0.split(BATCH)])


def _score(method, w0, dt, true):
    """The summary of a method's errors, or None if it does not do jumps of this length."""
    try:
        guess = _answers(method, true if getattr(method, "oracle", False) else w0, dt)
    except ValueError:
        return None
    return metrics.summarise(metrics.rows(metrics.errors(guess, true, start=w0)))


def evaluate(methods, split, data_dir="experiments/jump/data", final=False, off_grid=False):
    """{method: {case: {measure: {"median", "p95", "worst"}}}}.  A case is where the jump starts and how long it is."""
    frames = _open(split, data_dir, final)
    at = lambda k: torch.tensor(np.array(frames[:, k]), dtype=torch.float64)
    cases = [(0, m) for m in common.EVAL_STEPS] + list(common.MID_CASES)
    out = {method.name: {} for method in methods}
    for a, m in cases:
        w0, true, dt = at(a), at(a + m), m * common.DT
        label = f"from {a * common.DT:g}{' s' if a else ''}, {dt:g} s"
        for method in methods:
            out[method.name][label] = _score(method, w0, dt, true)
    if off_grid:
        w0, truth = at(0), SolverJump(workers=6)
        for dt in OFF_GRID:
            true = truth(w0, dt)
            for method in methods:
                out[method.name][f"from 0, {dt:g} s"] = _score(method, w0, dt, true)
    return out


def consistency(op, split, data_dir="experiments/jump/data", final=False):
    """Does the method agree with itself?  The largest difference between a jump and the same jump in two parts, and the
    error at 600 s after a hundred jumps of 6 s beside that of a single one."""
    frames = _open(split, data_dir, final)
    w0, true = (torch.tensor(np.array(frames[:, k]), dtype=torch.float64) for k in (0, 100))
    largest = lambda a, b: metrics.summarise(metrics.rows({"max": (a - b).abs().amax(dim=(1, 2))}))["max"]
    out = {}
    for a, b in SPLITS_IN_TWO:
        out[f"{a:g} + {b:g} s against {a + b:g} s"] = largest(_answers(op, _answers(op, w0, a), b), _answers(op, w0, a + b))
    w = w0
    for _ in range(100):
        w = _answers(op, w, common.DT)
    out["error at 600 s, 100 jumps of 6 s"] = largest(w, true)
    out["error at 600 s, one jump"] = largest(_answers(op, w0, common.T_MAX), true)
    return out


def _seconds(method, w0, dt, repeats=5):
    """The best of five, the first call (which compiles, on a GPU) not counted.  Includes finishing on the GPU."""
    def once():
        t0 = time.perf_counter()
        method(w0, dt)
        if w0.device.type == "xpu":
            torch.xpu.synchronize()
        return time.perf_counter() - t0
    once()
    return min(once() for _ in range(repeats))


def timing(methods, device):
    """{method: {"6 s, 1 field": seconds, ..., "600 s, 256 fields": seconds}}.  The solver does one field at a time: its
    256 fields are 32 times the time of 8, and say so."""
    fields = torch.tensor(np.array(data.load("val")[0][:, 0]))
    fields = fields.repeat(3, 1, 1)[:256].to(device)
    out = {}
    for method in methods:
        row = {}
        for dt in (6.0, 60.0, 600.0):
            row[f"{dt:g} s, 1 field"] = _seconds(method, fields[:1], dt)
            if isinstance(method, SolverJump):
                row[f"{dt:g} s, 256 fields (32 x the time of 8)"] = 32 * _seconds(method, fields[:8], dt, repeats=1)
            else:
                row[f"{dt:g} s, 256 fields"] = _seconds(method, fields, dt)
        out[method.name] = row
    return out


# --- the script ---------------------------------------------------------------------------------------------------

def fitted_methods():
    """The non-neural constant-cost methods, and the bounds on them."""
    at = lambda name: os.path.join(FITTED, name)
    basis = PODBasis.load(at("pod_w.pt"))
    return ([LinearJump.load(at(f)) for f in ("linear_one.pt", "linear_table.pt")]
            + [DMD.load(at(f"dmd_{r}.pt")) for r in (64, 256, 1024)] + [DMD.load(at(f"edmd_{r}.pt")) for r in (256, 1024)]
            + [LinearMap.load(at(f"linear_map_{r}.pt")) for r in (256, 1024)] + [PODProjection(basis, r) for r in R_VALUES])


def solvers(**options):
    return [SolverJump(**options), SolverJump(tol=1e-3, **options), SolverJump(n=64, tol=1e-3, **options)]


def _write(name, content):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(content, f, indent=1)


def _read(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def show(results, measure="max", which="median"):
    """Print one number per method and case as a table."""
    cases = list(next(iter(results.values())))
    print(f"\n{measure}, {which}\n{'':40s}" + "".join(f"{c.replace('from ', ''):>14s}" for c in cases))
    for name, row in results.items():
        print(f"{name:40s}" + "".join(f"{row[c][measure][which]:14.2e}" if row[c] else f"{'-':>14s}" for c in cases))


def verdict():
    """The plan's criteria C1 to C4, from test.json and timing.json, each with the numbers it was decided on."""
    test, times = _read("test.json"), _read("timing.json")
    net, solver = JumpOperator.name, SolverJump().name
    jumps = [f"from 0, {m * common.DT:g} s" for m in common.EVAL_STEPS]
    scores, own = test["methods"], test["methods"][net]
    rivals = [n for n in scores if n.startswith(("linear, ", "DMD", "extended DMD"))]
    median, p95 = ({c: own[c]["max"][k] for c in jumps} for k in ("median", "p95"))
    best = {c: min((scores[n][c]["max"]["median"], n) for n in rivals) for c in jumps}
    of_solver = {d: times[d][solver] for d in times}
    many = min(t["600 s, 256 fields (32 x the time of 8)"] for t in of_solver.values()) / times["xpu"][net]["600 s, 256 fields"]
    one = {"network, CPU": times["cpu"][net]["600 s, 1 field"], "solver": min(t["600 s, 1 field"] for t in of_solver.values())}
    kept = max(row["water"]["worst"] for row in own.values())
    above = {c: row["above"]["p95"] for c, row in own.items()}
    defect = test["consistency"]["300 + 300 s against 600 s"]["median"]
    return {
        "C1 accuracy": {"met": all(v <= 1e-2 for v in median.values()) and all(v <= 3e-2 for v in p95.values()), "median": median, "p95": p95},
        "C2 beats classical constant-cost methods": {"met": all(median[c] <= best[c][0] / 3 for c in jumps),
                                                     "network": median, "best of the others": best},
        "C3 speed": {"met": many >= 20 and one["network, CPU"] < one["solver"], "times faster, 256 fields, 600 s": many, "one field, seconds": one},
        "C4 physics": {"met": kept <= 1e-5 and max(above.values()) <= 1e-3 and defect <= 2 * median[jumps[-1]],
                       "water, worst": kept, "above the start's maximum, p95": above, "semigroup defect, median": defect,
                       "allowed defect": 2 * median[jumps[-1]]},
    }


def main():
    parser = argparse.ArgumentParser(description="Score the jump methods.")
    parser.add_argument("what", choices=["val", "test", "ood", "timing", "verdict"])
    parser.add_argument("--final", action="store_true")
    options = parser.parse_args()
    gpu = "xpu" if torch.xpu.is_available() else "cpu"
    if options.what == "verdict":
        out = verdict()
        _write("verdict.json", out)
        print(json.dumps(out, indent=1))
    elif options.what == "timing":
        print("load:", os.getloadavg())
        out = {"cpu": timing([JumpOperator.load(WEIGHTS)] + fitted_methods() + solvers(), "cpu")}
        if gpu != "cpu":
            out[gpu] = timing([JumpOperator.load(WEIGHTS, gpu), SolverJump(device=gpu, precision="float32")], gpu)
        _write("timing.json", out)
        for device, rows in out.items():
            for name, row in rows.items():
                print(f"{device}  {name:40s}" + "  ".join(f"{k}: {v:.3g} s" for k, v in row.items()))
    else:
        op = JumpOperator.load(WEIGHTS, gpu)
        out = {"methods": evaluate([op] + fitted_methods() + solvers(workers=6), options.what, final=options.final, off_grid=True),
               "consistency": consistency(op, options.what, final=options.final)}
        _write(f"{options.what}.json", out)
        for measure, which in (("max", "median"), ("max", "p95"), ("mean", "median"), ("edge", "median"), ("above", "p95")):
            show(out["methods"], measure, which)
        print(json.dumps(out["consistency"], indent=1))


if __name__ == "__main__":
    main()
