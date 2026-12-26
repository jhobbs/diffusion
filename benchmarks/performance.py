"""Measures the tables of docs/models.md and writes them into it (between its <!-- table --> marks).  About three minutes.

    python benchmarks/performance.py                  # measure, and update docs/models.md
    python benchmarks/performance.py --print          # only print the tables

Accuracy and orders of convergence come from the cases of convergence.py that have an exact answer.  LETd has none: its
runs give what they cost, whether the water and the dyes are kept, and how much the answer still changes when the grid is refined."""
import datetime, os, platform, re, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convergence
from diffusion import Diffusivity, dome, make_grid, make_sheet, make_stepper, simulate, thickened, pore_diffusivity, total_water
from diffusion.networks import WaterDropPINN

DOC = os.path.join(os.path.dirname(HERE), "docs", "models.md")
CASES = {case.name: case for case in convergence.CASES}
EXACT = {                                   # case -> (what it is, the equation's diffusivity)
    "heat": ("cosine pattern, no-flux edges", "constant"), "gaussian": ("Gaussian", "constant"),
    "dome": ("Barenblatt, into dry paper", "D0 w"), "steep dome": ("Barenblatt, into dry paper", "D0 w²"),
    "dome dye": ("dye carried by the dome, not diffusing", "D0 w"), "dome dyes": ("three dyes, even in the dome", "D0 w"),
    "still dyes": ("three dyes in still, evenly wet paper", "D0 w"), "still dye": ("a dye that also binds, in still paper", "D0 w"),
    "dye dome": ("a dye with D_d ~ its concentration", "none")}
TOL, GRIDS = 1e-4, (65, 129)


def percent(share):
    return f"{100 * share:.2g}%"


def table(head, rows):
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
    return "\n".join([line(head), line(["---"] + ["---:"] * (len(head) - 1))] + [line(row) for row in rows])


def found_orders(name):
    """The orders seen in time and in space (in the average error, at the finest refinement), the worst over the fields."""
    torch.set_num_threads(1)
    case = CASES[name]
    space = min(convergence.last_order(rows, field) for rows in [convergence.space_study(case)] for field in case.expect["space"])
    if case.expect["time"] == "exact":
        return name, "exact", f"{space:.2f}"
    rows = convergence.time_study(case)
    return name, f"{min(convergence.last_order(rows, field) for field in case.expect['time']):.2f}", f"{space:.2f}"


def against_exact(name):
    """Largest and average error on each of GRIDS with adaptive steps, as shares of the answer's peak, and the finest run's seconds."""
    case, out = CASES[name], []
    for N in GRIDS:
        start = time.perf_counter()
        got, info = convergence.run(case, N, case.T, TOL)
        seconds, answer = time.perf_counter() - start, case.exact(N)
        fields = [f for f in answer if f in case.expect["space"]]
        areas = convergence.cell_areas(N)
        off = [convergence.sizes(got[f] - answer[f], areas) for f in fields]
        peaks = [np.abs(answer[f]).max() for f in fields]
        out += [max(e[0] / p for e, p in zip(off, peaks)), max(e[1] / p for e, p in zip(off, peaks))]
    return out, info["substeps"], seconds


def water_drop(N, **options):
    x, h, X, Y = make_grid(N)
    return {"w": dome(X, Y, 0.5, 0.5, 0.1)}, make_stepper(N, 6.0, Diffusivity("LETd"), 0.05, tol=TOL, **options), 600.0


def realistic_ink(N, **options):
    """The dyes of 'mixed drop', which diffuse and bind, here with every coupling on: they share the sites and thicken the water."""
    x, h, X, Y = make_grid(N)
    w, D = dome(X, Y, 0.5, 0.5, 0.1), pore_diffusivity(4.3e-10, 0.7, 0.2)
    dyes = {name: {"D_d": D, "k_a": k, "k_r": 0.2} for name, k in (("blue", 0.035), ("yellow", 0.067), ("red", 0.30))}
    fields = {"w": w, **{n: 0.5 * w for n in dyes}, **{n + " bound": 0 * w for n in dyes}}
    return fields, make_stepper(N, 6.0, thickened(Diffusivity("LETd"), 0.2), 0.05, dyes, tol=TOL, sites=0.6, **options), 600.0


def strip(N):
    """A strip of 1 cm x 5 cm standing 1 cm deep in water, with a dried spot of one dye; N points across it."""
    shape, side = (N, 5 * (N - 1) + 1), (0.01, 0.05)
    x, y, X, Y = make_sheet(shape, side)
    wet, spot = Y <= 0.01 + 1e-9, dome(X, Y, 0.005, 0.02, 0.002)
    fields = {"w": np.where(wet, 1.0, 0.0), "ink": 0 * spot, "ink bound": spot}
    return fields, make_stepper(shape, 6.0, Diffusivity("LETd"), side, {"ink": {"D_d": 2e-10, "k_a": 0.05, "k_r": 0.05}}, tol=1e-3, held=wet), 120.0


def timed(setup, N, **options):
    fields, step, T = setup(N, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = simulate(fields, step, 6.0, T)
    return run, step.info["substeps"]


def drift(run, name):
    """The relative change of a dye's (dissolved and bound) or the water's total over a run."""
    amount = lambda k: total_water(run.frames[name][k]) + (total_water(run.frames[name + " bound"][k]) if name + " bound" in run.frames else 0)
    return abs(amount(-1) / amount(0) - 1)


def letd_rows():
    rows = []
    for title, setup, Ns, field in (("a drop of water, 600 s", water_drop, (65, 129, 257), "w"),
                                    ("a drop of thick ink: 3 dyes, binding, shared sites, 600 s", realistic_ink, (65, 129), "red"),
                                    ("a strip in water, 1 dye, 120 s", strip, (11, 21), "ink")):
        runs = [(N, *timed(setup, N)) for N in Ns]
        for k, (N, run, steps) in enumerate(runs):
            change = "(finest)"
            if k + 1 < len(runs):
                finer = runs[k + 1][1].frames[field][:, ::2, ::2]                # the same frames, at the points both grids have
                off, peak = np.abs(run.frames[field] - finer)[1:], finer[1:].max(axis=(1, 2))
                change = f"{percent((off.max(axis=(1, 2)) / peak).max())} / {percent((off.mean(axis=(1, 2)) / peak).max())}"
            kept = "held" if setup is strip else f"{drift(run, 'w'):.0e}"
            dyes = [n for n in run.frames if n != "w" and not n.endswith(" bound")]
            grid = " x ".join(map(str, run.final["w"].shape))
            rows.append([title, grid, f"{run.elapsed:.1f} s", steps, kept, f"{max(drift(run, n) for n in dyes):.0e}" if dyes else "", change])
    return rows


def device_rows():
    gpu = next((d for d, there in (("xpu", torch.xpu.is_available()), ("cuda", torch.cuda.is_available())) if there), None)
    if gpu:
        timed(water_drop, 33, device=gpu, precision="float32")                  # the first use compiles its kernels
    rows = []
    for N in (129, 257):
        cells = [f"{timed(water_drop, N, **o)[0].elapsed:.1f} s" for o in ({}, {"precision": "float32"})]
        rows.append([f"{N} x {N}", *cells, f"{timed(water_drop, N, device=gpu, precision='float32')[0].elapsed:.1f} s" if gpu else "no GPU"])
    return rows


def network_rows():
    net, times = WaterDropPINN(), np.arange(0, 606, 6.0)
    best = lambda f: min((lambda t: (f(), time.perf_counter() - t)[1])(time.perf_counter()) for _ in range(3))
    M0 = net.frame(257, 0.0)
    lost = max(abs(total_water(net.frame(257, t)) / total_water(M0) - 1) for t in (6.0, 60.0, 300.0, 600.0))
    return [[f"{N} x {N}", f"{1000 * best(lambda: net.frame(N, 600.0)):.0f} ms", f"{best(lambda: net.frames(N, times)):.1f} s", f"{lost:.0e}"] for N in (129, 257)]


def main():
    with ProcessPoolExecutor(5, mp_context=get_context("spawn")) as pool:       # orders first: several at once would spoil the timings
        orders = {name: rest for name, *rest in pool.map(found_orders, EXACT)}
    rows = []
    for name, (what, D) in EXACT.items():
        off, steps, seconds = against_exact(name)
        rows.append([f"{what} (`{name}`)", D, *map(percent, off), *orders[name], steps, f"{seconds:.2f} s"])
    tables = {
        "exact": table(["exact solution (case)", "D_w"] + [f"{kind} error, N = {N}" for N in GRIDS for kind in ("largest", "average")]
                       + ["order in time", "order in space", f"steps, N = {GRIDS[-1]}", f"time, N = {GRIDS[-1]}"], rows),
        "letd": table(["run (LETd)", "grid", "time", "steps", "water drifts by", "dyes drift by", "change on the next grid, largest / average"], letd_rows()),
        "devices": table(["a drop of water, 600 s", "processor, float64", "processor, float32", "GPU, float32"], device_rows()),
        "network": table(["grid", "one frame", "101 frames", "water drifts by"], network_rows()),
        "measured": f"Measured on {datetime.date.today()} on a laptop ({platform.system()}, {os.cpu_count()} logical cores), PyTorch {torch.__version__}."}
    for name, text in tables.items():
        print(f"\n{name}\n{text}")
    if "--print" in sys.argv:
        return
    doc = open(DOC).read()
    for name, text in tables.items():
        doc, n = re.subn(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m: m[1] + text + "\n" + m[2], doc, flags=re.S)
        assert n == 1, f"docs/models.md has no place for the table {name!r}"
    open(DOC, "w").write(doc)
    print(f"\nwrote {DOC}")


if __name__ == "__main__":
    main()
