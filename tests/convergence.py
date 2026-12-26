"""Convergence cases for paper.py: a ladder from problems with exact answers up to the three-dyes run.

    python tests/convergence.py                 # the tables for every case
    python tests/convergence.py barenblatt      # only the cases whose names contain a word
    python tests/convergence.py --more          # one refinement further in dt and in N (slower)
    python tests/convergence.py drops --path=2  # refine dt along with the grid, dt ~ h^2 (also 1, 3, ...)

Each Case says what to solve, what the answer is if one is known, and which orders the solver is expected to
reach; tests/test_convergence.py checks those.  To add a case, append one to CASES.

Time: the solutions with dt and dt/2 are compared on one grid (no reference run needed): for a method of order p
that difference shrinks by 2^p per halving.  Space: the error against the exact answer when there is one, else
the difference between grids N and 2N - 1 (which share points), compared at the points of the coarsest grid.
Errors are absolute (every field here is of size 1): "max" is the largest, "L1" the average over the sheet.
Adaptive steps (make_stepper's tol): the solutions with tol and tol / 4 are compared.  The error should fall in
proportion to tol while the number of steps only doubles, so that change should shrink 4-fold per row: "order 2".
Each time table also gives mu = D_max dt / h^2, the step measured in units of the fastest time scale on the grid:
the step is stable for any mu, but a nonlinear problem only shows its full order once mu is small enough.

The six analytical benchmarks we settled on, and what there is to test against them now:
  1. isotropic diffusion, a Gaussian           case "gaussian" (and "heat", which also tests the no-flux edges)
  2. anisotropic diffusion, a slanted Gaussian NOT YET: the solver's diffusivity is one number per point, not a tensor
  3. water into dry paper, Barenblatt          cases "dome" (D ~ w) and "steep dome" (D ~ w^2)
  4. Barenblatt water with proportional dyes   case "dome dyes" ("dome dye" has an uneven dye that does not diffuse)
  5. dyes in evenly wet paper, Gaussians       case "still dyes"
  6. manufactured solutions                    NOT YET: the solver has no forcing term
The formulas of 1 to 5 are for a sheet without edges: these cases stop before anything noticeable reaches one.
The jump network (jump/) is NOT YET tested on any of them: it was trained with the LETd D(w) only, for which none
of these are solutions.  It needs training on a constant D (1) or D0 w^p (3), or a forcing term (6), first.
"""
import inspect, os, sys, warnings
from dataclasses import dataclass, field
import numpy as np
import torch
from scipy.linalg import expm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import make_grid
from paper import Diffusivity, make_stepper
import paper


def cell_areas(N):
    """paper.cell_areas as an array, to weigh differences between runs with."""
    return paper.cell_areas(N).numpy()


@dataclass
class Case:
    name: str
    about: str                       # one line: what it shows
    start: callable                  # start(N) -> the fields at t = 0
    D_w: callable                    # the water's diffusivity
    T: float                         # compare at this time
    N_time: int                      # grid for the time study
    dts: tuple                       # its time steps, each half the one before
    Ns: tuple = ()                   # grids for the space study, each 2N - 1 of the one before (none: no space study)
    dt_space: float = None           # its time step, small enough for the time error not to matter
    sheet: float = 1.0
    dyes: dict = None
    sites: float = None              # make_stepper's sites and cross: couplings between the species
    cross: dict = None
    exact: callable = None           # exact(N) -> {field: the PDE's solution at t = T on the grid}
    measure: callable = None         # measure(fields) -> {name: array}, what is compared (default: every field)
    expect: dict = field(default_factory=dict)
    tols: tuple = (4e-3, 1e-3, 2.5e-4, 6.25e-5)      # for the adaptive study (on the grid N_time), each a quarter of the last
    # expect = {"time": {name: p}, "space": {name: p}, "tol": {name: p}}: the order seen in L1 at the finest
    # refinement must be >= p.  "time": "exact" instead: the step is exact in time, so different dt agree to rounding.


def run(case, N, dt, tol=None):
    """(the case's fields at t = T, the stepper's info), on N x N points with time step dt, or with adaptive steps
    of at most dt if there is a tol."""
    steps = int(round(case.T / dt))
    assert abs(steps * dt - case.T) < 1e-9 * case.T, f"{case.name}: T = {case.T} is not a whole number of steps of {dt}"
    step = make_stepper(N, dt, case.D_w, case.sheet, case.dyes, tol=tol, sites=case.sites, cross=case.cross)
    fields = {name: np.array(value, dtype=float) for name, value in case.start(N).items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(steps):
            fields = step(fields)
    return {name: value.numpy() for name, value in fields.items()}, step.info


def solve(case, N, dt, tol=None):
    """The case's fields at t = T."""
    return run(case, N, dt, tol)[0]


def measured(case, fields):
    return case.measure(fields) if case.measure else fields


def sizes(diff, areas):
    """(max, L1) of a difference on the grid."""
    return np.abs(diff).max(), np.sum(areas * np.abs(diff)) / np.sum(areas)


def orders(errors):
    """Observed orders log2(E_k / E_{k+1}) of a sequence of errors, each from half the dt (or h) of the one before."""
    e = np.asarray(errors, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(e[:-1] / e[1:])


def time_study(case, more=0):
    """Rows (label, {name: (max, L1)}): the change in the solution each time dt is halved, on the grid N_time."""
    dts = list(case.dts) + [case.dts[-1] / 2**k for k in range(1, more + 1)]
    A = cell_areas(case.N_time)
    runs = [measured(case, solve(case, case.N_time, dt)) for dt in dts]
    return [(f"dt {dts[k]:g} -> {dts[k + 1]:g}", {name: sizes(runs[k][name] - runs[k + 1][name], A) for name in runs[k]})
            for k in range(len(dts) - 1)]


def tol_study(case, more=0):
    """Rows (label, {name: (max, L1)}): the change in the solution each time tol is quartered, with adaptive steps
    (free to be as long as T) on the grid N_time.  The label gives the number of steps each run took."""
    tols = list(case.tols) + [case.tols[-1] / 4**k for k in range(1, more + 1)]
    A = cell_areas(case.N_time)
    runs = [run(case, case.N_time, case.T, tol) for tol in tols]
    found = [measured(case, fields) for fields, _ in runs]
    return [(f"tol {tols[k]:.3g} -> {tols[k + 1]:.3g} ({runs[k][1]['substeps']} -> {runs[k + 1][1]['substeps']} steps)",
             {name: sizes(found[k][name] - found[k + 1][name], A) for name in found[k]}) for k in range(len(tols) - 1)]


def stiffness(case, N, dt):
    """mu = D_max dt / h^2 at the start: how many of the grid's fastest time scales one step spans."""
    start = case.start(N)
    w = start["w"]
    if len(inspect.signature(case.D_w).parameters) > 1:  # a D_w that depends on the dyes wants their concentrations
        c = {name: torch.from_numpy(np.divide(start[name], w, out=np.zeros_like(w), where=w > 0)) for name in case.dyes}
        D = case.D_w(torch.from_numpy(w), c)             # (the solver gives a diffusivity tensors, so this does too)
    else:
        D = case.D_w(torch.from_numpy(w))
    return float(D.max()) * dt / (case.sheet / (N - 1))**2


def space_study(case, more=0, path=0):
    """Rows (label, {name: (max, L1)}): the error against the exact answer on each grid, or with no exact answer
    the change from each grid to the next finer one, at the points of the coarsest grid.
    path = k refines the time step with the grid, dt ~ h^k, starting from dt_space on the coarsest grid."""
    Ns = list(case.Ns)
    for _ in range(more):
        Ns.append(2 * Ns[-1] - 1)
    runs = [measured(case, solve(case, N, case.dt_space * ((Ns[0] - 1) / (N - 1))**path)) for N in Ns]
    if case.exact:
        return [(f"N {N} vs exact", {name: sizes(run[name] - answer[name], cell_areas(N)) for name in answer})
                for N, run in zip(Ns, runs) for answer in [measured(case, case.exact(N))]]
    A = cell_areas(Ns[0])
    on_coarsest = [{name: value[::(N - 1) // (Ns[0] - 1), ::(N - 1) // (Ns[0] - 1)] for name, value in run.items()}
                   for N, run in zip(Ns, runs)]
    return [(f"N {Ns[k]} -> {Ns[k + 1]}", {name: sizes(on_coarsest[k][name] - on_coarsest[k + 1][name], A) for name in on_coarsest[k]})
            for k in range(len(Ns) - 1)]


def last_order(rows, name, norm="L1"):
    """The observed order of `name` over the last two rows of a study."""
    i = {"max": 0, "L1": 1}[norm]
    return orders([row[1][name][i] for row in rows])[-1]


def show(title, rows):
    print(f"  {title}")
    names = list(rows[0][1])
    width = max(len(label) for label, _ in rows)
    for k, (label, errs) in enumerate(rows):
        line = f"    {label:<{width}}"
        for name in names:
            line += f" | {name}: max {errs[name][0]:.2e} L1 {errs[name][1]:.2e}"
            if k and min(rows[k - 1][1][name]) > 1e-13:           # no order for differences that are only rounding
                p = [orders([rows[k - 1][1][name][i], errs[name][i]])[0] for i in (0, 1)]
                line += f" (order {p[0]:5.2f} / {p[1]:5.2f})"
        print(line, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# The cases, simplest first.  Unit square with D of size 0.01 unless they say otherwise.

def _mode(N):                                           # an eigenfunction of the Laplacian with no-flux edges
    x, h, X, Y = make_grid(N)
    return np.cos(np.pi * X) * np.cos(2 * np.pi * Y)

MODE_RATE = 5 * np.pi**2                                # -Laplacian of _mode / _mode


# 1. Linear heat equation: the step is the exact exponential, so only the grid's error is left.
HEAT_D = 0.01
heat = Case(
    name="heat", about="constant D: exact in time, second order in space",
    start=lambda N: {"w": 0.5 + 0.3 * _mode(N)},
    D_w=lambda w: HEAT_D + 0 * w, T=5.0,
    exact=lambda N: {"w": 0.5 + 0.3 * np.exp(-HEAT_D * MODE_RATE * 5.0) * _mode(N)},
    N_time=17, dts=(2.5, 1.25, 0.625), Ns=(9, 17, 33, 65), dt_space=1.0,
    expect={"time": "exact", "space": {"w": 1.9}})


# 2. Still, evenly wet paper: the dye only diffuses and binds, a linear problem with an exact answer.
STILL = dict(w=0.6, D_d=0.01, k_a=0.3, k_r=0.1, T=5.0)

def _still_exact(N):
    p = STILL
    amount = lambda rate: expm(p["T"] * np.array([[-rate - p["k_a"], p["k_r"]], [p["k_a"], -p["k_r"]]])) @ [1.0, 0.0]
    flat, wavy = amount(0.0), amount(p["D_d"] * MODE_RATE)       # (dissolved, bound) per unit of each at t = 0
    m = _mode(N)
    return {"w": p["w"] + 0 * m, "ink": p["w"] * (0.5 * flat[0] + 0.3 * wavy[0] * m),
            "ink bound": p["w"] * (0.5 * flat[1] + 0.3 * wavy[1] * m)}

still_dye = Case(
    name="still dye", about="no flow: dye diffuses and binds; exact in time, second order in space",
    start=lambda N: {"w": STILL["w"] + 0 * _mode(N), "ink": STILL["w"] * (0.5 + 0.3 * _mode(N)), "ink bound": 0 * _mode(N)},
    D_w=lambda w: 0.01 * w, T=STILL["T"], dyes={"ink": {k: STILL[k] for k in ("D_d", "k_a", "k_r")}},
    exact=_still_exact,
    N_time=17, dts=(2.5, 1.25, 0.625), Ns=(9, 17, 33, 65), dt_space=1.0,
    expect={"time": "exact", "space": {"ink": 1.9, "ink bound": 1.9}})


# 3. Nonlinear water, smooth and nowhere dry: the integrator's own order shows.
def _smooth_start(N):
    x, h, X, Y = make_grid(N)
    w = 0.2 + 0.5 * np.exp(-((X - .5)**2 + (Y - .5)**2) / (2 * 0.1**2))
    return {"w": w, "ink": w * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.1)), "ink bound": 0 * w, "even": 0.3 * w}

power = lambda w: 0.01 * w.clamp(min=0)               # D_w = 0.01 w

smooth_water = Case(
    name="smooth water", about="D = 0.01 w, a bump on wet paper: second order in time and in space",
    start=lambda N: {"w": _smooth_start(N)["w"]}, D_w=power, T=20.0,
    N_time=33, dts=(0.5, 0.25, 0.125, 0.0625, 0.03125), Ns=(17, 33, 65, 129), dt_space=0.125,
    expect={"time": {"w": 1.85}, "space": {"w": 1.9}, "tol": {"w": 1.4}})


# 4. The same water carrying a dye that also diffuses and binds.
smooth_dye = Case(
    name="smooth dye", about="dye carried by smooth water, diffusing and binding: second order in time and in space",
    start=lambda N: {k: v for k, v in _smooth_start(N).items() if k != "even"}, D_w=power, T=20.0,
    dyes={"ink": {"D_d": 1e-3, "k_a": 0.05, "k_r": 0.02}},
    N_time=33, dts=(0.5, 0.25, 0.125, 0.0625, 0.03125), Ns=(17, 33, 65, 129), dt_space=0.125,
    expect={"time": {"ink": 1.85, "ink bound": 1.85}, "space": {"ink": 1.8, "ink bound": 1.8}, "tol": {"ink": 1.4, "ink bound": 1.4}})
    # (with make_stepper's limiter=None, the upwind rule, the dye is first order in space: tests/test_paper.py checks that)


# 5. Evenly dyed water: the dye must stay 0.3 w, and misses only because water and dye use different frozen matrices.
even_dye = Case(
    name="even dye", about="evenly dyed water: dye - 0.3 w is a pure time-stepping error, second order",
    start=lambda N: {k: v for k, v in _smooth_start(N).items() if k in ("w", "even")}, D_w=power, T=20.0,
    dyes={"even": {}},
    measure=lambda f: {"even - 0.3 w": f["even"] - 0.3 * f["w"]},
    N_time=33, dts=(0.5, 0.25, 0.125, 0.0625, 0.03125),
    expect={"time": {"even - 0.3 w": 1.85}, "tol": {"even - 0.3 w": 1.5}})


# 6. A dome spreading into dry paper (Barenblatt): exact, with a moving wet edge where the solution has a kink.
#    w = A (1 - r^2 / R^2)_+,  R^4 = R0^4 + 8 D0 A0 R0^2 t,  A = A0 R0^2 / R^2  solves w_t = div(D0 w grad w).
DOME = dict(D0=0.01, A0=1.0, R0=0.2, T=10.0)

def _dome(N, t):
    p = DOME
    x, h, X, Y = make_grid(N)
    R = (p["R0"]**4 + 8 * p["D0"] * p["A0"] * p["R0"]**2 * t) ** 0.25
    w = p["A0"] * (p["R0"] / R)**2 * np.maximum(0.0, 1 - ((X - .5)**2 + (Y - .5)**2) / R**2)
    # the water moves outward in proportion to R, so each bit of it keeps the concentration it started with
    c = 0.5 + 0.4 * np.tanh(((X - .5) * p["R0"] / R + 0.05) / 0.05)
    return {"w": w, "ink": c * w}

dome = Case(
    name="dome", about="D = 0.01 w, a dome spreading into dry paper: exact (Barenblatt); the edge limits the order",
    start=lambda N: {"w": _dome(N, 0.0)["w"]}, D_w=power, T=DOME["T"],
    exact=lambda N: {"w": _dome(N, DOME["T"])["w"]},
    N_time=33, dts=(0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.025,
    expect={"time": {"w": 1.7}, "space": {"w": 1.8}, "tol": {"w": 1.6}})          # in L1; at the edge itself (max) the grid gives order 1


# 7. The dome carrying a dye that does not diffuse: exact too.  (The space study needs a smaller dt than the dome's:
#    at 0.025 the dye's time error, 4e-5, is already what is left at N = 129.)
dome_dye = Case(
    name="dome dye", about="dye carried by the spreading dome, D_d = 0: exact; second order in L1 (the edge gives order 1 in max)",
    start=lambda N: _dome(N, 0.0), D_w=power, T=DOME["T"], dyes={"ink": {}},
    exact=lambda N: _dome(N, DOME["T"]),
    N_time=33, dts=(0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.00625,
    expect={"time": {"ink": 1.7}, "space": {"ink": 1.7}, "tol": {"ink": 1.6}})


# 8, 9. Three Gaussian bumps on LETd paper (5 cm sheet, SI units), below saturation and then at it: LETd is very
#       stiff near w = 1, but nothing here is exactly dry.
def _spots():
    return [(0.5 + 0.15 * np.cos(a), 0.5 + 0.15 * np.sin(a)) for a in np.radians([90, 210, 330])]

def _dyed(g):                                           # each bump's or drop's water carries its own dye
    w, total = np.minimum(sum(g), 1.0), sum(g)
    share = lambda gk: np.divide(gk, total, out=np.zeros_like(total), where=total > 0)
    return {"cyan": w * share(g[0]), "magenta": w * share(g[1]), "yellow": w * share(g[2]), "w": w}

def _three_bumps(N, peak):
    x, h, X, Y = make_grid(N)
    return _dyed([peak * np.exp(-((X - bx)**2 + (Y - by)**2) / (2 * 0.03**2)) for bx, by in _spots()])

_three = dict(D_w=Diffusivity("LETd"), sheet=0.05, T=4.0, dyes={n: {"D_d": 5e-10} for n in ("cyan", "magenta", "yellow")},
              measure=lambda f: {"w": f["w"], "cyan": f["cyan"]},
              N_time=65, dts=(0.4, 0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.05)

bumps = Case(
    name="bumps", about="three Gaussian bumps of peak 0.9 on LETd paper (no exact answer): close to second order",
    start=lambda N: _three_bumps(N, 0.9), **_three,
    expect={"time": {"w": 1.6, "cyan": 1.6}, "space": {"w": 1.8, "cyan": 1.8}, "tol": {"w": 1.6, "cyan": 1.6}})

soaked_bumps = Case(
    name="soaked bumps", about="the same with saturated tops (mu in the hundreds): equal steps are only about first order "
                               "in time here (until mu ~ 1); adaptive steps are what fix it",
    start=lambda N: _three_bumps(N, 1.0), **_three,
    expect={"time": {"w": 0.5, "cyan": 0.5}, "space": {"w": 1.8, "cyan": 1.4}, "tol": {"w": 1.5, "cyan": 1.5}})


# 10, 11. The three-dyes notebook's problem: three domes on dry LETd paper.  LETd's D_w jumps from 0 on dry paper to
#         3.6e-8 m^2/s on barely wet paper, so the wet edge is steep and each step can wet only the next ring of points.
def _three_drops(N, peak):
    x, h, X, Y = make_grid(N)
    return _dyed([peak * np.maximum(0.0, 1 - ((X - bx)**2 + (Y - by)**2) / 0.1**2) for bx, by in _spots()])

drops = Case(
    name="drops", about="three domes of peak 0.9 on dry LETd paper: the wet edge makes equal steps first order in time "
                        "and the grid about first order until it resolves the edge (second order from N = 257: --more); "
                        "adaptive steps do better",
    start=lambda N: _three_drops(N, 0.9), **_three,
    expect={"time": {"w": 0.9, "cyan": 1.2}, "space": {"w": 1.1, "cyan": 1.1}, "tol": {"w": 1.2, "cyan": 1.4}})

soaked_drops = Case(
    name="soaked drops", about="the same with saturated centres: the three-dyes notebook's start",
    start=lambda N: _three_drops(N, 1.0), **_three,
    expect={"time": {"w": 0.8, "cyan": 0.7}, "space": {"w": 1.1, "cyan": 0.9}, "tol": {"w": 1.5, "cyan": 1.5}})


# 12 to 16. The couplings between the species (make_stepper's sites, D_d(w, c), D_w(w, c) and cross), one at a time
#           on the smooth case 4, where the uncoupled solver shows its full order; then all together on the drops.
def _two_dyes(N):
    x, h, X, Y = make_grid(N)
    w = _smooth_start(N)["w"]
    return {"w": w, "ink": w * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.1)), "ink bound": 0 * w,
            "salt": w * 0.6 * np.exp(-((X - .4)**2 + (Y - .6)**2) / (2 * 0.15**2)), "salt bound": 0 * w}

_coupled = dict(start=_two_dyes, T=20.0, N_time=33, dts=(0.5, 0.25, 0.125, 0.0625, 0.03125), Ns=(17, 33, 65, 129), dt_space=0.125)
_two = {"ink": {"D_d": 1e-3, "k_a": 0.05, "k_r": 0.02}, "salt": {"D_d": 1e-3, "k_a": 0.1, "k_r": 0.02}}

shared_sites = Case(
    name="shared sites", about="two dyes binding to a limited number of sites (competitive adsorption)",
    D_w=power, dyes=_two, sites=0.15, **_coupled,
    expect={"time": {"ink": 1.8, "ink bound": 1.8, "salt bound": 1.8}, "space": {"ink": 1.8, "ink bound": 1.8},
            "tol": {"ink": 1.4, "ink bound": 1.4}})

# A dye whose diffusivity is proportional to its own concentration, in soaked still paper, spreads as the water's
# dome does: the same exact answer (Barenblatt), now for the dye.
def _dye_dome(N, t):
    w = _dome(N, t)["w"]
    return {"w": 1.0 + 0 * w, "ink": w}

dye_dome = Case(
    name="dye dome", about="D_d = 0.01 c in soaked still paper: a dome of dye spreading into clear water, exact (Barenblatt)",
    start=lambda N: _dye_dome(N, 0.0), D_w=lambda w: 0.0 * w, T=DOME["T"],
    dyes={"ink": {"D_d": lambda w, c: DOME["D0"] * c["ink"]}},
    exact=lambda N: {"ink": _dye_dome(N, DOME["T"])["ink"]},
    N_time=33, dts=(0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.025,
    expect={"time": {"ink": 1.6}, "space": {"ink": 1.8}, "tol": {"ink": 1.4}})

thick_water = Case(
    name="thick water", about="dye that slows the water, D_w = 0.01 w / (1 + 2 c): the water's order is kept",
    D_w=lambda w, c: 0.01 * w.clamp(min=0) / (1 + 2 * c["ink"]), dyes=_two, **_coupled,
    expect={"time": {"w": 1.85, "ink": 1.85}, "space": {"w": 1.7, "ink": 1.8}, "tol": {"w": 1.4, "ink": 1.4}})

cross_dyes = Case(
    name="cross", about="cross-diffusion: ink pushed away from salt, salt drawn to ink, water drawn to salt "
                        "(a pushed dye crosses a face at the face's concentration, like a carried one: second order)",
    D_w=power, dyes=_two, cross={("ink", "salt"): 2e-3, ("salt", "ink"): -1e-3, ("w", "salt"): -1e-3}, **_coupled,
    expect={"time": {"w": 1.8, "ink": 1.8, "salt": 1.8}, "space": {"w": 1.6, "ink": 1.8, "salt": 1.7},
            "tol": {"w": 1.4, "ink": 1.4, "salt": 1.4}})

_bound3 = lambda fields: {**fields, **{name + " bound": 0 * fields["w"] for name in ("cyan", "magenta", "yellow")}}
_paper = Diffusivity("LETd")
coupled_drops = Case(
    name="coupled drops", about="the soaked drops with every coupling at once, on LETd paper",
    start=lambda N: _bound3(_three_drops(N, 1.0)), sheet=0.05, T=4.0,
    D_w=lambda w, c: _paper(w) / (1 + c["cyan"]),
    dyes={"cyan": {"D_d": lambda w, c: 5e-9 * (1 + 4 * c["magenta"]), "k_a": 0.05, "k_r": 0.01},
          "magenta": {"D_d": 5e-9, "k_a": 0.2, "k_r": 0.01}, "yellow": {"D_d": lambda w: 5e-9 * w}},
    sites=0.2, cross={("yellow", "magenta"): 2e-8, ("magenta", "cyan"): -1e-8, ("w", "yellow"): -1e-8},
    measure=lambda f: {"w": f["w"], "cyan": f["cyan"], "magenta bound": f["magenta bound"]},
    N_time=65, dts=(0.4, 0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.05,
    expect={"time": {"w": 0.8, "cyan": 0.8}, "space": {"w": 1.0, "cyan": 0.7}, "tol": {"w": 1.5, "cyan": 1.5}})


# The analytical benchmarks 1, 3, 4 and 5 (see the top of this file), where the cases above do not have them already.
def _gaussian(N, t, D, at=(0.5, 0.5), width=0.05):      # a point source's Gaussian, of peak 1 and this width at t = 0
    x, h, X, Y = make_grid(N)
    t0 = width**2 / (2 * D)                             # its age at t = 0
    return t0 / (t0 + t) * np.exp(-((X - at[0])**2 + (Y - at[1])**2) / (4 * D * (t0 + t)))

gaussian = Case(
    name="gaussian", about="constant D, a point source's Gaussian: exact in time, second order in space",
    start=lambda N: {"w": _gaussian(N, 0.0, 0.01)}, D_w=lambda w: 0.01 + 0 * w, T=0.2,
    exact=lambda N: {"w": _gaussian(N, 0.2, 0.01)},
    N_time=33, dts=(0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.1,
    expect={"time": "exact", "space": {"w": 1.9}})


def _barenblatt(N, t, p):                               # w_t = div(D0 w^p grad w), with the dome's D0, height and radius at t = 0
    x, h, X, Y = make_grid(N)
    D0, A0, R0 = DOME["D0"], DOME["A0"], DOME["R0"]
    t0 = p * R0**2 / (4 * D0 * (p + 1) * A0**p)         # its age at t = 0
    s = (t0 + t)**(-1 / (p + 1))
    C = (A0 * t0**(1 / (p + 1)))**p
    return s * np.maximum(0.0, C - p * ((X - .5)**2 + (Y - .5)**2) / (4 * D0 * (p + 1)) * s)**(1 / p)

steep_dome = Case(
    name="steep dome", about="D = 0.01 w^2, spreading into dry paper: exact (Barenblatt); the front is vertical, which limits the order",
    start=lambda N: {"w": _barenblatt(N, 0.0, 2)}, D_w=lambda w: 0.01 * w.clamp(min=0)**2, T=DOME["T"],
    exact=lambda N: {"w": _barenblatt(N, DOME["T"], 2)},
    N_time=33, dts=(0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.025,
    expect={"time": {"w": 1.7}, "space": {"w": 1.3}, "tol": {"w": 1.5}})


_SHARES = {"cyan": 0.2, "magenta": 0.5, "yellow": 0.9}  # of each dye, per unit of water: the same everywhere
dome_dyes = Case(
    name="dome dyes", about="the dome evenly dyed with three dyes that also diffuse: exact, every dye stays its share of the water",
    start=lambda N: {"w": _dome(N, 0.0)["w"], **{dye: k * _dome(N, 0.0)["w"] for dye, k in _SHARES.items()}},
    D_w=power, T=DOME["T"], dyes={"cyan": {}, "magenta": {"D_d": 1e-3}, "yellow": {"D_d": lambda w: 5e-3 * w}},
    exact=lambda N: {dye: k * _dome(N, DOME["T"])["w"] for dye, k in _SHARES.items()},
    N_time=33, dts=(0.2, 0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.00625,
    expect={"time": {dye: 1.7 for dye in _SHARES}, "space": {dye: 1.7 for dye in _SHARES}, "tol": {dye: 1.6 for dye in _SHARES}})


_SOAKED = 0.6                                           # the water, everywhere
_BLOTS = {"cyan": (0.01, (0.5, 0.5)), "magenta": (0.005, (0.4, 0.6)), "yellow": (0.002, (0.6, 0.45))}   # its D in that water, its centre
_blots = lambda N, t: {dye: 0.5 * _gaussian(N, t, D, at) for dye, (D, at) in _BLOTS.items()}
still_dyes = Case(
    name="still dyes", about="evenly wet paper, three dyes each with its own D: three Gaussians, exact in time, second order in space",
    start=lambda N: {"w": np.full((N, N), _SOAKED), **_blots(N, 0.0)}, D_w=power, T=0.2,
    dyes={"cyan": {"D_d": 0.01}, "magenta": {"D_d": 0.005}, "yellow": {"D_d": lambda w: 0.002 / _SOAKED * w}},
    exact=lambda N: _blots(N, 0.2),
    N_time=33, dts=(0.1, 0.05, 0.025), Ns=(33, 65, 129), dt_space=0.1,
    expect={"time": "exact", "space": {dye: 1.9 for dye in _BLOTS}})


CASES = [heat, still_dye, smooth_water, smooth_dye, even_dye, dome, dome_dye, bumps, soaked_bumps, drops, soaked_drops,
         shared_sites, dye_dome, thick_water, cross_dyes, coupled_drops,
         gaussian, steep_dome, dome_dyes, still_dyes]


if __name__ == "__main__":
    from time import perf_counter
    words = [a for a in sys.argv[1:] if not a.startswith("--")]
    more = sys.argv.count("--more")
    path = next((int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--path=")), 0)
    for case in CASES:
        if words and not any(word in case.name for word in words):
            continue
        start = perf_counter()
        print(f"{case.name}: {case.about}")
        mu = [stiffness(case, case.N_time, dt) for dt in (case.dts[0], case.dts[-1] / 2**more)]
        show(f"time (N = {case.N_time}, t = {case.T:g}, mu from {mu[0]:.3g} to {mu[1]:.3g}): change when dt is halved, orders max / L1",
             time_study(case, more))
        if "tol" in case.expect:
            show(f"adaptive (N = {case.N_time}, t = {case.T:g}): change when tol is quartered, orders max / L1", tol_study(case, more))
        if case.Ns:
            show(f"space (dt = {case.dt_space:g}" + (f" on the coarsest grid, then ~ h^{path}" if path else "") + "): "
                 + ("error against the exact answer" if case.exact else "change when the grid is refined"), space_study(case, more, path))
        print(f"  ({perf_counter() - start:.0f} s)\n", flush=True)
