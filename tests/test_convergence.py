"""Checks the orders of convergence listed with each case in convergence.py.  Run from anywhere: python tests/test_convergence.py
(about two minutes; `python tests/convergence.py` prints the full tables instead)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convergence import CASES, Case, time_study, space_study, tol_study, last_order, orders, sizes, solve

_studies = {}
def study(case, kind):                                      # each study is run once and shared by the checks below
    key = (case.name, kind)
    if key not in _studies:
        _studies[key] = {"time": time_study, "space": space_study, "tol": tol_study}[kind](case)
    return _studies[key]

def check(case, kind):
    rows, expected = study(case, kind), case.expect[kind]
    if expected == "exact":
        worst = max(e[0] for _, errs in rows for e in errs.values())
        print(f"    {case.name}: different dt agree to {worst:.1e}")
        assert worst < 1e-12, f"{case.name} should not depend on dt, but changes by {worst:.1e}"
        return
    for name, least in expected.items():
        p = last_order(rows, name)
        print(f"    {case.name}, {name} in {kind}: order {p:.2f} (L1; at least {least} expected), last change {rows[-1][1][name][1]:.1e}")
        assert p >= least, f"{case.name}: {name} converges in {kind} with order {p:.2f}, expected at least {least}"
        errs = [row[1][name][1] for row in rows]
        assert all(b < a for a, b in zip(errs, errs[1:])), f"{case.name}: {name} does not keep improving in {kind}: {errs}"

for _case in CASES:                                          # test_<case>_in_time, _in_space and _in_tol (adaptive steps)
    for _kind in _case.expect:
        globals()[f"test_{_case.name.replace(' ', '_')}_in_{_kind}"] = lambda case=_case, kind=_kind: check(case, kind)

def test_orders_recover_a_known_rate():
    assert np.allclose(orders([8.0, 2.0, 0.5]), [2, 2]) and np.allclose(orders([3.0, 1.5]), [1])

def test_sizes_are_the_largest_and_the_area_average():
    from convergence import cell_areas
    d = np.zeros((5, 5)); d[2, 2] = -2.0                     # one inner point of 16 cells' worth of area
    assert np.allclose(sizes(d, cell_areas(5)), (2.0, 2.0 / 16))

def test_every_case_has_a_time_check_and_whole_steps():
    names = [case.name for case in CASES]
    assert len(set(names)) == len(names)
    for case in CASES:
        assert "time" in case.expect, case.name
        for dt in list(case.dts) + ([case.dt_space] if case.Ns else []):
            assert abs(round(case.T / dt) * dt - case.T) < 1e-9, (case.name, dt)
        assert all(abs(a / b - 2) < 1e-12 for a, b in zip(case.dts, case.dts[1:])), case.name
        assert all(b == 2 * a - 1 for a, b in zip(case.Ns, case.Ns[1:])), case.name

def test_exact_answers_match_the_start_at_time_zero_where_they_can():
    # the dome's formula is used for both its start and its answer: at t = 0 it must be the notebook-style dome
    from convergence import _dome, DOME
    from helpers import make_grid
    x, h, X, Y = make_grid(33)
    assert np.allclose(_dome(33, 0.0)["w"], np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / DOME["R0"]**2))

def test_the_gaussian_and_barenblatt_formulas_solve_their_equations():
    # without the solver: the two sides of the equation, by differences of the formulas, on one fine grid
    from convergence import _gaussian, _barenblatt, _dome, cell_areas
    N, t, e = 401, 0.5, 1e-4
    h, inside = 1 / (N - 1), (slice(1, -1), slice(1, -1))
    laplacian = lambda f: (f[2:, 1:-1] + f[:-2, 1:-1] + f[1:-1, 2:] + f[1:-1, :-2] - 4 * f[inside]) / h**2
    f = lambda t: _gaussian(N, t, D=0.01)
    rate = ((f(t + e) - f(t - e)) / (2 * e))[inside]
    assert np.abs(rate - 0.01 * laplacian(f(t))).max() < 1e-3 * np.abs(rate).max()
    for p in (1, 2):                                         # div(D0 w^p grad w) = D0 / (p + 1) laplacian(w^(p + 1))
        f = lambda t: _barenblatt(N, t, p)
        rate = ((f(t + e) - f(t - e)) / (2 * e))[inside]
        well_wet = f(t)[inside] > 0.3 * f(t).max()           # (the front itself has a kink)
        assert np.abs(rate - 0.01 / (p + 1) * laplacian(f(t)**(p + 1)))[well_wet].max() < 1e-2 * np.abs(rate[well_wet]).max(), p
        A = cell_areas(N)
        assert abs((A * f(10.0)).sum() / (A * f(0.0)).sum() - 1) < 1e-3, p
    assert np.allclose(_barenblatt(33, 10.0, 1), _dome(33, 10.0)["w"])      # the same solution, written another way

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        name = t.__name__ if t.__name__ != "<lambda>" else next(k for k, v in globals().items() if v is t)
        try:
            t(); print("PASS", name)
        except Exception as e:
            failed += 1; print("FAIL", name, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(failed > 0)
