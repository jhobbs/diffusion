"""The trained water-drop PINN (pinn/infer.py with pinn/water_drop_pinn.npz): what holds by construction (the start,
no flux through the edges), what the training had to achieve (the water is kept, w stays in range) and that it is
the solver's answer: it stays within the 128 grid's own error of the solver, and while the solver's error is the
larger of the two (up to about two minutes) the solver gets closer to it as its grid is refined.
Run from anywhere: python tests/test_pinn.py"""
import os, sys, warnings, numpy as np
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
from helpers import make_grid
from paper import Diffusivity, make_stepper, dome
from pinn.infer import WaterDropPINN

WEIGHTS = os.path.join(repo, "pinn", "water_drop_pinn.npz")
net = WaterDropPINN(WEIGHTS, dtype=np.float64)
DROP, SHEET, T = (0.5, 0.5, 0.1), 0.05, 600.0
TIMES = (6.0, 60.0, 300.0, 600.0)


def solver_frames(N, times=TIMES, tol=1e-4, dt=6.0):
    """The notebook's run on an N x N grid: {t: w} at the given frame times."""
    x, h, X, Y = make_grid(N)
    f = {"w": dome(X, Y, *DROP)}
    step = make_stepper(N, dt, Diffusivity("LETd"), SHEET, tol=tol)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(1, int(round(max(times) / dt)) + 1):
            f = step(f)
            if any(abs(k * dt - t) < 1e-9 for t in times):
                out[k * dt] = f["w"].numpy()
    return out


def test_it_is_for_the_notebooks_drop():
    assert np.allclose(net.drops, [DROP]) and net.sheet == SHEET and net.T == T


def test_starts_as_the_drop_exactly():
    x, h, X, Y = make_grid(128)
    assert np.abs(net.frame(128, 0.0) - dome(X, Y, *DROP)).max() < 1e-12


def test_no_slope_across_the_edges():
    e, eps = np.linspace(0, 1, 201), 1e-6
    for t in (1.0, 60.0, 600.0):
        for a, b in [((0 * e, e), (0 * e + eps, e)), ((0 * e + 1, e), (0 * e + 1 - eps, e)),
                     ((e, 0 * e), (e, 0 * e + eps)), ((e, 0 * e + 1), (e, 0 * e + 1 - eps))]:
            slope = (net(*b, t) - net(*a, t)) / eps
            assert np.abs(slope).max() < 1e-6, (t, np.abs(slope).max())          # a slope would be O(1e-3) here


def test_keeps_the_water():
    M0 = np.pi * DROP[2]**2 / 2                                  # the dome's water, in units of the sheet's area
    n = 512
    g = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    for t in (3.0,) + TIMES:
        assert abs(net(X, Y, t).mean() / M0 - 1) < 3e-4, (t, net(X, Y, t).mean() / M0 - 1)


def test_stays_between_dry_and_saturated():
    for t in (1e-3, 0.1, 0.3, 1.0) + TIMES:
        w = net.frame(256, t)                                   # dry paper comes out as low as -6e-5 (at t = 0.3 s)
        assert w.min() > -1.5e-4 and w.max() <= 1.0, (t, w.min(), w.max())


def test_agrees_with_the_solver_which_closes_in_on_it_as_its_grid_is_refined():
    coarse, fine = solver_frames(64), solver_frames(128)
    for t in TIMES:
        d64, d128 = np.abs(net.frame(64, t) - coarse[t]), np.abs(net.frame(128, t) - fine[t])
        assert d128.max() < 2.5e-3 and d128.mean() < 5e-5, (t, d128.max(), d128.mean())     # the 128 grid's own error
        if t <= 60:         # later the network's own error (3e-5 on average at 600 s) is what is left, and refining cannot remove it
            assert d128.mean() < 0.6 * d64.mean(), (t, d64.mean(), d128.mean())              # refining the solver brings it closer


def test_single_precision_and_any_points():
    fast = WaterDropPINN(WEIGHTS)                               # float32, the default
    x, h, X, Y = make_grid(64)
    for t in (0.5, 60.0):
        assert np.abs(fast.frame(64, t) - net.frame(64, t)).max() < 5e-6
        assert np.array_equal(net(X, Y, t), net.frame(64, t))
    assert net.frames(64, [6.0, 60.0]).shape == (2, 64, 64)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print("PASS", t.__name__)
        except Exception as e:
            failed += 1; print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(failed > 0)
