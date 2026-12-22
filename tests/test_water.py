"""Tests for 'water drop.ipynb' (its code cells are run here).  Run from anywhere: python tests/test_water.py"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import warnings; warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
from scipy.sparse import diags, kron, identity
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
from helpers import simulate, make_grid

nb = json.load(open(os.path.join(repo, "water drop.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {}
for s in cells:
    if "= simulate(" in s or "run.save_gif(" in s or "run.plot(" in s:
        continue                                            # skip the run / GIF / look-around cells
    exec("\n".join(l for l in s.splitlines() if not l.lstrip().startswith("%")), ns)
assemble, make_stepper, cell_areas = ns["assemble"], ns["make_stepper"], ns["cell_areas"]

def neumann_S(N):
    h = 1 / (N - 1)
    S = diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format="lil", dtype=float); S[0, 1] = 2; S[-1, -2] = 2
    return S.tocsr() / h**2

def test_constant_D_gives_the_neumann_laplacian():
    N, D0 = 12, 0.01
    A = assemble(D0 * np.ones((N, N)), 1 / (N - 1)).toarray()
    S, I = neumann_S(N), identity(N)
    L = (D0 * (kron(S, I) + kron(I, S))).toarray()
    assert np.allclose(A, L, rtol=1e-13, atol=0)

def test_m0_matches_exact_linear_solution():
    N, D0, dt, T = 24, 0.01, 2.0, 50.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.1**2)
    run = simulate({"w": w0}, make_stepper(N, dt, lambda w: D0 + 0 * w), dt, T)
    lam, V = np.linalg.eig(neumann_S(N).toarray()); lam, V = lam.real, V.real; Vi = np.linalg.inv(V)
    exact = V @ (np.exp(T * D0 * (lam[:, None] + lam[None, :])) * (Vi @ w0 @ Vi.T)) @ V.T
    err = np.abs(run.final["w"] - exact).max()
    print(f"    m = 0 vs exact: {err:.1e}")
    assert err < 1e-10

def test_m1_drop_conserves_water_and_stays_in_0_1():
    N, dt, T = 32, 1.0, 40.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.15**2)
    run = simulate({"w": w0}, make_stepper(N, dt, lambda w: 0.01 * np.maximum(w, 0)), dt, T)
    W, A = run.frames["w"], cell_areas(N)
    M = np.array([np.sum(A * w) for w in W])
    print(f"    mass drift {np.abs(M / M[0] - 1).max():.1e}, w in [{W.min():.1e}, {W.max():.6f}]")
    assert np.abs(M / M[0] - 1).max() < 1e-12
    assert W.min() >= -1e-14 and W.max() <= 1 + 1e-12

def test_water_reaches_at_most_one_more_grid_point_per_step():
    # finite speed, discretely: D = 0 on dry paper, so each step can wet only the next ring of points
    from scipy.ndimage import binary_dilation, generate_binary_structure
    N, dt, n = 32, 1.0, 5
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.15**2)
    run = simulate({"w": w0}, make_stepper(N, dt, lambda w: 0.01 * np.maximum(w, 0)), dt, n * dt)
    reach = binary_dilation(w0 > 0, generate_binary_structure(2, 1), iterations=n + 1)  # +1: the midpoint first step
    print(f"    after {n} steps: {(run.final['w'][~reach] != 0).sum()} wet points beyond {n + 1} rings, "
          f"{(run.final['w'] > 0).sum() - (w0 > 0).sum()} newly wet")
    assert np.all(run.final["w"][~reach] == 0)
    assert (run.final["w"] > 0).sum() > (w0 > 0).sum()          # and it does spread

D_MAX = 4.660e-4

def letd(w):                       # the published LETd formula, written out independently of the notebook
    return D_MAX * w**0.004569 / (w**0.004569 + 12930 * (1 - w)**1.505)

def notebook_D_w(w, **settings):
    """The notebook's D_w with some parameter-cell values temporarily changed."""
    saved = {k: ns[k] for k in settings}
    ns.update(settings)
    try:
        return ns["D_w"](np.asarray(w, dtype=float))
    finally:
        ns.update(saved)

def test_letd_matches_the_published_formula():
    assert notebook_D_w(0.0, diffusivity="LETd") == 0.0
    assert notebook_D_w(1.0, diffusivity="LETd") == D_MAX
    w = np.array([1e-6, 0.1, 0.5, 0.9, 0.99, 0.999])
    assert np.allclose(notebook_D_w(w, diffusivity="LETd"), letd(w), rtol=1e-12, atol=0)
    D = notebook_D_w(np.linspace(0, 1, 1001), diffusivity="LETd")
    assert np.all(np.diff(D) > 0)                                   # wetter paper always conducts better

def test_D_w_is_finite_just_outside_0_1_for_both_models():
    w = np.array([-1e-17, 0.0, 0.25, 1.0, 1.0 + 1e-15])               # rounding errors either side of [0, 1]
    for settings in ({"diffusivity": "LETd"}, {"diffusivity": "power", "m": 0.5}, {"diffusivity": "power", "m": 1}):
        D = notebook_D_w(w, **settings)
        assert np.all(np.isfinite(D)) and np.all(D >= 0), settings
        assert D[-1] == D[-2], settings                              # just above 1 counts as saturated

def test_unknown_diffusivity_name_raises():
    try:
        notebook_D_w(0.5, diffusivity="letd")
    except ValueError as e:
        assert "LETd" in str(e)
    else:
        raise AssertionError("a misspelled diffusivity must not silently pick a model")

def test_power_law_in_m2_per_s_on_a_5cm_sheet_matches_the_sheet_units_run():
    N, dt, T = 24, 0.5, 10.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.15**2)
    old = simulate({"w": w0}, make_stepper(N, dt, lambda w: 0.01 * np.maximum(w, 0)), dt, T).final["w"]
    new = simulate({"w": w0}, make_stepper(N, dt, lambda w: 2.5e-5 * np.maximum(w, 0), 0.05), dt, T).final["w"]
    assert np.abs(new - old).max() < 1e-13

def test_letd_drop_conserves_water_and_stays_in_its_starting_range():
    N, dt, T = 32, 0.1, 20.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.15**2)
    D = lambda w: notebook_D_w(w, diffusivity="LETd")
    run = simulate({"w": w0}, make_stepper(N, dt, D, 0.05), dt, T)
    W, A = run.frames["w"], cell_areas(N)
    M = np.array([np.sum(A * w) for w in W])
    print(f"    LETd: mass drift {np.abs(M / M[0] - 1).max():.1e}, w in [{W.min():.1e}, {W.max():.4f}], "
          f"peak {W[0].max():.3f} -> {W[-1].max():.3f}")
    assert np.abs(M / M[0] - 1).max() < 1e-12
    assert W.min() >= -1e-14 and W.max() <= w0.max() + 1e-12
    assert W[-1].max() < W[0].max()                                   # it does spread

def test_two_fresh_steppers_give_identical_runs():
    N, dt, T = 16, 1.0, 10.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.2**2)
    D = lambda w: 0.01 * np.maximum(w, 0)
    r1 = simulate({"w": w0}, make_stepper(N, dt, D), dt, T)
    r2 = simulate({"w": w0}, make_stepper(N, dt, D), dt, T)
    assert np.array_equal(r1.frames["w"], r2.frames["w"])

def test_second_order_in_dt_on_a_smooth_case():
    N, T = 24, 20.0
    x, h, X, Y = make_grid(N)
    w0 = 0.2 + 0.5 * np.exp(-((X - .5)**2 + (Y - .5)**2) / (2 * 0.1**2))
    D = lambda w: 0.01 * np.maximum(w, 0)
    sol = lambda dt: simulate({"w": w0}, make_stepper(N, dt, D), dt, T).final["w"]
    ref = sol(T / 5120)
    errs = [np.abs(sol(dt) - ref).max() for dt in (0.25, 0.125, 0.0625)]   # larger dt: still pre-asymptotic (stiff)
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    print(f"    errors {['%.2e' % e for e in errs]}, observed orders {np.round(orders, 2)}")
    assert np.all((1.8 < orders) & (orders < 2.2))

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
