"""Tests for paper.py, the water-on-paper solver shared by the water notebooks.  Run from anywhere: python tests/test_paper.py"""
import io, os, sys, contextlib, numpy as np, matplotlib
matplotlib.use("Agg")
import warnings; warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
from scipy.sparse import diags, kron, identity
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
from helpers import simulate, make_grid
from paper import Diffusivity, assemble, make_stepper, cell_areas, total_water, report, gif_name, dye_matrix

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

def letd(w):                       # the published LETd formula, written out independently of paper.py
    return D_MAX * w**0.004569 / (w**0.004569 + 12930 * (1 - w)**1.505)

def D_of(w, model, **kw):
    return Diffusivity(model, **kw)(np.asarray(w, dtype=float))

def test_letd_matches_the_published_formula():
    assert D_of(0.0, "LETd") == 0.0
    assert D_of(1.0, "LETd") == D_MAX
    w = np.array([1e-6, 0.1, 0.5, 0.9, 0.99, 0.999])
    assert np.allclose(D_of(w, "LETd"), letd(w), rtol=1e-12, atol=0)
    D = D_of(np.linspace(0, 1, 1001), "LETd")
    assert np.all(np.diff(D) > 0)                                   # wetter paper always conducts better

def test_D_w_is_finite_just_outside_0_1_for_both_models():
    w = np.array([-1e-17, 0.0, 0.25, 1.0, 1.0 + 1e-15])               # rounding errors either side of [0, 1]
    for settings in ({"model": "LETd"}, {"model": "power", "m": 0.5}, {"model": "power", "m": 1}):
        D = D_of(w, **settings)
        assert np.all(np.isfinite(D)) and np.all(D >= 0), settings
        assert D[-1] == D[-2], settings                              # just above 1 counts as saturated

def test_power_law_uses_D0_and_m():
    w = np.array([0.0, 0.25, 0.5, 1.0])
    assert np.allclose(D_of(w, "power", D0=3e-5, m=2), 3e-5 * w**2, rtol=1e-15, atol=0)
    assert np.allclose(D_of(w, "power", D0=3e-5, m=0), 3e-5, rtol=1e-15, atol=0)

def test_unknown_diffusivity_name_raises_when_made():
    try:
        Diffusivity("letd")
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
    run = simulate({"w": w0}, make_stepper(N, dt, Diffusivity("LETd"), 0.05), dt, T)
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

def test_movie_names_can_have_another_extension():
    assert gif_name("three_dyes", Diffusivity("LETd"), 0.05, 256, 4.5, 450.0, "png") == "three_dyes_LETd_sheet5cm_N256_dt4.5_T450.png"

def test_labels_and_gif_names_say_which_model():
    assert Diffusivity("LETd").label == "LETd (Whatman No. 1)"
    assert Diffusivity("power", D0=2.5e-5, m=1).label == "D_w = 2.5e-05 w^1 m²/s"
    assert gif_name("water_drop", Diffusivity("LETd"), 0.05, 64, 0.1, 600.0) == "water_drop_LETd_sheet5cm_N64_dt0.1_T600.gif"
    assert (gif_name("three_dyes", Diffusivity("power", D0=2.5e-5, m=2), 0.05, 128, 0.0625, 50.0)
            == "three_dyes_power_D02.5e-05_m2_sheet5cm_N128_dt0.0625_T50.gif")

def test_report_gives_model_sheet_water_and_wet_area():
    N, dt, T = 16, 0.5, 2.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.3**2)
    run = simulate({"w": w0}, make_stepper(N, dt, Diffusivity("LETd"), 0.05), dt, T)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        report(run, Diffusivity("LETd"), 0.05, dt)
    text = out.getvalue()
    print("    " + text.replace("\n", "\n    ").rstrip())
    assert text.startswith(f"LETd (Whatman No. 1) on a 5 cm sheet: 4 steps (N = 16, dt = 0.5 s)")
    assert f"total water: {total_water(w0):.6g} at t = 0" in text
    wet = np.sum(cell_areas(N)[w0 > 1e-3]) * 5**2                      # cm^2 on a 5 cm sheet
    assert f"wet area (w > 0.001): {wet:.2f} cm² at t = 0" in text
    assert "w stayed within [" in text

# --- dyes ------------------------------------------------------------------------------------

def bumpy_water(N, seed=0):
    """Water with dry patches, nearly dry points and wet points, for checking matrix properties."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0, 1, (N, N)) ** 3
    w[rng.uniform(size=(N, N)) < 0.3] = 0.0                         # dry points
    w[rng.uniform(size=(N, N)) < 0.1] = 1e-300                      # nearly dry points
    return w

def test_dye_matrix_keeps_dye_nonnegative_and_conserved_even_at_dry_points():
    N, h = 10, 0.05 / 9
    w = bumpy_water(N)
    for D_d in (0.0, 5e-10, lambda W: 1e-9 * W):
        B = dye_matrix(Diffusivity("LETd")(w), w, h, D_d).toarray()
        assert np.all(np.isfinite(B))
        off = B - np.diag(np.diag(B))
        assert off.min() >= 0                                        # e^{tB} >= 0 elementwise: dye stays >= 0
        a = cell_areas(N).ravel()
        assert np.abs(a @ B).max() <= 1e-12 * np.abs(B).max() * a.max()      # columns sum to zero: dye conserved
        assert np.abs(B).max() < 50 * np.abs(assemble(Diffusivity("LETd")(w), h).toarray()).max() + 1e-300 + 100 * 2e-9 / h**2

def test_dye_matrix_moves_evenly_dyed_water_like_the_water():
    N, h = 10, 0.05 / 9
    w = bumpy_water(N, 1)
    D = Diffusivity("LETd")(w)
    B, A = dye_matrix(D, w, h, 5e-10), assemble(D, h)
    assert np.allclose(B @ (0.3 * w.ravel()), 0.3 * (A @ w.ravel()), rtol=0, atol=1e-12 * np.abs(A @ w.ravel()).max())

def test_dye_diffuses_like_the_heat_equation_in_evenly_wet_still_paper():
    N, D_d, dt, T = 16, 2e-3, 1.0, 20.0                              # unit square, w = 0.6 everywhere: no water flows
    x, h, X, Y = make_grid(N)
    w0 = 0.6 * np.ones((N, N))
    d0 = 0.6 * np.exp(-((X - .3)**2 + (Y - .6)**2) / (2 * 0.1**2))
    fields = {"w": w0, "ink": d0, "ink bound": 0 * d0}
    run = simulate(fields, make_stepper(N, dt, lambda w: 0.01 * w, dyes={"ink": {"D_d": D_d}}), dt, T)
    lam, V = np.linalg.eig(neumann_S(N).toarray()); lam, V = lam.real, V.real; Vi = np.linalg.inv(V)
    exact = V @ (np.exp(T * D_d * (lam[:, None] + lam[None, :])) * (Vi @ d0 @ Vi.T)) @ V.T
    err = np.abs(run.final["ink"] - exact).max()
    print(f"    dye diffusion vs exact: {err:.1e}")
    assert err < 1e-10
    assert np.abs(run.final["w"] - w0).max() < 1e-14                     # still water stays still (up to rounding)

def test_binding_follows_the_exact_exchange_in_still_paper():
    N, dt, T, k_a, k_r = 8, 0.5, 10.0, 0.3, 0.1
    w0 = 0.5 * np.ones((N, N))
    run = simulate({"w": w0, "ink": 0.5 * np.ones((N, N)), "ink bound": np.zeros((N, N))},
                   make_stepper(N, dt, lambda w: 0.01 * w, dyes={"ink": {"D_d": 0.0, "k_a": k_a, "k_r": k_r}}), dt, T)
    k = k_a + k_r
    d_exact = 0.5 * (k_r + k_a * np.exp(-k * T)) / k
    assert np.allclose(run.final["ink"], d_exact, rtol=1e-12, atol=0)
    assert np.allclose(run.final["ink bound"], 0.5 - d_exact, rtol=1e-12, atol=0)

def three_drops(N):
    x, h, X, Y = make_grid(N)
    g = [np.exp(-((X - bx)**2 + (Y - by)**2) / (2 * 0.06**2)) for bx, by in ((.5, .7), (.33, .4), (.67, .4))]
    w0 = np.minimum(sum(g), 1.0)
    return w0, {name: w0 * gk / sum(g) for name, gk in zip(("cyan", "magenta", "yellow"), g)}

def test_water_is_the_same_with_or_without_dyes():
    N, dt, T = 24, 0.2, 6.0
    w0, d0 = three_drops(N)
    D = Diffusivity("LETd")
    plain = simulate({"w": w0}, make_stepper(N, dt, D, 0.05), dt, T)
    dyes = {name: {"D_d": 5e-10, "k_a": 0.01} for name in d0}
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    dyed = simulate(fields, make_stepper(N, dt, D, 0.05, dyes), dt, T)
    assert np.array_equal(plain.frames["w"], dyed.frames["w"])

def test_the_dyes_do_not_change_the_water():
    N, dt, T = 24, 0.2, 6.0
    w0, d0 = three_drops(N)
    D = Diffusivity("LETd")
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    runs = [simulate(fields, make_stepper(N, dt, D, 0.05, dyes), dt, T).frames["w"]
            for dyes in ({n: {} for n in d0}, {n: {"D_d": 5e-10, "k_a": 0.01} for n in d0},
                         {"cyan": {"D_d": 1e-9}, "magenta": {"k_a": 0.3, "k_r": 0.1}, "yellow": {}})]
    assert np.array_equal(runs[0], runs[1]) and np.array_equal(runs[0], runs[2])

def test_dyes_are_conserved_nonnegative_and_carried_by_the_water():
    N, dt, T = 32, 0.1, 30.0
    w0, d0 = three_drops(N)
    D = Diffusivity("LETd")
    dyes = {"cyan": {"D_d": 0.0}, "magenta": {"D_d": 5e-10}, "yellow": {"D_d": 5e-10, "k_a": 0.05, "k_r": 0.01}}
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    run = simulate(fields, make_stepper(N, dt, D, 0.05, dyes), dt, T)
    for n in d0:
        tot = np.array([total_water(d) + total_water(s) for d, s in zip(run.frames[n], run.frames[f"{n} bound"])])
        print(f"    {n}: dye drift {np.abs(tot / tot[0] - 1).max():.1e}, min {min(run.frames[n].min(), run.frames[n + ' bound'].min()):.1e}, "
              f"bound at the end {total_water(run.final[n + ' bound']) / tot[-1]:.1%}")
        assert np.abs(tot / tot[0] - 1).max() < 1e-12
        assert run.frames[n].min() >= -1e-15 and run.frames[f"{n} bound"].min() >= -1e-15

def test_passive_dyes_stay_proportional_to_the_water():
    # all the water starts dyed (the concentrations add up to 1); with no dye diffusion and no binding
    # the dyes only ride along with the water, so they must keep adding up to it (up to time-stepping error)
    N, dt, T = 32, 0.1, 30.0
    w0, d0 = three_drops(N)
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    run = simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, {n: {"D_d": 0.0} for n in d0}), dt, T)
    W = run.frames["w"]
    total = sum(run.frames[n] for n in d0)
    wet = W > 1e-3
    err = np.abs(total[wet] / W[wet] - 1).max()
    print(f"    sum of dyes / water - 1 where wet: max {err:.1e}")
    assert err < 1e-2                        # time-stepping error: water and dye use different frozen matrices

def test_dye_is_second_order_in_dt_on_a_smooth_case():
    N, T = 24, 20.0
    x, h, X, Y = make_grid(N)
    w0 = 0.2 + 0.5 * np.exp(-((X - .5)**2 + (Y - .5)**2) / (2 * 0.1**2))
    d0 = w0 * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.1))                 # smooth concentration across the bump
    D = lambda w: 0.01 * np.maximum(w, 0)
    dyes = {"ink": {"D_d": 1e-3, "k_a": 0.05, "k_r": 0.02}}
    sol = lambda dt: simulate({"w": w0, "ink": d0, "ink bound": 0 * d0}, make_stepper(N, dt, D, dyes=dyes), dt, T).final["ink"]
    ref = sol(T / 5120)
    errs = [np.abs(sol(dt) - ref).max() for dt in (0.25, 0.125, 0.0625)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    print(f"    dye errors {['%.2e' % e for e in errs]}, observed orders {np.round(orders, 2)}")
    assert np.all((1.8 < orders) & (orders < 2.2))

def test_binding_needs_a_bound_field():
    N = 6
    w0 = 0.5 * np.ones((N, N))
    step = make_stepper(N, 0.1, lambda w: 0.01 * w, dyes={"ink": {"k_a": 0.1}})
    try:
        step({"w": w0, "ink": w0})
    except ValueError as e:
        assert "ink bound" in str(e)
    else:
        raise AssertionError("binding without a place to put the bound dye must not silently drop it")

def test_report_includes_each_dye():
    N, dt, T = 16, 0.5, 2.0
    w0, d0 = three_drops(N)
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    run = simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, {n: {} for n in d0}), dt, T)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        report(run, Diffusivity("LETd"), 0.05, dt)
    text = out.getvalue()
    for n in d0:
        assert f"dye {n}: {total_water(d0[n]):.6g} at t = 0" in text, text

# --- adaptive steps: make_stepper(..., tol=...) ----------------------------------------------------------------

def test_with_a_tol_each_call_still_advances_exactly_dt():
    # constant D: every substep is an exact exponential, so however dt is split the answer must be the exact one at T
    N, D0, dt, T = 24, 0.01, 2.0, 50.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.1**2)
    step = make_stepper(N, dt, lambda w: D0 + 0 * w, tol=1e-4)
    run = simulate({"w": w0}, step, dt, T)
    lam, V = np.linalg.eig(neumann_S(N).toarray()); lam, V = lam.real, V.real; Vi = np.linalg.inv(V)
    exact = V @ (np.exp(T * D0 * (lam[:, None] + lam[None, :])) * (Vi @ w0 @ Vi.T)) @ V.T
    err = np.abs(run.final["w"] - exact).max()
    print(f"    {step.info['substeps']} substeps for {run.n_steps} steps, vs exact: {err:.1e}")
    assert step.info["substeps"] > run.n_steps                          # it did split
    assert err < 1e-10

def test_with_a_tol_every_accepted_substep_meets_it_and_small_steps_come_first():
    N, dt, T, tol = 32, 1.0, 10.0, 1e-3
    w0, d0 = three_drops(N)
    step = make_stepper(N, dt, Diffusivity("LETd"), 0.05, {n: {} for n in d0}, tol=tol)
    simulate({"w": w0, **d0}, step, dt, T)
    info = step.info
    print(f"    {info}")
    assert 0 < info["worst"] <= tol
    assert info["smallest"] < 0.05 * dt and info["largest"] == dt        # short steps for the soaked start, then full ones
    assert info["retried"] < info["substeps"]

def test_without_a_tol_one_call_is_one_step():
    N, dt = 16, 0.5
    w0, d0 = three_drops(N)
    step = make_stepper(N, dt, Diffusivity("LETd"), 0.05)
    simulate({"w": w0}, step, dt, 5.0)
    assert step.info["substeps"] == 10 and step.info["retried"] == 0 and step.info["smallest"] == step.info["largest"] == dt

def test_adaptive_steps_conserve_water_and_dye_and_keep_them_nonnegative():
    N, dt, T = 32, 2.0, 30.0
    w0, d0 = three_drops(N)
    D = Diffusivity("LETd")
    dyes = {"cyan": {"D_d": 0.0}, "magenta": {"D_d": 5e-10}, "yellow": {"D_d": 5e-10, "k_a": 0.05, "k_r": 0.01}}
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    run = simulate(fields, make_stepper(N, dt, D, 0.05, dyes, tol=1e-3), dt, T)
    W = run.frames["w"]; M = np.array([total_water(w) for w in W])
    assert np.abs(M / M[0] - 1).max() < 1e-12 and W.min() >= -1e-15 and W.max() <= 1 + 1e-12
    for n in d0:
        tot = np.array([total_water(d) + total_water(s) for d, s in zip(run.frames[n], run.frames[f"{n} bound"])])
        assert np.abs(tot / tot[0] - 1).max() < 1e-12
        assert run.frames[n].min() >= -1e-15 and run.frames[f"{n} bound"].min() >= -1e-15

def test_adaptive_steps_beat_the_same_number_of_equal_steps():
    # the saturated start needs tiny steps for an instant and long ones after: spend the steps where they matter
    N, T = 32, 8.0
    w0, d0 = three_drops(N)
    D, dyes, fields = Diffusivity("LETd"), {n: {"D_d": 5e-10} for n in d0}, {"w": w0, **d0}
    def solve(dt, tol):
        step = make_stepper(N, dt, D, 0.05, dyes, tol=tol)
        return simulate(fields, step, dt, T).final, step.info["substeps"]
    ref, _ = solve(T / 4, 1e-6)
    adaptive, n = solve(T / 4, 1e-3)
    equal, _ = solve(T / n, None)
    err = lambda f: max(np.abs(f[name] - ref[name]).max() for name in f)
    print(f"    {n} steps: adaptive error {err(adaptive):.1e}, equal steps {err(equal):.1e}")
    assert err(adaptive) < 0.2 * err(equal)
    tighter, m = solve(T / 4, 1e-4)
    print(f"    tol 1e-4: {m} steps, error {err(tighter):.1e}")
    assert m > n and err(tighter) < 0.5 * err(adaptive)                 # a smaller tol buys accuracy

def test_report_says_how_the_steps_were_split():
    N, dt, T = 16, 1.0, 4.0
    w0, d0 = three_drops(N)
    D = Diffusivity("LETd")
    step = make_stepper(N, dt, D, 0.05, tol=1e-3)
    run = simulate({"w": w0}, step, dt, T)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        report(run, D, 0.05, dt, step)
    text = out.getvalue()
    assert f"{step.info['substeps']} adaptive steps" in text and "tol = 0.001" in text, text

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
