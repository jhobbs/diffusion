"""Tests for the water-on-paper solver shared by the water notebooks.  Run from anywhere: python tests/test_solver.py

They use the solver only as the notebooks do: make_stepper and the helpers beside it, never the pieces inside it.
What a run must do (follow an exact solution, conserve, stay >= 0, converge at its order) is checked on runs."""
import io, os, sys, contextlib, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import warnings; warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
from scipy.sparse import diags
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import diffusion
from diffusion import Diffusivity, gif_name, make_grid, make_stepper, report, simulate, total_water

T64 = lambda a: torch.tensor(np.asarray(a, dtype=float))                # the solver's kind of field, from an array

def cell_areas(N):
    """diffusion.cell_areas as an array, to weigh the runs' kept frames (which are arrays) with."""
    return diffusion.cell_areas(N).numpy()

def neumann_S(N):
    h = 1 / (N - 1)
    S = diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format="lil", dtype=float); S[0, 1] = 2; S[-1, -2] = 2
    return S.tocsr() / h**2

def exact_diffusion(f0, D0, T):
    """What constant diffusivity D0 makes of the field f0 (N, N) on the unit square after time T, on the grid (exactly)."""
    lam, V = np.linalg.eig(neumann_S(f0.shape[0]).toarray()); lam, V = lam.real, V.real; Vi = np.linalg.inv(V)
    return V @ (np.exp(T * D0 * (lam[:, None] + lam[None, :])) * (Vi @ f0 @ Vi.T)) @ V.T

def test_constant_D_follows_the_exact_solution_from_any_start_however_long_the_step():
    # an uneven start with no symmetry, so every point's link to each neighbour and the edges all matter
    N, D0, T = 12, 0.01, 20.0
    w0 = np.random.default_rng(0).uniform(0, 1, (N, N))
    exact = exact_diffusion(w0, D0, T)
    for dt in (20.0, 2.0, 0.5):                          # 20: about 200 of the grid's fastest time scales in one step
        got = simulate({"w": w0}, make_stepper(N, dt, lambda w: D0 + 0 * w), dt, T).final["w"]
        err = np.abs(got - exact).max()
        print(f"    dt {dt:g}: {err:.1e} from exact")
        assert err < 1e-11, dt
    assert np.abs(exact - w0).max() > 0.3 and np.ptp(exact) > 1e-3     # it moved a lot and is not yet even

def test_m0_matches_exact_linear_solution():
    N, D0, dt, T = 24, 0.01, 2.0, 50.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.1**2)
    run = simulate({"w": w0}, make_stepper(N, dt, lambda w: D0 + 0 * w), dt, T)
    err = np.abs(run.final["w"] - exact_diffusion(w0, D0, T)).max()
    print(f"    m = 0 vs exact: {err:.1e}")
    assert err < 1e-10

def test_m1_drop_conserves_water_and_stays_in_0_1():
    N, dt, T = 32, 1.0, 40.0
    x, h, X, Y = make_grid(N)
    w0 = np.maximum(0, 1 - ((X - .5)**2 + (Y - .5)**2) / 0.15**2)
    run = simulate({"w": w0}, make_stepper(N, dt, lambda w: 0.01 * w.clamp(min=0)), dt, T)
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
    run = simulate({"w": w0}, make_stepper(N, dt, lambda w: 0.01 * w.clamp(min=0)), dt, n * dt)
    reach = binary_dilation(w0 > 0, generate_binary_structure(2, 1), iterations=n + 1)  # +1: the midpoint first step
    print(f"    after {n} steps: {(run.final['w'][~reach] != 0).sum()} wet points beyond {n + 1} rings, "
          f"{(run.final['w'] > 0).sum() - (w0 > 0).sum()} newly wet")
    assert np.all(run.final["w"][~reach] == 0)
    assert (run.final["w"] > 0).sum() > (w0 > 0).sum()          # and it does spread

D_MAX = 4.660e-4

def letd(w):                       # the published LETd formula, written out independently of the package
    return D_MAX * w**0.004569 / (w**0.004569 + 12930 * (1 - w)**1.505)

def D_of(w, model, **kw):
    return Diffusivity(model, **kw)(T64(w)).numpy()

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
    old = simulate({"w": w0}, make_stepper(N, dt, lambda w: 0.01 * w.clamp(min=0)), dt, T).final["w"]
    new = simulate({"w": w0}, make_stepper(N, dt, lambda w: 2.5e-5 * w.clamp(min=0), 0.05), dt, T).final["w"]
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
    D = lambda w: 0.01 * w.clamp(min=0)
    r1 = simulate({"w": w0}, make_stepper(N, dt, D), dt, T)
    r2 = simulate({"w": w0}, make_stepper(N, dt, D), dt, T)
    assert np.array_equal(r1.frames["w"], r2.frames["w"])

def test_second_order_in_dt_on_a_smooth_case():
    N, T = 24, 20.0
    x, h, X, Y = make_grid(N)
    w0 = 0.2 + 0.5 * np.exp(-((X - .5)**2 + (Y - .5)**2) / (2 * 0.1**2))
    D = lambda w: 0.01 * w.clamp(min=0)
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
    """Water with dry patches, nearly dry points and wet points: as rough a start as a run can be given."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0, 1, (N, N)) ** 3
    w[rng.uniform(size=(N, N)) < 0.3] = 0.0                         # dry points
    w[rng.uniform(size=(N, N)) < 0.1] = 1e-300                      # nearly dry points
    return w

def bumpy_dye(N, seed=0):
    """A concentration with ups, downs and zeros."""
    rng = np.random.default_rng(seed + 100)
    c = rng.uniform(0, 1, (N, N)) ** 2
    c[rng.uniform(size=(N, N)) < 0.15] = 0.0
    return c

def totals(run, name):
    """The total of a dye (dissolved and bound) in every kept frame, or of the water."""
    bound = run.frames.get(name + " bound")
    return np.array([total_water(d) + (0 if bound is None else total_water(bound[k])) for k, d in enumerate(run.frames[name])])

def test_from_a_rough_start_with_dry_points_everything_stays_finite_nonnegative_and_conserved():
    # dry points, points with 1e-300 of water, jumps everywhere, and steps far longer than the grid's time scales
    N, dt, T = 10, 5.0, 30.0
    w0 = bumpy_water(N)
    fields = {"w": w0, "ink": bumpy_dye(N) * w0, "ink bound": 0 * w0, "x": bumpy_dye(N, 1) * w0}
    for limiter in (None,) + diffusion.LIMITERS:
        for D_d in (0.0, 5e-10, lambda W: 1e-9 * W):
            for options in ({}, {"cross": {("ink", "x"): 1e-8, ("w", "x"): -1e-8}}, {"tol": 1e-3}):
                dyes = {"ink": {"D_d": D_d, "k_a": 0.05, "k_r": 0.02}, "x": {"D_d": D_d}}
                run = simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, limiter=limiter, **options), dt, T)
                case = (limiter, D_d, options)
                for name in ("w", "ink", "x"):
                    tot = totals(run, name)
                    assert np.all(np.isfinite(run.frames[name])), case
                    assert run.frames[name].min() >= 0, case                         # exactly: never the least bit negative
                    assert np.abs(tot / tot[0] - 1).max() < 1e-12, (case, name)
                assert run.frames["ink bound"].min() >= 0, case
                assert np.abs(run.final["ink"] - fields["ink"]).max() > 1e-3, case     # and the dye did move

def test_evenly_dyed_water_stays_evenly_dyed_whatever_the_limiter():
    # the dye must move exactly as the water does.  Water and dye are stepped with different frozen matrices, so the
    # concentration drifts by a time-stepping error: small, and falling as the square of the step
    N, T = 32, 8.0
    w0, _ = three_drops(N)
    def drift(dt, limiter):
        run = simulate({"w": w0, "ink": 0.3 * w0}, make_stepper(N, dt, Diffusivity("LETd"), 0.05, {"ink": {"D_d": 5e-10}}, limiter=limiter), dt, T)
        wet = run.final["w"] > 1e-3
        return np.abs(run.final["ink"][wet] / run.final["w"][wet] - 0.3).max()
    for limiter in (None,) + diffusion.LIMITERS:
        coarse, fine = drift(0.1, limiter), drift(0.025, limiter)
        print(f"    {limiter}: concentration off by {coarse:.1e} with dt = 0.1 and {fine:.1e} with dt = 0.025")
        assert coarse < 3e-3 and fine < coarse / 8, limiter

def test_dye_diffuses_like_the_heat_equation_in_evenly_wet_still_paper():
    N, D_d, dt, T = 16, 2e-3, 1.0, 20.0                              # unit square, w = 0.6 everywhere: no water flows
    x, h, X, Y = make_grid(N)
    w0 = 0.6 * np.ones((N, N))
    d0 = 0.6 * np.exp(-((X - .3)**2 + (Y - .6)**2) / (2 * 0.1**2))
    fields = {"w": w0, "ink": d0, "ink bound": 0 * d0}
    run = simulate(fields, make_stepper(N, dt, lambda w: 0.01 * w, dyes={"ink": {"D_d": D_d}}), dt, T)
    err = np.abs(run.final["ink"] - exact_diffusion(d0, D_d, T)).max()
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
    D = lambda w: 0.01 * w.clamp(min=0)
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
    exact = exact_diffusion(w0, D0, T)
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

# --- starts shared by the tests below: a drop off centre, holding two dyes

def dome_fields(N, binding=True):
    x, h, X, Y = make_grid(N)
    w0 = diffusion.dome(X, Y, 0.45, 0.55, 0.2)
    fields = {"w": w0, "a": 0.6 * w0, "b": 0.4 * w0}
    if binding:
        fields.update({"a bound": 0 * w0, "b bound": 0 * w0})
    return fields

def uneven_dome_fields(N):
    """dome_fields without binding, with dye a at a concentration that changes across the drop."""
    fields = dome_fields(N, binding=False)
    x, h, X, Y = make_grid(N)
    fields["a"] = fields["w"] * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.05))
    return fields

def test_a_sheet_with_nothing_on_it_stays_as_it_is():
    N = 12
    fields = {"w": np.zeros((N, N)), "ink": np.zeros((N, N)), "ink bound": np.zeros((N, N))}
    for tol in (None, 1e-4):
        step = make_stepper(N, 1.0, Diffusivity("LETd"), 0.05, {"ink": {"D_d": 5e-10, "k_a": 0.1, "k_r": 0.02}}, tol=tol)
        out = step(step(fields))
        assert all(np.array_equal(out[name].numpy(), fields[name]) for name in fields), tol

# --- second order in space for the dyes: the water carries a dye at the concentration on the face it crosses,
#     not at that of the point it leaves (upwind, first order).  make_stepper's limiter

def smooth_dyed_water(N):
    x, h, X, Y = make_grid(N)
    w = 0.2 + 0.5 * np.exp(-((X - .5)**2 + (Y - .5)**2) / (2 * 0.1**2))
    return {"w": w, "ink": w * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.1))}

def space_orders(limiter, Ns=(17, 33, 65), dt=0.25, T=20.0):
    D = lambda w: 0.01 * w.clamp(min=0)
    ink = []
    for N in Ns:
        step = make_stepper(N, dt, D, dyes={"ink": {"D_d": 1e-3}}, limiter=limiter)
        s = (N - 1) // (Ns[0] - 1)
        ink.append(simulate(smooth_dyed_water(N), step, dt, T).final["ink"][::s, ::s])
    change = [np.abs(a - b).mean() for a, b in zip(ink, ink[1:])]         # each grid against the next, at the coarsest's points
    return np.log2(change[0] / change[1])

def test_the_dyes_are_second_order_in_space_and_first_order_with_the_upwind_rule():
    upwind = space_orders(None)
    print(f"    upwind: order {upwind:.2f}")
    assert 0.7 < upwind < 1.4
    for limiter in diffusion.LIMITERS:
        p = space_orders(limiter)
        print(f"    {limiter}: order {p:.2f}")
        assert p > 1.8, limiter

def test_the_default_is_the_first_of_the_limiters_and_not_the_upwind_rule():
    N, dt, T = 24, 2.0, 12.0
    fields = uneven_dome_fields(N)
    go = lambda **kw: simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, {"a": {}, "b": {}}, **kw), dt, T).final["a"]
    assert np.array_equal(go(), go(limiter=diffusion.LIMITERS[0]))
    assert not np.array_equal(go(), go(limiter=None))

def test_runs_with_a_limiter_conserve_the_dyes_and_keep_them_nonnegative():
    N, dt, T = 40, 2.0, 60.0
    fields = dome_fields(N)
    dyes = {"a": {"D_d": 5e-10, "k_a": 0.05, "k_r": 0.02}, "b": {"D_d": 5e-10}}
    D = Diffusivity("LETd")
    for limiter in diffusion.LIMITERS:
        for tol in (None, 1e-4):
            run = simulate(fields, make_stepper(N, dt, D, 0.05, dyes, tol=tol, limiter=limiter), dt, T)
            W = run.frames["w"]
            M = np.array([total_water(w) for w in W])
            assert np.abs(M / M[0] - 1).max() < 1e-12 and W.min() >= 0 and W.max() <= 1 + 1e-12
            for n in dyes:
                tot = np.array([total_water(d) + total_water(b) for d, b in zip(run.frames[n], run.frames[n + " bound"])])
                assert np.abs(tot / tot[0] - 1).max() < 1e-12, (limiter, tol, n)
                assert min(run.frames[n].min(), run.frames[n + " bound"].min()) >= 0, (limiter, tol, n)

def test_the_water_is_the_same_whatever_the_limiter():
    N, dt, T = 32, 2.0, 20.0
    fields = dome_fields(N, binding=False)
    dyes = {"a": {"D_d": 5e-10}, "b": {"D_d": 5e-10}}
    D = Diffusivity("LETd")
    runs = [simulate(fields, make_stepper(N, dt, D, 0.05, dyes, tol=1e-4, limiter=limiter), dt, T) for limiter in (None, "koren")]
    assert np.array_equal(runs[0].frames["w"], runs[1].frames["w"])
    assert not np.array_equal(runs[0].frames["a"], runs[1].frames["a"])

def test_a_turned_or_mirrored_sheet_gives_the_turned_or_mirrored_answer():
    N, dt, T = 24, 2.0, 20.0
    x, h, X, Y = make_grid(N)
    w0 = np.minimum(diffusion.dome(X, Y, 0.4, 0.55, 0.22) + diffusion.dome(X, Y, 0.62, 0.4, 0.15), 1.0)
    fields = {"w": w0, "a": w0 * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.05)), "b": w0 * (0.5 + 0.4 * np.sin(9 * Y))}
    dyes = {"a": {"D_d": 5e-10}, "b": {"D_d": 2e-9}}
    D = Diffusivity("LETd")
    go = lambda f: simulate(f, make_stepper(N, dt, D, 0.05, dyes, tol=1e-4), dt, T).final
    straight = go(fields)
    for turn in (lambda a: a.T, lambda a: a[::-1], lambda a: a[:, ::-1]):
        turned = go({n: np.ascontiguousarray(turn(v)) for n, v in fields.items()})
        for n in fields:
            assert np.abs(turned[n] - turn(straight[n])).max() < 1e-11, n

def test_unknown_limiter_raises_when_the_stepper_is_made():
    try:
        make_stepper(8, 1.0, Diffusivity("LETd"), dyes={"a": {}}, limiter="sharpest")
    except ValueError as e:
        assert "sharpest" in str(e) and "koren" in str(e)
    else:
        raise AssertionError("expected ValueError")

def test_dyes_with_the_same_parameters_are_each_limited_by_their_own_concentration():
    # two dyes with equal parameters and different shapes: each must come out as it does alone
    N, dt, T = 24, 2.0, 12.0
    f = dome_fields(N, binding=False)
    x, h, X, Y = make_grid(N)
    f["b"] = f["w"] * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.05))
    D = Diffusivity("LETd")
    both = simulate(f, make_stepper(N, dt, D, 0.05, {"a": {"D_d": 5e-10}, "b": {"D_d": 5e-10}}), dt, T).final
    alone = simulate({"w": f["w"], "b": f["b"]}, make_stepper(N, dt, D, 0.05, {"b": {"D_d": 5e-10}}), dt, T).final
    assert np.array_equal(both["b"], alone["b"])

# --- shared pieces of the notebooks: the drop, and an ink's effect on diffusion

def test_dome_is_peak_at_its_centre_and_dry_from_its_radius_out():
    x, h, X, Y = make_grid(41)
    w = diffusion.dome(X, Y, 0.5, 0.25, 0.2, peak=0.8)
    r2 = (X - 0.5)**2 + (Y - 0.25)**2
    assert np.array_equal(w, 0.8 * np.maximum(0.0, 1 - r2 / 0.2**2))
    assert w[20, 10] == 0.8 and w[r2 >= 0.2**2].max() == 0.0 and w.min() == 0.0
    assert np.array_equal(diffusion.dome(X, Y, 0.5, 0.25, 0.2), w / 0.8 * 1.0) or np.allclose(diffusion.dome(X, Y, 0.5, 0.25, 0.2), w / 0.8, rtol=1e-15)

def test_pore_diffusivity_is_millington_quirk_slowed_by_the_inks_viscosity():
    w = T64([0.0, 0.25, 1.0])
    c = {"a": T64([0.0, 0.5, 1.0]), "b": T64([0.0, 0.5, 0.5])}
    D = diffusion.pore_diffusivity(4e-10, porosity=0.68)
    assert np.allclose(D(w, c), 4e-10 * 0.68**(1 / 3) * w**(7 / 3), rtol=1e-14)
    thick = diffusion.pore_diffusivity(4e-10, porosity=0.68, thicken=0.2)
    assert np.allclose(thick(w, c), D(w, c) / (1 + 0.2 * (c["a"] + c["b"])), rtol=1e-14)
    fields = uneven_dome_fields(16)                                        # in a run the solver gives it the concentrations
    go = lambda D_d: simulate(fields, make_stepper(16, 2.0, Diffusivity("LETd"), 0.05, {"a": {"D_d": D_d}, "b": {}}), 2.0, 8.0).final["a"]
    assert not np.array_equal(go(thick), go(D)) and not np.array_equal(go(D), go(0.0))

def test_thickened_water_is_slower_by_the_inks_viscosity_and_keeps_the_papers_name():
    D = Diffusivity("LETd")
    thick = diffusion.thickened(D, 0.2)
    w = T64([0.1, 0.5, 0.99])
    c = {"a": T64([0.0, 0.5, 1.0]), "b": T64([0.0, 0.5, 0.5])}
    assert torch.is_tensor(thick(w, c)) and np.allclose(thick(w, c), D(w) / (1 + 0.2 * (c["a"] + c["b"])), rtol=1e-14)
    fields = uneven_dome_fields(16)                                        # in a run the solver gives it the concentrations
    go = lambda D_w: simulate(fields, make_stepper(16, 2.0, D_w, 0.05, {"a": {}, "b": {}}), 2.0, 8.0).final["w"]
    assert not np.array_equal(go(thick), go(D))
    assert "LETd" in thick.label and "0.2" in thick.label and thick.tag.startswith("LETd")
    assert gif_name("x", thick, 0.05, 8, 1, 2).startswith("x_LETd")
    plain = diffusion.thickened(D, 0.0)
    assert np.array_equal(plain(w, c), D(w))

# --- the couplings between species: shared binding sites, diffusivities that depend on the dyes, dye feedback on
# --- the water, and cross-diffusion (one species pushed along by another's gradient)

still = lambda w: 0.0 * w                                              # paper in which the water does not move

def spot(N, x0=0.5, y0=0.5, width=0.12):
    x, h, X, Y = make_grid(N)
    return np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * width**2))

def amount(run, name, k=-1):
    return total_water(run.frames[name][k]) + (total_water(run.frames[name + " bound"][k]) if name + " bound" in run.frames else 0.0)

def test_plenty_of_sites_changes_nothing():
    N, dt, T = 16, 0.5, 5.0
    w0, d0 = three_drops(N)
    dyes = {"cyan": {"D_d": 5e-10, "k_a": 0.3, "k_r": 0.1}, "magenta": {"k_a": 0.05}, "yellow": {}}
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    free = simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes), dt, T)
    roomy = simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, sites=1e9), dt, T)
    for name in fields:
        assert np.abs(free.final[name] - roomy.final[name]).max() < 1e-8, name

def test_bound_dye_never_exceeds_the_sites_and_dye_is_still_conserved():
    N, dt, T, sites = 16, 2.0, 20.0, 0.05                              # steps much longer than 1 / k_a
    w0, d0 = three_drops(N)
    dyes = {"cyan": {"k_a": 5.0, "k_r": 0.01}, "magenta": {"k_a": 1.0}, "yellow": {"D_d": 5e-10, "k_a": 0.2, "k_r": 0.2}}
    fields = {"w": w0, **d0, **{f"{n} bound": 0 * w0 for n in d0}}
    for tol in (None, 1e-3):
        run = simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, tol=tol, sites=sites), dt, T)
        bound = sum(run.frames[f"{n} bound"] for n in d0)
        print(f"    tol {tol}: most bound {bound.max():.6f} of {sites} sites")
        assert bound.max() <= sites * (1 + 1e-12)
        assert bound.max() > 0.9 * sites                                # and the sites do fill up here
        for n in d0:
            drift = max(abs(amount(run, n, k) / amount(run, n, 0) - 1) for k in range(len(run.times)))
            assert drift < 1e-12, (n, drift)
            assert run.frames[n].min() >= -1e-15 and run.frames[f"{n} bound"].min() >= -1e-15

def test_binding_settles_at_the_competitive_langmuir_isotherm():
    # still, evenly wet paper with two dyes dissolved evenly: s_i = s_max K_i d_i / (1 + K_a d_a + K_b d_b),
    # K_i = k_a,i / (k_r,i s_max), with d_i the dissolved dye left at the end
    N, dt, T, sites = 6, 0.25, 400.0, 0.2
    dyes = {"a": {"k_a": 0.4, "k_r": 0.1}, "b": {"k_a": 0.1, "k_r": 0.2}}
    one = np.ones((N, N))
    fields = {"w": 0.8 * one, "a": 0.5 * one, "a bound": 0 * one, "b": 0.3 * one, "b bound": 0 * one}
    f = simulate(fields, make_stepper(N, dt, still, dyes=dyes, sites=sites), dt, T).final
    K = {n: dyes[n]["k_a"] / (dyes[n]["k_r"] * sites) for n in dyes}
    full = 1 + sum(K[n] * f[n] for n in dyes)
    for n in dyes:
        print(f"    {n}: bound {f[n + ' bound'].mean():.6f}, isotherm {(sites * K[n] * f[n] / full).mean():.6f}")
        assert np.allclose(f[n + " bound"], sites * K[n] * f[n] / full, rtol=1e-6, atol=0)
        assert np.allclose(f[n] + f[n + " bound"], fields[n], rtol=1e-12, atol=0)

def test_a_second_dye_takes_sites_from_the_first():
    N, dt, T, sites = 6, 0.25, 400.0, 0.2
    one = np.ones((N, N))
    def bound_a(b):
        dyes = {"a": {"k_a": 0.4, "k_r": 0.1}, "b": {"k_a": 0.4, "k_r": 0.1}}
        fields = {"w": 0.8 * one, "a": 0.5 * one, "a bound": 0 * one, "b": b * one, "b bound": 0 * one}
        return simulate(fields, make_stepper(N, dt, still, dyes=dyes, sites=sites), dt, T).final["a bound"].mean()
    alone, crowded = bound_a(0.0), bound_a(0.5)
    print(f"    bound a alone {alone:.4f}, with as much b {crowded:.4f}")
    assert crowded < 0.75 * alone
    # with no limit on the sites the second dye makes no difference at all
    def bound_free(b):
        dyes = {"a": {"k_a": 0.4, "k_r": 0.1}, "b": {"k_a": 0.4, "k_r": 0.1}}
        fields = {"w": 0.8 * one, "a": 0.5 * one, "a bound": 0 * one, "b": b * one, "b bound": 0 * one}
        return simulate(fields, make_stepper(N, dt, still, dyes=dyes), dt, T).final["a bound"].mean()
    assert abs(bound_free(0.0) - bound_free(0.5)) < 1e-13

def test_a_dyes_diffusivity_can_depend_on_the_dyes():
    # D_d(w, c) gets the water on each face and every dye's concentration there
    N, dt, T = 24, 1.0, 20.0
    seen = {}
    def D_d(w, c):
        seen["names"] = sorted(c)
        seen.setdefault("shapes", set()).update({c["a"].shape, w.shape})
        seen["largest"] = max(seen.get("largest", 0.0), float(c["a"].max()))
        return 2e-3 * c["a"]                                           # spreads only where there is dye already
    w0 = 0.8 * np.ones((N, N))
    fields = {"w": w0, "a": 0.8 * spot(N), "b": 0.2 * w0}
    run = simulate(fields, make_stepper(N, dt, still, dyes={"a": {"D_d": D_d}, "b": {}}), dt, T)
    plain = simulate(fields, make_stepper(N, dt, still, dyes={"a": {"D_d": 2e-3}, "b": {}}), dt, T)
    assert seen["names"] == ["a", "b"] and seen["shapes"] == {(N - 1, N), (N, N - 1)}, seen
    assert 0.9 < seen["largest"] <= 1.0 + 1e-12                         # concentrations (d / w), not amounts
    assert abs(amount(run, "a") / amount(run, "a", 0) - 1) < 1e-12 and run.frames["a"].min() >= -1e-15
    centre, corner = (N // 2, N // 2), (0, 0)
    print(f"    D = 2e-3 c against D = 2e-3: centre {run.final['a'][centre]:.4f} / {plain.final['a'][centre]:.4f}, "
          f"corner {run.final['a'][corner]:.2e} / {plain.final['a'][corner]:.2e}")
    assert run.final["a"][centre] > plain.final["a"][centre]            # slower overall than with the full D
    assert run.final["a"][corner] < 0.1 * plain.final["a"][corner]      # and hardly any reaches the dye-free corner
    assert np.array_equal(run.final["b"], plain.final["b"])            # the other dye is not touched

def test_dye_can_change_how_fast_the_water_spreads():
    # evenly dyed water whose dye halves D_w: the water then moves exactly as undyed water does in half the time
    N, dt, T, c0 = 24, 0.25, 10.0, 0.5
    w0 = 0.2 + 0.6 * spot(N)
    paper = lambda w: 0.01 * w.clamp(min=0)
    thick = lambda w, c: paper(w) / (1 + 2 * c["ink"])                 # 1 / (1 + 2 * 0.5) = 1/2
    dyed = simulate({"w": w0, "ink": c0 * w0}, make_stepper(N, dt, thick, dyes={"ink": {}}), dt, T).final["w"]
    half = simulate({"w": w0}, make_stepper(N, dt / 2, paper), dt / 2, T / 2).final["w"]
    full = simulate({"w": w0}, make_stepper(N, dt, paper), dt, T).final["w"]
    print(f"    water with thickening dye: {np.abs(dyed - half).max():.1e} from half-speed water, {np.abs(dyed - full).max():.1e} from undyed")
    assert np.abs(dyed - half).max() < 2e-4
    assert np.abs(dyed - full).max() > 100 * np.abs(dyed - half).max()

def test_water_with_dye_feedback_is_conserved_and_stays_in_0_1():
    N, dt, T = 24, 0.5, 20.0
    w0, d0 = three_drops(N)
    paper = Diffusivity("LETd")
    thick = lambda w, c: paper(w) / (1 + 5 * c["cyan"])
    fields = {"w": w0, **d0}
    for tol in (None, 1e-3):
        run = simulate(fields, make_stepper(N, dt, thick, 0.05, {n: {"D_d": 5e-10} for n in d0}, tol=tol), dt, T)
        W = run.frames["w"]
        M = np.array([total_water(w) for w in W])
        assert np.abs(M / M[0] - 1).max() < 1e-12 and W.min() >= -1e-14 and W.max() <= 1 + 1e-12
        for n in d0:
            assert abs(amount(run, n) / amount(run, n, 0) - 1) < 1e-12 and run.frames[n].min() >= -1e-15
    plain = simulate(fields, make_stepper(N, dt, paper, 0.05, {n: {"D_d": 5e-10} for n in d0}, tol=1e-3), dt, T)
    x, h, X, Y = make_grid(N)
    reach = lambda w, where: np.sum(cell_areas(N)[(w > 1e-3) & where])
    print(f"    wet area above the middle: {reach(run.final['w'], Y > 0.55):.4f} with thick cyan, {reach(plain.final['w'], Y > 0.55):.4f} without")
    assert reach(run.final["w"], Y > 0.55) < 0.9 * reach(plain.final["w"], Y > 0.55)     # the cyan drop (on top) spreads less

def test_cross_diffusion_moves_an_even_dye_down_another_dyes_gradient():
    # dye a is spread evenly, so its own gradient is zero; dye b (which stays put) is a spot in the middle
    N, dt, T, X = 24, 1.0, 10.0, 2e-3
    w0 = 0.8 * np.ones((N, N))
    fields = {"w": w0, "a": 0.3 * w0, "b": 0.8 * spot(N)}
    mid = (N // 2, N // 2)
    found = {}
    for sign in (+1, -1, 0):
        cross = {("a", "b"): sign * X} if sign else None
        run = simulate(fields, make_stepper(N, dt, still, dyes={"a": {}, "b": {}}, cross=cross), dt, T)
        found[sign] = run.final["a"][mid]
        assert abs(amount(run, "a") / amount(run, "a", 0) - 1) < 1e-12 and run.frames["a"].min() >= -1e-15
        assert np.array_equal(run.final["b"], fields["b"])             # b does not feel a
        assert np.array_equal(run.final["w"], fields["w"])
    print(f"    a at the middle of b's spot: {found[+1]:.4f} pushed away, {found[0]:.4f} without, {found[-1]:.4f} drawn in")
    assert found[0] == 0.3 * 0.8
    assert found[+1] < 0.9 * found[0] and found[-1] > 1.1 * found[0]

def test_cross_diffusion_balances_against_diffusion_like_a_boltzmann_factor():
    # steady state of  D grad c_a + c_a X grad c_b = 0  with b fixed:  c_a ~ exp(-X c_b / D)
    N, D, X = 41, 0.01, 0.01
    w0 = np.ones((N, N))
    b = 0.8 * spot(N, width=0.2)
    fields = {"w": w0, "a": 0.5 * w0, "b": b}
    step = make_stepper(N, 50.0, still, dyes={"a": {"D_d": D}, "b": {}}, cross={("a", "b"): X})
    a = simulate(fields, step, 50.0, 500.0).final["a"]
    shape = np.exp(-X * b / D)
    exact = shape * total_water(0.5 * w0) / total_water(shape)
    err = np.abs(a / exact - 1).max()
    print(f"    a against the Boltzmann balance: within {err:.2%} (ranging over a factor {exact.max() / exact.min():.2f})")
    assert err < 0.02

def test_cross_diffusion_cannot_push_dye_into_dry_paper():
    N, dt, T = 24, 1.0, 20.0
    x, h, Xg, Y = make_grid(N)
    w0 = np.where(Xg < 0.5, 0.8, 0.0)                                  # the right half is dry
    fields = {"w": w0, "a": 0.3 * w0, "b": w0 * (1 - Xg)}              # b falls towards the dry half
    run = simulate(fields, make_stepper(N, dt, still, dyes={"a": {}, "b": {}}, cross={("a", "b"): 0.05}), dt, T)
    assert run.final["a"][w0 == 0].max() == 0.0
    assert run.final["a"][N // 2 - 1, :].min() > 1.2 * 0.3 * 0.8         # it piles up at the wet edge instead
    assert abs(amount(run, "a") / amount(run, "a", 0) - 1) < 1e-12

def test_a_dye_can_draw_water_towards_it():
    # damp, still paper with a spot of dye: water gathers at the dye (osmosis) and carries the other dye along
    N, dt, T = 24, 1.0, 20.0
    w0 = 0.5 * np.ones((N, N))
    fields = {"w": w0, "salt": 0.5 * spot(N), "even": 0.3 * w0}
    mid = (N // 2, N // 2)
    for tol in (None, 1e-3):
        step = make_stepper(N, dt, still, dyes={"salt": {}, "even": {}}, cross={("w", "salt"): -5e-3}, tol=tol)
        run = simulate(fields, step, dt, T)
        W = run.frames["w"]
        M = np.array([total_water(w) for w in W])
        print(f"    tol {tol}: water at the dye {W[-1][mid]:.3f} (from 0.5), range [{W.min():.3f}, {W.max():.3f}], "
              f"even / w within {np.abs(run.final['even'] / run.final['w'] - 0.3).max():.1e} of 0.3")
        assert W[-1][mid] > 0.6 and W[-1][0, 0] < 0.5
        # the water stays >= 0 and conserved exactly; saturation is passed by at most tol (without one, by the step's error)
        assert np.abs(M / M[0] - 1).max() < 1e-12 and W.min() >= 0 and W.max() <= 1 + (tol or 1e-2)
        for n in ("salt", "even"):
            assert abs(amount(run, n) / amount(run, n, 0) - 1) < 1e-12 and run.frames[n].min() >= -1e-15
        assert np.abs(run.final["even"] / run.final["w"] - 0.3).max() < 5e-3      # evenly dyed water stays evenly dyed

def test_drawn_water_stops_at_saturation():
    N, dt, T = 24, 2.0, 400.0
    w0 = 0.9 * np.ones((N, N))
    fields = {"w": w0, "salt": 0.9 * spot(N, width=0.08)}
    run = simulate(fields, make_stepper(N, dt, still, dyes={"salt": {}}, cross={("w", "salt"): -0.05}, tol=1e-3), dt, T)
    W = run.frames["w"]
    print(f"    water pulled hard into a spot: largest {W.max():.6f}")
    assert 0.99 < W.max() <= 1 + 1e-3                                  # tol

def test_cross_diffusion_names_must_be_species():
    try:
        make_stepper(8, 1.0, still, dyes={"a": {}}, cross={("a", "nobody"): 1e-3})
    except ValueError as e:
        assert "nobody" in str(e) and "a" in str(e)
    else:
        raise AssertionError("an unknown name in cross was accepted")

def test_coupled_runs_are_second_order_in_dt():
    # everything at once on a smooth case: shared sites, D_d(w, c), D_w(w, c) and cross-diffusion
    N, T = 24, 8.0
    w0 = 0.3 + 0.5 * spot(N)
    x, h, X, Y = make_grid(N)
    fields = {"w": w0, "a": w0 * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.15)), "a bound": 0 * w0,
              "b": w0 * 0.4 * spot(N, 0.4, 0.6, 0.2), "b bound": 0 * w0}
    D_w = lambda w, c: 0.01 * w.clamp(min=0) / (1 + c["a"])
    dyes = {"a": {"D_d": lambda w, c: 1e-3 * (1 + c["b"]), "k_a": 0.1, "k_r": 0.05}, "b": {"D_d": 1e-3, "k_a": 0.2, "k_r": 0.05}}
    cross = {("a", "b"): 2e-3, ("b", "a"): -1e-3, ("w", "b"): -1e-3}
    def at(dt):
        return simulate(fields, make_stepper(N, dt, D_w, dyes=dyes, sites=0.1, cross=cross), dt, T).final
    f = [at(dt) for dt in (0.25, 0.125, 0.0625)]
    for name in fields:
        e1, e2 = np.abs(f[0][name] - f[1][name]).max(), np.abs(f[1][name] - f[2][name]).max()
        print(f"    {name}: changes {e1:.1e}, {e2:.1e}, order {np.log2(e1 / e2):.2f}")
        assert np.log2(e1 / e2) > 1.6, name                           # (the same case with no couplings: 1.75 to 1.87)

def test_adaptive_steps_watch_the_dyes_when_the_dyes_matter():
    # fast binding onto few sites in still water: the water needs no small steps, the dyes do
    N, dt, T = 8, 20.0, 20.0
    one = np.ones((N, N))
    fields = {"w": 0.8 * one, "a": 0.5 * one, "a bound": 0 * one}
    dyes = {"a": {"k_a": 2.0, "k_r": 0.1}}
    exact = simulate(fields, make_stepper(N, 0.005, still, dyes=dyes, sites=0.2), 0.005, T).final["a bound"]
    errs = []
    for tol in (1e-2, 1e-4):
        step = make_stepper(N, dt, still, dyes=dyes, sites=0.2, tol=tol)
        errs.append(np.abs(simulate(fields, step, dt, T).final["a bound"] - exact).max())
        print(f"    tol {tol:g}: {step.info['substeps']} steps, bound dye off by {errs[-1]:.1e}")
        assert step.info["substeps"] > 5
    assert errs[1] < 1e-3 and errs[1] < 0.1 * errs[0]

# --- amounts of very different sizes side by side: nothing may cancel, so tiny amounts are as accurate as large ones

def test_tiny_amounts_of_water_are_moved_as_accurately_as_large_ones():
    N, D0, dt, T = 12, 0.01, 10.0, 40.0
    rng = np.random.default_rng(2)
    w0 = rng.uniform(0.1, 1, (N, N))
    go = lambda start: simulate({"w": start}, make_stepper(N, dt, lambda w: D0 + 0 * w), dt, T).final["w"]
    assert np.allclose(go(1e-250 * w0), 1e-250 * go(w0), rtol=1e-12, atol=0)
    mixed = w0 * 10.0 ** rng.integers(-250, 1, (N, N))                   # from 1e-250 to 1 side by side, and dry points
    mixed[rng.uniform(size=(N, N)) < 0.2] = 0.0
    got = go(mixed)
    assert got.min() >= 0
    assert abs(total_water(got) / total_water(mixed) - 1) < 1e-13
    assert np.abs(got - exact_diffusion(mixed, D0, T)).max() < 1e-12

def test_a_trace_of_dye_is_carried_exactly_like_a_lot_of_it():
    # the dyes do not act on each other or on the water here, so 1e-200 of the dye must do 1e-200 of what the dye does
    N, dt, T = 24, 2.0, 20.0
    fields = dome_fields(N)
    x, h, X, Y = make_grid(N)
    fields["a"] = fields["w"] * (0.5 + 0.4 * np.tanh((X - 0.45) / 0.05))
    dyes = {"a": {"D_d": 5e-10, "k_a": 0.05, "k_r": 0.02}, "b": {"D_d": 5e-10}}
    go = lambda f: simulate(f, make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, tol=1e-4), dt, T).final
    much, trace = go(fields), go({**fields, "a": 1e-200 * fields["a"]})
    for name in ("a", "a bound"):
        assert trace[name].min() >= 0
        assert np.allclose(trace[name], 1e-200 * much[name], rtol=1e-9, atol=0), name
    assert np.array_equal(trace["b"], much["b"]) and np.array_equal(trace["w"], much["w"])

# --- where and how it is computed: make_stepper's device and precision.  The fields are PyTorch tensors

def test_a_step_gives_new_tensors_and_leaves_the_fields_it_was_given_alone():
    N = 16
    dyes = {"a": {"k_a": 0.05, "k_r": 0.02}, "b": {}}
    fields = {name: T64(value) for name, value in dome_fields(N).items()}
    before = {name: value.clone() for name, value in fields.items()}
    step = make_stepper(N, 2.0, Diffusivity("LETd"), 0.05, dyes)
    once = step(fields)
    for name in fields:
        assert torch.is_tensor(once[name]) and once[name].shape == (N, N) and once[name].dtype == torch.float64, name
        assert once[name] is not fields[name] and torch.equal(fields[name], before[name]), name
    kept = {name: value.clone() for name, value in once.items()}
    twice = step(once)
    for name in fields:
        assert torch.equal(once[name], kept[name]), name                 # stepping on does not change what it returned
    kept = {name: value.clone() for name, value in twice.items()}
    for value in twice.values():                                          # and what it returned is the caller's to change:
        value[:] = 0.0                                                    #   the stepper's memory of the run is not touched by it
    again = make_stepper(N, 2.0, Diffusivity("LETd"), 0.05, dyes)
    thrice, want = step(kept), again(again(again(fields)))
    assert all(torch.equal(thrice[name], want[name]) for name in fields)

def test_the_arrays_of_the_grid_lists_and_views_of_tensors_are_taken_too():
    N = 12
    x, h, X, Y = make_grid(N)
    w0 = diffusion.dome(X, Y, 0.4, 0.55, 0.3)                                 # an array, as the notebooks make it
    assert isinstance(w0, np.ndarray)
    go = lambda w: make_stepper(N, 2.0, Diffusivity("LETd"), 0.05)({"w": w})["w"]
    want = go(T64(w0))
    for given in (w0, w0.tolist(), np.asfortranarray(w0), T64(w0.T).T):
        assert torch.equal(go(given), want)
    assert torch.equal(diffusion.dome(T64(X), T64(Y), 0.4, 0.55, 0.3), T64(w0))  # and a drop on a grid of tensors is a tensor

def test_single_precision_gives_nearly_the_same_run_and_says_so():
    N, dt, T = 32, 2.0, 40.0
    fields = dome_fields(N)
    dyes = {"a": {"D_d": 5e-10, "k_a": 0.05, "k_r": 0.02}, "b": {"D_d": 5e-10}}
    runs = {}
    for precision in ("float64", "float32"):
        step = make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, tol=1e-4, precision=precision)
        runs[precision] = simulate(fields, step, dt, T)
        assert step.info["precision"] == precision and step.info["device"] == "cpu"
    single = runs["float32"]
    worst = max(np.abs(single.final[n] - runs["float64"].final[n]).max() for n in fields)
    drift = max(np.abs(totals(single, n) / totals(single, n)[0] - 1).max() for n in ("w", "a", "b"))
    print(f"    float32 against float64: fields differ by at most {worst:.1e}, totals drift by at most {drift:.1e}")
    assert 0 < worst < 1e-4 and drift < 1e-4
    assert min(single.frames[n].min() for n in fields) >= 0              # still never negative

def gpu():
    """The name of a GPU PyTorch can use on this machine, or None."""
    found = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return None if found is None else found.type

def test_a_gpu_gives_the_same_run():
    device = gpu()
    if device is None:
        print("    no GPU that PyTorch can use here: not tested")
        return
    N, dt, T = 32, 2.0, 20.0
    fields = dome_fields(N)
    dyes = {"a": {"D_d": lambda w, c: 5e-10 * (1 + c["b"]), "k_a": 0.05, "k_r": 0.02}, "b": {"D_d": 5e-10}}
    options = dict(tol=1e-4, sites=0.2, cross={("a", "b"): 2e-8})
    go = lambda **kw: simulate(fields, make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, **options, **kw), dt, T)
    on_cpu = go()
    for precision, close in (("float32", 1e-4), ("float64", 1e-11)):
        try:
            step = make_stepper(N, dt, Diffusivity("LETd"), 0.05, dyes, device=device, precision=precision, **options)
        except ValueError as e:                                           # some GPUs have no double precision
            print(f"    {device} {precision}: not available here ({str(e)[:60]}...)")
            continue
        run = simulate(fields, step, dt, T)
        worst = max(np.abs(run.final[n] - on_cpu.final[n]).max() for n in fields)
        print(f"    {device} {precision}: differs from the processor's float64 run by at most {worst:.1e}")
        assert worst < close, precision
        assert step.info["device"].startswith(device)
        out = step({name: T64(value) for name, value in fields.items()})         # a step's own answer stays on the GPU
        assert all(value.device.type == device for value in out.values())

def test_unknown_device_or_precision_raises_when_the_stepper_is_made():
    for options, word in (({"precision": "float16"}, "float16"), ({"device": "abacus"}, "abacus")):
        try:
            make_stepper(8, 1.0, Diffusivity("LETd"), **options)
        except ValueError as e:
            assert word in str(e), e
        else:
            raise AssertionError(f"expected ValueError for {options}")

# ---- sheets that are not square, and water that is held (a strip standing in water) ----

def exact_diffusion_on(f0, D0, T, sides):
    """What constant diffusivity D0 makes of the field f0 (Nx, Ny) on a sheet with those sides after time T (exactly)."""
    parts = []
    for n, side in zip(f0.shape, sides):
        lam, V = np.linalg.eig(neumann_S(n).toarray() / side**2)
        parts.append((lam.real, V.real, np.linalg.inv(V.real)))
    (lx, Vx, Vxi), (ly, Vy, Vyi) = parts
    return Vx @ (np.exp(T * D0 * (lx[:, None] + ly[None, :])) * (Vxi @ f0 @ Vyi.T)) @ Vy.T

def front_height(w_line, y, level=0.5):
    """Where the water along a line falls through the level, between grid points."""
    j = int(np.nonzero(w_line > level)[0].max())
    return y[j] + (y[j + 1] - y[j]) * (w_line[j] - level) / (w_line[j] - w_line[j + 1])

def test_cell_areas_of_any_sheet_add_up_to_the_sheet():
    for N in (9, (5, 9), (12, 4)):
        areas = diffusion.cell_areas(N)
        shape = (N, N) if isinstance(N, int) else N
        assert tuple(areas.shape) == shape and abs(float(areas.sum()) - 1) < 1e-14
        assert abs(total_water(np.ones(shape)) - 1) < 1e-14
        assert np.isclose(float(areas[0, 0]) * 4, float(areas[1, 1])) and np.isclose(float(areas[0, 1]) * 2, float(areas[1, 1]))

def test_a_sheet_that_is_not_square_follows_the_exact_solution():
    # different numbers of points and different spacings in the two directions
    N, sides, D0, T = (7, 12), (0.5, 2.0), 0.01, 20.0
    rng = np.random.default_rng(1)
    starts = {"uneven": rng.uniform(0, 1, N), "even across x": np.tile(rng.uniform(0, 1, N[1]), (N[0], 1))}
    for name, w0 in starts.items():
        exact = exact_diffusion_on(w0, D0, T, sides)
        for dt in (20.0, 2.0):
            got = simulate({"w": w0}, make_stepper(N, dt, lambda w: D0 + 0 * w, sides), dt, T).final["w"]
            err = np.abs(got - exact).max()
            print(f"    {name}, dt {dt:g}: {err:.1e} from exact")
            assert err < 1e-11, (name, dt)

def strip_start(N, sides, seed=0):
    """A wet patch with two dyes in it, nowhere near symmetric, on a sheet of that shape."""
    x, y = np.linspace(0, sides[0], N[0]), np.linspace(0, sides[1], N[1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    w = diffusion.dome(X, Y, 0.4 * sides[0], 0.3 * sides[1], 0.45 * min(sides), 0.9)
    return {"w": w, "a": 0.7 * w * (X > 0.4 * sides[0]), "a bound": 0 * w, "b": 0.3 * w, "b bound": 0.1 * w}

STRIP_DYES = {"a": {"D_d": 2e-9, "k_a": 0.05, "k_r": 0.02}, "b": {"D_d": lambda w: 1e-9 * w, "k_a": 0.02, "k_r": 0.05}}

def test_a_square_sheet_given_as_a_pair_is_the_same_run():
    N, side = 20, 0.03
    f0 = strip_start((N, N), (side, side))
    one = simulate(f0, make_stepper(N, 2.0, Diffusivity("LETd"), side, STRIP_DYES, tol=1e-4), 2.0, 20.0).final
    two = simulate(f0, make_stepper((N, N), 2.0, Diffusivity("LETd"), (side, side), STRIP_DYES, tol=1e-4), 2.0, 20.0).final
    assert all(np.array_equal(one[name], two[name]) for name in one)

def test_turning_the_sheet_a_quarter_turn_turns_the_run():
    N, sides = (16, 27), (0.02, 0.045)
    f0 = strip_start(N, sides)
    upright = simulate(f0, make_stepper(N, 2.0, Diffusivity("LETd"), sides, STRIP_DYES, tol=1e-4), 2.0, 30.0).final
    turned = simulate({name: f.T for name, f in f0.items()},
                      make_stepper(N[::-1], 2.0, Diffusivity("LETd"), sides[::-1], STRIP_DYES, tol=1e-4), 2.0, 30.0).final
    worst = max(np.abs(upright[name] - turned[name].T).max() for name in f0)
    print(f"    the two runs differ by {worst:.1e}")
    assert worst < 1e-12
    assert np.abs(upright["w"] - f0["w"]).max() > 0.05         # and the run did something

def test_a_sheet_that_is_not_square_keeps_water_and_dyes_and_nothing_goes_negative():
    N, sides = (16, 27), (0.02, 0.045)
    f0 = strip_start(N, sides)
    for limiter in (None, "koren"):
        f = simulate(f0, make_stepper(N, 2.0, Diffusivity("LETd"), sides, STRIP_DYES, tol=1e-4, limiter=limiter), 2.0, 60.0).final
        assert all(f[name].min() >= 0 for name in f) and f["w"].max() <= 1
        drift = {"w": total_water(f["w"]) / total_water(f0["w"]) - 1}
        for dye in STRIP_DYES:
            drift[dye] = (total_water(f[dye]) + total_water(f[dye + " bound"])) / (total_water(f0[dye]) + total_water(f0[dye + " bound"])) - 1
        print(f"    limiter {limiter}: drift " + ", ".join(f"{name} {d:.1e}" for name, d in drift.items()))
        assert all(abs(d) < 1e-12 for d in drift.values()), drift

def test_water_that_is_even_across_the_sheet_stays_even_and_runs_like_water_that_is_almost_even():
    # water that is the same all along x is advanced as one line; a speck in one corner makes it take the general way
    N, sides = (6, 40), (0.005, 0.04)
    y = np.linspace(0, sides[1], N[1])
    w0 = np.tile(0.9 * np.exp(-((y - 0.012) / 0.004)**2), (N[0], 1))
    speck = w0.copy(); speck[0, 12] += 1e-10
    for D_w in (Diffusivity("LETd"), lambda w: 1e-7 + 0 * w):
        even = simulate({"w": w0}, make_stepper(N, 2.0, D_w, sides, tol=1e-5), 2.0, 40.0).final["w"]
        almost = simulate({"w": speck}, make_stepper(N, 2.0, D_w, sides, tol=1e-5), 2.0, 40.0).final["w"]
        assert np.array_equal(even, np.tile(even[0], (N[0], 1)))                  # still exactly even
        assert abs(total_water(even) / total_water(w0) - 1) < 1e-13
        print(f"    even and almost even differ by {np.abs(even - almost).max():.1e}; the water moved by {np.abs(even - w0).max():.2f}")
        assert np.abs(even - almost).max() < 1e-8 and np.abs(even - w0).max() > 0.01

def strip_in_water(N, sides, depth):
    x, y = np.linspace(0, sides[0], N[0]), np.linspace(0, sides[1], N[1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    bath = Y <= depth + 1e-12
    return y, Y, bath, np.where(bath, 1.0, 0.0)

def test_held_water_stays_exactly_as_it_is_and_feeds_the_rest_of_the_sheet():
    N, sides = (5, 41), (0.004, 0.04)
    y, Y, bath, w0 = strip_in_water(N, sides, 0.005)
    w0[bath] = 0.8 + 0.2 * np.random.default_rng(2).uniform(size=bath.sum())     # held as the fields give it, not at some fixed value
    step = make_stepper(N, 1.0, Diffusivity("LETd"), sides, tol=1e-4, held=bath)
    run = simulate({"w": w0}, step, 1.0, 30.0)
    W = run.frames["w"]
    assert all(np.array_equal(frame[bath], w0[bath]) for frame in W)
    totals = [total_water(frame) for frame in W]
    assert all(b > a for a, b in zip(totals, totals[1:])) and totals[-1] > 1.5 * totals[0]
    assert W.min() >= 0 and W.max() <= 1
    assert step.info["held"] == bath.sum()
    print(f"    the sheet's water grew {totals[-1] / totals[0]:.2f} times; the held points did not change")

def test_water_climbs_from_held_water_as_the_square_root_of_time():
    # from held water into a long dry strip, the profile depends only on height / sqrt(time)
    for D_w, T in ((Diffusivity("power", D0=2e-6, m=2), 100.0), (Diffusivity("LETd"), 60.0)):
        N, sides = (3, 161), (0.002, 0.08)
        y, Y, bath, w0 = strip_in_water(N, sides, 0.01)
        run = simulate({"w": w0}, make_stepper(N, T / 4, D_w, sides, tol=1e-4, held=bath), T / 4, 4 * T, n_frames=16)
        climbed = [front_height(run.at(t)[0]["w"][1], y) - 0.01 for t in (T, 4 * T)]
        print(f"    {D_w.label}: climbed {1000 * climbed[0]:.2f} mm by t = {T:g} s and {1000 * climbed[1]:.2f} mm by {4 * T:g} s, ratio {climbed[1] / climbed[0]:.3f}")
        assert run.final["w"][1, -20:].max() < 1e-9                        # the far end is still dry: the strip is long enough
        assert climbed[0] > 10 * (y[1] - y[0]) and abs(climbed[1] / climbed[0] - 2) < 0.04

def test_between_two_held_ends_the_water_settles_to_the_steady_profile():
    # constant D: a straight line between the held values; D = D0 w: w^2 is the straight line
    N, sides, lo, hi = (3, 33), (0.002, 0.032), 0.2, 1.0
    y = np.linspace(0, sides[1], N[1])
    held = np.zeros(N, dtype=bool); held[:, 0] = held[:, -1] = True
    w0 = np.zeros(N); w0[:, 0], w0[:, -1] = hi, lo
    line = hi + (lo - hi) * y / sides[1]
    for name, D_w, steady in (("constant", lambda w: 1e-6 + 0 * w, line), ("D0 w", Diffusivity("power", D0=1e-6, m=1), np.sqrt(hi**2 + (lo**2 - hi**2) * y / sides[1]))):
        f = simulate({"w": w0}, make_stepper(N, 100.0, D_w, sides, tol=1e-4, held=held), 100.0, 20000.0).final["w"]
        err = np.abs(f - steady[None, :]).max()
        print(f"    {name}: {err:.1e} from the steady profile")
        assert err < (1e-9 if name == "constant" else 2e-4), name
    # and a sheet that starts on the steady profile stays on it
    stay = simulate({"w": np.tile(line, (N[0], 1))}, make_stepper(N, 100.0, lambda w: 1e-6 + 0 * w, sides, held=held), 100.0, 1000.0).final["w"]
    assert np.abs(stay - line[None, :]).max() < 1e-13

def test_dyes_are_kept_and_are_carried_out_of_held_water():
    N, sides = (9, 41), (0.008, 0.04)
    y, Y, bath, w0 = strip_in_water(N, sides, 0.005)
    X = np.linspace(0, sides[0], N[0])[:, None] + 0 * Y
    spot = np.exp(-((X - 0.003)**2 + (Y - 0.005)**2) / 0.001**2)              # at the top of the held water, off-centre
    dried = np.exp(-((X - 0.005)**2 + (Y - 0.012)**2) / 0.001**2)             # and one on dry paper above it
    f0 = {"w": w0, "a": spot, "a bound": 0 * spot, "b": 0 * spot, "b bound": dried}
    dyes = {"a": {"D_d": 3e-10, "k_a": 0.05, "k_r": 0.2}, "b": {"D_d": 3e-10, "k_a": 0.05, "k_r": 0.2}}
    f = simulate(f0, make_stepper(N, 1.0, Diffusivity("LETd"), sides, dyes, tol=1e-4, held=bath), 1.0, 60.0).final
    area = cell_areas(N)
    for dye, start in (("a", spot), ("b", dried)):
        amount = f[dye] + f[dye + " bound"]
        assert amount.min() >= 0 and abs((area * amount).sum() / (area * start).sum() - 1) < 1e-12, dye
        height = lambda a: (area * a * Y).sum() / (area * a).sum()
        print(f"    dye {dye}: centre from {1000 * height(start):.1f} mm to {1000 * height(amount):.1f} mm")
        assert height(amount) > height(start) + 0.002, dye                    # carried upwards with the water
    left = (area * (f["a"] + f["a bound"]))[bath].sum() / (area * spot)[bath].sum()
    print(f"    {left:.0%} of the dye that was in the held water is still there")
    assert left < 0.8                                                         # the water leaving the held points took dye with it

def test_a_strip_runs_the_same_however_many_points_wide_it_is():
    # nothing varies across the strip, so its width in points must not matter: water, held water and dye
    sides, Ny = (0.008, 0.04), 41
    def column(Nx):
        y, Y, bath, w0 = strip_in_water((Nx, Ny), sides, 0.005)
        band = np.exp(-((Y - 0.012) / 0.002)**2)
        dyes = {"a": {"D_d": 3e-10, "k_a": 0.05, "k_r": 0.2}}
        step = make_stepper((Nx, Ny), 1.0, Diffusivity("LETd"), sides, dyes, tol=1e-4, held=bath)
        f = simulate({"w": w0, "a": 0 * band, "a bound": band}, step, 1.0, 40.0).final
        assert all(np.abs(f[name] - f[name][:1]).max() < 1e-13 for name in f)
        return {name: f[name][0] for name in f}
    narrow, wide = column(3), column(8)
    worst = max(np.abs(narrow[name] - wide[name]).max() for name in narrow)
    print(f"    3 points wide and 8 points wide differ by {worst:.1e}")
    assert worst < 1e-12 and narrow["a"].max() > 0.05

def test_a_strip_in_water_runs_nearly_the_same_in_single_precision():
    N, sides = (5, 41), (0.004, 0.04)
    y, Y, bath, w0 = strip_in_water(N, sides, 0.005)
    band = np.exp(-((Y - 0.012) / 0.002)**2)
    dyes = {"a": {"D_d": 3e-10, "k_a": 0.05, "k_r": 0.2}}
    runs = {}
    for precision in ("float64", "float32"):
        step = make_stepper(N, 1.0, Diffusivity("LETd"), sides, dyes, tol=1e-3, held=bath, precision=precision)
        runs[precision] = simulate({"w": w0, "a": 0 * band, "a bound": band}, step, 1.0, 20.0).final
    worst = max(np.abs(runs["float64"][name] - runs["float32"][name]).max() for name in runs["float64"])
    print(f"    single and double precision differ by {worst:.1e}")
    assert worst < 1e-3 and np.array_equal(runs["float32"]["w"][bath], w0[bath]) and runs["float32"]["w"][2, 12] > 0.5

def test_dried_dye_on_paper_that_is_barely_damp_stays_finite_and_is_kept():
    # as the water reaches a dried spot, the paper under it passes through the smallest numbers there are; a
    # concentration (dye / water) there is beyond the largest.  Start in that state, in either precision
    N, sides = (7, 31), (0.006, 0.03)
    y, Y, bath, w0 = strip_in_water(N, sides, 0.005)
    X = np.linspace(0, sides[0], N[0])[:, None] + 0 * Y
    spot = diffusion.dome(X, Y, 0.003, 0.009, 0.0025)
    for precision, barely in (("float64", 1e-310), ("float32", 1e-42)):
        w = np.where(Y > 0.0065, barely * (Y < 0.012), np.where(bath, 1.0, 0.6))    # wet up to 6 mm, then barely damp, then dry
        f0 = {"w": w, "a": 0.5 * spot, "a bound": 0.5 * spot}
        dyes = {"a": {"D_d": diffusion.pore_diffusivity(4e-10, 0.7), "k_a": 0.05, "k_r": 0.2}}
        f = simulate(f0, make_stepper(N, 1.0, Diffusivity("LETd"), sides, dyes, tol=1e-3, held=bath, precision=precision), 1.0, 30.0).final
        amount = f["a"] + f["a bound"]
        drift = (cell_areas(N) * amount).sum() / (cell_areas(N) * spot).sum() - 1
        moved = ((cell_areas(N) * amount * Y).sum() / (cell_areas(N) * amount).sum() - 0.009) * 1000
        print(f"    {precision}: dye drift {drift:.1e}, carried up {moved:.1f} mm")
        assert all(np.isfinite(a).all() and a.min() >= 0 for a in f.values()), precision
        assert abs(drift) < (1e-12 if precision == "float64" else 1e-4) and moved > 2, precision

def test_held_must_be_a_grid_of_true_and_false_of_the_fields_shape_and_none_held_changes_nothing():
    N, sides = (6, 9), (0.006, 0.009)
    for held, word in ((np.zeros((9, 6), dtype=bool), "shape"), (np.ones(N), "True and False")):
        try:
            make_stepper(N, 1.0, Diffusivity("LETd"), sides, held=held)
        except ValueError as e:
            assert word in str(e), e
        else:
            raise AssertionError(f"expected ValueError for held = {held.dtype} {held.shape}")
    f0 = strip_start(N, sides)
    plain = simulate(f0, make_stepper(N, 1.0, Diffusivity("LETd"), sides, STRIP_DYES), 1.0, 5.0).final
    none_held = simulate(f0, make_stepper(N, 1.0, Diffusivity("LETd"), sides, STRIP_DYES, held=np.zeros(N, dtype=bool)), 1.0, 5.0).final
    assert all(np.array_equal(plain[name], none_held[name]) for name in plain)

def test_bad_grid_sizes_and_sheets_raise():
    for N, sheet in (((6, 1), 1.0), (1, 1.0), (6.5, 1.0), ((6, 9), (0.1, 0.0)), (6, -1.0)):
        try:
            make_stepper(N, 1.0, Diffusivity("LETd"), sheet)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for N = {N}, sheet = {sheet}")

def test_report_and_gif_name_describe_a_sheet_that_is_not_square():
    N, sides = (5, 21), (0.02, 0.1)
    y, Y, bath, w0 = strip_in_water(N, sides, 0.01)
    step = make_stepper(N, 1.0, Diffusivity("LETd"), sides, tol=1e-3, held=bath)
    run = simulate({"w": w0}, step, 1.0, 5.0)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        report(run, Diffusivity("LETd"), sides, 1.0, step)
    text = out.getvalue()
    print("    " + text.replace("\n", "\n    "))
    assert "on a 2x10 cm sheet" in text and "N = 5 x 21" in text and "held at 15 grid points" in text
    assert "wet area (w > 0.001): 2.50 cm² at t = 0" in text                  # 2 cm wide, and the cells of the three rows in the water
    assert gif_name("strip", Diffusivity("LETd"), sides, N, 6, 1200, "png") == "strip_LETd_sheet2x10cm_N5x21_dt6_T1200.png"
    assert gif_name("drop", Diffusivity("LETd"), 0.05, 64, 0.1, 600) == "drop_LETd_sheet5cm_N64_dt0.1_T600.gif"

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
