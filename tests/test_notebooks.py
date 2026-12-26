"""The water notebooks run on the shared solver of the diffusion package; 'three dyes' starts from three equal drops (domes, as in
'water drop') at the corners of an equilateral triangle, 'mixed drop' from one drop of black ink, and 'paper strip'
from a dried spot of that ink on a strip that stands in water.  The notebooks' setup cells are run here (not the run, GIF or plot cells).
Run from anywhere: python tests/test_notebooks.py"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import warnings; warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import diffusion


def load(notebook, **change):
    """Run a notebook's code cells, except the run / movie / look-around cells, and return its variables.
    change = {name: value} replaces the notebook's own setting of that name (a line `name = ...`), e.g. N=64."""
    import re
    nb = json.load(open(os.path.join(repo, notebook)))
    ns, changed = {}, set()
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] != "code" or "= simulate(" in s or "movie(run" in s or s.startswith("frame(run") or "run.at(" in s or s.startswith("compare("):
            continue
        for name, value in change.items():
            s, n = re.subn(rf"^{name}\s*=[^=].*$", f"{name} = {value!r}", s, flags=re.M)
            changed |= {name} if n else set()
        exec("\n".join(l for l in s.splitlines() if not l.lstrip().startswith("%")), ns)
    assert changed == set(change), f"{notebook} has no setting for {set(change) - changed}"
    return ns


def check_uses_the_shared_solver(ns):
    assert ns["make_stepper"] is diffusion.make_stepper
    assert isinstance(ns["D_w"], diffusion.Diffusivity)
    for name in ("assemble", "cell_areas", "total_water"):           # no private copies left in the notebook
        assert name not in ns or ns[name] is getattr(diffusion, name), name


def test_water_drop_uses_the_shared_solver():
    check_uses_the_shared_solver(load("water drop.ipynb"))


def test_water_drop_takes_adaptive_steps():
    ns = load("water drop.ipynb")
    assert ns["tol"] is not None and 0 < ns["tol"] <= 1e-3
    assert abs(round(ns["T"] / ns["dt"]) * ns["dt"] - ns["T"]) < 1e-9          # dt is the frame spacing: a whole number of them
    cells = ["".join(c["source"]) for c in json.load(open(os.path.join(repo, "water drop.ipynb")))["cells"] if c["cell_type"] == "code"]
    runs = [s for s in cells if "make_stepper(" in s]
    assert len(runs) == 1 and "tol=tol" in runs[0] and "report(run, D_w, sheet, dt, step)" in runs[0]


def test_three_dyes_uses_the_shared_solver():
    check_uses_the_shared_solver(load("three dyes.ipynb"))


def test_three_dyes_starts_with_three_equal_domes_on_an_equilateral_triangle():
    from scipy.ndimage import maximum_filter
    ns = load("three dyes.ipynb")
    B, c = np.array(ns["drops"]), np.array(ns["centre"])
    assert B.shape == (3, 2)
    sides = [np.linalg.norm(B[i] - B[(i + 1) % 3]) for i in range(3)]
    assert np.allclose(sides, sides[0], rtol=1e-12)                   # evenly spaced
    assert np.allclose(np.linalg.norm(B - c, axis=1), ns["distance"], rtol=1e-12)
    w0, X, Y, h = ns["w0"], ns["X"], ns["Y"], ns["h"]
    assert w0.min() >= 0 and w0.max() <= 1
    from scipy.ndimage import label, center_of_mass
    tops = (w0 == maximum_filter(w0, size=3)) & (w0 > 0.5 * ns["peak"])
    groups, n = label(tops, np.ones((3, 3)))          # a drop between grid points has two equal tops side by side
    found = np.array([(np.mean(X[groups == k]), np.mean(Y[groups == k])) for k in range(1, n + 1)])
    print(f"    drops at {np.round(B, 3).tolist()}, peaks found at {np.round(found, 3).tolist()}")
    assert len(found) == 3                                            # three separate drops ...
    for b in B:
        assert np.min(np.linalg.norm(found - b, axis=1)) <= h        # ... one at each corner
    R = ns["radius"]
    water, expected = diffusion.total_water(w0), 3 * ns["peak"] * np.pi * R**2 / 2
    print(f"    total water {water:.6g}, three domes {expected:.6g}")
    assert abs(water / expected - 1) < 2e-3                           # three whole domes, apart and none cut off
    for b in B:                                                       # the same dome as in water drop: dry from R on
        r = np.hypot(X - b[0], Y - b[1])
        mine = r < R
        assert np.allclose(w0[mine], ns["peak"] * (1 - r[mine]**2 / R**2), rtol=1e-12, atol=1e-15)
    assert np.all(w0[np.min([np.hypot(X - b[0], Y - b[1]) for b in B], axis=0) >= R] == 0)
    drop = load("water drop.ipynb")
    assert drop["drops"][0][2] == R                                   # and the same size


def test_three_dyes_drops_sit_in_the_middle_of_the_sheet():
    # the triangle has a corner up, so its centroid is below the middle of its height: what is centred on the
    # sheet is the drops themselves, as far from the top edge as from the bottom, and from the left as from the right
    ns = load("three dyes.ipynb")
    B, R = np.array(ns["drops"]), ns["radius"]
    lo, hi = B.min(axis=0) - R, B.max(axis=0) + R
    print(f"    the drops span x {lo[0]:.4f} to {hi[0]:.4f}, y {lo[1]:.4f} to {hi[1]:.4f}")
    assert np.allclose(lo + hi, 1.0, atol=1e-12)
    assert lo.min() > 0 and hi.max() < 1                              # and they are on the sheet


def test_three_dyes_each_drop_carries_its_own_dye():
    ns = load("three dyes.ipynb")
    f0, dyes, B, X, Y, w0 = ns["fields0"], ns["dyes"], np.array(ns["drops"]), ns["X"], ns["Y"], ns["w0"]
    assert len(dyes) == 3 and set(f0) == {"w", *dyes, *(n + " bound" for n in dyes)}
    assert np.array_equal(f0["w"], w0)
    assert np.allclose(sum(f0[n] for n in dyes), w0, rtol=1e-14, atol=0)      # all the water starts dyed
    for n, b in zip(dyes, B):
        i, j = np.unravel_index(np.argmax(f0[n]), w0.shape)
        assert np.hypot(X[i, j] - b[0], Y[i, j] - b[1]) <= ns["h"], n           # each dye sits on its own drop
        assert np.all(f0[n + " bound"] == 0) and f0[n].min() >= 0
    assert all(np.isfinite(f0[n]).all() for n in f0)

def test_three_dyes_fields_fit_the_stepper_and_the_picture():
    ns = load("three dyes.ipynb")
    step = diffusion.make_stepper(ns["N"], ns["dt"], ns["D_w"], ns["sheet"], ns["dyes"], tol=ns["tol"])   # as the notebook runs it
    out = step(ns["fields0"])
    assert set(out) == set(ns["fields0"])
    mix = ns["style"]["dyes"]["mix"]
    assert {f for parts in mix.values() for f in parts} == set(ns["fields0"]) - {"w"}   # the picture shows all the dye

def test_mixed_drop_starts_with_one_evenly_mixed_dome_in_the_middle():
    from diffusion import make_grid
    ns = load("mixed drop.ipynb")
    check_uses_the_shared_solver(ns)
    N, f = ns["N"], ns["fields0"]
    x, h, X, Y = make_grid(N)
    assert ns["drop"] == (0.5, 0.5)
    assert np.array_equal(f["w"], diffusion.dome(X, Y, 0.5, 0.5, ns["radius"], ns["peak"]))
    assert np.allclose(f["w"], f["w"][::-1, :]) and np.allclose(f["w"], f["w"].T)          # centred
    assert set(ns["mix"]) == set(ns["dyes"])
    for name, share in ns["mix"].items():                         # the same concentration in all of the drop's water
        assert np.array_equal(f[name], share * f["w"]) and not f[name + " bound"].any()


def test_mixed_drop_is_drawn_black_in_the_middle_and_white_where_there_is_no_ink():
    from diffusion import Panels
    ns = load("mixed drop.ipynb", N=32)
    f, look = ns["fields0"], ns["style"]["dyes"]
    assert {field for parts in look["mix"].values() for field in parts} == set(f) - {"w"}     # the picture shows all the dye
    assert set(look["labels"].values()) == set(ns["dyes"])                                    # under the dyes' own names
    rgb = np.asarray(Panels(f, style=ns["style"], only=["dyes"]).maps["dyes"].get_array()).transpose(1, 0, 2)
    i = ns["N"] // 2
    print(f"    the drop's centre is drawn {np.round(rgb[i, i], 3)}, a corner {rgb[0, 0]}")
    assert rgb[i, i].max() < 0.25 and np.ptp(rgb[i, i]) < 1e-12              # dark, and neither bluish, reddish nor yellowish
    assert np.allclose(rgb[f["w"] == 0], 1.0, rtol=0, atol=1e-12)            # dry paper stays white


def test_mixed_drop_separates_the_dyes_in_the_order_of_their_binding():
    # on a small grid: the weaker a dye binds, the further out it gets, and everything is conserved
    from diffusion import simulate
    ns = load("mixed drop.ipynb", N=48, T=120.0)
    N, f0, dyes = ns["N"], ns["fields0"], ns["dyes"]
    step = diffusion.make_stepper(N, ns["dt"], diffusion.thickened(ns["D_w"], ns["thicken"]), ns["sheet"], dyes, tol=ns["tol"], sites=ns["sites"])
    f = simulate(f0, step, ns["dt"], ns["T"]).final
    for name in dyes:
        total = f[name] + f[name + " bound"]
        assert abs(diffusion.total_water(total) / diffusion.total_water(f0[name]) - 1) < 1e-12 and min(f[name].min(), f[name + " bound"].min()) >= -1e-15
    assert abs(diffusion.total_water(f["w"]) / diffusion.total_water(f0["w"]) - 1) < 1e-12
    if ns["sites"] is not None:
        assert sum(f[name + " bound"] for name in dyes).max() <= ns["sites"] * (1 + 1e-12)
    x, h, X, Y = diffusion.make_grid(N)
    r2 = (X - 0.5)**2 + (Y - 0.5)**2
    spread = {name: np.sum(diffusion.cell_areas(N).numpy() * (f[name] + f[name + " bound"]) * r2) / diffusion.total_water(f[name] + f[name + " bound"]) for name in dyes}
    K = {name: p["k_a"] / p["k_r"] for name, p in dyes.items()}
    by_binding = sorted(dyes, key=lambda name: K[name])           # weakest binder first
    print("    mean square distance from the centre: " + ", ".join(f"{name} (K = {K[name]:g}) {spread[name]:.4f}" for name in by_binding))
    assert all(spread[a] > 1.05 * spread[b] for a, b in zip(by_binding, by_binding[1:]))


def test_dye_effects_runs_every_mechanism_and_each_one_changes_the_picture():
    # the notebook's cases, on a small grid for a short time: each must run on the shared solver, keep the water and
    # the dyes conserved and >= 0, and (apart from the first of its section) differ from the first of its section
    from diffusion import simulate
    ns = load("dye effects.ipynb", N=24, T=45.0)
    assert ns["make_stepper"] is diffusion.make_stepper
    assert [key.split()[0] for key in ns["effects"]] == ["1", "3", "4", "5", "6", "7", "8", "9"]     # 2 is on in all of them
    names, fields0 = ns["names"], ns["fields0"]
    amount = lambda f, n: diffusion.total_water(f[n]) + diffusion.total_water(f[n + " bound"])
    for key, cases in ns["effects"].items():
        first = None
        for label, options in cases.items():
            step = diffusion.make_stepper(ns["N"], ns["dt"], options.get("D_w", ns["D_w"]), ns["sheet"], options.get("dyes", ns["plain"]),
                                      tol=ns["tol"], sites=options.get("sites"), cross=options.get("cross"))
            f = simulate(fields0, step, ns["dt"], ns["T"]).final
            assert abs(diffusion.total_water(f["w"]) / diffusion.total_water(fields0["w"]) - 1) < 1e-12, label
            assert f["w"].min() >= 0 and f["w"].max() <= 1 + ns["tol"], label
            for n in names:
                assert abs(amount(f, n) / amount(fields0, n) - 1) < 1e-12 and min(f[n].min(), f[n + " bound"].min()) >= -1e-15, (label, n)
            if "sites" in options:
                assert sum(f[n + " bound"] for n in names).max() <= options["sites"] * (1 + 1e-12), label
            if first is None:
                first = f
            else:
                change = max(np.abs(f[n] + f[n + " bound"] - first[n] - first[n + " bound"]).max() for n in names)
                print(f"    {key}: {label!r} changes the dyes by up to {change:.3f}")
                assert change > 1e-3, (key, label, change)       # (the least, "repel", is 0.004 this early on this grid)


def test_paper_strip_starts_dry_above_the_water_with_a_dried_spot_on_the_pencil_line():
    ns = load("paper strip.ipynb", spacing=0.001)
    check_uses_the_shared_solver(ns)
    f, strip, depth, line = ns["fields0"], ns["strip"], ns["depth"], ns["line"]
    assert ns["N"] == (21, 101) and all(a.shape == (21, 101) for a in f.values())
    X, Y = ns["X"], ns["Y"]
    assert X.max() == strip[0] and Y.max() == strip[1]                        # the grid is the strip, in metres
    assert np.array_equal(f["w"], np.where(Y <= depth + 1e-9, 1.0, 0.0))      # full in the water, dry above it
    assert np.array_equal(ns["in_water"], f["w"] == 1) and ns["in_water"][:, :11].all() and not ns["in_water"][:, 11:].any()
    assert line - ns["spot_radius"] > depth                                   # the spot is clear of the water
    r = np.hypot(X - strip[0] / 2, Y - line)
    for name in ns["dyes"]:
        dried = f[name + " bound"]
        assert not f[name].any()                                              # nothing in solution: there is no water there
        assert dried[10, 20] == ns["mix"][name] == dried.max()                # the spot's middle: mid-strip, on the line
        assert not dried[r >= ns["spot_radius"]].any() and (dried[r < 0.9 * ns["spot_radius"]] > 0).all()
        assert not dried[f["w"] > 0].any()
    assert ns["water_edge"](f) == Y[0, 10] and not ns["taken_out"](f)


def test_paper_strip_is_drawn_white_with_a_black_spot_and_the_two_lines():
    from diffusion import Panels
    import matplotlib.pyplot as plt
    ns = load("paper strip.ipynb", spacing=0.001)
    f, look = ns["fields0"], ns["style"]["dyes"]
    assert {field for parts in look["mix"].values() for field in parts} == set(f) - {"w"}     # the picture shows all the dye
    assert set(look["labels"].values()) == set(ns["dyes"])
    assert ns["sides"] == (2.0, 10.0) and set(look["marks"]) == {2.0, 1.0}    # cm: the pencil line and the water's surface
    panels = Panels(f, style=ns["style"], only=["dyes"], sides=ns["sides"], slice_x=ns["slice_x"], size=ns["size"])
    rgb = np.asarray(panels.maps["dyes"].get_array()).transpose(1, 0, 2)
    assert list(panels.maps["dyes"].get_extent()) == [0, 2, 0, 10]
    plt.close(panels.fig)
    print(f"    the spot's middle is drawn {np.round(rgb[10, 20], 3)}")
    assert rgb[10, 20].max() < 0.1 and np.ptp(rgb[10, 20]) < 1e-12            # black, and neither bluish, reddish nor yellowish
    no_ink = sum(f[name + " bound"] for name in ns["dyes"]) == 0
    assert np.allclose(rgb[no_ink], 1.0, rtol=0, atol=1e-12)                  # paper without ink is white, wet or dry


def test_paper_strip_is_taken_out_before_the_water_reaches_the_top_with_the_dyes_drawn_apart_in_order():
    # a short, narrow strip on a coarse grid: 1 cm x 5 cm, a point every mm
    from diffusion import simulate
    ns = load("paper strip.ipynb", strip=(0.01, 0.05), spacing=0.001)
    N, f0, dyes, strip, line, Y = ns["N"], ns["fields0"], ns["dyes"], ns["strip"], ns["line"], ns["Y"]
    step = diffusion.make_stepper(N, ns["dt"], diffusion.thickened(ns["D_w"], ns["thicken"]), strip, dyes, tol=ns["tol"], sites=ns["sites"], held=ns["in_water"])
    run = simulate(f0, step, ns["dt"], ns["T"], stop=ns["taken_out"])
    f, t_end = run.final, run.times[-1]
    edge = ns["water_edge"](f)
    print(f"    taken out after {t_end:g} s with the water's edge at {100 * edge:.1f} cm of {100 * strip[1]:g}")
    assert t_end < ns["T"] and strip[1] - ns["leave"] <= edge < strip[1]      # in time: the top is still dry
    assert all(ns["water_edge"]({"w": frame}) < strip[1] - ns["leave"] for frame in run.frames["w"][:-1])    # and not a step too late
    assert all(np.array_equal(frame[ns["in_water"]], f0["w"][ns["in_water"]]) for frame in run.frames["w"])   # the paper in the water stays full
    assert np.abs(f["w"] - f["w"][:1]).max() == 0                             # the water is the same all the way across
    area, y = diffusion.cell_areas(N).numpy(), Y[0]
    middle = {}
    for name in dyes:
        amount = f[name] + f[name + " bound"]
        assert abs(diffusion.total_water(amount) / diffusion.total_water(f0[name + " bound"]) - 1) < 1e-12 and min(f[name].min(), f[name + " bound"].min()) >= 0
        below = np.cumsum((area * amount).sum(axis=0))
        middle[name] = float(np.interp(0.5 * below[-1], below, y))            # the height with half of the dye below it
    share = {name: p["k_r"] / (p["k_a"] + p["k_r"]) for name, p in dyes.items()}
    by_binding = sorted(dyes, key=lambda name: -share[name])                  # weakest binder first
    print("    " + ", ".join(f"{name} at {100 * middle[name]:.2f} cm (R_f {(middle[name] - line) / (edge - line):.2f}, k_r / (k_a + k_r) = {share[name]:.2f})" for name in by_binding))
    assert all(middle[a] > middle[b] + 0.001 for a, b in zip(by_binding, by_binding[1:]))     # in order, at least 1 mm apart
    assert all(line + 0.003 < middle[name] < edge for name in dyes)           # all carried up from the line, none past the water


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
