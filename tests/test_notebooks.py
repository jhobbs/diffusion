"""The water notebooks run on the shared paper.py, and 'three dyes' starts from three equal Gaussian bumps at the
corners of an equilateral triangle.  The notebooks' setup cells are run here (not the run, GIF or plot cells).
Run from anywhere: python tests/test_notebooks.py"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import warnings; warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
import paper


def load(notebook):
    """Run a notebook's code cells, except the run / GIF / look-around cells, and return its variables."""
    nb = json.load(open(os.path.join(repo, notebook)))
    ns = {}
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] != "code" or "= simulate(" in s or "run.save_gif(" in s or "run.plot(" in s:
            continue
        exec("\n".join(l for l in s.splitlines() if not l.lstrip().startswith("%")), ns)
    return ns


def check_uses_the_shared_solver(ns):
    assert ns["make_stepper"] is paper.make_stepper
    assert isinstance(ns["D_w"], paper.Diffusivity)
    for name in ("assemble", "cell_areas", "total_water"):           # no private copies left in the notebook
        assert name not in ns or ns[name] is getattr(paper, name), name


def test_water_drop_uses_the_shared_solver():
    check_uses_the_shared_solver(load("water drop.ipynb"))


def test_three_dyes_uses_the_shared_solver():
    check_uses_the_shared_solver(load("three dyes.ipynb"))


def test_three_dyes_starts_with_three_equal_bumps_on_an_equilateral_triangle():
    from scipy.ndimage import maximum_filter
    ns = load("three dyes.ipynb")
    B, c = np.array(ns["bumps"]), np.array(ns["centre"])
    assert B.shape == (3, 2)
    sides = [np.linalg.norm(B[i] - B[(i + 1) % 3]) for i in range(3)]
    assert np.allclose(sides, sides[0], rtol=1e-12)                   # evenly spaced
    assert np.allclose(np.linalg.norm(B - c, axis=1), ns["distance"], rtol=1e-12)
    w0, X, Y, h = ns["w0"], ns["X"], ns["Y"], ns["h"]
    assert w0.min() >= 0 and w0.max() <= 1
    tops = (w0 == maximum_filter(w0, size=3)) & (w0 > 0.5 * ns["peak"])
    found = np.c_[X[tops], Y[tops]]
    print(f"    bumps at {np.round(B, 3).tolist()}, peaks found at {np.round(found, 3).tolist()}")
    assert len(found) == 3                                            # three separate bumps ...
    for b in B:
        assert np.min(np.linalg.norm(found - b, axis=1)) <= h        # ... one at each corner
    water, expected = paper.total_water(w0), 3 * ns["peak"] * 2 * np.pi * ns["sigma"]**2
    print(f"    total water {water:.6g}, three Gaussians {expected:.6g}")
    assert abs(water / expected - 1) < 1e-6                           # three whole Gaussians, none cut off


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
