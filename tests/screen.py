"""How close is a run to a better one, as seen on screen?  The four numbers and their targets:

    mean colour difference (CIE delta E 2000)       < 0.5       (1 is about the smallest difference an eye can see)
    its 99th percentile                             < 1.0
    how far the boundaries between dyes move        < 0.5 pixel
    RMS error of the red, green and blue levels     < 0.5 of 255

    python tests/screen.py                        # the three-dyes notebook as it is, against twice the grid
    python tests/screen.py 256 512                # grid 256 against grid 512
    python tests/screen.py 128 128 --tol 1e-3 1e-5    # same grid, looser against tighter steps: the time error alone
    python tests/screen.py 128 256 --tol 1e-5 1e-5    # tight steps on both: the grid error alone
    python tests/screen.py 128 256 --pixels 400   # for a picture 400 pixels across (default 727: the notebook's movie)

Both runs are drawn the way the notebook draws the paper (inks mixing, its gamma, smooth between grid points) at
the size it has on screen, and compared frame by frame; the worst frame counts.  compare() does the same for any
two runs.  At one tol the time error grows with the grid, so to see the grid's error alone use a tight tol on both.  The reference has an error of its own: halving the grid spacing roughly halves the dyes' error, so
the true error of a run is about twice its distance from a run on twice the grid.
"""
import os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy.spatial import cKDTree
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.measure import find_contours
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helpers import _mix_colours, simulate

TARGETS = {"mean dE00": 0.5, "99th percentile dE00": 1.0, "dye boundary shift, pixels": 0.5, "RMS RGB, levels": 0.5}


class Picture:
    """The paper as drawn on screen, pixels x pixels: picture(amounts) -> (pixels, pixels, 3) levels 0..255.
    amounts is one (N, N) array per dye, colours their colours; scale and gamma as in the notebook's style."""
    def __init__(self, N, colours, pixels, scale=1.0, gamma=1.0):
        self.colours, self.scale, self.gamma = [to_rgb(c) for c in colours], scale, gamma
        self.fig = plt.figure(figsize=(pixels / 100, pixels / 100), dpi=100)
        ax = self.fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        self.image = ax.imshow(np.ones((N, N, 3)), origin="lower", extent=[0, 1, 0, 1], interpolation="bilinear")

    def __call__(self, amounts):
        rgb = _mix_colours(amounts, self.colours, [self.scale] * len(amounts), self.gamma)
        self.image.set_data(rgb.transpose(1, 0, 2))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        plt.close(self.fig)


def colour_errors(picture, reference):
    """(mean dE00, 99th percentile dE00, RMS of the RGB levels) between two pictures."""
    dE = deltaE_ciede2000(rgb2lab(picture / 255.0), rgb2lab(reference / 255.0))
    return dE.mean(), np.percentile(dE, 99), np.sqrt(np.mean((picture.astype(float) - reference)**2))


def _points(curves, N, spacing):
    """Contour lines from find_contours on an N x N grid, as points in sheet units every `spacing`."""
    out = []
    for c in curves:
        c = c / (N - 1)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        if s[-1] > 0:
            t = np.linspace(0, s[-1], max(2, int(s[-1] / spacing) + 1))
            out.append(np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])])
    return np.concatenate(out) if out else np.zeros((0, 2))


def _shift(here, there, pixels):
    """Distances (pixels) from each point of the reference's line to the run's line."""
    return cKDTree(here).query(there)[0] * pixels if len(here) and len(there) else np.zeros(0)


def boundary_shift(amounts, ref_amounts, pixels):
    """(mean, largest) distance in pixels from the reference's boundaries between dyes to the run's.  A boundary
    is where two dyes are equally strong; it counts where they are strong enough to see (amounts above 0.01)."""
    d = []
    for i in range(len(amounts)):
        for j in range(i + 1, len(amounts)):
            a, b = amounts[i] - amounts[j], ref_amounts[i] - ref_amounts[j]
            there = _points(find_contours(b, 0.0, mask=(ref_amounts[i] + ref_amounts[j]) > 1e-2), b.shape[0], 0.05 / pixels)
            here = _points(find_contours(a, 0.0, mask=(amounts[i] + amounts[j]) > 1e-3), a.shape[0], 0.05 / pixels)
            d.append(_shift(here, there, pixels))
    d = np.concatenate(d) if d else np.zeros(0)
    return (d.mean(), d.max()) if len(d) else (0.0, 0.0)


def edge_shift(w, ref_w, pixels, level=1e-3):
    """(mean, largest) distance in pixels from the reference's wet edge (w = level) to the run's."""
    d = _shift(_points(find_contours(w, level), w.shape[0], 0.05 / pixels),
               _points(find_contours(ref_w, level), ref_w.shape[0], 0.05 / pixels), pixels)
    return (d.mean(), d.max()) if len(d) else (0.0, 0.0)


def compare(run, ref, mix, pixels=727, scale=1.0, gamma=1.0, edge=1e-3):
    """Worst-frame on-screen differences between two runs (helpers.Run) at the times they both kept.
    mix = {colour: [field, ...]} as in the notebook's style.  Returns {name: value}, the TARGETS first."""
    amounts = lambda r, k: [sum(np.asarray(r.frames[f][k], float) for f in fields) for fields in mix.values()]
    pairs = [(k, int(np.argmin(np.abs(ref.times - t)))) for k, t in enumerate(run.times) if np.abs(ref.times - t).min() < 1e-6]
    here, there = (Picture(r.frames["w"].shape[1], list(mix), pixels, scale, gamma) for r in (run, ref))
    rows = []
    for k, kr in pairs:
        a, b = amounts(run, k), amounts(ref, kr)
        rows.append(colour_errors(here(a), there(b)) + boundary_shift(a, b, pixels)
                    + edge_shift(run.frames["w"][k], ref.frames["w"][kr], pixels, edge))
    here.close(); there.close()
    worst = np.max(rows, axis=0)
    return {"mean dE00": worst[0], "99th percentile dE00": worst[1], "dye boundary shift, pixels": worst[3],
            "RMS RGB, levels": worst[2], "largest dye boundary shift, pixels": worst[4],
            "wet edge shift, pixels": worst[5], "largest wet edge shift, pixels": worst[6], "frames": len(pairs)}


def show(result, title):
    print(title)
    for name, value in result.items():
        if name in TARGETS:
            print(f"  {name:<36} {value:7.3f}   target < {TARGETS[name]:g}   {'ok' if value < TARGETS[name] else 'MISSED'}")
        elif name != "frames":
            print(f"  {name:<36} {value:7.3f}")
    print(f"  (worst of {result['frames']} frames)", flush=True)


def three_dyes(N, tol, n_frames=20):
    """The three-dyes notebook's run on an N x N grid with adaptive steps: (run, mix, gamma)."""
    from test_notebooks import load
    ns = load("three dyes.ipynb", N=N)
    dt = ns["T"] / n_frames
    step = ns["make_stepper"](N, dt, ns["D_w"], ns["sheet"], ns["dyes"], tol=tol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = simulate(ns["fields0"], step, dt, ns["T"], n_frames)
    look = ns["style"]["dyes"]
    return run, look["mix"], look.get("gamma", 1.0), step.info


if __name__ == "__main__":
    args = sys.argv[1:]
    def option(name, default, count=1):
        if name not in args:
            return default
        i = args.index(name); values = [float(v) for v in args[i + 1:i + 1 + count]]; del args[i:i + 1 + count]
        return values if count > 1 else values[0]
    from test_notebooks import load
    notebook = load("three dyes.ipynb")
    tol, ref_tol = option("--tol", [notebook["tol"]] * 2, 2)          # default: the notebook's own tol for both
    pixels = int(option("--pixels", 727))
    N = int(args[0]) if args else notebook["N"]
    N_ref = int(args[1]) if len(args) > 1 else 2 * N
    run, mix, gamma, info = three_dyes(N, tol)
    print(f"N = {N}, tol = {tol:g}: {info['substeps']} steps, {run.elapsed:.0f} s", flush=True)
    ref, _, _, info = three_dyes(N_ref, ref_tol)
    print(f"N = {N_ref}, tol = {ref_tol:g}: {info['substeps']} steps, {ref.elapsed:.0f} s", flush=True)
    show(compare(run, ref, mix, pixels, gamma=gamma), f"three dyes at N = {N}, tol = {tol:g} against N = {N_ref}, tol = {ref_tol:g}, {pixels} pixels across:")
