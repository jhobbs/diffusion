"""The trained PINN against the numerical solver, on the run of 'water drop.ipynb': accuracy and time.

    python pinn/benchmark.py [pinn/water_drop_pinn.npz]

Both are asked for the same thing, the notebook's 101 frames (t = 0, 6, ..., 600 s) on an N x N grid, and both are
compared with the same reference (the solver on a 509 grid with tight steps, see make_reference.py) at the times
it was kept whole.  The solver's grid is refined from 64 to 255 and its tol from 1e-3 to 1e-5; the PINN is one
network, evaluated with numpy, with PyTorch on the CPU and on the GPU, and with OpenVINO on the CPU, GPU and NPU.

Errors: the largest and the mean absolute difference from the reference over each grid, then the largest (and the
mean) of those over the compared times.  The reference is interpolated (cubic) to grids that do not share its
points.  Its own error is estimated from the next coarser reference run and printed, since nothing can be shown
to be more accurate than that.
"""
import json, os, sys, time, warnings
import numpy as np
from scipy.interpolate import RectBivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from helpers import make_grid
from paper import Diffusivity, make_stepper, dome
from infer import WaterDropPINN

SHEET, T, DT = 0.05, 600.0, 6.0
DROPS = [(0.5, 0.5, 0.1)]
FRAME_TIMES = np.arange(0, T + DT / 2, DT)


def best_of(f, repeats=3):
    """(f's result, the shortest of `repeats` timings in seconds)."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter(); out = f(); best = min(best, time.perf_counter() - t0)
    return out, best


class Reference:
    def __init__(self):
        ref = np.load(os.path.join(HERE, "ref", "ref_N509_tol1e-05.npz"))
        self.times = [float(t) for t in ref["full_times"] if t >= DT]         # the frame times kept whole
        self.full = {float(t): w.astype(float) for t, w in zip(ref["full_times"], ref["full"])}
        self.x = ref["x"]
        self.splines = {}
        coarse = np.load(os.path.join(HERE, "ref", "ref_N255_tol1e-06.npz"))
        k = [int(np.argmin(np.abs(ref["times"] - t))) for t in self.times]
        d = np.abs(ref["w128"][k] - coarse["w128"][k]) / 3                    # second order: the finer run has 1/4 the error
        self.own = (d.max(axis=(1, 2)).max(), d.mean(axis=(1, 2)).mean())

    def on(self, N, t):
        """The reference at time t on the N x N grid."""
        if (len(self.x) - 1) % (N - 1) == 0:
            s = (len(self.x) - 1) // (N - 1)
            return self.full[t][::s, ::s]
        if t not in self.splines:
            self.splines[t] = RectBivariateSpline(self.x, self.x, self.full[t], kx=3, ky=3)
        g = np.linspace(0, 1, N)
        return self.splines[t](g, g)

    def errors(self, frames, N):
        """frames: {t: (N, N)}.  (largest error over the compared times, mean error averaged over them)."""
        d = [np.abs(frames[t] - self.on(N, t)) for t in self.times]
        return max(e.max() for e in d), float(np.mean([e.mean() for e in d]))


def solver_run(N, tol):
    """The notebook's run: 100 calls of the stepper, every frame kept.  {t: w}."""
    x, h, X, Y = make_grid(N)
    f = {"w": np.minimum(sum(dome(X, Y, *d) for d in DROPS), 1.0)}
    step = make_stepper(N, DT, Diffusivity("LETd"), SHEET, tol=tol)
    frames = {0.0: f["w"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(1, len(FRAME_TIMES)):
            f = step(f)
            frames[float(FRAME_TIMES[k])] = f["w"].numpy()
    return frames


def grid_points(N, times):
    g = np.linspace(0, 1, N)
    X, Y = np.meshgrid(g, g, indexing="ij")
    return np.tile(X.ravel(), len(times)), np.tile(Y.ravel(), len(times)), np.repeat(np.asarray(times, float), N * N)


def torch_model(path):
    import torch
    from model import WaterPINN
    f = np.load(path)
    width, depth = f["W0"].shape[0], sum(1 for k in f.files if k.startswith("W")) - 1
    m = WaterPINN([tuple(d) for d in f["drops"]], float(f["sheet"]), float(f["T"]), float(f["T0"]), width, depth, T_rim=float(f["T_rim"]), T_fade=float(f["T_fade"]))
    with torch.no_grad():
        for k, layer in enumerate(m.layers):
            layer.weight.copy_(torch.tensor(f[f"W{k}"])); layer.bias.copy_(torch.tensor(f[f"b{k}"]))
    return m.float().eval()


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "water_drop_pinn.npz")
    ref = Reference()
    rows = []
    print(f"reference: solver, N = 509, tol = 1e-5; its own error is about {ref.own[0]:.1e} (largest), {ref.own[1]:.1e} (mean)")
    print(f"compared at t = {', '.join(f'{t:g}' for t in ref.times)} s;  times are for all {len(FRAME_TIMES)} frames, best of 3\n")
    print(f"{'':44s} {'largest error':>14s} {'mean error':>11s} {'101 frames':>11s} {'one frame':>10s}")

    def show(name, N, err, seconds, single):
        rows.append({"name": name, "N": N, "max": err[0], "mean": err[1], "seconds": seconds, "one_frame": single})
        print(f"{name:44s} {err[0]:14.1e} {err[1]:11.1e} {seconds:9.3f} s " + (f"{single:8.4f} s" if single is not None else ""), flush=True)

    # --- the solver: to reach the frame at 600 s it has to make the whole run -------------------------------
    for N, tol in [(64, 1e-3), (64, 1e-4), (128, 1e-3), (128, 1e-4), (128, 1e-5), (255, 1e-4)]:
        frames, seconds = best_of(lambda: solver_run(N, tol), 3 if N < 255 else 1)
        show(f"solver  N = {N:3d}, tol = {tol:g}", N, ref.errors(frames, N), seconds, seconds)

    # --- the PINN -------------------------------------------------------------------------------------------
    print()
    net = WaterDropPINN(path)
    for N in (128, 509):
        acc = {t: net.frame(N, t) for t in ref.times}
        _, seconds = best_of(lambda: net.frames(N, FRAME_TIMES), 3 if N == 128 else 1)
        _, single = best_of(lambda: net.frame(N, 600.0))
        show(f"PINN    N = {N:3d}, numpy (1 CPU thread)", N, ref.errors(acc, N), seconds, single)

    import torch
    model = torch_model(path)
    N = 128
    xs, ys, ts = (torch.tensor(v, dtype=torch.float32) for v in grid_points(N, FRAME_TIMES))
    x1, y1, t1 = (torch.tensor(v, dtype=torch.float32) for v in grid_points(N, [600.0]))
    xa, ya, ta = (torch.tensor(v, dtype=torch.float32) for v in grid_points(N, ref.times))

    def as_frames(w):
        return {t: np.asarray(w, dtype=float).reshape(len(ref.times), N, N)[k] for k, t in enumerate(ref.times)}

    for device in ["cpu"] + (["xpu"] if torch.xpu.is_available() else []):
        m = model.to(device)
        a, b, c = xs.to(device), ys.to(device), ts.to(device)
        a1, b1, c1 = x1.to(device), y1.to(device), t1.to(device)
        with torch.no_grad():
            m(a, b, c).cpu(); m(a1, b1, c1).cpu()                             # the first call compiles kernels
            _, seconds = best_of(lambda: m(a, b, c).cpu())                    # includes bringing the result back
            _, single = best_of(lambda: m(a1, b1, c1).cpu())
            acc = as_frames(m(xa.to(device), ya.to(device), ta.to(device)).cpu().numpy())
        name = f"PyTorch, CPU ({torch.get_num_threads()} threads)" if device == "cpu" else "PyTorch, GPU"
        show(f"PINN    N = {N:3d}, {name}", N, ref.errors(acc, N), seconds, single)

    try:
        import openvino as ov
        pts = {n: np.stack(grid_points(N, times), axis=1).astype(np.float32) for n, times in [("all", FRAME_TIMES), ("one", [600.0]), ("acc", ref.times)]}
        for device in ov.Core().available_devices:
            try:
                run = {n: net.openvino(device, len(p)) for n, p in pts.items()}     # one fixed shape each (the NPU needs one)
                run["all"](pts["all"]); run["one"](pts["one"])
                _, seconds = best_of(lambda: run["all"](pts["all"]))
                _, single = best_of(lambda: run["one"](pts["one"]))
                show(f"PINN    N = {N:3d}, OpenVINO, {device}", N, ref.errors(as_frames(run["acc"](pts["acc"])), N), seconds, single)
            except Exception as problem:
                print(f"PINN    N = {N:3d}, OpenVINO, {device}: failed ({str(problem).splitlines()[0][:160]})")
    except ImportError:
        print("(OpenVINO is not installed)")

    with open(os.path.join(HERE, "benchmark.json"), "w") as f:
        json.dump({"reference_error": ref.own, "compared_times": ref.times, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
