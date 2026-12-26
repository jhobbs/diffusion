"""The trained water-drop PINN, for use: w(x, y, t) anywhere on the sheet at any time, with numpy and scipy alone.

    from diffusion.networks import WaterDropPINN
    net = WaterDropPINN()
    w = net.frame(128, 60.0)                 # the 128 x 128 grid of make_grid at t = 60 s
    W = net.frames(128, run_times)           # (len(times), 128, 128), like run.frames["w"]
    net(x, y, t)                             # any points (in units of the sheet) and times (s); arrays broadcast

There is no time stepping: every time is as cheap as any other, and any grid can be asked for.
The formulas are those of experiments/pinn/model.py (WaterPINN.forward), whose export writes the weights.

On a GPU or NPU, through OpenVINO (pip install openvino; no PyTorch needed):

    run = net.openvino("GPU", n_points)      # "CPU", "GPU" or "NPU"; compiled for exactly n_points points
    w = run(points)                          # points: (n_points, 3) float32 of x, y, t  ->  (n_points,)
"""
import os

import numpy as np
from scipy.special import ndtr


def _tanh(f):
    """tanh(f) in place, as 1 - 2 / (exp(2 f) + 1): numpy's exp is several times faster than its tanh."""
    f *= 2
    np.clip(f, -30, 30, out=f)
    np.exp(f, out=f)
    f += 1
    np.divide(-2, f, out=f)
    f += 1


WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "water_drop.npz")


class WaterDropPINN:
    def __init__(self, path=WEIGHTS, dtype=np.float32):
        f = np.load(path)
        self.drops, self.zooms, self.similar, self.spread = f["drops"], f["zooms"], f["similar"], float(f["spread"])
        self.reach0, self.reach_k, self.edge = float(f["reach0"]), float(f["reach_k"]), float(f["edge"])
        self.sheet, self.T, self.T0, self.T_rim, self.T_fade, self.D_dry = (float(f[k]) for k in ("sheet", "T", "T0", "T_rim", "T_fade", "D_dry"))
        self.tau_max = np.log1p(self.T / self.T0)
        n = sum(1 for k in f.files if k.startswith("W"))
        self.dtype = dtype
        self.W = [f[f"W{k}"].T.astype(dtype) for k in range(n)]           # (inputs, outputs): rows are points
        self.b = [f[f"b{k}"].astype(dtype) for k in range(n)]

    def __call__(self, x, y, t):
        x, y, t = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (x, y, t)))
        return self._points(x.ravel(), y.ravel(), t.ravel()).reshape(x.shape)

    def frame(self, N, t):
        """w on the N x N grid (edges included) at time t: (N, N), indexed [i, j] for (x_i, y_j)."""
        return self.frames(N, [t])[0]

    def frames(self, N, times):
        """w on the N x N grid at each of times: (len(times), N, N)."""
        g = np.linspace(0, 1, N)
        X, Y = np.meshgrid(g, g, indexing="ij")
        out = np.empty((len(times), N, N))
        for k, t in enumerate(times):
            out[k] = self._points(X.ravel(), Y.ravel(), np.full(N * N, float(t))).reshape(N, N)
        return out

    def _features(self, x, y, t):
        """(the smoothed start S times its fade, the network's inputs (points, n_in), the factor on its output:
        t / (t + T0) times the reach)."""
        tau = np.log1p(t / self.T0)
        cols = [np.cos(np.pi * x), np.cos(np.pi * y), 2 * tau / self.tau_max - 1, None]
        S, reach = 0.0, 0.0
        for x0, y0, R in self.drops:
            s = ((x - x0)**2 + (y - y0)**2) / R**2
            flat = lambda v, v0: v - v0 + self.edge * (np.exp(-v / self.edge) - np.exp(-(1 - v) / self.edge)) / (1 + np.exp(-1 / self.edge))   # v - v0, level at the edges
            sf = (flat(x, x0)**2 + flat(y, y0)**2) / R**2
            reach = reach + np.exp(-sf / (2 * (self.reach0 + self.reach_k**2 * 2 * self.D_dry / R**2 * t)))
            sigma = 2 / R * np.sqrt(2 * self.D_dry * t * self.T_rim / (t + self.T_rim)) + 1e-12
            z = (1 - s) / sigma
            cdf = ndtr(z)
            S = S + sigma * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) + (1 - s) * cdf       # the smoothed start
            cols.append(2 * cdf - 1)
            cols += [2 * sf / (sf + a) - 1 for a in self.zooms]
            cols += [2 * sf / (sf + m * self.spread * np.sqrt(t + self.T0)) - 1 for m in self.similar]
        cols[3] = 2 * S - 1
        return self.T_fade / (t + self.T_fade) * S, np.stack(cols, axis=1).astype(self.dtype), t / (t + self.T0) * reach

    def _points(self, x, y, t):
        S, f, gate = self._features(x, y, t)
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            f = f @ W
            f += b
            if k < len(self.W) - 1:
                _tanh(f)
        return S + gate * f[:, 0]

    def openvino(self, device, n_points, whole=None):
        """The same formulas as an OpenVINO graph compiled for `device`.  Returns run(points) -> w, for points
        (n_points, 3) float32 of x, y, t.  The shape is fixed because the NPU needs one.

        whole=True: the device computes everything, in float32.  whole=False: numpy computes the network's inputs
        and the device only the network itself.  The NPU needs that (the default there): it computes in half
        precision, which cannot hold t / T0, so its answers are good to about 1e-3 at best."""
        import openvino as ov
        import openvino.opset13 as op
        c = lambda v: op.constant(np.asarray(v, dtype=np.float32))
        whole = (device != "NPU") if whole is None else whole
        config = {} if device == "NPU" else {"INFERENCE_PRECISION_HINT": "f32"}       # the GPU would default to half precision

        def network(f):
            for k, (W, b) in enumerate(zip(self.W, self.b)):
                f = op.add(op.matmul(f, c(W), False, False), c(b))
                if k < len(self.W) - 1:
                    f = op.tanh(f)
            return f

        if not whole:
            f = op.parameter([n_points, self.W[0].shape[0]], np.float32, name="features")
            compiled = ov.Core().compile_model(ov.Model([network(f)], [f], "water_drop_pinn_net"), device, config)

            def run(points):
                S, feats, gate = self._features(*(points[:, k].astype(float) for k in range(3)))
                return S + gate * compiled(feats.astype(np.float32))[0][:, 0]
            return run

        p = op.parameter([n_points, 3], np.float32, name="points")
        x, y, t = (op.split(p, 1, 3).output(k) for k in range(3))                   # each (n_points, 1)
        tau = op.log(op.add(c(1), op.divide(t, c(self.T0))))
        cols = [op.cos(op.multiply(x, c(np.pi))), op.cos(op.multiply(y, c(np.pi))),
                op.subtract(op.multiply(tau, c(2 / self.tau_max)), c(1)), None]
        rim_t = op.divide(op.multiply(t, c(self.T_rim)), op.add(t, c(self.T_rim)))
        S, reach = None, None
        for x0, y0, R in self.drops:
            dx, dy = op.subtract(x, c(x0)), op.subtract(y, c(y0))
            s = op.multiply(op.add(op.multiply(dx, dx), op.multiply(dy, dy)), c(1 / R**2))
            flat = lambda v, v0: op.add(op.subtract(v, c(v0)), op.multiply(                          # v - v0, level at the edges
                op.subtract(op.exp(op.multiply(v, c(-1 / self.edge))), op.exp(op.multiply(op.subtract(c(1), v), c(-1 / self.edge)))),
                c(self.edge / (1 + np.exp(-1 / self.edge)))))
            fx, fy = flat(x, x0), flat(y, y0)
            sf = op.multiply(op.add(op.multiply(fx, fx), op.multiply(fy, fy)), c(1 / R**2))
            width2 = op.add(op.multiply(t, c(self.reach_k**2 * 2 * self.D_dry / R**2)), c(self.reach0))
            E = op.exp(op.divide(op.multiply(sf, c(-0.5)), width2))
            reach = E if reach is None else op.add(reach, E)
            d = op.subtract(c(1), s)
            sigma = op.add(op.multiply(op.sqrt(rim_t), c(2 / R * np.sqrt(2 * self.D_dry))), c(1e-12))
            z = op.divide(d, sigma)
            cdf2 = op.erf(op.multiply(z, c(np.sqrt(0.5))))                             # 2 cdf - 1
            pdf = op.multiply(op.exp(op.multiply(op.multiply(z, z), c(-0.5))), c(1 / np.sqrt(2 * np.pi)))
            one = op.add(op.multiply(sigma, pdf), op.multiply(d, op.multiply(op.add(cdf2, c(1)), c(0.5))))
            S = one if S is None else op.add(S, one)
            cols.append(cdf2)
            cols += [op.subtract(op.divide(op.multiply(sf, c(2)), op.add(sf, c(a))), c(1)) for a in self.zooms]
            lam = op.multiply(op.sqrt(op.add(t, c(self.T0))), c(self.spread))
            cols += [op.subtract(op.divide(op.multiply(sf, c(2)), op.add(sf, op.multiply(lam, c(m)))), c(1)) for m in self.similar]
        cols[3] = op.subtract(op.multiply(S, c(2)), c(1))
        fade = op.divide(c(self.T_fade), op.add(t, c(self.T_fade)))
        w = op.add(op.multiply(fade, S), op.multiply(op.multiply(op.divide(t, op.add(t, c(self.T0))), reach), network(op.concat(cols, 1))))
        compiled = ov.Core().compile_model(ov.Model([w], [p], "water_drop_pinn"), device, config)
        return lambda points: compiled(points)[0][:, 0]
