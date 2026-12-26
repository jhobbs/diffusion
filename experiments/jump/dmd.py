"""Jumps that are one fixed linear map, learned from the training runs: dynamic mode decomposition (DMD), its extension
with a nonlinear variable, which is the usual finite form of a Koopman operator, and a bound on both.

    z(t + 6 s) = K z(t)   for the coordinates z of a field,   so   z(t + dt) = K^(dt / 6 s) z(t) = V L^(dt / 6 s) V^-1 z(t).

z is the field's POD coefficients (experiments/jump/pod.py).  Extended DMD adds those of the Kirchhoff variable
Phi(w) = integral of D from 0 to w: the equation is w_t = laplacian of Phi(w), so with Phi among the coordinates
the first instant, at least, is linear.

    .venv/bin/python experiments/jump/dmd.py         fits all of them, saves them in experiments/jump/fitted/, prints their errors on val"""
import functools
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common, data, metrics
from jump.pod import PODBasis

_POINTS = 100000                                      # intervals in the table of the Kirchhoff variable


@functools.lru_cache(maxsize=1)
def _kirchhoff_table():
    D = common.PAPER(torch.linspace(0, 1, _POINTS + 1, dtype=torch.float64))
    total = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumulative_trapezoid(D, dx=1 / _POINTS)])
    return total / total[-1]


def kirchhoff(w):
    """The integral of the paper's diffusivity from 0 to w, as a share of that from 0 to 1."""
    table = _kirchhoff_table().to(w.device, w.dtype)
    x = w.clamp(0.0, 1.0) * _POINTS
    k = x.long().clamp(max=_POINTS - 1)
    return torch.lerp(table[k], table[k + 1], x - k)


def coordinates(frames, basis, r, lift=None, chunk=4):
    """The coordinates of every frame of every run: (runs, times, r), or (runs, times, 2 r) with a lift."""
    out = []
    for k in range(0, len(frames), chunk):
        w = torch.tensor(np.array(frames[k:k + chunk]), dtype=torch.float64)
        out.append(_coordinates(w.flatten(0, 1), basis, r, lift).reshape(*w.shape[:2], -1))
    return torch.cat(out)


def _coordinates(w, basis, r, lift):
    z = basis.coefficients(w, r)
    return z if lift is None else torch.cat([z, lift.coefficients(kirchhoff(w), r)], dim=1)


def _best_map(z, m, ridge, chunk=100):
    """The matrix K with K z(t) closest to z(t + m frames), over all runs and times of the coordinates z (runs, times,
    dim): ridge regression, summed up a few runs at a time to spare the memory."""
    dim = z.shape[-1]
    C, G = torch.zeros(dim, dim, dtype=z.dtype), torch.zeros(dim, dim, dtype=z.dtype)
    for part in z.split(chunk):
        before, after = part[:, :-m].reshape(-1, dim), part[:, m:].reshape(-1, dim)
        C += before.T @ before
        G += before.T @ after
    C.diagonal().add_(ridge * C.trace() / dim)
    return torch.linalg.solve(C, G).T


class DMD:
    def __init__(self, basis, r, lift=None, ridge=1e-6):
        self.basis, self.r, self.lift, self.ridge = basis, r, lift, ridge
        self.name = f"DMD r={r}" if lift is None else f"extended DMD (Kirchhoff) r={r}"

    def fit(self, frames, z=None):
        """One map for all fields, from every pair of consecutive frames.  z: the frames' coordinates, if they are
        already there (they take longest)."""
        z = coordinates(frames, self.basis, self.r, self.lift) if z is None else z
        K = _best_map(z, 1, self.ridge)
        values, V = torch.linalg.eig(K)
        self.values = values / values.abs().clamp(min=1.0)                # nothing may grow
        self.into = torch.linalg.inv(V)
        self.back = V[:self.r]                        # only the field's own coordinates are read out
        return self

    def __call__(self, w0, dt):
        w0 = w0.to("cpu", torch.float64)
        z = _coordinates(w0, self.basis, self.r, self.lift).to(self.into.dtype)
        t = dt / common.DT
        power = torch.polar(self.values.abs()**t, self.values.angle() * t)
        a = ((z @ self.into.T) * power @ self.back.T).real
        return common.finish(self.basis.reconstruct(a), w0)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"basis": self.basis.first(self.r).state(), "lift": self.lift and self.lift.first(self.r).state(), "r": self.r,
                    "ridge": self.ridge, "values": self.values, "into": self.into, "back": self.back}, path)

    @classmethod
    def load(cls, path):
        kept = torch.load(path)
        out = cls(PODBasis(**kept["basis"]), kept["r"], kept["lift"] and PODBasis(**kept["lift"]), kept["ridge"])
        out.values, out.into, out.back = kept["values"], kept["into"], kept["back"]
        return out


class LinearMap:
    """The best linear map for each of the scored jumps, fitted to that jump alone: no DMD on the same coordinates can
    do better there (in the mean square), and it knows no other jumps."""

    def __init__(self, basis, r, ridge=1e-6):
        self.basis, self.r, self.ridge, self.maps = basis, r, ridge, {}
        self.name = f"best linear map r={r}"

    def fit(self, frames, z=None):
        z = coordinates(frames, self.basis, self.r) if z is None else z
        self.maps = {m: _best_map(z, m, self.ridge) for m in common.EVAL_STEPS}
        return self

    def __call__(self, w0, dt):
        m = dt / common.DT
        if m not in self.maps:
            raise ValueError(f"there is no map for a jump of {dt:g} s, only for {[k * common.DT for k in self.maps]}")
        w0 = w0.to("cpu", torch.float64)
        return common.finish(self.basis.reconstruct(self.basis.coefficients(w0, self.r) @ self.maps[m].T), w0)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"basis": self.basis.first(self.r).state(), "r": self.r, "ridge": self.ridge, "maps": self.maps}, path)

    @classmethod
    def load(cls, path):
        kept = torch.load(path)
        out = cls(PODBasis(**kept["basis"]), kept["r"], kept["ridge"])
        out.maps = kept["maps"]
        return out


if __name__ == "__main__":
    train, val = data.load("train")[0], data.load("val")[0]
    basis = PODBasis.load("experiments/jump/fitted/pod_w.pt")
    lift = PODBasis.fit(train, transform=kirchhoff)
    lift.save("experiments/jump/fitted/pod_kirchhoff.pt")
    print("bases ready", flush=True)
    r_max = 1024
    z = coordinates(train, basis, r_max, lift)        # once, for every fit: the first r of a basis are the basis of r
    print("coordinates ready", flush=True)
    own, lifted = z[..., :r_max], z[..., r_max:]
    print(f"{'median largest error on val at':44s}" + "".join(f"{m * common.DT:8g} s" for m in common.EVAL_STEPS))

    def report(fitted, file):
        fitted.save(os.path.join("experiments/jump/fitted", file))
        print(metrics.line(fitted.name, metrics.medians(fitted, val)), flush=True)

    for r in (64, 256, 1024):
        report(DMD(basis, r).fit(train, own[..., :r]), f"dmd_{r}.pt")
    for r in (256, 1024):
        both = z if r == r_max else torch.cat([own[..., :r], lifted[..., :r]], dim=-1)
        report(DMD(basis, r, lift).fit(train, both), f"edmd_{r}.pt")
    for r in (256, 1024):
        report(LinearMap(basis, r).fit(train, own[..., :r]), f"linear_map_{r}.pt")
