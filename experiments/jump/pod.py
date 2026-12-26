"""The reduced basis: the r patterns that hold as much as possible of the training runs (POD, the same thing as PCA
without subtracting a mean), and how well they can hold a field at all.  No method that answers with a combination
of r patterns can be closer, in the mean square over the sheet, than the projection of the true answer on them.

    .venv/bin/python experiments/jump/pod.py         fits the basis on train, saves experiments/jump/fitted/pod_w.pt, prints the bound on val"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common, data, metrics, physics

R_VALUES = (64, 256, 1024)


class PODBasis:
    """modes (r_max, N * N), orthonormal when points count by the area they own; values: all the singular values."""

    def __init__(self, modes, values):
        self.modes, self.values = modes, values
        self.n = round(modes.shape[1]**0.5)
        self.area = common.areas(self.n, modes.dtype, modes.device).reshape(-1)

    @classmethod
    def fit(cls, frames, n_snapshots=8000, r_max=1024, seed=0, transform=None):
        """From random frames of the runs (runs, times, N, N).  transform is applied to each frame first; the basis
        is then one for transformed fields, and what it is given later must be transformed by the caller."""
        runs, times = frames.shape[:2]
        n_snapshots = min(n_snapshots, runs * times)
        chosen = np.sort(np.random.default_rng(seed).choice(runs * times, n_snapshots, replace=False))
        n = frames.shape[-1]
        weight = common.areas(n, torch.float64, torch.device("cpu")).reshape(-1).sqrt()
        A = torch.empty(n_snapshots, n * n, dtype=torch.float64)
        for k in range(0, n_snapshots, 250):          # (a transform of all of them at once takes several times A's memory)
            w = torch.tensor(np.stack([frames[c // times, c % times] for c in chosen[k:k + 250]]), dtype=torch.float64)
            A[k:k + 250] = (w if transform is None else transform(w)).reshape(len(w), -1) * weight
        eigenvalues, U = torch.linalg.eigh(A @ A.T)                       # ascending
        values = eigenvalues.flip(0).clamp(min=0.0).sqrt()
        r = min(r_max, n_snapshots, A.shape[1])
        modes = torch.linalg.qr(A.T @ U.flip(1)[:, :r] / values[:r].clamp(min=1e-300)).Q      # (QR: exactly orthonormal)
        return cls((modes.T / weight).contiguous(), values)

    def coefficients(self, w, r):
        return (w.to(self.modes.dtype).reshape(len(w), -1) * self.area) @ self.modes[:r].T

    def reconstruct(self, a):
        return (a @ self.modes[:a.shape[1]]).reshape(len(a), self.n, self.n)

    def project(self, w, r):
        return self.reconstruct(self.coefficients(w, r))

    def first(self, r):
        """The basis of the first r patterns alone."""
        return PODBasis(self.modes[:r].clone(), self.values)

    def state(self):
        return {"modes": self.modes, "values": self.values}

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(self.state(), path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path))


class PODProjection:
    """Not a method but a bound: it is handed the true answer, and gives what r patterns can hold of it."""
    oracle = True

    def __init__(self, basis, r):
        self.basis, self.r = basis, r
        self.name = f"POD projection of the truth r={r}"

    def __call__(self, true, dt):
        return self.basis.project(true.to("cpu", torch.float64), self.r)


class PODGalerkin:
    """The classical reduced-basis model: the equation itself, projected on r patterns, stepped through time.  Each
    step freezes the diffusivity at the current state, so that a' = A a with an r x r matrix A, and solves that
    exactly.  The steps grow by a quarter each and add up to the jump: the fast start gets the short ones."""

    def __init__(self, basis, r, steps=40, diffusivity=common.PAPER):
        self.basis, self.r, self.steps, self.diffusivity = basis, r, steps, diffusivity
        self.name = f"POD-Galerkin r={r}, {steps} steps"

    def _one(self, w0, dt):
        patterns = self.basis.modes[:self.r].reshape(self.r, *w0.shape)
        lengths = 1.25**torch.arange(self.steps, dtype=torch.float64)
        a = self.basis.coefficients(w0[None], self.r)[0]
        for tau in (dt * lengths / lengths.sum()).tolist():
            D = self.diffusivity(self.basis.reconstruct(a[None]))
            A = self.basis.coefficients(physics.frozen_operator(D, patterns), self.r)
            rates, V = torch.linalg.eigh(0.5 * (A + A.T))                 # symmetric, up to rounding: e^(tau A) by its eigenvectors
            a = V @ (torch.exp(tau * rates) * (V.T @ a))
        return self.basis.reconstruct(a[None])[0]

    def __call__(self, w0, dt):
        w0 = w0.to("cpu", torch.float64)
        return common.finish(torch.stack([self._one(w, dt) for w in w0]), w0)


if __name__ == "__main__":
    basis = PODBasis.fit(data.load("train")[0])
    basis.save("experiments/jump/fitted/pod_w.pt")
    print("singular values, relative to the first:", {k: f"{float(basis.values[k - 1] / basis.values[0]):.2e}" for k in (1, 16, 64, 256, 1024)})
    val = data.load("val")[0]
    print(f"{'median largest error on val at':44s}" + "".join(f"{m * common.DT:8g} s" for m in (0,) + common.EVAL_STEPS))
    for r in R_VALUES:
        bound, row = PODProjection(basis, r), []
        for m in (0,) + common.EVAL_STEPS:
            true = torch.tensor(np.array(val[:, m]))
            row.append(float(metrics.errors(bound(true, m * common.DT), true)["max"].median()))
        print(metrics.line(bound.name, row), flush=True)
