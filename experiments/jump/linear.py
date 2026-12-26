"""The classical constant-cost jump: pretend the diffusivity is constant.  The equation is then linear, and any time
is one matrix product per direction away,

    w(dt) = P w P^T,    P = exp(D dt / SHEET^2 S),    S the second difference with mirrored ends.

Paper's diffusivity is far from constant, so the D that does least harm is fitted to the training runs: one for
everything, or one that depends on the jump and on how wet the wettest point is.

    .venv/bin/python experiments/jump/linear.py      fits both, saves them in experiments/jump/fitted/ and prints their errors on val"""
import math
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common, data, metrics

N_DT, N_PEAK = 12, 6                                  # the cells of the table: log(jump) x the start's highest value
FEWEST = 20                                           # examples a cell needs for a D of its own
CANDIDATES = torch.logspace(math.log10(float(common.PAPER(1e-6))), math.log10(float(common.PAPER(1.0))), 60, dtype=torch.float64)


def _second_difference(n):
    S = -2 * torch.eye(n, dtype=torch.float64) + torch.diag(torch.ones(n - 1, dtype=torch.float64), 1) \
        + torch.diag(torch.ones(n - 1, dtype=torch.float64), -1)
    S[0, 1] = S[-1, -2] = 2.0                         # the mirror image beyond a no-flux edge
    return S * (n - 1)**2


def _propagators(D, dt, n=common.N):
    """P for each of the diffusivities D (k,): (k, n, n)."""
    return torch.linalg.matrix_exp((D * dt / common.SHEET**2)[:, None, None] * _second_difference(n))


def _candidate_errors(frames, i, a, m):
    """The mean absolute error of every example (i, a, m) with every candidate D: (examples, candidates)."""
    area = common.areas(common.N, torch.float32, torch.device("cpu"))
    out = torch.empty(len(i), len(CANDIDATES))
    for steps in np.unique(m):                        # one set of propagators per length of jump
        P = _propagators(CANDIDATES, steps * common.DT).float()
        for chunk in np.array_split(np.flatnonzero(m == steps), max(1, (m == steps).sum() // 32)):
            w0 = torch.tensor(np.stack([frames[i[k], a[k]] for k in chunk]))
            w1 = torch.tensor(np.stack([frames[i[k], a[k] + steps] for k in chunk]))
            guess = P[:, None] @ w0[None] @ P[:, None].mT                       # (candidates, chunk, N, N)
            out[chunk] = ((guess - w1).abs_() * area).sum(dim=(2, 3)).T
    return out


class LinearJump:
    def __init__(self, D=None):
        self.D, self.table = D, None                  # table: log10 D at the middle of each cell (N_DT, N_PEAK)

    @property
    def name(self):
        return "linear, one D" if self.table is None else "linear, D table"

    @staticmethod
    def _cell(dt, peak):
        """Where in the table (as fractional indices, cell k's middle being k) a jump and a highest value are."""
        u = math.log(dt / common.DT) / math.log(common.T_MAX / common.DT) * N_DT - 0.5
        return min(max(u, 0.0), N_DT - 1.0), (peak * N_PEAK - 0.5).clamp(0.0, N_PEAK - 1.0)

    def _diffusivity(self, w0, dt):
        if self.table is None:
            return torch.full((len(w0),), float(self.D), dtype=torch.float64)
        u, v = self._cell(dt, w0.amax(dim=(1, 2)))
        k, l = min(int(u), N_DT - 2), v.long().clamp(max=N_PEAK - 2)
        f, g = u - k, v - l
        T = self.table
        return 10**((1 - f) * ((1 - g) * T[k, l] + g * T[k, l + 1]) + f * ((1 - g) * T[k + 1, l] + g * T[k + 1, l + 1]))

    def __call__(self, w0, dt):
        w0 = w0.to("cpu", torch.float64)
        if self.table is None:                        # the same matrix for every field
            P = _propagators(torch.tensor([self.D], dtype=torch.float64), dt, w0.shape[-1])
        else:
            P = _propagators(self._diffusivity(w0, dt), dt, w0.shape[-1])
        return P @ w0 @ P.mT

    def fit(self, frames, table=False, seed=0):
        """Choose D (or the table of D) with the smallest mean absolute error over random training examples."""
        i, a, m = data.pairs(len(frames), 12000 if table else 2000, seed)
        errs = _candidate_errors(frames, i, a, m)
        if not table:
            self.D, self.table = float(CANDIDATES[errs.mean(dim=0).argmin()]), None
            return self
        peak = np.array([frames[k, s].max() for k, s in zip(i, a)])
        row = np.minimum((np.log(m) / math.log(common.T_MAX / common.DT) * N_DT).astype(int), N_DT - 1)
        col = np.minimum((peak * N_PEAK).astype(int), N_PEAK - 1)
        T = torch.full((N_DT, N_PEAK), math.nan, dtype=torch.float64)
        for r in range(N_DT):
            for c in range(N_PEAK):
                here = np.flatnonzero((row == r) & (col == c))
                if len(here) >= FEWEST:
                    T[r, c] = torch.log10(CANDIDATES[errs[here].mean(dim=0).argmin()])
        filled = (~T.isnan()).nonzero()
        full = T.clone()
        for r, c in T.isnan().nonzero().tolist():     # too few examples: the nearest cell that has a D
            r1, c1 = filled[((filled - torch.tensor([r, c]))**2).sum(dim=1).argmin()].tolist()
            full[r, c] = T[r1, c1]
        self.D, self.table = None, full
        return self

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"D": self.D, "table": self.table}, path)

    @classmethod
    def load(cls, path):
        kept = torch.load(path)
        out = cls(kept["D"])
        out.table = kept["table"]
        return out


if __name__ == "__main__":
    train, val = data.load("train")[0], data.load("val")[0]
    for table, file in ((False, "linear_one.pt"), (True, "linear_table.pt")):
        jump = LinearJump().fit(train, table=table)
        jump.save(os.path.join("experiments/jump/fitted", file))
        print(f"{jump.name}: D = {jump.D:.3g} m^2/s" if not table else f"{jump.name}: log10 D =\n{jump.table}")
        print(metrics.line(jump.name, metrics.medians(jump, val)), flush=True)
