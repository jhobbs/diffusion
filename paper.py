"""Water soaking into paper: the diffusivity models and the solver shared by the water notebooks.

    w_t = div( D_w(w) grad w )   on a square sheet, no-flux edges,   w in [0, 1] (0 dry, 1 saturated)

The method and the models are described in 'water drop.ipynb'.  Grids come from helpers.make_grid and runs
from helpers.simulate; this module supplies the step function, the diffusivity and the run summary.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import expm_multiply


class Diffusivity:
    """D_w(w) in m^2/s for paper at effective saturation w.  Call it like a function: D_w(w).

    model "LETd":  Gerlero et al. (2022), fitted to Whatman No. 1 filter paper:
                   D_max w^L / (w^L + E (1 - w)^T),  D_max = 4.660e-4 m^2/s, L = 0.004569, E = 12930, T = 1.505
    model "power": D0 w^m  (D0 in m^2/s; m = 0 is ordinary diffusion)
    """
    MODELS = ("LETd", "power")

    def __init__(self, model="LETd", D0=2.5e-5, m=1):
        if model not in self.MODELS:                   # a typo must not silently pick a model
            raise ValueError(f'diffusivity must be "LETd" or "power", not {model!r}')
        self.model, self.D0, self.m = model, D0, m

    def __call__(self, w):
        w = np.clip(w, 0.0, 1.0)                       # a rounding error outside [0, 1] must not give NaN
        if self.model == "LETd":
            D_max, L, E, T_LET = 4.660e-4, 0.004569, 12930, 1.505     # T_LET is LETd's "T", not a final time
            return D_max * w**L / (w**L + E * (1 - w)**T_LET)
        return self.D0 * w**self.m

    @property
    def label(self):
        """For printing: which model, with units."""
        return "LETd (Whatman No. 1)" if self.model == "LETd" else f"D_w = {self.D0:g} w^{self.m:g} m²/s"

    @property
    def tag(self):
        """For file names."""
        return "LETd" if self.model == "LETd" else f"power_D0{self.D0:g}_m{self.m:g}"

    def __repr__(self):
        return f"Diffusivity({self.model!r})" if self.model == "LETd" else f"Diffusivity('power', D0={self.D0:g}, m={self.m:g})"


def cell_areas(N):
    """Area of paper each grid point owns, in units of the sheet's area: h^2 inside, half that on an edge,
    a quarter at a corner."""
    h = 1 / (N - 1)
    e = np.ones(N); e[[0, -1]] = 0.5
    return h**2 * np.outer(e, e)


def total_water(w):
    """sum over the grid of (cell area) w, in units of the sheet's area."""
    return np.sum(cell_areas(w.shape[0]) * w)


def assemble(Dnode, h):
    """Conservative diffusion matrix A (N^2 x N^2, sparse) for diffusivities Dnode (N, N) at the grid points.
    Point (i, j) is entry i*N + j, the same order as w.ravel()."""
    N = Dnode.shape[0]
    e = np.ones(N); e[[0, -1]] = 0.5                  # edge points own half a cell in that direction
    idx = np.arange(N * N).reshape(N, N)
    Dx = 0.5 * (Dnode[1:, :] + Dnode[:-1, :])         # faces between (i, j) and (i+1, j)
    Dy = 0.5 * (Dnode[:, 1:] + Dnode[:, :-1])         # faces between (i, j) and (i, j+1)
    rows = [idx[:-1, :], idx[1:, :], idx[:, :-1], idx[:, 1:]]
    cols = [idx[1:, :], idx[:-1, :], idx[:, 1:], idx[:, :-1]]
    vals = [Dx / (h**2 * e[:-1, None]), Dx / (h**2 * e[1:, None]),
            Dy / (h**2 * e[None, :-1]), Dy / (h**2 * e[None, 1:])]
    off = coo_matrix((np.concatenate([v.ravel() for v in vals]),
                      (np.concatenate([r.ravel() for r in rows]), np.concatenate([c.ravel() for c in cols]))),
                     shape=(N * N, N * N)).tocsr()
    return off - diags(np.asarray(off.sum(axis=1)).ravel())     # diagonal: rows sum to zero


def make_stepper(N, dt, D_w, sheet=1.0):
    """Returns step(fields) -> fields for {"w": w}, one step of the extrapolated exponential integrator.
    sheet is the side of the sheet in the length unit of D_w (m for m^2/s); 1 means a unit square.
    The stepper remembers the previous step's diffusivities, so make a fresh one for every run."""
    h = sheet / (N - 1)                               # grid spacing in the units of D_w
    D_prev = None

    def evolve(D, t, w):                              # e^{t A(D)} w
        return expm_multiply(t * assemble(D, h), w.ravel()).reshape(N, N)

    def step(fields):
        nonlocal D_prev
        w = fields["w"]
        D_k = D_w(w)
        if D_prev is None:                            # first step: exponential midpoint
            D_star = D_w(evolve(D_k, dt / 2, w))
        else:
            D_star = np.maximum(0.0, 1.5 * D_k - 0.5 * D_prev)
        D_prev = D_k
        return {"w": evolve(D_star, dt, w)}

    return step


def report(run, D_w, sheet, dt):
    """Print what a run did: model, sheet, steps and time, water conservation, wet area, range of w."""
    W = run.frames["w"]
    N = W.shape[1]
    M0, M1 = total_water(W[0]), total_water(W[-1])
    wet_cm2 = lambda w: np.sum(cell_areas(N)[w > 1e-3]) * (100 * sheet)**2      # area where w > 0.001, cm^2
    label = getattr(D_w, "label", "D_w")
    print(f"{label} on a {100 * sheet:g} cm sheet: {run.n_steps} steps (N = {N}, dt = {dt:g} s) in {run.elapsed:.1f} s, "
          f"kept {len(run.times)} frames")
    print(f"total water: {M0:.6g} at t = 0, {M1:.6g} at t = {run.times[-1]:g} s (relative change {(M1 - M0) / M0:.1e})")
    print(f"wet area (w > 0.001): {wet_cm2(W[0]):.2f} cm² at t = 0, {wet_cm2(W[-1]):.2f} cm² at t = {run.times[-1]:g} s")
    print(f"w stayed within [{W.min():.3g}, {W.max():.3g}]")


def gif_name(prefix, D_w, sheet, N, dt, T):
    """e.g. water_drop_LETd_sheet5cm_N64_dt0.1_T600.gif"""
    return f"{prefix}_{getattr(D_w, 'tag', 'custom')}_sheet{100 * sheet:g}cm_N{N}_dt{dt:g}_T{T:g}.gif"
