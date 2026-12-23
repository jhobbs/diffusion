"""Water soaking into paper: the diffusivity models and the solver shared by the water notebooks.

    w_t = div( D_w(w) grad w )   on a square sheet, no-flux edges,   w in [0, 1] (0 dry, 1 saturated)

The method and the models are described in 'water drop.ipynb'.  Grids come from helpers.make_grid and runs
from helpers.simulate; this module supplies the step function, the diffusivity and the run summary.
"""
import numpy as np
from scipy.sparse import bmat, coo_matrix, diags, identity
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


def _couplings(Dx, Dy, h):
    """The neighbour couplings of a conservative diffusion matrix, from values on the faces between grid points:
    Dx (N-1, N) on the faces between (i, j) and (i+1, j), Dy (N, N-1) between (i, j) and (i, j+1).
    Returns rows p, cols q and values D_face / (h^2 e_p), e_p = 1/2 if p is an edge point in that direction."""
    N = Dy.shape[0]
    e = np.ones(N); e[[0, -1]] = 0.5                  # edge points own half a cell in that direction
    idx = np.arange(N * N).reshape(N, N)
    rows = [idx[:-1, :], idx[1:, :], idx[:, :-1], idx[:, 1:]]
    cols = [idx[1:, :], idx[:-1, :], idx[:, 1:], idx[:, :-1]]
    vals = [Dx / (h**2 * e[:-1, None]), Dx / (h**2 * e[1:, None]),
            Dy / (h**2 * e[None, :-1]), Dy / (h**2 * e[None, 1:])]
    flat = lambda parts: np.concatenate([a.ravel() for a in parts])
    return flat(rows), flat(cols), flat(vals)


def _face_means(Dnode):
    return 0.5 * (Dnode[1:, :] + Dnode[:-1, :]), 0.5 * (Dnode[:, 1:] + Dnode[:, :-1])


def assemble(Dnode, h):
    """Conservative diffusion matrix A (N^2 x N^2, sparse) for diffusivities Dnode (N, N) at the grid points.
    Point (i, j) is entry i*N + j, the same order as w.ravel()."""
    N = Dnode.shape[0]
    rows, cols, vals = _couplings(*_face_means(Dnode), h)       # face value: the mean of the two points
    off = coo_matrix((vals, (rows, cols)), shape=(N * N, N * N)).tocsr()
    return off - diags(np.asarray(off.sum(axis=1)).ravel())     # diagonal: rows sum to zero


def _ratio(a, b):
    """a / b, and 0 where b = 0 (callers ensure 0 <= a <= b)."""
    out = np.zeros_like(a)
    np.divide(a, b, out=out, where=b > 0)
    return out


def dye_matrix(Dnode, w, h, D_d):
    """Dye transport matrix B (N^2 x N^2, sparse): d' = B d for the dye dissolved in water w (N, N), given the water's
    diffusivities Dnode (N, N) at the grid points and the dye's own diffusivity D_d (a number or a function of w).

    The dye flux is c J_w - w D_d grad c, with concentration c = d / w and water flux J_w = -D_w grad w.
    Advection: the water crossing each face (the same flux as in assemble) carries the dye at the concentration
    of the point it comes from (upwind), so the coefficient is (water flux) / w_upwind <= the water's own coupling,
    with no division by zero at dry points.  Diffusion: through each face in proportion to the harmonic mean of
    the water on its two sides, so dye cannot diffuse into dry paper and the coefficients stay bounded.
    Off-diagonal entries >= 0 and (area-weighted) columns sum to zero, so e^{tB} keeps d >= 0 and conserves it.
    With an even concentration it moves the dye exactly like the water: B (c w) = c A w."""
    N = w.shape[0]
    wf = w.ravel()
    rows, cols, vals = _couplings(*_face_means(Dnode), h)       # A[p, q]: the water's coupling of p to q
    wp, wq = wf[rows], wf[cols]
    inflow = vals * _ratio(np.maximum(wq - wp, 0.0), wq)        # water q -> p brings d_q / w_q per unit water
    outflow = vals * _ratio(np.maximum(wp - wq, 0.0), wp)       # water p -> q takes d_p / w_p per unit water

    W_x = _ratio(2 * w[1:, :] * w[:-1, :], w[1:, :] + w[:-1, :])        # harmonic mean of the water on each face
    W_y = _ratio(2 * w[:, 1:] * w[:, :-1], w[:, 1:] + w[:, :-1])
    Dd = D_d if callable(D_d) else (lambda W: D_d + 0.0 * W)
    _, _, k = _couplings(Dd(W_x), Dd(W_y), h)                   # D_d,face / (h^2 e_p)
    s = wp + wq
    gin = k * _ratio(2 * wp, s)              # k W_face / w_q: coefficient of d_q in p's row (W_face harmonic mean)
    gout = k * _ratio(2 * wq, s)             # k W_face / w_p: loss of d_p towards q

    off = coo_matrix((inflow + gin, (rows, cols)), shape=(N * N, N * N)).tocsr()
    loss = np.bincount(rows, weights=outflow + gout, minlength=N * N)
    return off - diags(loss)


def make_stepper(N, dt, D_w, sheet=1.0, dyes=None):
    """Returns step(fields) -> fields for {"w": w}, one step of the extrapolated exponential integrator.
    sheet is the side of the sheet in the length unit of D_w (m for m^2/s); 1 means a unit square.
    The stepper remembers the previous step, so make a fresh one for every run.

    dyes = {name: {"D_d": ..., "k_a": ..., "k_r": ...}} also moves dyes with the water (each key optional, default 0):
    fields[name] is the dye dissolved in the water, fields[name + " bound"] the dye stuck to the fibres, both per
    unit area.  D_d is the dye's diffusivity in the water (units of D_w; a number or a function of w), k_a and k_r
    the rates (1 / time) at which dissolved dye binds and bound dye comes loose:
        d' = div(c D_w grad w + w D_d grad c) - k_a d + k_r s,    s' = k_a d - k_r s,    c = d / w.
    The water does not feel the dye.  Each step freezes the dye's operator at the middle of the step, with the
    water's extrapolated diffusivities and a midpoint estimate of the water, and applies its exponential.  Water and
    dye use different frozen matrices, so evenly dyed water drifts from the water by a time-stepping error (moving
    the water with the dye's matrix instead would remove that, but loses the water step's stability for large dt)."""
    h = sheet / (N - 1)                               # grid spacing in the units of D_w
    D_prev = w_prev = None
    dyes = {name: {"D_d": 0.0, "k_a": 0.0, "k_r": 0.0, **(params or {})} for name, params in (dyes or {}).items()}

    def evolve(D, t, w):                              # e^{t A(D)} w
        return expm_multiply(t * assemble(D, h), w.ravel()).reshape(N, N)

    groups = {}                                       # dyes with the same parameters share one matrix and one e^{tM}
    for name, params in dyes.items():
        groups.setdefault((params["D_d"], params["k_a"], params["k_r"]), []).append(name)

    def move_dyes(names, D_d, k_a, k_r, fields, D_star, w_mid):
        B = dye_matrix(D_star, w_mid, h, D_d)
        d = np.stack([fields[name].ravel() for name in names], axis=1)          # one column per dye
        if k_a == 0 and k_r == 0:                     # nothing binds: the bound dye (if any) stays where it is
            x = expm_multiply(dt * B, d)
            out = {name: x[:, k].reshape(N, N) for k, name in enumerate(names)}
            out.update({name + " bound": fields[name + " bound"] for name in names if name + " bound" in fields})
            return out
        for name in names:
            if name + " bound" not in fields:
                raise ValueError(f'dye {name!r} binds (k_a or k_r > 0), so the fields need a {name + " bound"!r} entry for it')
        I = identity(N * N, format="csr")
        M = bmat([[B - k_a * I, k_r * I], [k_a * I, -k_r * I]], format="csr")
        s = np.stack([fields[name + " bound"].ravel() for name in names], axis=1)
        x = expm_multiply(dt * M, np.concatenate([d, s]))
        out = {name: x[:N * N, k].reshape(N, N) for k, name in enumerate(names)}
        out.update({name + " bound": x[N * N:, k].reshape(N, N) for k, name in enumerate(names)})
        return out

    def step(fields):
        nonlocal D_prev, w_prev
        w = fields["w"]
        D_k = D_w(w)
        if D_prev is None:                            # first step: exponential midpoint
            w_mid = evolve(D_k, dt / 2, w)
            D_star = D_w(w_mid)
        else:
            D_star = np.maximum(0.0, 1.5 * D_k - 0.5 * D_prev)
            w_mid = np.maximum(0.0, 1.5 * w - 0.5 * w_prev) if dyes else None   # the water halfway through the step
        D_prev, w_prev = D_k, w
        out = {"w": evolve(D_star, dt, w)}           # the water's step, exactly as without dyes
        for (D_d, k_a, k_r), names in groups.items():
            out.update(move_dyes(names, D_d, k_a, k_r, fields, D_star, w_mid))
        return out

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
    for name in run.frames:                               # dyes: every field with a " bound" partner, or any non-w field
        if name == "w" or name.endswith(" bound"):
            continue
        d = run.frames[name]
        s = run.frames.get(name + " bound", np.zeros_like(d))
        D0, D1 = total_water(d[0]) + total_water(s[0]), total_water(d[-1]) + total_water(s[-1])
        print(f"dye {name}: {D0:.6g} at t = 0, {D1:.6g} at t = {run.times[-1]:g} s (relative change {(D1 - D0) / D0:.1e}); "
              f"bound at the end {total_water(s[-1]) / D1:.0%}; smallest value {min(d.min(), s.min()):.2g}")


def gif_name(prefix, D_w, sheet, N, dt, T):
    """e.g. water_drop_LETd_sheet5cm_N64_dt0.1_T600.gif"""
    return f"{prefix}_{getattr(D_w, 'tag', 'custom')}_sheet{100 * sheet:g}cm_N{N}_dt{dt:g}_T{T:g}.gif"
