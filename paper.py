"""Water soaking into paper: the diffusivity models and the solver shared by the water notebooks.

    w_t = div( D_w(w) grad w )   on a square sheet, no-flux edges,   w in [0, 1] (0 dry, 1 saturated)

The method and the models are described in 'water drop.ipynb'.  Grids come from helpers.make_grid and runs
from helpers.simulate; this module supplies the step function, the diffusivity and the run summary.

Dyes ride on the water (make_stepper's dyes), diffuse in it and bind to the fibres, and the species can be coupled:
bound dyes can compete for a limited number of sites, diffusivities (the water's too) can depend on the dyes, and
one species can be pushed along by another's gradient (cross-diffusion).  'dye effects.ipynb' shows each of these.
"""
import inspect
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


def dome(X, Y, x0, y0, radius, peak=1.0):
    """A drop on the grid X, Y (from helpers.make_grid): w = peak at (x0, y0), falling as 1 - r^2 / radius^2 to
    exactly 0 (dry paper) from the radius outwards."""
    return peak * np.maximum(0.0, 1 - ((X - x0)**2 + (Y - y0)**2) / radius**2)


def _viscosity(c, thicken):
    """An ink's viscosity relative to water's: 1 + thicken * (the dyes' concentrations added up)."""
    return 1 + thicken * sum(c.values())


def pore_diffusivity(D_open, porosity, thicken=0.0):
    """A dye's diffusivity D_d(w, c) in the water in paper's pores, from its diffusivity D_open in open water:
    D_open porosity^(1/3) w^(7/3)  (the Millington-Quirk tortuosity: the fuller the pores, the straighter the way),
    divided by the ink's viscosity 1 + thicken * (sum of the dyes' concentrations)  (Stokes-Einstein)."""
    def D_d(w, c):
        D = D_open * porosity**(1 / 3) * w**(7 / 3)
        return D / _viscosity(c, thicken) if thicken else D
    return D_d


class thickened:
    """The water's diffusivity D_w(w, c) when its dyes make it more viscous: D_w(w) / (1 + thicken * (sum of the
    dyes' concentrations)), since capillary flow goes as 1 / viscosity.  D_w is the paper's diffusivity for clean water."""

    def __init__(self, D_w, thicken):
        self.D_w, self.thicken = D_w, thicken

    def __call__(self, w, c):
        return self.D_w(w) / _viscosity(c, self.thicken) if self.thicken else self.D_w(w)

    @property
    def label(self):
        return f"{getattr(self.D_w, 'label', 'D_w')}, ink thickening {self.thicken:g}"

    @property
    def tag(self):
        return f"{getattr(self.D_w, 'tag', 'custom')}_thick{self.thicken:g}"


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


def _takes_dyes(f):
    """Is f a function of (w, c), the water and the dyes' concentrations, and not of w alone?"""
    if not callable(f):
        return False
    needed = [p for p in inspect.signature(f).parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
    return len(needed) >= 2


def _drift(w, h, pushes, water=False):
    """Upwind couplings for a species that is pushed along by other species' gradients (cross-diffusion):
    its flux is -(its amount) sum of X grad(phi) over pushes = [(X, phi), ...], phi (N, N) being what pushes it
    (a concentration, or the water) and X how hard, in the units of D_w.  X > 0 pushes it towards lower phi.
    Returns rows p, cols q, gain (the coefficient of the amount at q in p's rate) and loss (of p's amount, towards q),
    in the order of _couplings.  What crosses a face is taken from the side it leaves (upwind) and is in proportion to
    the harmonic mean of the water on the two sides over the water where it comes from, so nothing is pushed into dry
    paper.  water=True is for the water itself: it also cannot enter paper that is already saturated (a factor 1 - w
    of the side it enters).  All coefficients are >= 0, and what p loses to q is what q gains from p."""
    N = w.shape[0]
    rows, cols, kappa = _couplings(np.ones((N - 1, N)), np.ones((N, N - 1)), h)       # 1 / (h^2 e_p)
    wf = w.ravel()
    wp, wq = wf[rows], wf[cols]
    G = sum(X * (phi.ravel()[cols] - phi.ravel()[rows]) for X, phi in pushes)         # > 0: pushed from q into p
    into_p, into_q = _ratio(2 * wp, wp + wq), _ratio(2 * wq, wp + wq)
    if water:
        into_p, into_q = into_p * np.clip(1 - wp, 0.0, 1.0), into_q * np.clip(1 - wq, 0.0, 1.0)
    return rows, cols, kappa * into_p * np.maximum(G, 0.0), kappa * into_q * np.maximum(-G, 0.0)


def water_matrix(Dnode, h, w=None, pushes=None):
    """The water's matrix: assemble(Dnode, h), plus (if the water is pushed by the dyes' gradients, see _drift) the
    drift of water w (N, N).  Off-diagonal entries >= 0 and (area-weighted) columns sum to zero either way."""
    A = assemble(Dnode, h)
    if not pushes:
        return A
    rows, cols, gain, loss = _drift(w, h, pushes, water=True)
    n = A.shape[0]
    return A + coo_matrix((gain, (rows, cols)), shape=(n, n)).tocsr() - diags(np.bincount(rows, weights=loss, minlength=n))


def dye_matrix(Dnode, w, h, D_d, c=None, pushes=None, water_pushes=None):
    """Dye transport matrix B (N^2 x N^2, sparse): d' = B d for the dye dissolved in water w (N, N), given the water's
    diffusivities Dnode (N, N) at the grid points and the dye's own diffusivity D_d: a number, a function of w, or a
    function of (w, c) with c = {dye: concentration (N, N)} (then give c), evaluated on the faces between grid points.
    pushes = [(X, phi), ...] adds cross-diffusion of this dye and water_pushes is the same for the water that carries
    it (see _drift).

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
    if not water_pushes:
        inflow = vals * _ratio(np.maximum(wq - wp, 0.0), wq)    # water q -> p brings d_q / w_q per unit water
        outflow = vals * _ratio(np.maximum(wp - wq, 0.0), wp)   # water p -> q takes d_p / w_p per unit water
    else:                                                       # the water is also pushed: carry the dye with all of it
        _, _, gain, loss = _drift(w, h, water_pushes, water=True)
        net = vals * (wq - wp) + gain * wq - loss * wp          # water arriving at p from q, less what leaves
        inflow, outflow = _ratio(np.maximum(net, 0.0), wq), _ratio(np.maximum(-net, 0.0), wp)

    W_x = _ratio(2 * w[1:, :] * w[:-1, :], w[1:, :] + w[:-1, :])        # harmonic mean of the water on each face
    W_y = _ratio(2 * w[:, 1:] * w[:, :-1], w[:, 1:] + w[:, :-1])
    if _takes_dyes(D_d):                                        # every dye's concentration on a face: the mean of its two points
        faces = [{name: m for name, m in zip(c, means)} for means in zip(*(_face_means(c[name]) for name in c))]
        Dd_x, Dd_y = np.maximum(D_d(W_x, faces[0]), 0.0) + 0.0 * W_x, np.maximum(D_d(W_y, faces[1]), 0.0) + 0.0 * W_y
    else:
        Dd = D_d if callable(D_d) else (lambda W: D_d + 0.0 * W)
        Dd_x, Dd_y = Dd(W_x), Dd(W_y)
    _, _, k = _couplings(Dd_x, Dd_y, h)                         # D_d,face / (h^2 e_p)
    s = wp + wq
    gin = k * _ratio(2 * wp, s)              # k W_face / w_q: coefficient of d_q in p's row (W_face harmonic mean)
    gout = k * _ratio(2 * wq, s)             # k W_face / w_p: loss of d_p towards q

    if pushes:                                                  # cross-diffusion: pushed by other species' gradients
        _, _, gain, lost = _drift(w, h, pushes)
        gin, gout = gin + gain, gout + lost
    off = coo_matrix((inflow + gin, (rows, cols)), shape=(N * N, N * N)).tocsr()
    loss = np.bincount(rows, weights=outflow + gout, minlength=N * N)
    return off - diags(loss)


def make_stepper(N, dt, D_w, sheet=1.0, dyes=None, tol=None, sites=None, cross=None):
    """Returns step(fields) -> fields for {"w": w}, which advances the fields by dt with the extrapolated
    exponential integrator.  sheet is the side of the sheet in the length unit of D_w (m for m^2/s); 1 means a
    unit square.  The stepper remembers the previous step, so make a fresh one for every run.

    tol = None: every call is one step of length dt.  With a tol the step sizes are chosen as it goes (adaptive):
    each call still advances by exactly dt, but in as many smaller steps as it takes to keep
        max | w_mid - (w_before + w_after) / 2 |  <=  tol
    in every one, where w_mid is the water the step assumed for its middle (the method's whole approximation is
    in that guess, for the water and for the dyes).  A step that misses is retried shorter; the next step's length
    is chosen from how close this one came (the estimate goes like length^2), growing at most twofold.  The first
    step tries h^2 / max D_w.  So dt is only the longest step allowed, and tol sets the accuracy: the error falls
    in proportion to tol, and the number of steps grows like 1 / sqrt(tol).  step.info counts what was done.

    dyes = {name: {"D_d": ..., "k_a": ..., "k_r": ...}} also moves dyes with the water (each key optional, default 0):
    fields[name] is the dye dissolved in the water, fields[name + " bound"] the dye stuck to the fibres, both per
    unit area.  D_d is the dye's diffusivity in the water (units of D_w), k_a and k_r the rates (1 / time) at which
    dissolved dye binds and bound dye comes loose:
        d' = div(c D_w grad w + w D_d grad c) - k_a d + k_r s,    s' = k_a d - k_r s,    c = d / w.
    Each step freezes the dye's operator at the middle of the step, with the water's extrapolated diffusivities and a
    midpoint estimate of the water, and applies its exponential.  Water and dye use different frozen matrices, so
    evenly dyed water drifts from the water by a time-stepping error (moving the water with the dye's matrix instead
    would remove that, but loses the water step's stability for large dt).

    As above, each dye only feels the water.  Four options couple the species to each other:

    D_d = a function: of w (how wet the paper is), or of (w, c) with c = {dye: its concentration d / w}, for a
        diffusivity that depends on the dyes, its own or another: lambda w, c: 1e-9 * (1 + 4 * c["cyan"]).
    sites = the most bound dye, of all the dyes together, that the fibres can hold per unit area.  Dye then binds at
        the rate k_a d (1 - S / sites), S the bound dye of every kind: the dyes compete, and in balance
        s_i = sites K_i d_i / (1 + sum_j K_j d_j),  K_i = k_a,i / (k_r,i sites)  (the competitive Langmuir isotherm).
    D_w = a function of (w, c): the dyes change how the water spreads: lambda w, c: paper(w) / (1 + 3 * c["cyan"]).
    cross = {(mover, driver): X}: cross-diffusion.  The mover gets the extra flux -(its amount) X grad(driver's
        concentration): it is pushed away from the driver if X > 0 and drawn to it if X < 0 (X in the units of D_w).
        Both are dye names or "w" for the water (as a driver "w" means w itself; as a mover its flux also has a
        factor 1 - w, so that water is not drawn into saturated paper).  Nothing is pushed into dry paper.
        Pushed water can still pass w = 1 by a time-stepping error: with a tol, by at most tol.

    With any of these the step also freezes what it needs of the dyes at the middle of the step, extrapolated from
    the last step like the water (the first step uses the start), so the frozen matrices still keep every dye >= 0
    and conserved, and the water too; bound dye that a long step put beyond the sites goes back into the water.
    With a tol the dyes then count in the test above, like the water."""
    h = sheet / (N - 1)                               # grid spacing in the units of D_w
    last = None                                       # the last step: where it started, and its length
    tau_next = None                                   # the length to try next
    info = {"tol": tol, "substeps": 0, "retried": 0, "smallest": np.inf, "largest": 0.0, "worst": 0.0}
    dyes = {name: {"D_d": 0.0, "k_a": 0.0, "k_r": 0.0, **(params or {})} for name, params in (dyes or {}).items()}

    cross = dict(cross or {})
    for mover, driver in cross:
        unknown = [name for name in (mover, driver) if name != "w" and name not in dyes]
        if unknown or mover == driver:
            raise ValueError(f"cross has {(mover, driver)!r}: each of the two must be 'w' or one of the dyes {list(dyes)}, "
                             f"and they must differ")
    pushed = {}                                       # species -> [(X, driver), ...]
    for (mover, driver), X in cross.items():
        if X != 0:
            pushed.setdefault(mover, []).append((X, driver))
    water_feels = _takes_dyes(D_w)
    coupled = bool(sites is not None or pushed or water_feels or any(_takes_dyes(p["D_d"]) for p in dyes.values()))

    groups = {}                                       # dyes with the same parameters share one matrix and one e^{tM}
    for name, params in dyes.items():
        groups.setdefault((params["D_d"], params["k_a"], params["k_r"], tuple(pushed.get(name, ()))), []).append(name)

    def diffusivity(w, c):
        return D_w(w, c) if water_feels else D_w(w)

    def concentrations(fields, w):                    # {dye: d / w}, 0 on dry paper
        return {name: _ratio(np.maximum(fields[name], 0.0), w) for name in dyes}

    def pushes_on(species, w_mid, c_mid):             # [(X, what pushes)] for _drift
        return [(X, w_mid if driver == "w" else c_mid[driver]) for X, driver in pushed.get(species, ())]

    def move_dyes(names, D_d, k_a, k_r, fields, B, free, tau):
        d = np.stack([fields[name].ravel() for name in names], axis=1)          # one column per dye
        if k_a == 0 and k_r == 0:                     # nothing binds: the bound dye (if any) stays where it is
            x = expm_multiply(tau * B, d)
            out = {name: x[:, k].reshape(N, N) for k, name in enumerate(names)}
            out.update({name + " bound": fields[name + " bound"] for name in names if name + " bound" in fields})
            return out
        for name in names:
            if name + " bound" not in fields:
                raise ValueError(f'dye {name!r} binds (k_a or k_r > 0), so the fields need a {name + " bound"!r} entry for it')
        I = identity(N * N, format="csr")
        K_a = k_a * I if free is None else diags(k_a * free.ravel())            # binding slows as the sites fill
        M = bmat([[B - K_a, k_r * I], [K_a, -k_r * I]], format="csr")
        s = np.stack([fields[name + " bound"].ravel() for name in names], axis=1)
        x = expm_multiply(tau * M, np.concatenate([d, s]))
        out = {name: x[:N * N, k].reshape(N, N) for k, name in enumerate(names)}
        out.update({name + " bound": x[N * N:, k].reshape(N, N) for k, name in enumerate(names)})
        return out

    def middle(now, before, r):                       # extrapolated from the last step's start to this step's middle
        return np.maximum(0.0, (1 + r) * now - r * before)

    def attempt(fields, D_k, c_k, tau):
        """One step of length tau from fields (where D_w is D_k and the concentrations are c_k): the new fields, and
        how far the step's guesses for its middle were from the average of its two ends (see tol)."""
        w = fields["w"]
        guess = {}                                    # what the step assumes for the middle, of what it must freeze
        if last is None:                              # first step: exponential midpoint for the water, the start for the dyes
            A_k = water_matrix(D_k, h, w, pushes_on("w", w, c_k))
            w_mid = expm_multiply(tau / 2 * A_k, w.ravel()).reshape(N, N)
            D_star = diffusivity(w_mid, c_k)
            c_mid = c_k
            if coupled:
                guess = {name: fields[name] for name in fields if name != "w"}
        else:                                         # extrapolate from the last step to the middle of this one
            r = tau / (2 * last["tau"])               #   (equal steps: r = 1/2, so 1.5 D_k - 0.5 D_prev)
            D_star = np.maximum(0.0, (1 + r) * D_k - r * last["D"])
            w_mid = np.maximum(0.0, (1 + r) * w - r * last["fields"]["w"])
            c_mid = None
            if coupled:
                guess = {name: middle(fields[name], last["fields"][name], r) for name in fields if name != "w"}
                was_dry = last["fields"]["w"] <= 0    # newly wet paper has no earlier concentration to extrapolate from
                c_mid = {name: middle(c_k[name], np.where(was_dry, c_k[name], last["c"][name]), r) for name in dyes}
        water_pushes = pushes_on("w", w_mid, c_mid)
        A = water_matrix(D_star, h, w_mid, water_pushes)
        out = {"w": expm_multiply(tau * A, w.ravel()).reshape(N, N)}
        miss = np.abs(w_mid - 0.5 * (w + out["w"])).max()
        if water_pushes:                              # pushed water must not pass saturation by more than tol either
            miss = max(miss, out["w"].max() - 1.0)
        if tol is not None and miss > tol and tau > 1e-9 * dt:
            return None, miss                         # the water alone already missed: no need to move the dyes
        free = None
        if sites is not None:                         # the share of the sites still free at the middle of the step
            taken = sum(guess[name] for name in guess if name.endswith(" bound"))
            free = np.clip(1 - taken / sites, 0.0, 1.0) + 0.0 * w
        for (D_d, k_a, k_r, _), names in groups.items():
            B = dye_matrix(D_star, w_mid, h, D_d, c_mid, pushes_on(names[0], w_mid, c_mid), water_pushes)
            out.update(move_dyes(names, D_d, k_a, k_r, fields, B, free, tau))
        if sites is not None:                         # a long step can overfill the sites: the excess goes back into the water
            held = [name for name in dyes if name + " bound" in out]
            taken = sum(out[name + " bound"] for name in held)
            if held and taken.max() > sites:
                keep = np.where(taken > sites, sites / np.maximum(taken, sites), 1.0)
                for name in held:
                    out[name], out[name + " bound"] = out[name] + (1 - keep) * out[name + " bound"], keep * out[name + " bound"]
        for name, middle_guess in guess.items():      # coupled: the dyes' guesses count like the water's
            miss = max(miss, np.abs(middle_guess - 0.5 * (fields[name] + out[name])).max())
        return out, miss

    def step(fields):
        nonlocal last, tau_next
        left = dt                                     # how much of dt is still to do
        while left > 1e-12 * dt:
            w = fields["w"]
            c_k = concentrations(fields, w) if coupled else None
            D_k = diffusivity(w, c_k)
            if tol is None:
                tau = dt
            else:
                if tau_next is None:                  # the very first step: one grid diffusion time
                    tau_next = h**2 / D_k.max() if D_k.max() > 0 else dt
                tau = left / np.ceil(left / tau_next - 1e-9)     # equal parts of what is left, none longer than tau_next
            while True:
                out, miss = attempt(fields, D_k, c_k, tau)
                if tol is None or miss <= tol or tau <= 1e-9 * dt:
                    break
                info["retried"] += 1
                tau *= max(0.25, 0.8 * np.sqrt(tol / miss))      # the estimate goes like tau^2
            if tol is not None:
                tau_next = tau * min(2.0, 0.8 * np.sqrt(tol / max(miss, 1e-300)))
                info["worst"] = float(max(info["worst"], miss))
            last = {"D": D_k, "fields": fields if coupled else {"w": w}, "c": c_k, "tau": tau}
            info["substeps"] += 1
            info["smallest"], info["largest"] = float(min(info["smallest"], tau)), float(max(info["largest"], tau))
            fields, left = out, left - tau
        return fields

    step.info = info
    return step


def report(run, D_w, sheet, dt, step=None):
    """Print what a run did: model, sheet, steps and time, water conservation, wet area, range of w.
    Give it the stepper to also say how an adaptive run (one with a tol) chose its steps."""
    W = run.frames["w"]
    N = W.shape[1]
    M0, M1 = total_water(W[0]), total_water(W[-1])
    wet_cm2 = lambda w: np.sum(cell_areas(N)[w > 1e-3]) * (100 * sheet)**2      # area where w > 0.001, cm^2
    label = getattr(D_w, "label", "D_w")
    info = getattr(step, "info", None)
    if info and info["tol"] is not None:
        steps = (f"{info['substeps']} adaptive steps of {info['smallest']:.2g} to {info['largest']:.3g} s "
                 f"(N = {N}, tol = {info['tol']:g}, {info['retried']} retried)")
    else:
        steps = f"{run.n_steps} steps (N = {N}, dt = {dt:g} s)"
    print(f"{label} on a {100 * sheet:g} cm sheet: {steps} in {run.elapsed:.1f} s, kept {len(run.times)} frames")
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


def gif_name(prefix, D_w, sheet, N, dt, T, ext="gif"):
    """e.g. water_drop_LETd_sheet5cm_N64_dt0.1_T600.gif (ext="png" for a lossless movie, see helpers.Run.save_movie)"""
    return f"{prefix}_{getattr(D_w, 'tag', 'custom')}_sheet{100 * sheet:g}cm_N{N}_dt{dt:g}_T{T:g}.{ext}"
