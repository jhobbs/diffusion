"""Water soaking into paper: the diffusivity models and the solver shared by the water notebooks.

    w_t = div( D_w(w) grad w )   on a sheet (a square, or any rectangle), no-flux edges,   w in [0, 1] (0 dry, 1 saturated)

The method and the models are described in 'water drop.ipynb'.  Grids come from helpers.make_grid and runs
from helpers.simulate; this module supplies the step function, the diffusivity and the run summary.

Dyes ride on the water (make_stepper's dyes), diffuse in it and bind to the fibres, and the species can be coupled:
bound dyes can compete for a limited number of sites, diffusivities (the water's too) can depend on the dyes, and
one species can be pushed along by another's gradient (cross-diffusion).  'dye effects.ipynb' shows each of these.

The sheet can be any rectangle (make_stepper's N and sheet as pairs), and the water can be held as it is at some
points (held): a strip standing in water, which 'paper strip.ipynb' runs.

Everything here is PyTorch: the fields are tensors, on the processor or on a GPU (make_stepper's device), and so
is what a diffusivity function is given.  Arrays for the pictures are made from them in helpers.py (simulate).
"""
import functools
import inspect
import math
import torch


class Diffusivity:
    """D_w(w) in m^2/s for paper at effective saturation w.  Call it like a function: D_w(w), with w a tensor (or a
    number); it gives a tensor, on the same device.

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
        if not torch.is_tensor(w):                     # a number
            w = torch.as_tensor(w, dtype=torch.float64)
        w = w.clamp(0.0, 1.0)                          # a rounding error outside [0, 1] must not give NaN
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
    """A drop on the grid X, Y: w = peak at (x0, y0), falling as 1 - r^2 / radius^2 to exactly 0 (dry paper) from
    the radius outwards.  X, Y are tensors, or the arrays of helpers.make_grid: the drop is of the same kind."""
    return peak * (1 - ((X - x0)**2 + (Y - y0)**2) / radius**2).clip(min=0)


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


def _shape(N):
    """The grid's shape (points along x, points along y) from N: one number for a square grid, or the two."""
    try:
        Nx, Ny = N
    except TypeError:
        Nx = Ny = N
    if int(Nx) != Nx or int(Ny) != Ny or Nx < 2 or Ny < 2:
        raise ValueError(f"N must be a whole number of grid points, 2 or more, or a pair of them, not {N!r}")
    return int(Nx), int(Ny)


def _sides(sheet):
    """The sheet's sides (along x, along y) from sheet: one length for a square, or the two."""
    try:
        a, b = sheet
    except TypeError:
        a = b = sheet
    if not (a > 0 and b > 0):
        raise ValueError(f"sheet must be a length above 0, or a pair of them, not {sheet!r}")
    return float(a), float(b)


def _edge_weights(n, dtype=torch.float64, device="cpu"):
    """1 for each of n points along a side, 1/2 for the two at its ends (they own half a cell)."""
    e = torch.ones(n, dtype=dtype, device=device)
    e[0] = e[-1] = 0.5
    return e


def cell_areas(N):
    """Area of paper each grid point owns, in units of the sheet's area: one cell inside, half of one on an edge,
    a quarter at a corner.  N is the number of points per direction, or the pair (along x, along y) for a sheet
    that is not square.  A tensor of that shape."""
    Nx, Ny = _shape(N)
    return torch.outer(_edge_weights(Nx), _edge_weights(Ny)) / ((Nx - 1) * (Ny - 1))


def total_water(w):
    """sum over the grid of (cell area) w, in units of the sheet's area: a number.  w is a field: a tensor, or a
    kept frame of a run (an array)."""
    w = torch.as_tensor(w).detach().to("cpu", torch.float64)
    return float((cell_areas(tuple(w.shape)) * w).sum())


def _flat(a, b, c, d):
    """Everything "per coupling" here is one flat tensor with a value for each point p and each of its neighbours q,
    in four blocks, each in the order of the grid: q above p in i, q below p in i, q above p in j, q below p in j.
    This makes it from the four blocks."""
    return torch.cat([a.reshape(-1), b.reshape(-1), c.reshape(-1), d.reshape(-1)])


@functools.lru_cache(maxsize=16)
def _unit(shape, h, dtype, device):
    """1 / (h^2 e_p) per coupling on a grid of that shape (points along x, along y), where h = (hx, hy) is the
    spacing and h the one in the coupling's direction, and e_p = 1/2 if p is an edge point in that direction (it
    owns half a cell), else 1."""
    Nx, Ny = shape
    ex = (_edge_weights(Nx, dtype, device) * h[0]**2)[:, None].expand(Nx, Ny)
    ey = (_edge_weights(Ny, dtype, device) * h[1]**2)[None, :].expand(Nx, Ny)
    return 1 / _flat(ex[:-1, :], ex[1:, :], ey[:, :-1], ey[:, 1:])


def _couplings(Dx, Dy, h):
    """The neighbour couplings of a conservative diffusion matrix, from values on the faces between grid points:
    Dx (Nx-1, Ny) on the faces between (i, j) and (i+1, j), Dy (Nx, Ny-1) between (i, j) and (i, j+1); h = (hx, hy)
    is the grid spacing.  Returns the values D_face / (h^2 e_p) per coupling (see _unit)."""
    return _flat(Dx, Dx, Dy, Dy) * _unit((Dy.shape[0], Dx.shape[1]), h, Dx.dtype, Dx.device)


def _ends(f):
    """A field at the two ends of every coupling: (at p, at q)."""
    a, b, c, d = f[:-1, :], f[1:, :], f[:, :-1], f[:, 1:]
    return _flat(a, b, c, d), _flat(b, a, d, c)


def _face_means(Dnode):
    return 0.5 * (Dnode[1:, :] + Dnode[:-1, :]), 0.5 * (Dnode[:, 1:] + Dnode[:, :-1])


def _as_field(value, like):
    """What a diffusivity function returned (a tensor or a number) as a tensor shaped like `like`."""
    value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return value if value.shape == like.shape else value.expand_as(like)


class Stencil:
    """A matrix that couples each point of a grid (Nx, Ny) only to itself and its four neighbours, kept as five tensors
    of coefficients by the point (the row) they belong to:
        (M v)[i, j] = mid[i, j] v[i, j] + hi[i, j] v[i+1, j] + lo[i-1, j] v[i-1, j] + right[i, j] v[i, j+1] + left[i, j-1] v[i, j-1]
    with hi, lo of shape (Nx-1, Ny) and right, left (Nx, Ny-1).  M @ v multiplies fields v of shape (..., Nx, Ny), any
    number of them at once, without ever forming the matrix."""

    def __init__(self, mid, hi, lo, right, left):
        self.mid, self.hi, self.lo, self.right, self.left = mid, hi, lo, right, left

    def __matmul__(self, v):
        out = self.mid * v
        out[..., :-1, :].addcmul_(self.hi, v[..., 1:, :])
        out[..., 1:, :].addcmul_(self.lo, v[..., :-1, :])
        out[..., :, :-1].addcmul_(self.right, v[..., :, 1:])
        out[..., :, 1:].addcmul_(self.left, v[..., :, :-1])
        return out

    def shifted(self, t, z):
        """t M + z I, for z >= t |every diagonal entry|: no entry is negative (the clamp only removes rounding)."""
        return Stencil((t * self.mid + z).clamp_(min=0.0), t * self.hi, t * self.lo, t * self.right, t * self.left)

    def without_rows(self, held):
        """The matrix with the rows of the points where held (Nx, Ny) is True set to zero: what it moves then stays
        as it is at those points, while their neighbours still feel them."""
        free = ~held
        return Stencil(self.mid * free, self.hi * free[:-1, :], self.lo * free[1:, :], self.right * free[:, :-1], self.left * free[:, 1:])

    def line(self):
        """For a diffusion matrix (each point loses to a neighbour what the neighbour gains from it, per unit of
        difference) whose couplings along y are the same at every x: what it does to a field that is the same all
        along x, as a matrix for one line of it along y.  Such a field has no differences along x, so the couplings
        in that direction do nothing to it, however large they are.  Returns (mid, up, down) for exp_line, or None
        if the couplings along y differ between one x and another."""
        if not (bool((self.right == self.right[:1]).all()) and bool((self.left == self.left[:1]).all())):
            return None
        up, down = self.right[0], self.left[0]
        mid = torch.zeros_like(self.mid[0])
        mid[:-1] -= up
        mid[1:] -= down
        return mid, up, down


def _matrix(shape, gain, loss):
    """The matrix (a Stencil) from its couplings (see _flat): gain is the coefficient of q's amount in p's rate, and
    loss that of p's own amount, towards q (so the diagonal is minus each row's losses added up).  If what p loses
    to q is what q gains from p (area-weighted), what the matrix moves is conserved; if no gain is negative, e^{tM}
    keeps it >= 0.  Every matrix here is made this way."""
    Nx, Ny = shape
    m = (Nx - 1) * Ny                                 # the size of each of the first two blocks of couplings (along x)
    mid = torch.zeros(Nx, Ny, dtype=loss.dtype, device=loss.device)
    mid[:-1, :] -= loss[:m].reshape(Nx - 1, Ny)
    mid[1:, :] -= loss[m:2 * m].reshape(Nx - 1, Ny)
    along_y = lambda v: v[2 * m:].reshape(2, Nx, Ny - 1)          # the last two blocks
    mid[:, :-1] -= along_y(loss)[0]
    mid[:, 1:] -= along_y(loss)[1]
    return Stencil(mid, gain[:m].reshape(Nx - 1, Ny), gain[m:2 * m].reshape(Nx - 1, Ny), along_y(gain)[0], along_y(gain)[1])


def _ratio(a, b):
    """a / b, and 0 where b = 0 (callers ensure 0 <= a <= b)."""
    return torch.where(b > 0, a / b, torch.zeros_like(a))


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
    Returns gain (the coefficient of the amount at q in p's rate) and loss (of p's amount, towards q), per coupling.
    What crosses a face is taken from the side it leaves (upwind) and is in proportion to the harmonic mean of the
    water on the two sides over the water where it comes from, so nothing is pushed into dry paper.  water=True is
    for the water itself: it also cannot enter paper that is already saturated (a factor 1 - w of the side it
    enters).  All coefficients are >= 0, and what p loses to q is what q gains from p."""
    kappa = _unit(tuple(w.shape), h, w.dtype, w.device)         # 1 / (h^2 e_p)
    wp, wq = _ends(w)
    G = 0.0
    for X, phi in pushes:                             # > 0: pushed from q into p
        at_p, at_q = _ends(phi)
        G = G + X * (at_q - at_p)
    into_p, into_q = _ratio(2 * wp, wp + wq), _ratio(2 * wq, wp + wq)
    if water:
        into_p, into_q = into_p * (1 - wp).clamp(0.0, 1.0), into_q * (1 - wq).clamp(0.0, 1.0)
    return kappa * into_p * G.clamp(min=0.0), kappa * into_q * (-G).clamp(min=0.0)


LIMITERS = ("koren", "mc", "vanleer", "minmod")       # see _limited; the first is make_stepper's default


def _limited(a, b, limiter):
    """The limited difference of a (the difference just upwind of a face) and b (the difference across it): 0 where
    they differ in sign, else between them in size and never more than twice the smaller.  Where the two agree
    (a straight line) every limiter returns that difference.  The limiters differ in what they return between:
    "koren": (a + 2 b) / 3 (third order where it is not cut off),  "mc": the mean,  "vanleer": the harmonic mean,
    "minmod": the smaller (the most cautious, and the most smeared)."""
    sign, B = torch.sign(b), b.abs()
    A = (sign * a).clamp(min=0.0)                     # |a| where a and b agree in sign, else 0: every formula then gives 0
    if limiter == "koren":
        size = torch.minimum(torch.minimum(2 * A, 2 * B), (A + 2 * B) / 3)
    elif limiter == "mc":
        size = torch.minimum(torch.minimum(2 * A, 2 * B), 0.5 * (A + B))
    elif limiter == "vanleer":
        size = _ratio(2 * A * B, A + B)
    elif limiter == "minmod":
        size = torch.minimum(A, B)
    else:
        raise ValueError(f"limiter must be one of {LIMITERS}, not {limiter!r}")
    return sign * size


def _face_ratios(c, w, limiter):
    """For a dye of concentration c (N, N) in water w (N, N): the concentration that water crossing a face carries,
    as a multiple of the concentration at the point the water leaves.  Returns two tensors per coupling (p, q):
    the multiple for water arriving at p from q, and for water leaving p for q.

    The face's concentration is the upwind point's plus half a limited difference (see _limited), which is second
    order where c is smooth.  It lies between the two points' values, so the multiple is between 0 and 2 (and
    needs no division by a zero concentration: the limited difference is then 0).  It is 1, plain upwind, where
    there is no wet point behind the upwind one: next to dry paper and at the sheet's edge."""
    def along(c, wet):                                # the faces between (i, j) and (i+1, j): face i
        across = c[1:] - c[:-1]
        inner = c[1:-1]                               # the points i = 1 .. N-2: those with a neighbour on both sides
        ok = wet[:-2] & wet[1:-1] & wet[2:] & (inner > 0)                 # the point and both its neighbours are wet
        over = lambda limited: torch.where(ok, limited / inner, torch.zeros_like(inner))   # |limited| <= 2 c: no overflow
        up, down = torch.ones_like(across), torch.ones_like(across)
        up[1:] += 0.5 * over(_limited(across[:-1], across[1:], limiter))      # leaving i upwards, across face i
        down[:-1] -= 0.5 * over(_limited(across[1:], across[:-1], limiter))   # leaving i downwards, across face i - 1
        return up.clamp_(0.0, 2.0), down.clamp_(0.0, 2.0)                     # (the clamp only removes rounding)
    wet = w > 0
    up_x, down_x = along(c, wet)
    up_y, down_y = (a.T for a in along(c.T, wet.T))
    return _flat(down_x, up_x, down_y, up_y), _flat(up_x, down_x, up_y, down_y)


def _water_couplings(vals, w, h, pushes):
    """(gain, loss) of the water's matrix, per coupling: the diffusion vals = D_face / (h^2 e_p), plus the drift if
    the water is pushed (see _drift)."""
    if not pushes:
        return vals, vals
    gain, loss = _drift(w, h, pushes, water=True)
    return vals + gain, vals + loss


def _dye_couplings(vals, w, h, D_d, c=None, pushes=None, water_pushes=None):
    """The parts of a dye's matrix that do not depend on which dye it is, per coupling (p, q), from the water's
    couplings vals = D_face / (h^2 e_p): (carried in, carried out, spread in, spread out).
    carried: what the water's flow, and any push on the dye, brings to p from q and takes from p to q, at the
    upwind point's concentration.  spread: the dye's own diffusion.  D_d is the dye's diffusivity: a number, a
    function of w, or a function of (w, c) with c = {dye: concentration (N, N)}, evaluated on the faces between
    grid points.  pushes = [(X, phi), ...] is cross-diffusion of this dye and water_pushes the same for the water
    that carries it (see _drift).  See _dye_matrix."""
    wp, wq = _ends(w)
    if not water_pushes:
        inflow = vals * _ratio((wq - wp).clamp(min=0.0), wq)    # water q -> p brings d_q / w_q per unit water
        outflow = vals * _ratio((wp - wq).clamp(min=0.0), wp)   # water p -> q takes d_p / w_p per unit water
    else:                                                       # the water is also pushed: carry the dye with all of it
        gain, loss = _drift(w, h, water_pushes, water=True)
        net = vals * (wq - wp) + gain * wq - loss * wp          # water arriving at p from q, less what leaves
        inflow, outflow = _ratio(net.clamp(min=0.0), wq), _ratio((-net).clamp(min=0.0), wp)
    if pushes:                                                  # cross-diffusion: pushed by other species' gradients
        gain, lost = _drift(w, h, pushes)
        inflow, outflow = inflow + gain, outflow + lost

    W_x = _ratio(2 * w[1:, :] * w[:-1, :], w[1:, :] + w[:-1, :])        # harmonic mean of the water on each face
    W_y = _ratio(2 * w[:, 1:] * w[:, :-1], w[:, 1:] + w[:, :-1])
    if _takes_dyes(D_d):                                        # every dye's concentration on a face: the mean of its two points
        faces = [{name: m for name, m in zip(c, means)} for means in zip(*(_face_means(c[name]) for name in c))]
        Dd_x, Dd_y = _as_field(D_d(W_x, faces[0]), W_x).clamp(min=0.0), _as_field(D_d(W_y, faces[1]), W_y).clamp(min=0.0)
    elif callable(D_d):
        Dd_x, Dd_y = _as_field(D_d(W_x), W_x), _as_field(D_d(W_y), W_y)
    elif D_d == 0:                                              # a dye that does not diffuse
        return inflow, outflow, 0.0, 0.0
    else:
        Dd_x, Dd_y = torch.full_like(W_x, D_d), torch.full_like(W_y, D_d)
    k = _couplings(Dd_x, Dd_y, h)                               # D_d,face / (h^2 e_p)
    s = wp + wq
    return inflow, outflow, k * _ratio(2 * wp, s), k * _ratio(2 * wq, s)    # k W_face / w_q into p, k W_face / w_p out of it


def _dye_matrix(parts, w, own=None, limiter="koren"):
    """The dye's transport matrix B (a Stencil): d' = B d for the dye dissolved in water w (N, N), from the parts of
    _dye_couplings.

    The dye flux is c J_w - w D_d grad c, with concentration c = d / w and water flux J_w = -D_w grad w.
    Advection: the water crossing each face (the same flux as in the water's matrix) carries the dye at the
    concentration of the point it comes from (upwind), so the coefficient is (water flux) / w_upwind <= the water's
    own coupling, with no division by zero at dry points.  That is first order in the grid spacing.  With own = this
    dye's own concentration (N, N), the water carries the concentration on the face instead (second order): the
    same coefficient times (face concentration) / (upwind concentration), a number between 0 and 2 that is found
    from own with the limiter (see _face_ratios), so the matrix depends on the dye it moves.  A push on the dye
    (cross-diffusion) carries it across a face in the same way.
    Diffusion: through each face in proportion to the harmonic mean of the water on its two sides, so dye cannot
    diffuse into dry paper and the coefficients stay bounded.
    Either way no gain is negative and what leaves one point arrives at the next, so e^{tB} keeps d >= 0 and
    conserves it, and with an even concentration it moves the dye exactly like the water: B (c w) = c A w."""
    carried_in, carried_out, spread_in, spread_out = parts
    if own is not None:                                         # second order: the face's concentration, not the upwind point's
        arriving, leaving = _face_ratios(own, w, limiter)
        carried_in, carried_out = carried_in * arriving, carried_out * leaving
    return _matrix(tuple(w.shape), carried_in + spread_in, carried_out + spread_out)


def _terms(z, left_out=1e-17):
    """How many terms of e^{-z} sum_k z^k / k! leave out less than left_out of it (the tail of a Poisson distribution)."""
    ks = torch.arange(int(z), int(z + 10 * math.sqrt(z) + 45), dtype=torch.float64)
    tail = torch.special.gammainc(ks + 1, torch.tensor(z, dtype=torch.float64))      # what is left out after term k
    enough = (tail < left_out).nonzero()
    return int(ks[enough[0, 0]]) if len(enough) else int(ks[-1])


def exp_times(product, z, x, pieces=1):
    """e^{tM} x, for a matrix M whose off-diagonal entries are >= 0 and fields x >= 0 (a tensor of any shape that
    product takes).  Give it z >= t |every diagonal entry of M| and product(v) = (t M + z I) v.

    The matrix P = t M + z I has no negative entry, and e^{tM} = e^{-z} sum_k P^k / k!.  Every term is >= 0, so
    nothing cancels: the result is >= 0 and as accurate where it is tiny as where it is large.  If M's columns sum
    to zero (area-weighted, as every matrix here does: what it moves is conserved), term k holds exactly the share
    e^{-z} z^k / k! of x's total, so the sum is cut where less than 1e-17 of it is left out (about z + 9 sqrt(z) + 10
    terms; 1e-9 in single precision), without looking at the terms.  pieces > 1 applies the whole thing that many
    times (e^{tM} for pieces * t): exp_pieces says how many it takes to keep z within the range of floating point."""
    F = x.clone()
    if not z > 0:
        return F
    K = _terms(z, 1e-17 if x.dtype == torch.float64 else 1e-9)
    for _ in range(pieces):
        term = F
        for k in range(1, K + 1):
            term = product(term)
            term *= 1.0 / k
            F = F + term if k == 1 else F.add_(term)      # (the first sum must not overwrite F: term 1 is made from it)
        F *= math.exp(-z)
    return F


def exp_pieces(z, most=600):
    """In how many equal pieces to take a step with z = t |largest diagonal entry| for exp_times: each at most `most`,
    so that e^{z} stays within the range of floating point (600 for double precision, 64 for single)."""
    return max(1, math.ceil(z / most))


def exp_line(mid, up, down, t, x, most=600):
    """e^{tM} x for one line of a field, x (n,) >= 0, and a matrix M that couples each point to its two neighbours:
        (M v)[j] = mid[j] v[j] + up[j] v[j+1] + down[j-1] v[j-1],    mid (n,) <= 0,  up and down (n-1,) >= 0.
    The same sum of terms >= 0 as exp_times, with z = t |largest of mid| in pieces of at most `most`, but added up
    from the inside out,  x + P (x + P (x + ...) / 2) / 1  with P = t M + z I,  in one buffer: four operations a
    term and nothing else, which is what counts on a line of a few hundred points."""
    z = t * float(mid.abs().max())
    if not z > 0:
        return x.clone()
    pieces = exp_pieces(z, most)
    t, z = t / pieces, z / pieces
    zero = torch.zeros(1, dtype=x.dtype, device=x.device)
    own, before, after = (t * mid + z).clamp(min=0.0), torch.cat([zero, t * down]), torch.cat([t * up, zero])    # P's coefficients, by row
    buffer = torch.zeros(len(x) + 2, dtype=x.dtype, device=x.device)     # the line, with a zero beyond each end
    S, S_before, S_after = buffer[1:-1], buffer[:-2], buffer[2:]         # views of it: each point, the one before it, the next
    PS = torch.empty_like(x)
    K = _terms(z, 1e-17 if x.dtype == torch.float64 else 1e-9)
    for _ in range(pieces):
        S.copy_(x)
        for k in range(K, 0, -1):
            torch.mul(own, S, out=PS).addcmul_(before, S_before).addcmul_(after, S_after)
            torch.add(x, PS, alpha=1.0 / k, out=S)
        x = S * math.exp(-z)
    return x


def make_stepper(N, dt, D_w, sheet=1.0, dyes=None, tol=None, sites=None, cross=None, limiter="koren",
                 device="cpu", precision="float64", threads=None, held=None):
    """Returns step(fields) -> fields for {"w": w}, which advances the fields by dt with the extrapolated
    exponential integrator.  sheet is the side of the sheet in the length unit of D_w (m for m^2/s); 1 means a
    unit square.  The stepper remembers the previous step, so make a fresh one for every run.

    A sheet that is not square: N = (points along x, points along y) and sheet = (its side along x, its side along
    y); the fields then have the shape N, and the grid spacing may differ between the two directions.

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

    limiter = how the water carries a dye across the face between two grid points.  None: at the concentration of
    the point it leaves (upwind), first order in the grid spacing: it smears the dyes' edges by about (the water's
    speed) x (the spacing) / 2.  A limiter's name ("koren", the default, or another of LIMITERS; see _limited): at the
    concentration on the face, which is second order where the dye is smooth.  The face's concentration is
    estimated for the middle of the step, extrapolated from the last step like the water, and frozen as a multiple
    of the upwind one, so the step is still the exponential of a matrix that keeps every dye >= 0 and conserved
    exactly.  Each dye then has a matrix of its own.  Next to dry paper and at the sheet's edge it is upwind.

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

    held = where the water is held as it is: a grid of True and False, True at the points that stand in water, say.
    The water at those points stays exactly what the fields say, whatever flows from them into the rest of the
    sheet, so the sheet's total water is not conserved: it grows by what the held points supply.  The dyes move
    through held points as anywhere else, carried off by the water that leaves them, and are still conserved
    (dye is not washed out of the paper there).

    With any of these the step also freezes what it needs of the dyes at the middle of the step, extrapolated from
    the last step like the water (the first step uses the start), so the frozen matrices still keep every dye >= 0
    and conserved, and the water too; bound dye that a long step put beyond the sites goes back into the water.
    With a tol the dyes then count in the test above, like the water.

    device = where it is computed: "cpu" (the default: the processor, on all its cores) or a GPU that PyTorch can use
    on this machine ("xpu" for an Intel one, "cuda", "mps").  precision = "float64" (the default) or "float32".
    float32 moves half the memory, which is what limits the speed on large grids, and it is the only precision most
    GPUs are fast in; but every exponential is then good to about 1e-7 and not 1e-16, so the totals drift over a
    run (the water by 2e-4 in the water drop run at N = 512) and a tol much below 1e-5 cannot be met.
    threads = how many of the processor's cores a step may use at once.  None: one for grids up to 256 x 256 and four
    for larger ones, which was fastest on the laptop this was written on.  PyTorch's own choice (every core) was up
    to three times slower there: the work is limited by how fast memory can be moved, not by arithmetic.

    fields are tensors of the grid's shape, and so is what step returns: new ones, on the device and in the precision above,
    which are the caller's to keep or change.  The fields given are not changed; they may be on another device, or
    be anything PyTorch makes a tensor of (the arrays of helpers.make_grid, for a start).  D_w and D_d, if they are
    functions, are called with tensors: write them with arithmetic and tensor methods (0.01 * w.clamp(min=0))."""
    if precision not in ("float64", "float32"):
        raise ValueError(f'precision must be "float64" or "float32", not {precision!r}')
    dtype = torch.float64 if precision == "float64" else torch.float32
    try:
        device = torch.zeros(1, dtype=dtype, device=device).device   # fails here, not in the first step
    except Exception as error:
        raise ValueError(f"PyTorch cannot compute in {precision} on device {device!r} here: {error}") from error
    shape = _shape(N)
    if threads is None:
        threads = 1 if shape[0] * shape[1] <= 256**2 else 4
    if threads != int(threads) or threads < 1:
        raise ValueError(f"threads must be a whole number of cores, 1 or more, not {threads!r}")
    threads = int(threads)
    most = 600 if precision == "float64" else 64      # the largest z of one piece of an exponential (see exp_pieces)
    h = tuple(side / (n - 1) for side, n in zip(_sides(sheet), shape))      # grid spacing (along x, along y) in the units of D_w
    if held is not None:
        held = torch.as_tensor(held, device=device)
        if held.dtype != torch.bool or tuple(held.shape) != shape:
            raise ValueError(f"held must be a grid of True and False of shape {shape}, not {held.dtype} of shape {tuple(held.shape)}")
        if not bool(held.any()):
            held = None
    last = None                                       # the last step: where it started, and its length
    tau_next = None                                   # the length to try next
    info = {"tol": tol, "substeps": 0, "retried": 0, "smallest": math.inf, "largest": 0.0, "worst": 0.0,
            "device": str(device), "precision": precision, "threads": threads, "held": 0 if held is None else int(held.sum())}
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

    if limiter is not None and limiter not in LIMITERS:
        raise ValueError(f"limiter must be None (upwind) or one of {LIMITERS}, not {limiter!r}")
    follow = coupled or bool(limiter and dyes)        # the step needs the dyes' concentrations at its middle

    groups = {}                                       # dyes with the same parameters share one matrix and one e^{tM}
    for name, params in dyes.items():                 #   (not with a limiter: a dye's matrix then depends on its own concentration)
        groups.setdefault((params["D_d"], params["k_a"], params["k_r"], tuple(pushed.get(name, ())), name if limiter else None), []).append(name)

    def diffusivity(w, c):
        return _as_field(D_w(w, c) if water_feels else D_w(w), w)

    most_c = torch.finfo(dtype).max ** 0.5            # (differences and doubles of numbers up to this do not overflow)

    def concentrations(fields, w):                    # {dye: d / w}, 0 on dry paper
        # dried dye on paper that the water has only just reached (w of the smallest numbers there are) would overflow: capped
        return {name: _ratio(fields[name].clamp(min=0.0), w).clamp_(max=most_c) for name in dyes}

    def pushes_on(species, w_mid, c_mid):             # [(X, what pushes)] for _drift
        return [(X, w_mid if driver == "w" else c_mid[driver]) for X, driver in pushed.get(species, ())]

    def water_matrix(D_faces, w_mid, pushes):         # the water's matrix, and its couplings (the dyes ride on the same)
        vals = _couplings(*D_faces, h)
        A = _matrix(shape, *_water_couplings(vals, w_mid, h, pushes))
        return (A if held is None else A.without_rows(held)), vals

    def spread(A, t, w, pushed):
        """e^{tA} w for the water.  Water that is the same all along x (a strip standing in water, say) is advanced
        as one line along y: the couplings along x then do nothing, but they would count in the exponential's cost."""
        line = A.line() if not pushed and bool((w == w[:1]).all()) else None
        return evolve(A, t, w) if line is None else exp_line(*line, t, w[0], most).expand_as(w).clone()

    def evolve(M, t, x):
        """e^{tM} x for fields x (..., Nx, Ny)."""
        z = t * float(M.mid.abs().max())
        pieces = exp_pieces(z, most)
        return exp_times(M.shifted(t / pieces, z / pieces).__matmul__, z / pieces, x, pieces)

    def move_dyes(names, k_a, k_r, fields, B, free, tau):
        d = torch.stack([fields[name] for name in names])                       # one layer per dye
        if k_a == 0 and k_r == 0:                     # nothing binds: the bound dye (if any) stays where it is
            x = evolve(B, tau, d)
            out = {name: x[k] for k, name in enumerate(names)}
            out.update({name + " bound": fields[name + " bound"] for name in names if name + " bound" in fields})
            return out
        for name in names:
            if name + " bound" not in fields:
                raise ValueError(f'dye {name!r} binds (k_a or k_r > 0), so the fields need a {name + " bound"!r} entry for it')
        s = torch.stack([fields[name + " bound"] for name in names])
        binds = k_a if free is None else k_a * free   # binding slows as the sites fill

        z = tau * max(float((B.mid.abs() + binds).max()), k_r)
        pieces = exp_pieces(z, most)
        t, z = tau / pieces, z / pieces
        stick, stay = t * binds, z - t * k_r          # the shares of d that bind, and of s that stays bound
        P = B.shifted(t, z)
        P.mid = (P.mid - stick).clamp_(min=0.0)       # (the clamp only removes rounding)

        def product(v):                               # (t M + z I) v for M = [[B - K_a, k_r I], [K_a, -k_r I]], v = [d, s]
            return torch.stack([(P @ v[0]).add_(t * k_r * v[1]), stick * v[0] + stay * v[1]])

        x = exp_times(product, z, torch.stack([d, s]), pieces)
        out = {name: x[0, k] for k, name in enumerate(names)}
        out.update({name + " bound": x[1, k] for k, name in enumerate(names)})
        return out

    def middle(now, before, r):                       # extrapolated from the last step's start to this step's middle
        return ((1 + r) * now - r * before).clamp_(min=0.0)

    def attempt(fields, D_k, c_k, tau):
        """One step of length tau from fields (where D_w is D_k and the concentrations are c_k): the new fields, and
        how far the step's guesses for its middle were from the average of its two ends (see tol)."""
        w = fields["w"]
        guess = {}                                    # what the step assumes for the middle, of what it must freeze
        if last is None:                              # first step: exponential midpoint for the water, the start for the dyes
            first_pushes = pushes_on("w", w, c_k)
            A_k, _ = water_matrix(_face_means(D_k), w, first_pushes)
            w_mid = spread(A_k, tau / 2, w, first_pushes)
            D_star = diffusivity(w_mid, c_k)
            c_mid = c_k
            if coupled:
                guess = {name: fields[name] for name in fields if name != "w"}
        else:                                         # extrapolate from the last step to the middle of this one
            r = tau / (2 * last["tau"])               #   (equal steps: r = 1/2, so 1.5 D_k - 0.5 D_prev)
            D_star = middle(D_k, last["D"], r)
            w_mid = middle(w, last["fields"]["w"], r)
            c_mid = None
            if coupled:
                guess = {name: middle(fields[name], last["fields"][name], r) for name in fields if name != "w"}
            if follow:
                was_dry = last["fields"]["w"] <= 0    # newly wet paper has no earlier concentration to extrapolate from
                c_mid = {name: middle(c_k[name], torch.where(was_dry, c_k[name], last["c"][name]), r) for name in dyes}
        water_pushes = pushes_on("w", w_mid, c_mid)
        A, vals = water_matrix(_face_means(D_star), w_mid, water_pushes)
        out = {"w": spread(A, tau, w, water_pushes)}
        if held is not None:
            out["w"] = torch.where(held, w, out["w"])            # (exactly: the exponential leaves them to rounding)
        miss = float((w_mid - 0.5 * (w + out["w"])).abs().max())
        if water_pushes:                              # pushed water must not pass saturation by more than tol either
            miss = max(miss, float(out["w"].max()) - 1.0)
        if tol is not None and miss > tol and tau > 1e-9 * dt:
            return None, miss                         # the water alone already missed: no need to move the dyes
        free = None
        if sites is not None:                         # the share of the sites still free at the middle of the step
            taken = [guess[name] for name in guess if name.endswith(" bound")]
            free = (1 - sum(taken) / sites).clamp_(0.0, 1.0) if taken else None
        parts = {}                                    # dyes with the same D_d and pushes share all but their face ratios
        for (D_d, k_a, k_r, pushes, _), names in groups.items():
            if (D_d, pushes) not in parts:
                parts[D_d, pushes] = _dye_couplings(vals, w_mid, h, D_d, c_mid, pushes_on(names[0], w_mid, c_mid), water_pushes)
            B = _dye_matrix(parts[D_d, pushes], w_mid, c_mid[names[0]] if limiter else None, limiter)
            out.update(move_dyes(names, k_a, k_r, fields, B, free, tau))
        if sites is not None:                         # a long step can overfill the sites: the excess goes back into the water
            binding = [name for name in dyes if name + " bound" in out]
            taken = sum(out[name + " bound"] for name in binding)
            if binding and float(taken.max()) > sites:
                keep = torch.where(taken > sites, sites / taken.clamp(min=sites), torch.ones_like(taken))
                for name in binding:
                    out[name], out[name + " bound"] = out[name] + (1 - keep) * out[name + " bound"], keep * out[name + " bound"]
        for name, middle_guess in guess.items():      # coupled: the dyes' guesses count like the water's
            miss = max(miss, float((middle_guess - 0.5 * (fields[name] + out[name])).abs().max()))
        return out, miss

    def advance(fields):
        nonlocal last, tau_next
        fields = {name: torch.as_tensor(value, dtype=dtype, device=device).detach().clone() for name, value in fields.items()}
        left = dt                                     # how much of dt is still to do
        while left > 1e-12 * dt:
            w = fields["w"]
            c_k = concentrations(fields, w) if follow else None
            D_k = diffusivity(w, c_k)
            if tol is None:
                tau = dt
            else:
                if tau_next is None:                  # the very first step: one grid diffusion time
                    D_max = float(D_k.max())
                    tau_next = min(h)**2 / D_max if D_max > 0 else dt
                tau = left / math.ceil(left / tau_next - 1e-9)     # equal parts of what is left, none longer than tau_next
            while True:
                out, miss = attempt(fields, D_k, c_k, tau)
                if tol is None or miss <= tol or tau <= 1e-9 * dt:
                    break
                info["retried"] += 1
                tau *= max(0.25, 0.8 * math.sqrt(tol / miss))      # the estimate goes like tau^2
            if tol is not None:
                tau_next = tau * min(2.0, 0.8 * math.sqrt(tol / max(miss, 1e-300)))
                info["worst"] = float(max(info["worst"], miss))
            last = {"D": D_k, "fields": fields if follow else {"w": w}, "c": c_k, "tau": tau}
            info["substeps"] += 1
            info["smallest"], info["largest"] = float(min(info["smallest"], tau)), float(max(info["largest"], tau))
            fields, left = out, left - tau
        return {name: value.clone() for name, value in fields.items()}      # (not the ones the next step extrapolates from)

    def step(fields):
        usual = torch.get_num_threads()               # PyTorch's setting is the whole program's: put it back afterwards
        torch.set_num_threads(threads)
        try:
            return advance(fields)
        finally:
            torch.set_num_threads(usual)

    step.info = info
    return step


def report(run, D_w, sheet, dt, step=None):
    """Print what a run (from helpers.simulate) did: model, sheet, steps and time, water conservation, wet area, range of w.
    Give it the stepper to also say how an adaptive run (one with a tol) chose its steps."""
    W = run.frames["w"]
    shape = tuple(W.shape[1:])
    N = shape[0] if shape[0] == shape[1] else f"{shape[0]} x {shape[1]}"
    a, b = _sides(sheet)
    M0, M1 = total_water(W[0]), total_water(W[-1])
    wet_cm2 = lambda w: float(cell_areas(shape)[torch.as_tensor(w) > 1e-3].sum()) * 1e4 * a * b    # area where w > 0.001, cm^2
    label = getattr(D_w, "label", "D_w")
    info = getattr(step, "info", None)
    if info and info["tol"] is not None:
        steps = (f"{info['substeps']} adaptive steps of {info['smallest']:.2g} to {info['largest']:.3g} s "
                 f"(N = {N}, tol = {info['tol']:g}, {info['retried']} retried)")
    else:
        steps = f"{run.n_steps} steps (N = {N}, dt = {dt:g} s)"
    print(f"{label} on a {_size(sheet)} cm sheet: {steps} in {run.elapsed:.1f} s, kept {len(run.times)} frames")
    if info and info.get("held"):
        print(f"total water: {M0:.6g} at t = 0, {M1:.6g} at t = {run.times[-1]:g} s ({M1 / M0:.3g} times as much: "
              f"the water is held at {info['held']} grid points, which supply the rest)")
    else:
        print(f"total water: {M0:.6g} at t = 0, {M1:.6g} at t = {run.times[-1]:g} s (relative change {(M1 - M0) / M0:.1e})")
    print(f"wet area (w > 0.001): {wet_cm2(W[0]):.2f} cm² at t = 0, {wet_cm2(W[-1]):.2f} cm² at t = {run.times[-1]:g} s")
    print(f"w stayed within [{W.min():.3g}, {W.max():.3g}]")
    for name in run.frames:                               # dyes: every field with a " bound" partner, or any non-w field
        if name == "w" or name.endswith(" bound"):
            continue
        d = run.frames[name]
        s = run.frames.get(name + " bound", 0 * d)
        D0, D1 = total_water(d[0]) + total_water(s[0]), total_water(d[-1]) + total_water(s[-1])
        print(f"dye {name}: {D0:.6g} at t = 0, {D1:.6g} at t = {run.times[-1]:g} s (relative change {(D1 - D0) / D0:.1e}); "
              f"bound at the end {total_water(s[-1]) / D1:.0%}; smallest value {min(d.min(), s.min()):.2g}")


def _size(sheet):
    """A sheet's size in cm for printing: "5" for a square of side 0.05 m, "2x10" for a sheet 0.02 m by 0.1 m."""
    a, b = _sides(sheet)
    return f"{100 * a:g}" if a == b else f"{100 * a:g}x{100 * b:g}"


def gif_name(prefix, D_w, sheet, N, dt, T, ext="gif"):
    """e.g. water_drop_LETd_sheet5cm_N64_dt0.1_T600.gif (ext="png" for a lossless movie, see helpers.Run.save_movie);
    a sheet that is not square gives ..._sheet2x10cm_N41x201_..."""
    Nx, Ny = _shape(N)
    return f"{prefix}_{getattr(D_w, 'tag', 'custom')}_sheet{_size(sheet)}cm_N{Nx if Nx == Ny else f'{Nx}x{Ny}'}_dt{dt:g}_T{T:g}.{ext}"
