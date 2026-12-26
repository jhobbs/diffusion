"""A physics-informed network for water soaking into paper (the problem of 'water drop.ipynb'):

    w_t = div( D_w(w) grad w )   on the unit square (lengths in units of the sheet), no-flux edges, w(0) = drops.

Nothing here uses a numerical solution: the network is trained on the equation alone (see train_lm.py).

The solution is written as

    w(x, y, t) = T_fade / (t + T_fade) * S(x, y, t)  +  t / (t + T0) * reach(x, y, t) * net(features of x, y, t),

S is the drops' start with the kink at each drop's rim smoothed the way diffusion in nearly dry paper smooths it
over a time t (see ramp); at t = 0 it is the start exactly, so the initial condition holds by construction.  The
smoothing stops growing after about T_rim, and S is faded out over T_fade, by when the drop has lost its shape
and the network has taken over.

reach is 1 around each drop and falls to 0 away from it, exp(-rho^2 / (2 width^2)), where rho is the distance from
the drop's centre in units of its radius (flattened towards the sheet's edges, see below); the width starts at
about one radius and grows with time, three times
as fast as water spreads in nearly dry paper.  It is always much wider than the wet spot, so it takes nothing away
from what the network can do there.  Its job is on dry paper far from the spot: a thin even film of water there
satisfies the equation almost exactly, so the equation alone cannot tell the network to leave that paper dry.

What the network sees (its features), all smooth and of size 1:
    cos(pi x), cos(pi y)        where on the sheet
    tau = ln(1 + t / T0)        the time: the drop's saturated centre starts to drain within T0 = 10 microseconds
                                and the spot is still spreading ten minutes later; equal steps of tau are equal
                                ratios of t
    S                           the smoothed start itself
  and for each drop, with rho = (distance from its centre) / (its radius R):
    cdf(z), z = (1 - rho^2) / sigma(t)    where in the rim's smoothing layer, whose width sigma starts like sqrt(t)
    rho^2 / (rho^2 + a)         the distance at several zoom levels a: two fixed ones (ZOOMS), and several that
                                widen with time as a = m lam(t), lam = SPREAD sqrt(t + T0) (SIMILAR holds the m).
                                lam is about how far (in rho^2) water at the drop's centre has had time to spread:
                                R / 50 across at first, the whole spot at the end.  In rho^2 / lam the solution
                                changes shape only slowly, and the network never has to undo detail finer than
                                the solution has at that time.

No flux through the sheet's edges holds by construction as well: everything above meets the edges with zero slope
across them.  cos(pi x) does; S and cdf(z) are level there to rounding (for drops well inside the sheet); and the
zoom levels and the reach use, instead of the true distance, one whose x - x0 (likewise y - y0) has its slope
taken to zero at x = 0 and x = 1 within a margin EDGE = 0.04 of them (see flat_offset).  Away from the edges it
is the true distance (to 1e-5 of the radius at a drop in the middle), so the drop keeps its round symmetry.
S and z keep the true distance: the start must be exact.

Derivatives are carried forward through everything as a Jet: the value and its x, y, tau, xx and yy derivatives.
"""
import math
import torch

D_MAX, L_LET, E_LET, T_LET = 4.660e-4, 0.004569, 12930.0, 1.505     # LETd (diffusion.Diffusivity), D in m^2/s
W_DRY = 1e-4                                                       # below this the paper's w^L is levelled off (see letd)
ZOOMS = (1.0, 6.25)                                                # fixed zoom levels a, in rho^2
SIMILAR = (0.3, 1.0, 3.0, 10.0, 30.0)                              # zoom levels that widen with time: a = m * lam(t)
SPREAD = 0.15                                                      # lam(t) = SPREAD sqrt(t + T0), in rho^2 (t in s)
EDGE = 0.04                                                        # the margin at the sheet's edges over which distances level off
REACH0, REACH_K = 0.5, 3.0                                         # reach: width^2 = REACH0 + REACH_K^2 * 2 D_dry t / R^2


def letd(w, sheet):
    """D_w(w) and its derivative D_w'(w), in (sheet side)^2 / s.

    LETd's factor w^L (L = 0.0046) has a slope that grows like 1 / w towards dry paper, which makes the equation's
    residual jump when a nearly dry point's w changes sign during the fit.  So w^L is taken of sqrt(w^2 + W_DRY^2):
    the same for w >> W_DRY = 1e-4, and level below it.  That changes D_w by a few percent where w < 1e-4, and the
    solution by less than 1e-5.  Above saturation (w > 1) D_w stays at its largest value."""
    w = w.clamp(max=1.0)
    soft = torch.sqrt(w * w + W_DRY**2)
    a, v = soft**L_LET, 1.0 - w
    da = L_LET * a * w / soft**2
    b, db = E_LET * v**T_LET, -E_LET * T_LET * v**(T_LET - 1)
    return D_MAX / sheet**2 * a / (a + b), D_MAX / sheet**2 * (da * b - a * db) / (a + b)**2


class Jet:
    """A function of (x, y, tau) at a batch of points, with derivatives: a[k] for k = value, x, y, tau, xx, yy."""
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    @staticmethod
    def of(v, dx=None, dy=None, dt=None, dxx=None, dyy=None):
        z = torch.zeros_like(v)
        return Jet(torch.stack([v] + [z if d is None else d for d in (dx, dy, dt, dxx, dyy)]))

    def __add__(self, other):
        return Jet(self.a + other.a)

    def __mul__(self, other):
        f, g = self.a, other.a
        first = f[0] * g[1:4] + f[1:4] * g[0]
        second = f[0] * g[4:6] + 2 * f[1:3] * g[1:3] + f[4:6] * g[0]
        return Jet(torch.cat([(f[0] * g[0])[None], first, second]))

    def apply(self, v, d1, d2, dtau=None):
        """phi(self) for a function phi whose value, first and second derivative at self's value are v, d1, d2.
        dtau: phi's own derivative in tau (through a parameter that changes with time), added to the chain rule's."""
        f = self.a
        first = d1 * f[1:4]
        if dtau is not None:
            first = first + torch.stack([torch.zeros_like(v), torch.zeros_like(v), dtau])
        return Jet(torch.cat([v[None], first, d2 * f[1:3]**2 + d1 * f[4:6]]))


def ramp(d, sigma):
    """max(0, d) smoothed by a Gaussian of width sigma: sigma pdf(z) + d cdf(z), z = d / sigma.  Returns it and
    its derivatives in d (first, second) and in sigma, and z.  With sigma = 0 it is max(0, d)."""
    z = d / sigma
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 0.5 * torch.erfc(-z / math.sqrt(2))
    return sigma * pdf + d * cdf, cdf, pdf / sigma, pdf, z


def flat_offset(x, x0):
    """x - x0 with its slope taken to zero at the sheet's edges x = 0 and x = 1, over a margin EDGE, and its first and
    second derivatives:  x - x0 + EDGE (e^(-x / EDGE) - e^(-(1 - x) / EDGE)) / (1 + e^(-1 / EDGE))."""
    lo, hi, k = torch.exp(-x / EDGE), torch.exp(-(1 - x) / EDGE), 1 + math.exp(-1 / EDGE)
    return x - x0 + EDGE * (lo - hi) / k, 1 - (lo + hi) / k, (lo - hi) / (EDGE * k)


class WaterPINN(torch.nn.Module):
    def __init__(self, drops, sheet=0.05, T=600.0, T0=1e-5, width=40, depth=3, kappa=0.97, T_rim=3.0, T_fade=20.0):
        super().__init__()
        self.drops, self.sheet, self.T, self.T0, self.T_rim, self.T_fade = [tuple(d) for d in drops], sheet, T, T0, T_rim, T_fade
        self.tau_max = math.log(1 + T / T0)
        self.D_dry = kappa * D_MAX / E_LET / sheet**2          # diffusivity of nearly dry paper, sheet^2 / s
        self.n_in = 4 + len(self.drops) * (1 + len(ZOOMS) + len(SIMILAR))
        sizes = [self.n_in] + [width] * depth + [1]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        for layer in self.layers:
            torch.nn.init.xavier_normal_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        torch.nn.init.zeros_(self.layers[-1].weight)           # start from w = S: the drops, their rims smoothing

    # --- the pieces, as Jets --------------------------------------------------------------------------
    def features(self, x, y, tau):
        """(S as a Jet, reach as a Jet, the network's inputs as one tensor (6, B, n_in))."""
        t = self.T0 * torch.expm1(tau)
        zero, one = torch.zeros_like(x), torch.ones_like(x)
        cx, cy = torch.cos(math.pi * x), torch.cos(math.pi * y)
        cols = [torch.stack([cx, -math.pi * torch.sin(math.pi * x), zero, zero, -math.pi**2 * cx, zero]),
                torch.stack([cy, zero, -math.pi * torch.sin(math.pi * y), zero, zero, -math.pi**2 * cy]),
                torch.stack([2 * tau / self.tau_max - 1, zero, zero, one * 2 / self.tau_max, zero, zero])]
        S, reach, per_drop = None, None, []
        for x0, y0, R in self.drops:
            s = Jet.of(((x - x0)**2 + (y - y0)**2) / R**2, dx=2 * (x - x0) / R**2, dy=2 * (y - y0) / R**2,
                       dxx=one * 2 / R**2, dyy=one * 2 / R**2)                    # rho^2
            px, dpx, ddpx = flat_offset(x, x0)                # the distance that meets the sheet's edges with zero slope
            py, dpy, ddpy = flat_offset(y, y0)
            sf = Jet.of((px**2 + py**2) / R**2, dx=2 * px * dpx / R**2, dy=2 * py * dpy / R**2,
                        dxx=2 * (dpx**2 + px * ddpx) / R**2, dyy=2 * (dpy**2 + py * ddpy) / R**2)
            rate = REACH_K**2 * 2 * self.D_dry / R**2
            width2 = REACH0 + rate * t
            E = torch.exp(-sf.a[0] / (2 * width2))
            E = sf.apply(E, -E / (2 * width2), E / (4 * width2**2), dtau=E * sf.a[0] / (2 * width2**2) * rate * (t + self.T0))
            reach = E if reach is None else reach + E
            d = Jet(-s.a); d.a[0] = 1 + d.a[0]                                  # the dome before it is cut off at 0
            c = 2 / R * math.sqrt(2 * self.D_dry)             # sigma = c sqrt(time): the slope at the rim is 2 / R
            rim_t = t * self.T_rim / (t + self.T_rim)         # the smoothing's time: t at first, levelling off at T_rim
            sigma = c * torch.sqrt(rim_t) + 1e-12
            dsigma = c / (2 * torch.sqrt(rim_t) + 1e-12) * (self.T_rim / (t + self.T_rim))**2 * (t + self.T0)   # d sigma / d tau
            v, cdf, pdf_s, pdf, z = ramp(d.a[0], sigma)
            smooth = d.apply(v, cdf, pdf_s, dtau=pdf * dsigma)
            S = smooth if S is None else S + smooth
            per_drop.append(d.apply(2 * cdf - 1, 2 * pdf_s, -2 * z * pdf_s / sigma, dtau=-2 * z * pdf_s * dsigma).a)
            for a in ZOOMS:
                q = sf.a[0] + a
                per_drop.append(sf.apply(2 * sf.a[0] / q - 1, 2 * a / q**2, -4 * a / q**3).a)
            lam = SPREAD * torch.sqrt(t + self.T0)            # d lam / d tau = lam / 2
            for m in SIMILAR:
                a = m * lam
                q = sf.a[0] + a
                per_drop.append(sf.apply(2 * sf.a[0] / q - 1, 2 * a / q**2, -4 * a / q**3, dtau=-sf.a[0] * a / q**2).a)
        cols.append(2 * S.a - torch.stack([one, zero, zero, zero, zero, zero]))
        return S, reach, torch.stack(cols + per_drop, dim=-1)

    def net(self, f, keep=None):
        """The network on its inputs f (6, B, n_in), as a Jet.  keep: a list that receives every layer's
        (inputs, outputs), for per-point derivatives in the parameters (see rows)."""
        for k, layer in enumerate(self.layers):
            h = f @ layer.weight.T
            h = torch.cat([(h[0] + layer.bias)[None], h[1:]])
            if keep is not None:
                keep.append((f, h))
            if k < len(self.layers) - 1:
                v = torch.tanh(h[0])
                s = 1 - v * v
                f = torch.cat([v[None], s * h[1:4], s * h[4:6] - 2 * v * s * h[1:3]**2])
        return Jet(h[..., 0])

    def jet(self, x, y, tau, keep=None):
        """w as a Jet at the points (x, y, tau)."""
        S, reach, f = self.features(x, y, tau)
        g = -torch.expm1(-tau)                                # t / (t + T0)
        t = self.T0 * torch.expm1(tau)
        fade = self.T_fade / (t + self.T_fade)
        return Jet.of(fade, dt=-fade * (t + self.T0) / (t + self.T_fade)) * S + Jet.of(g, dt=1 - g) * reach * self.net(f, keep)

    # --- what training and inference use ------------------------------------------------------------------
    def residual(self, x, y, tau, keep=None):
        """(the equation's residual in the network's time, w_tau - (t + T0) div(D_w grad w);  w's Jet (6, B))."""
        w = self.jet(x, y, tau, keep).a
        D, dD = letd(w[0], self.sheet)
        t_plus = self.T0 * torch.exp(tau)
        return w[3] - t_plus * (D * (w[4] + w[5]) + dD * (w[1]**2 + w[2]**2)), w

    def rows(self, x, y, tau, edge=None, edge_weight=1.0):
        """For least squares: one row per point, its value (B,) and its derivatives in every parameter (B, P), the
        parameters in the order of self.parameters().  A point's row is the equation's residual, or on the sheet's
        edge (edge: 0 none, 1 an edge of constant x, 2 of constant y) the slope of w across the edge times edge_weight."""
        keep = []
        r, w = self.residual(x, y, tau, keep)
        if edge is not None:
            r = torch.where(edge == 1, edge_weight * w[1], torch.where(edge == 2, edge_weight * w[2], r))
        deltas = torch.autograd.grad(r.sum(), [h for _, h in keep])
        blocks = []
        for (f, _), delta in zip(keep, deltas):               # every point's row depends on that point's values only
            blocks.append(torch.einsum("cbo,cbi->boi", delta, f).reshape(len(x), -1))
            blocks.append(delta[0])
        return r.detach(), torch.cat(blocks, dim=1).detach()

    def forward(self, x, y, t):
        """w at points (x, y) in units of the sheet and times t in seconds: values only, no derivatives (the same
        formulas as features and net)."""
        tau = torch.log1p(t / self.T0)
        cols = [torch.cos(math.pi * x), torch.cos(math.pi * y), 2 * tau / self.tau_max - 1]
        S, reach, per_drop = 0.0, 0.0, []
        for x0, y0, R in self.drops:
            s = ((x - x0)**2 + (y - y0)**2) / R**2
            sf = (flat_offset(x, x0)[0]**2 + flat_offset(y, y0)[0]**2) / R**2
            reach = reach + torch.exp(-sf / (2 * (REACH0 + REACH_K**2 * 2 * self.D_dry / R**2 * t)))
            sigma = 2 / R * math.sqrt(2 * self.D_dry) * torch.sqrt(t * self.T_rim / (t + self.T_rim)) + 1e-12
            v, cdf, _, _, _ = ramp(1 - s, sigma)
            S = S + v
            per_drop.append(2 * cdf - 1)
            per_drop += [2 * sf / (sf + a) - 1 for a in ZOOMS]
            per_drop += [2 * sf / (sf + m * SPREAD * torch.sqrt(t + self.T0)) - 1 for m in SIMILAR]
        f = torch.stack(cols + [2 * S - 1] + per_drop, dim=-1)
        for k, layer in enumerate(self.layers):
            f = layer(f)
            if k < len(self.layers) - 1:
                f = torch.tanh(f)
        return self.T_fade / (t + self.T_fade) * S + t / (t + self.T0) * reach * f[..., 0]

    def export(self, path):
        """Save what inference needs (infer.py reads it with numpy alone)."""
        import numpy as np
        np.savez(path, drops=np.array(self.drops), sheet=self.sheet, T=self.T, T0=self.T0, T_rim=self.T_rim, T_fade=self.T_fade,
                 D_dry=self.D_dry, zooms=np.array(ZOOMS), similar=np.array(SIMILAR), spread=SPREAD, reach0=REACH0, reach_k=REACH_K, edge=EDGE,
                 **{f"W{k}": layer.weight.detach().cpu().double().numpy() for k, layer in enumerate(self.layers)},
                 **{f"b{k}": layer.bias.detach().cpu().double().numpy() for k, layer in enumerate(self.layers)})
