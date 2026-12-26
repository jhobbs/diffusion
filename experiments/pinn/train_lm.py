"""Train the water-drop PINN (model.py) on the equation alone, by least squares (Levenberg-Marquardt).

    python experiments/pinn/train_lm.py NAME [--width 40] [--depth 3] [--points 8192] [--march 0.05] [--polish 200] ...

Every iteration draws fresh points, takes the equation's residual r at each and its derivatives J in every
parameter, and solves (J^T J / n + lam diag(J^T J / n)) step = -J^T r / n; the step is kept if the residuals really shrink, and
lam (how cautious the step is) is adjusted by how well the straight-line prediction held.  Double precision, CPU.

Besides the equation there are rows for the total water at a few times, which must stay what the drops brought
(the equation alone holds the total only as well as it is fitted everywhere, and a small even error over the whole
sheet costs it almost nothing).  The start and the no-flux edges need no rows: the model has them by construction.

Time is marched: the points' times go up to a limit that starts near 0 and rises (by --march, in units of
tau = ln(1 + t / T0)) each time the newest times are fitted about as well as the earlier ones, so that later times
are fitted only once the earlier ones are; half the points are kept on the newest times.  Then the whole range is
polished, with more points, half of them after 1 s, some of them near the sheet's edges at late times (--margin), and
reaching a little past the final time (the fit is worst at the end of its range, so the end is moved beyond what
will be used).

The reference solutions in experiments/pinn/ref are only read to print how far off the network is; they never enter the fit.
Writes experiments/pinn/runs/NAME/{log.txt, model.pt}.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import WaterPINN, SPREAD

DROPS = [(0.5, 0.5, 0.1)]


def sample(model, n, n_edge, tau_c, gen, newest=0.0, late=0.0, margin=0.0):
    """n random points with tau up to tau_c, and n_edge more on the sheet's edges.  With newest, half the points
    have tau in the last `newest` before tau_c (the times just added by the march); with late, that share of them
    has t > 1 s (where the frames one looks at are).  In space: 30% anywhere, 30%
    around a drop (evenly in distance from its centre), 20% in its central cap (denser towards the centre) and 20% in its rim's smoothing layer.
    With margin, that share of the points is moved to within 0.12 of the sheet's edges (denser towards them) at
    t > 100 s: when the water reaches the edges it turns back within such a margin, which few points would see.
    Returns x, y, tau, edge (0 inside, 1 on an edge of constant x, 2 of constant y)."""
    u = torch.rand(6, n, dtype=torch.float64, generator=gen)
    tau = u[0] * tau_c
    if newest:
        recent = torch.rand(n, dtype=torch.float64, generator=gen) < 0.5
        tau = torch.where(recent, tau_c - u[0] * min(newest, tau_c), tau)
    if late:
        tau_1s = math.log1p(1.0 / model.T0)
        tau = torch.where(torch.rand(n, dtype=torch.float64, generator=gen) < late, tau_1s + u[0] * (tau_c - tau_1s), tau)
    drop = torch.tensor(model.drops, dtype=torch.float64)[torch.randint(len(model.drops), (n,), generator=gen)]
    R = drop[:, 2]
    t = model.T0 * torch.expm1(tau)
    sigma = 2 / R * math.sqrt(2 * model.D_dry) * torch.sqrt(t * model.T_rim / (t + model.T_rim))   # the rim layer's width, in the dome's units
    d_rim = ((2 * u[4] - 1) * 5 * sigma).clamp(-3.0, 1.0)
    kind = u[3]
    cap = torch.sqrt(3 * SPREAD * torch.sqrt(t + model.T0)).clamp(0.6, 5.0)          # the cap widens with time (see model.SPREAD)
    r = torch.where(kind < 0.3, R * 5 * u[4], torch.where(kind < 0.5, R * cap * u[4]**2, R * torch.sqrt(1 - d_rim)))
    angle = 2 * math.pi * u[5]
    anywhere = kind > 0.7
    x = torch.where(anywhere, u[1], drop[:, 0] + r * torch.cos(angle)).clamp(0, 1)
    y = torch.where(anywhere, u[2], drop[:, 1] + r * torch.sin(angle)).clamp(0, 1)
    tau_100s = math.log1p(100.0 / model.T0)
    if margin and tau_c > tau_100s:
        v = torch.rand(5, n, dtype=torch.float64, generator=gen)
        near, side, off = v[0] < margin, (4 * v[1]).long(), 0.12 * v[2]**2
        x = torch.where(near, torch.where(side == 0, off, torch.where(side == 1, 1 - off, v[3])), x)
        y = torch.where(near, torch.where(side == 2, off, torch.where(side == 3, 1 - off, v[3])), y)
        tau = torch.where(near, tau_100s + v[4] * (tau_c - tau_100s), tau)
    e = torch.rand(3, n_edge, dtype=torch.float64, generator=gen)
    side = torch.randint(4, (n_edge,), generator=gen)
    ex = torch.where(side == 0, 0.0, torch.where(side == 1, 1.0, e[0]))
    ey = torch.where(side == 2, 0.0, torch.where(side == 3, 1.0, e[0]))
    edge = torch.cat([torch.zeros(n, dtype=torch.long), torch.where(side < 2, 1, 2)])
    return torch.cat([x, ex]), torch.cat([y, ey]), torch.cat([tau, e[1] * tau_c]), edge


def water_points(model, taus, q, gen):
    """The points of the midpoint rule on a q x q grid (shifted at random, so the mean over the grid is the sheet's
    total without bias) at each of taus: x, y, tau, each (len(taus), q * q)."""
    shift = torch.rand(2, len(taus), 1, dtype=torch.float64, generator=gen)
    g = torch.arange(q, dtype=torch.float64)
    X = ((g[:, None] + 0 * g[None, :]).reshape(1, -1) + shift[0]) / q
    Y = ((0 * g[:, None] + g[None, :]).reshape(1, -1) + shift[1]) / q
    return X, Y, taus[:, None].expand(-1, q * q)


def water_rows(model, points, M0, weight, grad=True):
    """One row per time: weight * (total water / M0 - 1), and (with grad) its derivatives in every parameter."""
    r, J = [], []
    for x, y, tau in zip(*points):
        with torch.set_grad_enabled(grad):
            value = weight * (model(x, y, model.T0 * torch.expm1(tau)).mean() / M0 - 1)
        r.append(value.detach())
        if grad:
            J.append(torch.cat([g.reshape(-1) for g in torch.autograd.grad(value, list(model.parameters()))]))
    return torch.stack(r), (torch.stack(J) if grad else None)


class Reference:
    """The finest reference run in experiments/pinn/ref, for printing errors only."""

    def __init__(self):
        files = sorted(glob.glob(os.path.join(HERE, "ref", "ref_N*.npz")), key=lambda f: int(np.load(f)["N"]))
        ref = np.load(files[-1])
        self.name = os.path.basename(files[-1])
        self.times, self.w = ref["times"], ref["w128"]
        x = torch.linspace(0, 1, 128, dtype=torch.float64)
        X, Y = torch.meshgrid(x, x, indexing="ij")
        self.X, self.Y = X.reshape(-1), Y.reshape(-1)

    @torch.no_grad()
    def errors(self, model, which=None):
        """(max, mean) absolute error on the 128 grid at the reference times (which: indices; default all)."""
        out = []
        for k in (range(len(self.times)) if which is None else which):
            w = model(self.X, self.Y, torch.full_like(self.X, float(self.times[k])))
            d = np.abs(w.reshape(128, 128).numpy() - self.w[k])
            out.append((d.max(), d.mean()))
        return np.array(out)


def get_flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat(model, theta):
    k = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(theta[k:k + p.numel()].reshape(p.shape)); k += p.numel()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--width", type=int, default=40)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--points", type=int, default=8192)
    p.add_argument("--polish_points", type=int, default=24576, help="points per iteration while polishing")
    p.add_argument("--late", type=float, default=0.5, help="while polishing, the share of points with t > 1 s")
    p.add_argument("--margin", type=float, default=0.15, help="while polishing, the share of points near the sheet's edges at t > 100 s")
    p.add_argument("--beyond", type=float, default=0.2, help="while polishing, the points' times go this far past the end, in tau (0.2: to 733 s)")
    p.add_argument("--edge_points", type=int, default=0, help="extra rows for the slope across the sheet's edges; not needed, the model has none by construction")
    p.add_argument("--edge_weight", type=float, default=3.0)
    p.add_argument("--water_weight", type=float, default=30.0, help="weight of (total water / what the drops brought - 1); 0: no such rows")
    p.add_argument("--water_times", type=int, default=32, help="how many times per iteration the total water is taken at")
    p.add_argument("--water_grid", type=int, default=256, help="the total is a mean over this many points each way")
    p.add_argument("--water_from", type=float, default=3.0, help="only at times after this (s), when that grid resolves the drop's rim")
    p.add_argument("--tau_start", type=float, default=2.0)
    p.add_argument("--march", type=float, default=0.15, help="how much the time limit rises at a time, in tau")
    p.add_argument("--stay", type=int, default=12, help="most iterations before the time limit rises anyway")
    p.add_argument("--settle", type=float, default=4.0, help="the time limit rises once the residual^2 of the newest times is within this factor of the earlier times', and theirs within it of what it was when the limit last rose")
    p.add_argument("--polish", type=int, default=150, help="iterations on the whole time range at the end")
    p.add_argument("--T0", type=float, default=1e-5)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default=None, help="carry on from this model.pt")
    p.add_argument("--every", type=int, default=10)
    a = p.parse_args()

    out = os.path.join(HERE, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")

    def say(*parts):
        line = " ".join(str(s) for s in parts)
        print(line, flush=True); log.write(line + "\n"); log.flush()

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    torch.set_default_dtype(torch.float64)
    model = WaterPINN(DROPS, T0=a.T0, width=a.width, depth=a.depth).double()
    tau_c = a.tau_start
    if a.init:
        ck = torch.load(a.init)
        model.load_state_dict(ck["state"])
        tau_c = ck.get("tau_c", model.tau_max)
    gen = torch.Generator(); gen.manual_seed(a.seed)
    ref = Reference()
    P = sum(p.numel() for p in model.parameters())
    say(json.dumps(vars(a)))
    say(f"{P} parameters; errors are against {ref.name} (not used in the fit)")
    show = [0, 2, 4, 6, 8, 17, 57, 107]                                # t = 0.001, 0.01, 0.1, 1, 6, 60, 300, 600

    M0 = sum(math.pi * R**2 / 2 for _, _, R in DROPS)                 # the drops' water (they do not overlap)
    tau_water = math.log1p(a.water_from / a.T0)

    def residuals(x, y, tau, edge, water):
        with torch.no_grad():
            r, w = model.residual(x, y, tau)
            r = torch.where(edge == 1, a.edge_weight * w[1], torch.where(edge == 2, a.edge_weight * w[2], r))
            return r if water is None else torch.cat([r, water_rows(model, water, M0, a.water_weight, grad=False)[0]])

    lam, t0, it, left, stay, level = 1e-3, time.time(), 0, None, 0, None
    while True:
        marching = tau_c < model.tau_max
        if not marching:
            left = a.polish if left is None else left - 1
            if left < 0:
                break
        newest = max(2 * a.march, 0.5) if marching else 0.0
        tau_hi = tau_c if marching else model.tau_max + a.beyond       # polishing: a little past the end, so the end is not an edge
        x, y, tau, edge = sample(model, a.points if marching else a.polish_points, a.edge_points, tau_hi, gen, newest, 0.0 if marching else a.late, 0.0 if marching else a.margin)
        r, J = model.rows(x, y, tau, edge, a.edge_weight)
        water = None
        if a.water_weight and tau_c > tau_water + 0.5:                 # the total water, at a few times after water_from
            taus = tau_water + torch.rand(a.water_times, dtype=torch.float64, generator=gen) * (tau_hi - tau_water)
            water = water_points(model, taus, a.water_grid, gen)
            r_w, J_w = water_rows(model, water, M0, a.water_weight)
            r, J = torch.cat([r, r_w]), torch.cat([J, J_w])
        n = len(x)
        loss = (r * r).mean().item()
        g, A = J.T @ r / n, J.T @ J / n
        scale = A.diagonal() + 1e-10 * A.diagonal().max()             # damp every parameter in its own units
        theta = get_flat(model)
        grow, accepted = 2.0, False
        while lam < 1e10:                              # shorten the step until the residuals really shrink
            step = torch.linalg.solve(A + torch.diag(lam * scale), -g)
            set_flat(model, theta + step)
            r_new = residuals(x, y, tau, edge, water)
            loss_new = (r_new * r_new).mean().item()
            predicted = -(2 * (g @ step) + step @ (A @ step)).item()
            gain = (loss - loss_new) / predicted if predicted > 0 else -1.0
            if math.isfinite(loss_new) and gain > 0:
                lam, accepted = max(1e-12, lam * max(1 / 3, 1 - (2 * gain - 1)**3)), True
                break
            lam, grow = lam * grow, grow * 2
        if not accepted:                               # no step helped at these points: keep the parameters, start over cautiously
            set_flat(model, theta)
            loss_new, lam = loss, 1.0
        # march: move the time limit on once this window has settled (the fit no longer improves much), or after --stay iterations
        stay += 1
        inside = edge == 0
        strip = inside & (tau > tau_c - a.march)
        r_pts = r_new[:len(x)]
        new_part, old_part = (r_pts[strip]**2).mean().item(), (r_pts[inside & ~strip]**2).mean().item()
        off = (r_new[len(x):].abs().max().item() / a.water_weight) if water is not None else float("nan")
        level = old_part if level is None else level  # how well the earlier times were fitted when the limit last rose
        advance = marching and accepted and ((new_part <= a.settle * old_part and old_part <= a.settle * level) or stay >= a.stay)
        if it % a.every == 0 or (not marching and left == 0):
            t_c = model.T0 * math.expm1(tau_c)
            e = ref.errors(model, show)
            edges = (r_pts[edge > 0]**2).mean().item() if a.edge_points else 0.0
            say(f"it {it:4d} {time.time() - t0:5.0f} s  t <= {t_c:8.3g} s  residual^2 {loss:.2e} -> {loss_new:.2e} (newest times {new_part:.1e}, earlier {old_part:.1e}, edge {edges:.1e}, water off {off:.0e}) "
                f"lam {lam:.0e} |step| {step.norm().item():.1e}{' ok' if accepted else ' REJECTED'} | max err at t=.001,.01,.1,1,6,60,300,600: " + " ".join(f"{v:.1e}" for v in e[:, 0]))
            torch.save({"state": model.state_dict(), "args": vars(a), "tau_c": tau_c}, os.path.join(out, "model.pt"))
        it += 1
        if advance:
            if int(tau_c + a.march) > int(tau_c):      # a snapshot each time tau passes a whole number
                torch.save({"state": model.state_dict(), "args": vars(a), "tau_c": tau_c}, os.path.join(out, f"tau{int(tau_c + a.march)}.pt"))
            tau_c, stay, level = min(model.tau_max, tau_c + a.march), 0, old_part
    e = ref.errors(model)
    say(f"done in {time.time() - t0:.0f} s.  frames t >= 6 s: max error {e[8:, 0].max():.2e}, mean error {e[8:, 1].mean():.2e}; "
        f"all reference times: max {e[:, 0].max():.2e}")
    torch.save({"state": model.state_dict(), "args": vars(a), "tau_c": tau_c}, os.path.join(out, "model.pt"))
    model.export(os.path.join(out, "water_drop_pinn.npz"))                # to use it: copy it to diffusion/networks/water_drop.npz


if __name__ == "__main__":
    main()
