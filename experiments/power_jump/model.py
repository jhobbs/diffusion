"""The power-law jump: jump(w0, tau) gives the field a time tau = D0 t / side^2 after any starting field, for D = D0 w^p.

It is built like the constant-D network (equation_jump.model): the start blended with a U-Net's field, layers that see a
no-flux wall's ghost points, and weights that are the same under the square's flips and turns.  So the start, the
sheet's water and the walls are exact whatever it has learned.  Linearity is gone, and two things take its place:
  the peak        a start a times as wet does the same a^p times as fast, so every start is first divided by its
                  highest value, and its time multiplied by that value's power p;
  an even sheet   the network's field is multiplied by how uneven the start is: it is zero for an even sheet.

The network is an ordinary U-Net with activations.  (One without them, whose channels' factors were set by the local
wetness, did worse in short trials: see RESULTS.md.)"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from equation_jump.model import LEVELS, TIME_WIDTH, EquationJump, _Conv, _gains, _TimeFeatures

from . import physics

LONG, FIRST = 0.02, 0.2                               # a jump longer than LONG (for a start of peak 1) is made in two: FIRST of it, then the rest


class _Block(nn.Module):
    """x + two convolutions of x with an activation between them; the time sets a factor and a shift there."""

    def __init__(self, channels, size=3):
        super().__init__()
        self.conv1, self.conv2 = _Conv(channels, channels, size=size), _Conv(channels, channels, size=size)
        self.conv2.weight.data *= 0.3
        self.time = _gains(2 * channels)

    def forward(self, x, t):
        factor, shift = self.time(t)[:, :, None, None].chunk(2, dim=1)
        return x + self.conv2(F.silu((1 + factor) * self.conv1(x) + shift))


class PowerNet(nn.Module):
    """forward(d (B, N, N), u (B, N, N), s (B,)) -> a field (B, N, N): d is the start less its mean, u the start itself,
    s the time's place."""

    def __init__(self, width, p):
        super().__init__()
        self.width, self.p = width, p
        self.time = _TimeFeatures()
        self.first = _Conv(2, width)
        self.down = nn.ModuleList([_Block(width) for _ in range(LEVELS)])
        self.shrink = nn.ModuleList([_Conv(width, width, stride=2) for _ in range(LEVELS - 1)])
        self.deep = _Block(width, size=5)
        self.up = nn.ModuleList([_Block(width) for _ in range(LEVELS - 1)])
        self.join = nn.ModuleList([_gains(2 * width, 0.5) for _ in range(LEVELS - 1)])
        self.out, self.last = _gains(width, 1.0), _Conv(width, 1)
        self.last.weight.data *= 0.1

    def _seen(self, d, u):
        """The channels the network is given (a network for another equation may add some)."""
        return torch.stack([d, u], dim=1)

    def forward(self, d, u, s):
        t = self.time(s)
        x = self.down[0](self.first(self._seen(d, u)), t)
        kept = [x]
        for k in range(1, LEVELS):
            x = self.down[k](self.shrink[k - 1](x), t)
            kept.append(x)
        x = self.deep(x, t)
        for k in reversed(range(LEVELS - 1)):
            below, here = self.join[k](t)[:, :, None, None].chunk(2, dim=1)
            x = below * F.interpolate(x, size=kept[k].shape[-2:], mode="bilinear", align_corners=True) + here * kept[k]
            x = self.up[k](x, t)
        return self.last(x * self.out(t)[:, :, None, None])[:, 0] * physics.rms(d)[:, None, None]


class PowerJump(EquationJump):
    """Used like EquationJump; `p` is the power it was trained for."""
    name = "power-law jump"

    @classmethod
    def fresh(cls, width, N, p, seed=0):
        """An untrained network for the grid of N x N points and D = D0 w^p."""
        cls._check_grid(N)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = PowerNet(width, p)
        return cls(net.eval(), N)

    @property
    def p(self):
        return self.net.p

    def raw(self, w0, tau):
        n = w0.shape[-1]
        peak = w0.amax(dim=(1, 2)).clamp(min=1e-6)            # (a dry sheet has none)
        u, tau = w0 / peak[:, None, None], tau * peak**self.p
        d = u - physics.mean(u)
        field = self.net(d, u, physics.place(tau, n))
        gate = (tau / (tau + physics.spacing2(n)))[:, None, None]
        return w0 + peak[:, None, None] * gate * (field - physics.mean(field) - d)

    def residual(self, w0, tau, step=None):
        return physics.residual(self.raw, w0, tau, self.p, step)

    def _checked(self, w0, tau):
        w, times, single = super()._checked(w0, tau)
        clock = times * w.amax(dim=(1, 2)).clamp(min=0)**self.p
        if bool((clock > physics.TAU_MAX * (1 + 1e-5)).any()):
            raise ValueError(f"wetter is faster: tau times the highest value to the power {self.p:g} must be at most {physics.TAU_MAX:g}, "
                             f"the longest it was trained for, not {float(clock.max()):.3g}")
        return w, times, single

    def _legs(self, w, times):
        """The one or two jumps that make up each field's: [(which fields, their starts, their times, their answers)].
        After the first of two the peak is lower, so the second is a shorter jump by the network's own clock."""
        long = times * w.amax(dim=(1, 2)).clamp(min=0)**self.p > LONG
        first = torch.where(long, FIRST * times, times)
        between = self.raw(w, first)
        legs = [(torch.ones_like(long), w, first, between)]
        if bool(long.any()):
            rest = (1 - FIRST) * times[long]
            legs.append((long, between[long], rest, self.raw(between[long], rest)))
        return legs

    @torch.no_grad()
    def __call__(self, w0, tau):
        """The field(s) a time tau after w0.  w0: (N, N) or (B, N, N); tau: a number, or one per field."""
        w, times, single = self._checked(w0, tau)
        out = w
        for which, _, _, answers in self._legs(w, times):
            out = out.index_put((which,), answers)
        return out[0] if single else out

    @torch.no_grad()
    def bound(self, w0, tau, steps=16):
        """An upper bound on the average error of each answer against the grid's exact one (physics.bound).  For a jump
        made in two it is the sum of theirs: the equation carries the first's error on without making it larger."""
        w, times, single = self._checked(w0, tau)
        out = torch.zeros_like(times)
        for which, starts, legs, _ in self._legs(w, times):
            out = out.index_put((which,), physics.bound(self.raw, starts, legs, self.p, steps), accumulate=True)
        return out[0] if single else out

    def _settings(self):
        return {"width": self.net.width, "N": self.N, "p": self.p}
