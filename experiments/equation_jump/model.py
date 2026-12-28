"""The equation jump's network: a U-Net that is told the time, is linear in the starting field, and whose answer is
blended with the start.

LinearNet is the bare network; EquationJump is what one uses: jump(w0, tau) takes any field on its grid (array or tensor,
one or a batch) and gives the field a time tau = D t / side^2 later, for any tau from 0 to 0.05, in one evaluation.

The answer is  mean + (1 - g) d + g (net(d) less its mean),  d = w0 - mean,  g = tau / (tau + h^2).
For constant D the equation is linear and knows no direction, and the network is built the same way.  These hold
whatever it has learned:
  the start       g = 0 at tau = 0: the answer is w0 exactly;
  the water       the mean level, which is the sheet's water, is kept to rounding;
  linearity       twice the pattern gives twice the answer, a raised level raises the answer by as much, a sum of
                  starts gives the sum of their answers, and an evenly wet sheet stays as it is;
  the walls       beyond a wall every layer sees the ghost points of a no-flux wall, and its weights are the same
                  under the square's flips and turns, so nothing ever crosses a wall.
What is learned is how patterns fade, and only from the equation.  (Linearity holds for constant D alone: a
diffusivity that depends on w needs another network.)"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import physics

LEVELS = 5                                            # of the grid: 129, 65, 33, 17 and 9 points per side
TIME_WIDTH = 128


class _Conv(nn.Module):
    """A convolution without a constant term, whose weights are the same under the square's flips and turns.  Beyond the
    walls it sees ghost points: each has the value of the point as far inside the wall as it is outside."""

    def __init__(self, a, b, stride=1, size=3):
        super().__init__()
        self.stride, self.reach = stride, size // 2
        self.weight = nn.Parameter(torch.randn(b, a, size, size) / math.sqrt(a * size**2))

    def forward(self, x):
        k = self.weight
        k = (k + k.flip(2)) / 2
        k = (k + k.flip(3)) / 2
        k = (k + k.transpose(2, 3)) / 2
        return F.conv2d(F.pad(x, (self.reach,) * 4, mode="reflect"), k, stride=self.stride)


def _gains(channels, start=0.0):
    """The time's say in the network: a factor for every channel, `start` at all times before training."""
    layer = nn.Linear(TIME_WIDTH, channels)
    nn.init.zeros_(layer.weight); nn.init.constant_(layer.bias, start)
    return layer


class _TimeFeatures(nn.Module):
    """The time's place s in [0, 1] (a log scale) as sines and cosines of 16 frequencies, then a small network."""

    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", math.pi / 2 * torch.logspace(0, 1.1, 16), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(32, TIME_WIDTH), nn.SiLU(), nn.Linear(TIME_WIDTH, TIME_WIDTH), nn.SiLU())

    def forward(self, s):
        angles = s[:, None] * self.frequencies
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class _Block(nn.Module):
    """x + two convolutions of x; the time sets a factor for every channel, of x and between the convolutions."""

    def __init__(self, channels, size=3):
        super().__init__()
        self.conv1, self.conv2 = _Conv(channels, channels, size=size), _Conv(channels, channels, size=size)
        self.conv2.weight.data *= 0.3
        self.time = _gains(2 * channels)

    def forward(self, x, t):
        between, through = self.time(t)[:, :, None, None].chunk(2, dim=1)
        return x * (1 + through) + self.conv2((1 + between) * self.conv1(x))


class LinearNet(nn.Module):
    """forward(d (B, N, N), s (B,)) -> a field (B, N, N), linear in d, for EquationJump.raw to blend with the start.
    There is no activation on the field anywhere: only the time goes through a nonlinear network, which sets the
    channels' factors.  Each level has 2n - 1 -> n points per side, so the levels' points and walls coincide."""

    def __init__(self, width=16):
        super().__init__()
        self.width = width
        self.time = _TimeFeatures()
        self.first = _Conv(1, width)
        self.down = nn.ModuleList([_Block(width) for _ in range(LEVELS)])
        self.shrink = nn.ModuleList([_Conv(width, width, stride=2) for _ in range(LEVELS - 1)])
        self.deep = _Block(width, size=5)
        self.up = nn.ModuleList([_Block(width) for _ in range(LEVELS - 1)])
        self.join = nn.ModuleList([_gains(2 * width, 0.5) for _ in range(LEVELS - 1)])
        self.out, self.last = _gains(width, 1.0), _Conv(width, 1)
        self.last.weight.data *= 0.1                  # an untrained network's field is small: at long times, a level sheet

    def forward(self, d, s):
        t = self.time(s)
        x = self.down[0](self.first(d[:, None]), t)
        kept = [x]
        for shrink, block in zip(self.shrink, self.down[1:]):
            x = block(shrink(x), t)
            kept.append(x)
        x = self.deep(x, t)
        for k in reversed(range(LEVELS - 1)):
            below, here = self.join[k](t)[:, :, None, None].chunk(2, dim=1)
            x = below * F.interpolate(x, size=kept[k].shape[-2:], mode="bilinear", align_corners=True) + here * kept[k]
            x = self.up[k](x, t)
        return self.last(x * self.out(t)[:, :, None, None])[:, 0]


def tau_of(D, t, sheet=1.0):
    """The time the network counts in, for a diffusivity D, a time t and a square sheet of this side."""
    return D * t / sheet**2


class EquationJump:
    name = "equation jump"

    def __init__(self, net, N):
        self.net, self.N = net, N

    @staticmethod
    def _check_grid(N):
        if N < 33 or (N - 1) % 16:
            raise ValueError(f"the network halves its grid four times: N - 1 must be a multiple of 16 (33, 65, 129, ...), not N = {N}")

    @classmethod
    def fresh(cls, width, N, seed=0):
        """An untrained network for the grid of N x N points."""
        cls._check_grid(N)
        with torch.random.fork_rng(devices=[]):       # the caller's random numbers are left as they were
            torch.manual_seed(seed)
            net = LinearNet(width)
        return cls(net.eval(), N)

    @property
    def device(self):
        return next(self.net.parameters()).device

    def to(self, device=None, dtype=None):
        self.net.to(device=device, dtype=dtype)
        return self

    def raw(self, w0, tau):
        """The answer for fields (B, N, N) and times (B,) that are already right: in the network's precision, on its
        device.  For training: nothing is checked, and gradients flow, through tau too."""
        n = w0.shape[-1]
        mean = physics.mean(w0)
        d = w0 - mean
        field = self.net(d, physics.place(tau, n))
        gate = (tau / (tau + physics.spacing2(n)))[:, None, None]      # 0 at tau = 0, and linear in tau below h^2
        change = gate * (field - physics.mean(field) - d)
        return w0 + change

    def residual(self, w0, tau, step=None):
        """(answer, scaled residual) of the equation this network is trained on (physics.residual)."""
        return physics.residual(self.raw, w0, tau, step)

    def _checked(self, w0, tau):
        """(fields (B, N, N), times (B,), was it a single field), on the network's device and in its precision."""
        weight = next(self.net.parameters())
        w = torch.as_tensor(w0)
        single = w.ndim == 2
        if single:
            w = w[None]
        if w.ndim != 3 or tuple(w.shape[1:]) != (self.N, self.N):
            raise ValueError(f"the jump works on the {self.N} x {self.N} grid it was trained on (fields (N, N) or (B, N, N)), "
                             f"not on shape {tuple(torch.as_tensor(w0).shape)}")
        if not bool(torch.isfinite(w).all()):
            raise ValueError("the field has NaN or infinite values")
        times = torch.as_tensor(tau, dtype=torch.float64).reshape(-1)
        if len(times) not in (1, len(w)):
            raise ValueError(f"{len(times)} times for {len(w)} fields: give one, or one per field")
        if not bool(((times >= 0) & (times <= physics.TAU_MAX * (1 + 1e-6))).all()):     # (written so that NaN fails too)
            raise ValueError(f"tau = D t / side^2 must be between 0 and {physics.TAU_MAX:g}, not {times.tolist()}")
        times = times.clamp(max=physics.TAU_MAX).to(weight.device, weight.dtype).expand(len(w))
        return w.to(weight.device, weight.dtype), times, single

    @torch.no_grad()
    def __call__(self, w0, tau):
        """The field(s) a time tau after w0.  w0: (N, N) or (B, N, N); tau: a number, or one per field."""
        w, times, single = self._checked(w0, tau)
        out = self.raw(w, times)
        return out[0] if single else out

    def bound(self, w0, tau, steps=16):
        """An upper bound on the root-mean-square error of each answer against the grid's exact one (physics.bound)."""
        w, times, single = self._checked(w0, tau)
        with torch.no_grad():
            out = physics.bound(self.raw, w, times, steps)
        return out[0] if single else out

    def _settings(self):
        """What fresh() needs to make this network again."""
        return {"width": self.net.width, "N": self.N}

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        weights = {name: value.detach().cpu() for name, value in self.net.state_dict().items()}
        torch.save({**self._settings(), "weights": weights}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        kept = torch.load(path, map_location="cpu")
        weights = kept.pop("weights")
        op = cls.fresh(**kept)
        op.net.load_state_dict(weights)
        return op.to(device)
