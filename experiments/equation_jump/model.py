"""The equation jump's network: a U-Net that is told the time and gives a field, which is blended with the start.

FieldNet is the bare network; EquationJump is what one uses: jump(w0, tau) takes any field on its grid (array or tensor,
one or a batch) and gives the field a time tau = D t / side^2 later, for any tau from 0 to 0.05, in one evaluation.

The answer is  (1 - g) w0 + g (the network's field, shifted to hold the start's water),  g = tau / (tau + h^2).
So two things hold whatever the network has learned:
  the start    g = 0 at tau = 0: the answer is w0 exactly, and close to it while tau is well below h^2;
  the water    both parts of the blend hold the start's water, so the sheet's water is kept to rounding, and none
               has crossed the walls.
Soon after h^2 the network's field is the answer itself, which is smooth and of order 1 at every time: an easy thing
to give.  (Giving the water moved across each face, as first designed, keeps water point by point, but at long times
needs large amounts that depend on the whole sheet; in a short trial it learned far more slowly.)"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import physics

GHOSTS = 16                                           # ghost points beyond each edge, set once, on the input
TIME_WIDTH = 128


def _conv(a, b, stride=1):
    return nn.Conv2d(a, b, 3, stride=stride, padding=1)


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
    """Two convolutions; the time sets a scale and a shift of every channel between them."""

    def __init__(self, a, b):
        super().__init__()
        self.conv1, self.norm1 = _conv(a, b), nn.GroupNorm(8, b)
        self.conv2, self.norm2 = _conv(b, b), nn.GroupNorm(8, b)
        self.time = nn.Linear(TIME_WIDTH, 2 * b)

    def forward(self, x, t):
        scale, shift = self.time(t)[:, :, None, None].chunk(2, dim=1)
        x = F.silu(self.norm1(self.conv1(x)) * (1 + scale) + shift)
        return F.silu(self.norm2(self.conv2(x)))


class _Attention(nn.Module):
    """Every point of the coarsest level looks at every other (four heads)."""

    def __init__(self, channels, heads=4):
        super().__init__()
        self.heads, self.norm = heads, nn.GroupNorm(8, channels)
        self.ask, self.out = nn.Conv2d(channels, 3 * channels, 1), nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.ask(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).transpose(-1, -2).unbind(1)
        seen = (q @ k.transpose(-1, -2) / math.sqrt(C // self.heads)).softmax(dim=-1) @ v
        return x + self.out(seen.transpose(-1, -2).reshape(B, C, H, W))


class FieldNet(nn.Module):
    """forward(w0 (B, N, N), s (B,)) -> a field (B, N, N), for EquationJump.raw to blend with the start.

    The field is continued once beyond the walls by GHOSTS ghost points, each given the value of the point as far
    inside the wall as it is outside (so there is no slope at a no-flux wall, and nothing flows across it); the network
    works on that larger field, and the sheet is cut out at the end.
    Each level has 2n - 1 -> n points per side, so the levels' points coincide: N - 1 must be a multiple of 16."""

    def __init__(self, width=24):
        super().__init__()
        self.width = width
        c = [width * k for k in (1, 2, 4, 6, 8)]
        self.time = _TimeFeatures()
        self.down = nn.ModuleList([_Block(1, c[0])] + [_Block(b, b) for b in c[1:]])
        self.shrink = nn.ModuleList([_conv(a, b, stride=2) for a, b in zip(c, c[1:])])
        self.look = _Attention(c[-1])
        self.grow = nn.ModuleList([_conv(b, a) for a, b in zip(c, c[1:])])
        self.up = nn.ModuleList([_Block(2 * a, a) for a in c[:-1]])
        self.last = _conv(c[0], 1)
        nn.init.normal_(self.last.weight, std=0.01); nn.init.zeros_(self.last.bias)

    def forward(self, w0, s):
        t = self.time(s)
        x = self.down[0](F.pad(w0[:, None], (GHOSTS,) * 4, mode="reflect"), t)
        kept = [x]
        for shrink, block in zip(self.shrink, self.down[1:]):
            x = block(shrink(x), t)
            kept.append(x)
        x = self.look(x)
        for k in reversed(range(len(self.up))):
            x = self.grow[k](F.interpolate(x, size=kept[k].shape[-2:], mode="bilinear", align_corners=True))
            x = self.up[k](torch.cat([x, kept[k]], dim=1), t)
        return self.last(x)[:, 0, GHOSTS:-GHOSTS, GHOSTS:-GHOSTS]


def tau_of(D, t, sheet=1.0):
    """The time the network counts in, for a diffusivity D, a time t and a square sheet of this side."""
    return D * t / sheet**2


class EquationJump:
    name = "equation jump"

    def __init__(self, net, N):
        self.net, self.N = net, N

    @classmethod
    def fresh(cls, width, N, seed=0):
        """An untrained network for the grid of N x N points."""
        if N < 17 or (N - 1) % 16:
            raise ValueError(f"the network halves its grid four times: N - 1 must be a multiple of 16 (17, 33, 65, 129, ...), not N = {N}")
        with torch.random.fork_rng(devices=[]):       # the caller's random numbers are left as they were
            torch.manual_seed(seed)
            net = FieldNet(width)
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
        field = self.net(w0, physics.place(tau, n))
        gate = (tau / (tau + physics.spacing2(n)))[:, None, None]      # 0 at tau = 0, and linear in tau below h^2
        return w0 + gate * (field - physics.mean(field) + physics.mean(w0) - w0)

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

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        weights = {name: value.detach().cpu() for name, value in self.net.state_dict().items()}
        torch.save({"width": self.net.width, "N": self.N, "weights": weights}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        kept = torch.load(path, map_location="cpu")
        op = cls.fresh(kept["width"], kept["N"])
        op.net.load_state_dict(kept["weights"])
        return op.to(device)
