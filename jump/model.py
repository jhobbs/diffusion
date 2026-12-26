"""The jump network: a U-Net that is told the length of the jump and gives the change of the water over it.

JumpNet is the bare network; JumpOperator is what one uses: jump(w0, dt) takes any field on the 128 grid (array or
tensor, one or a batch) and gives the field dt later, for any dt from 6 to 600 s, in one evaluation.  The answer
holds w0's water and nothing in it is below dry, whatever the network says (common.finish)."""
import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common

TIME_WIDTH = 128


def _conv(a, b, stride=1):
    """3 x 3, continued beyond the edges by the mirror image about the edge points: the no-flux edge on this grid."""
    return nn.Conv2d(a, b, 3, stride=stride, padding=1, padding_mode="reflect")


class _TimeFeatures(nn.Module):
    """The jump's place s in [0, 1] (on a log scale) as sines and cosines of 16 frequencies, then a small network.
    The highest frequency is 20: the shortest jumps in training, 6 and 12 s, are 0.15 apart in s, and anything
    faster would be free to do as it likes between them."""

    def __init__(self):
        super().__init__()
        self.register_buffer("frequencies", math.pi / 2 * torch.logspace(0, 1.1, 16), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(32, TIME_WIDTH), nn.SiLU(), nn.Linear(TIME_WIDTH, TIME_WIDTH), nn.SiLU())

    def forward(self, s):
        angles = s[:, None] * self.frequencies
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class _Block(nn.Module):
    """Two convolutions; the jump's length sets a scale and a shift of every channel between them."""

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


class JumpNet(nn.Module):
    """forward(features (B, 3, N, N), s (B,)) -> the change of w (B, N, N), before anything is imposed on it."""

    def __init__(self, width=32, attention=True):
        super().__init__()
        self.width, self.attention = width, attention
        c = [width * k for k in (1, 2, 4, 6, 8)]      # at 128, 64, 32, 16 and 8 points per side
        self.time = _TimeFeatures()
        self.down = nn.ModuleList([_Block(3, c[0])] + [_Block(b, b) for b in c[1:]])
        self.shrink = nn.ModuleList([_conv(a, b, stride=2) for a, b in zip(c, c[1:])])
        self.look = _Attention(c[-1]) if attention else nn.Identity()
        self.grow = nn.ModuleList([_conv(b, a) for a, b in zip(c, c[1:])])
        self.up = nn.ModuleList([_Block(2 * a, a) for a in c[:-1]])
        self.last = _conv(c[0], 1)
        nn.init.zeros_(self.last.weight); nn.init.zeros_(self.last.bias)       # untrained, it changes nothing

    def forward(self, features, s):
        t = self.time(s)
        x = self.down[0](features, t)
        kept = [x]
        for shrink, block in zip(self.shrink, self.down[1:]):
            x = block(shrink(x), t)
            kept.append(x)
        x = self.look(x)
        for k in reversed(range(len(self.up))):
            x = self.grow[k](F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
            x = self.up[k](torch.cat([x, kept[k]], dim=1), t)
        return self.last(x)[:, 0]


class JumpOperator:
    name = "jump network"

    def __init__(self, net):
        self.net = net

    @property
    def device(self):
        return next(self.net.parameters()).device

    def to(self, device):
        self.net.to(device)
        return self

    def raw(self, w0, dt):
        """The answer for fields (B, N, N) and jumps dt (B,) that are already right: float32, on the network's device.
        For training: nothing is checked, and gradients flow, through dt too."""
        log_D = torch.log10(common.PAPER(w0.clamp(1e-6, 1.0)))
        features = torch.stack([w0, torch.sqrt(w0.clamp(min=0.0) + 1e-6), (log_D + 7.5) / 4.2], dim=1)
        s = torch.log(dt / common.DT) / math.log(common.T_MAX / common.DT)
        return common.finish(w0 + self.net(features, s), w0)

    @torch.no_grad()
    def __call__(self, w0, dt):
        """The field(s) dt seconds after w0.  w0: (N, N) or (B, N, N); dt: a number, or one per field."""
        w, single = common.as_batch(w0, self.device, torch.float32)
        dts = [common.check_dt(t) for t in torch.as_tensor(dt, dtype=torch.float64).reshape(-1).tolist()]
        if len(dts) not in (1, len(w)):
            raise ValueError(f"{len(dts)} jumps for {len(w)} fields: give one, or one per field")
        out = self.raw(w, torch.tensor(dts, dtype=torch.float32, device=self.device).expand(len(w)))
        return out[0] if single else out

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        weights = {name: value.detach().cpu() for name, value in self.net.state_dict().items()}
        torch.save({"width": self.net.width, "attention": self.net.attention, "weights": weights}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        kept = torch.load(path, map_location="cpu")
        net = JumpNet(kept["width"], kept["attention"])
        net.load_state_dict(kept["weights"])
        net.eval()
        return cls(net.to(device))
