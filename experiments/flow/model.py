"""The flow operator: flow(w0, t) gives the water t seconds after w0, 0 or 0.1 to 600 s, for LETd on a 5 cm sheet.

It is the power-law jump's U-Net (power_jump.model), which also sees how fast the water moves at every point (the logarithm
of the diffusivity there: LETd's varies ten-thousand-fold).  Exact whatever it has learned: the start at t = 0, the
sheet's water, never drier or wetter than the start's extremes, the walls, an even or dry sheet, and the square's flips and turns.  That two jumps in a row give what one
long jump does is not built in: it is trained for (train.py) and measured (score.py)."""
import math

import torch

from diffusion import Diffusivity
from equation_jump.model import EquationJump, _Conv
from power_jump import physics
from power_jump.model import PowerNet

T_MIN, T_MAX = 0.1, 600.0                             # s: the shortest and the longest jump
SOON = 0.02                                           # s: about where time starts to count by its logarithm (the first networks: 1 s)
_PAPER = Diffusivity("LETd")


def _speed(w):
    """log of the diffusivity: about -1 when nearly dry, 2.5 when saturated.  Below w = 0.001 it is taken as there: LETd's
    is exactly 0 in dry paper."""
    return (torch.log10(_PAPER(w.clamp(1e-3, 1.0))) + 6.3) / 1.2


def finish(w, w0):
    """w brought between the lowest and the highest water of the start, with the start's total: water only spreads, so no point
    is ever drier or wetter than the start's extremes (to rounding).  What cutting adds or takes is shared out by the room each point has left."""
    low, high = w0.amin(dim=(1, 2), keepdim=True), w0.amax(dim=(1, 2), keepdim=True)
    w = torch.minimum(torch.maximum(w, low), high)
    lost = physics.mean(w0) - physics.mean(w)
    room = torch.where(lost > 0, high - w, low - w)
    all_room = physics.mean(room)
    return w + room * lost / torch.where(all_room == 0, torch.ones_like(all_room), all_room)


class FlowNet(PowerNet):
    def __init__(self, width):
        super().__init__(width, None)
        self.first = _Conv(3, width)

    def _seen(self, d, u):
        return torch.stack([d, u, _speed(u)], dim=1)


class FlowJump(EquationJump):
    name = "flow operator"

    @classmethod
    def fresh(cls, width, N, seed=0, soon=SOON):
        cls._check_grid(N)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = FlowNet(width)
        op = cls(net.eval(), N)
        op.soon = soon
        return op

    def _settings(self):
        return {**super()._settings(), "soon": self.soon}

    @classmethod
    def load(cls, path, device="cpu", soon=None):
        """soon: to go on training with another one than the network's own."""
        kept = torch.load(path, map_location="cpu")
        weights = kept.pop("weights")
        op = cls.fresh(**{"soon": 1.0, **kept, **({"soon": soon} if soon else {})})      # (files without one are the first networks')
        op.net.load_state_dict(weights)
        return op.to(device)

    def raw(self, w0, t):
        """The answer for fields (B, N, N) and times (B,) that are already right.  For training: nothing is checked.
        The network gives the change (LETd water moves slowly: "nothing moved" is a good first guess).
        Not yet brought into the start's range (finish)."""
        d = w0 - physics.mean(w0)
        place = torch.log(t + self.soon) / math.log(T_MAX + 1)
        field = self.net(d, w0, place)
        gate = (t / (t + self.soon))[:, None, None]
        return w0 + gate * (field - physics.mean(field))

    def jump(self, w0, t):
        return finish(self.raw(w0, t), w0)

    @torch.no_grad()
    def __call__(self, w0, t):
        """The field(s) t seconds after w0.  w0: (N, N) or (B, N, N); t: a number, or one per field."""
        w, times, single = self._checked(w0, t)
        out = self.jump(w, times)
        return out[0] if single else out

    def _checked(self, w0, t):
        weight = next(self.net.parameters())
        w = torch.as_tensor(w0)
        single = w.ndim == 2
        w = w[None] if single else w
        if w.ndim != 3 or tuple(w.shape[1:]) != (self.N, self.N):
            raise ValueError(f"fields must be on the {self.N} x {self.N} grid it was trained on, not {tuple(torch.as_tensor(w0).shape)}")
        if not bool(((w > -1e-3) & (w < 1.001)).all()):  # (NaN fails too; rounding is let through)
            raise ValueError("the water must be between 0 (dry) and 1 (saturated)")
        times = torch.as_tensor(t, dtype=torch.float64).reshape(-1)
        if len(times) not in (1, len(w)):
            raise ValueError(f"{len(times)} times for {len(w)} fields: give one, or one per field")
        if not bool(((times >= 0) & (times <= T_MAX * (1 + 1e-6))).all()):
            raise ValueError(f"the time must be between 0 and {T_MAX:g} s, not {times.tolist()}")
        if bool(((times > 0) & (times < T_MIN * (1 - 1e-6))).any()):
            raise ValueError(f"the shortest jump it learned is {T_MIN:g} s, not {float(times[times > 0].min()):g} s")
        return w.to(weight.device, weight.dtype), times.to(weight.device, weight.dtype).expand(len(w)), single

    def residual(self, *_):
        raise NotImplementedError("the flow operator learns from solver runs")

    bound = residual
