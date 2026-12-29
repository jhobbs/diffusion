"""Muon (Jordan et al. 2024): an optimiser that treats each layer's weights as a matrix and evens out its update, so that
it goes about equally far in every direction, not mostly along the few that dominate the gradient."""
import torch


class Muon:
    """Muon for weights that are matrices or convolutions, at RATE times the learning rate; AdamW for all others.
    Weights of one shape are updated together."""
    RATE, MOMENTUM = 5, 0.95

    def __init__(self, weights, lr, weight_decay=0.0):
        matrices = [w for w in weights if w.ndim >= 2 and min(w.shape[0], w[0].numel()) > 1]
        chosen = {id(w) for w in matrices}
        self.adam = torch.optim.AdamW([w for w in weights if id(w) not in chosen], lr=lr, weight_decay=weight_decay)
        self.param_groups = self.adam.param_groups     # (a schedule sets the learning rate here)
        shapes = {}
        for w in matrices:
            shapes.setdefault(tuple(w.shape), []).append(w)
        self.groups = [(some, torch.zeros((len(some),) + shape, device=some[0].device, dtype=some[0].dtype)) for shape, some in shapes.items()]

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=True)
        for some, _ in self.groups:
            for w in some:
                w.grad = None

    def state_dict(self):
        return {"adam": self.adam.state_dict(), "momenta": [momentum for _, momentum in self.groups]}

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        self.param_groups = self.adam.param_groups
        for (_, momentum), kept in zip(self.groups, state["momenta"], strict=True):
            momentum.copy_(kept)

    @torch.no_grad()
    def step(self):
        rate = self.param_groups[0]["lr"] * self.RATE
        for some, momentum in self.groups:
            gradient = torch.stack([w.grad for w in some])
            momentum.mul_(self.MOMENTUM).add_(gradient)
            g = (gradient + self.MOMENTUM * momentum).flatten(2)
            tall = g.shape[1] > g.shape[2]
            if tall:
                g = g.mT
            g = g / (g.flatten(1).norm(dim=1)[:, None, None] + 1e-12)
            for _ in range(5):                        # Newton-Schulz: drives all singular values towards 1
                square = g @ g.mT
                cube = square @ g
                g = 3.4445 * g - 4.7750 * cube + 2.0315 * square @ cube
            if tall:
                g = g.mT
            torch._foreach_add_(some, list(g.reshape(gradient.shape).unbind()), alpha=-rate)
        self.adam.step()
