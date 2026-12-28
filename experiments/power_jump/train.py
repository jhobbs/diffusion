"""Training the power-law jump, from the equation alone: no solver is run and no exact solution is used.

    .venv/bin/python experiments/power_jump/train.py NAME --p 1 [--hours h] [--steps n] [--width 32] [--init weights.pt] ...

The loop is constant D's (equation_jump/train.py: fresh random fields and times every step, averaged weights).  What
differs: the residual is that of D = D0 w^p; it is measured by physics.lasting, which counts the errors that last for
more; some starting fields are bands; and the optimiser is Muon.  Writes experiments/power_jump/runs/NAME/log.txt,
best.pt and last.pt.  The validation number is the lasting size of the residual on fields never trained on."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from equation_jump.train import TIME_STEP, VALIDATION_PLACES, fit, validation_fields
from power_jump import fields, physics
from power_jump.model import PowerJump
from power_jump.muon import Muon


def _shares(op, w0, tau, step=None):
    """The lasting size of each field's residual, as a share of how far its answer is from level (at least a tenth of how
    far its start was)."""
    w, scaled = op.residual(w0, tau, step)
    size = lambda v: physics.rms(v - physics.mean(v)).detach()
    return physics.lasting(scaled, tau) / (torch.maximum(size(w), 0.1 * size(w0)) + 1e-3)


def loss(op, w0, tau):
    """What training lowers: the mean square of those shares."""
    return (_shares(op, w0, tau, TIME_STEP)**2).mean()


def validation(op):
    """The root mean square of those shares over 32 fixed fields at four fixed times each, with the exact derivative."""
    weight = next(op.net.parameters())
    squares = []
    with torch.no_grad():
        for s in VALIDATION_PLACES:
            for w0 in validation_fields(op.N).to(weight.device, weight.dtype).split(16):
                tau = physics.time_at(torch.full((len(w0),), s, device=weight.device, dtype=weight.dtype), op.N)
                squares.append(_shares(op, w0, tau)**2)
    return float(torch.cat(squares).mean().sqrt())


def train(name, p=1, hours=None, steps=None, width=32, batch=16, lr=1e-3, N=129, device="xpu",
          out_dir="experiments/power_jump/runs", init=None, seed=0):
    """Train for `hours` or `steps`, whichever ends first.  Returns first_loss, last_loss, best_val and best_path."""
    op = PowerJump.load(init) if init else PowerJump.fresh(width, N, p, seed)
    op.net.p = p                                      # (weights trained for another p are a good place to start)
    return fit(op, name, hours, steps, batch, lr, device, out_dir, seed, loss, validation, Muon, fields.random_field, init)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the power-law jump.")
    parser.add_argument("name")
    for option, kind, default in (("p", float, 1), ("hours", float, None), ("steps", int, None), ("width", int, 32), ("batch", int, 16),
                                  ("lr", float, 1e-3), ("device", str, "xpu"), ("init", str, None), ("seed", int, 0)):
        parser.add_argument("--" + option, type=kind, default=default)
    print(train(**vars(parser.parse_args())))
