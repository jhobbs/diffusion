"""How far an answer is from the true one, field by field, and the summary of that over many fields.
Everything is computed on the CPU in float64, whatever the fields came in."""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jump import common

WET = 1e-3                                            # w above this is wet: the edge the notebooks draw


def errors(pred, true, start=None):
    """One number per field (B,) for each of:
        max      the largest absolute error
        mean     the mean absolute error over the sheet
        rel_l2   the root mean square error over the sheet, relative to the true field's
        edge     the share of the sheet that is wet in one of the two and dry in the other
        water    the total water's relative error
        below    how far the answer goes below dry
        above    how far it goes above the highest value of the start (diffusion never does); only if start is given"""
    pred, true = (torch.as_tensor(w).detach().to("cpu", torch.float64) for w in (pred, true))
    area = common.areas(true.shape[-1], torch.float64, true.device)
    over = lambda f: (area * f).sum(dim=(1, 2))       # the integral over the sheet, whose area is 1
    miss, tiny = (pred - true).abs(), 1e-300          # (tiny: a dry sheet must not divide by zero)
    out = {
        "max": miss.amax(dim=(1, 2)),
        "mean": over(miss),
        "rel_l2": torch.sqrt(over(miss**2) / over(true**2).clamp(min=tiny)),
        "edge": over(((pred > WET) != (true > WET)).double()),
        "water": (over(pred) - over(true)) / over(true).clamp(min=tiny),
        "below": (-pred.amin(dim=(1, 2))).clamp(min=0.0),
    }
    if start is not None:
        start = torch.as_tensor(start).detach().to("cpu", torch.float64)
        out["above"] = (pred.amax(dim=(1, 2)) - start.amax(dim=(1, 2))).clamp(min=0.0)
    return out


def rows(errs):
    """errors()'s result as one {measure: number} per field."""
    return [dict(zip(errs, values)) for values in zip(*(v.tolist() for v in errs.values()))]


def summarise(rows):
    """{measure: {"median", "p95", "worst"}} of the absolute values, over one {measure: number} per field."""
    out = {}
    for key in rows[0]:
        values = np.abs([row[key] for row in rows])
        out[key] = {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "worst": float(values.max())}
    return out


def medians(method, frames, steps=common.EVAL_STEPS, batch=50):
    """The number everything is judged by, for each jump (in frames) from t = 0: the median over the runs (runs, 101,
    N, N) of the largest absolute error."""
    starts, out = torch.tensor(np.array(frames[:, 0])), []
    for m in steps:
        true = torch.tensor(np.array(frames[:, m]))
        worst = [errors(method(starts[k:k + batch], m * common.DT), true[k:k + batch])["max"] for k in range(0, len(starts), batch)]
        out.append(float(torch.cat(worst).median()))
    return out


def line(name, values):
    """One row of a table of medians()."""
    return f"{name:44s}" + "".join(f"{v:10.2e}" for v in values)
