"""The time loop: simulate takes any step(fields) -> fields from t = 0 to T and keeps frames along the way, as a Run.
render.py draws runs; report prints what a run did.

    run = simulate({"w": w0}, step, dt, T)
    run.frames["w"]                          # every kept frame, (frames, N, N)
    run.at(60)                               # the fields of the kept frame nearest t = 60, and its time"""
from time import perf_counter

import numpy as np
import torch

from .grid import _array, _shape, _sides, cell_areas, field_limits, total_water
from .render import LiveView


class Run:
    """The result of simulate(): kept frames plus ways to look at them.

    All pictures share one colour scale over the whole run (clims) unless rescale_colors is True,
    in which case each picture rescales to its own min and max."""

    def __init__(self, times, frames, n_steps, elapsed, rescale_colors, style, slice_y, sides=None, slice_x=None, size=4.0):
        self.times = times                      # 1D array, times[0] = 0, times[-1] = final time
        self.frames = frames                    # {name: array (n_frames, N, N)}, frames[name][k] at times[k]
        self.n_steps = n_steps
        self.elapsed = elapsed                  # wall-clock seconds spent in the time loop
        self.rescale_colors = rescale_colors
        self.style = style                      # how each field is drawn (see Panels)
        self.slice_y, self.slice_x = slice_y, slice_x
        self.sides = sides                      # (width, height) of a sheet that is not the unit square
        self.size = size                        # the pictures' height in inches

    @property
    def final(self):
        return {name: fr[-1] for name, fr in self.frames.items()}

    @property
    def clims(self):
        return None if self.rescale_colors else field_limits(self.frames)

    def at(self, t):
        """(fields, t_k) for the kept frame closest to time t."""
        k = int(np.argmin(np.abs(self.times - t)))
        return {name: fr[k] for name, fr in self.frames.items()}, self.times[k]


def simulate(fields0, step, dt, T, n_frames=100, live_view=False, rescale_colors=False, style=None, slice_y=None,
             sides=None, slice_x=None, size=4.0, stop=None):
    """Run from t = 0 to t = T with step(fields) -> fields, and return a Run.

    stop = a function of the fields (as step returns them) that says True when the run should end before T: it is
    asked after every step, and the state it stopped at is the run's last frame.

    About n_frames frames are kept, evenly spaced; the first is t = 0 and the last is the final state, so the
    last GIF frame and frame(run) always show the same thing.  Frames are copies, so a step may work in place.
    The fields are arrays or PyTorch tensors, whichever step takes and gives; the frames kept are always arrays.
    style, slice_y, slice_x, sides and size (the pictures' height in inches) say how the pictures are drawn (see Panels).

    The live view (if on) rescales its colours every redraw when rescale_colors is True.  Otherwise its scale
    is the range of every frame kept so far: it only widens, and by the end equals the run's colour scale.
    """
    n_steps = int(round(T / dt))
    keep_every = max(1, n_steps // n_frames)
    names = list(fields0)
    fields = {name: _array(fields0[name]) for name in names}     # a copy: fields0 is never touched

    times = [0.0]
    kept = {name: [fields[name].copy()] for name in names}
    seen = field_limits(fields)                                  # range of the kept frames so far
    view = LiveView(fields, 0.0, None, style, slice_y, sides, slice_x, size) if live_view else None

    start = perf_counter()
    for n in range(1, n_steps + 1):
        fields = step(fields)
        last = n == n_steps or (stop is not None and bool(stop(fields)))
        if n % keep_every == 0 or last:
            times.append(n * dt)
            frame = {name: _array(fields[name]) for name in names}     # copies
            for name in names:
                kept[name].append(frame[name])
            seen = {name: (min(seen[name][0], lo), max(seen[name][1], hi))
                    for name, (lo, hi) in field_limits(frame).items()}
            if view and (len(times) % 5 == 0 or last):                 # redraw about every 5th kept frame
                view.update(frame, n * dt, None if rescale_colors else seen)
        if last:
            break
    elapsed = perf_counter() - start

    frames = {name: np.array(kept[name]) for name in names}
    return Run(np.array(times), frames, n, elapsed, rescale_colors, style or {}, slice_y, sides, slice_x, size)


def report(run, D_w, sheet, dt, step=None):
    """Print what a run (from simulate) did: model, sheet, steps and time, water conservation, wet area, range of w.
    Give it the stepper to also say how an adaptive run (one with a tol) chose its steps."""
    W = run.frames["w"]
    shape = tuple(W.shape[1:])
    N = shape[0] if shape[0] == shape[1] else f"{shape[0]} x {shape[1]}"
    a, b = _sides(sheet)
    M0, M1 = total_water(W[0]), total_water(W[-1])
    wet_cm2 = lambda w: float(cell_areas(shape)[torch.as_tensor(w) > 1e-3].sum()) * 1e4 * a * b    # area where w > 0.001, cm^2
    label = getattr(D_w, "label", "D_w")
    info = getattr(step, "info", None)
    if info and info["tol"] is not None:
        steps = (f"{info['substeps']} adaptive steps of {info['smallest']:.2g} to {info['largest']:.3g} s "
                 f"(N = {N}, tol = {info['tol']:g}, {info['retried']} retried)")
    else:
        steps = f"{run.n_steps} steps (N = {N}, dt = {dt:g} s)"
    print(f"{label} on a {_size(sheet)} cm sheet: {steps} in {run.elapsed:.1f} s, kept {len(run.times)} frames")
    if info and info.get("held"):
        print(f"total water: {M0:.6g} at t = 0, {M1:.6g} at t = {run.times[-1]:g} s ({M1 / M0:.3g} times as much: "
              f"the water is held at {info['held']} grid points, which supply the rest)")
    else:
        print(f"total water: {M0:.6g} at t = 0, {M1:.6g} at t = {run.times[-1]:g} s (relative change {(M1 - M0) / M0:.1e})")
    print(f"wet area (w > 0.001): {wet_cm2(W[0]):.2f} cm² at t = 0, {wet_cm2(W[-1]):.2f} cm² at t = {run.times[-1]:g} s")
    print(f"w stayed within [{W.min():.3g}, {W.max():.3g}]")
    for name in run.frames:                               # dyes: every field with a " bound" partner, or any non-w field
        if name == "w" or name.endswith(" bound"):
            continue
        d = run.frames[name]
        s = run.frames.get(name + " bound", 0 * d)
        D0, D1 = total_water(d[0]) + total_water(s[0]), total_water(d[-1]) + total_water(s[-1])
        print(f"dye {name}: {D0:.6g} at t = 0, {D1:.6g} at t = {run.times[-1]:g} s (relative change {(D1 - D0) / D0:.1e}); "
              f"bound at the end {total_water(s[-1]) / D1:.0%}; smallest value {min(d.min(), s.min()):.2g}")


def _size(sheet):
    """A sheet's size in cm for printing: "5" for a square of side 0.05 m, "2x10" for a sheet 0.02 m by 0.1 m."""
    a, b = _sides(sheet)
    return f"{100 * a:g}" if a == b else f"{100 * a:g}x{100 * b:g}"


def gif_name(prefix, D_w, sheet, N, dt, T, ext="gif"):
    """e.g. water_drop_LETd_sheet5cm_N64_dt0.1_T600.gif (ext="png" for a lossless movie, see render.movie);
    a sheet that is not square gives ..._sheet2x10cm_N41x201_..."""
    Nx, Ny = _shape(N)
    return f"{prefix}_{getattr(D_w, 'tag', 'custom')}_sheet{_size(sheet)}cm_N{Nx if Nx == Ny else f'{Nx}x{Ny}'}_dt{dt:g}_T{T:g}.{ext}"
