"""Pictures of runs.  Three ways, for one run or for several to compare:

    frame(run, 60)                           # one state: the kept frame nearest t = 60 (no time: the last)
    panel([a, b], [0, 60, 600])              # a row for each run, a column for each time
    movie(run, "drop.png")                   # every kept frame: .png .webp .mp4 .mkv exactly as drawn, .gif in 256 colours

frame and panel return an image, which a notebook shows, and also save it if they are given a file.  frame draws plain
fields too, before there is a run: frame({"w": w0}).  All three take the same options:

    only = [panel, ...]    just those panels (a field's name, or a mix's name in the style)
    slices = True, False   with the line plots next to the maps, or without (by default with, for one run, and without for several)
    size                   the height of each picture in inches, 100 pixels each (by default the run's)
    rescale_colors         True: each picture on its own colour scale; False: one scale for the whole run (by default the run's choice)

How each field looks is the run's style: see Panels."""
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from PIL import Image

from .grid import _array, _square, field_limits


DEFAULT_CMAPS = ("magma", "viridis", "cividis", "plasma")


# white at 0 (dry paper), darker blue for wetter: unlike "Blues", whose lowest colour is already a pale blue
PAPER = LinearSegmentedColormap.from_list("paper", ["white", "#c6dbef", "#2171b5", "#08306b"])


def mix_colours(amounts, colours, scales, gamma):
    """Inks on white paper: each dye takes away the light its colour doesn't reflect, in proportion to
    (amount / scale)^gamma (at most 1), and overlapping dyes multiply, so cyan over yellow is green."""
    rgb = np.ones(amounts[0].shape + (3,))
    for a, colour, scale in zip(amounts, colours, scales):
        strength = np.clip(a / scale, 0.0, 1.0) ** gamma
        rgb *= 1.0 - strength[..., None] * (1.0 - np.asarray(colour))
    return rgb


def _absorb_colours(amounts, colours):
    """Inks on white paper, by the law of absorption: an amount a of a dye (in absorbance units) lets through
    10^(-a) of the light its colour doesn't reflect, and all of the rest; overlapping dyes multiply.  The light
    that is left is then turned into the numbers a screen takes (the sRGB curve), so 1 of every dye looks as dark
    as paper that reflects a tenth of the light."""
    absorbed = sum(np.maximum(a, 0.0)[..., None] * (1.0 - np.asarray(colour)) for a, colour in zip(amounts, colours))
    light = 10.0 ** (-absorbed)
    return np.clip(np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055), 0.0, 1.0)


class Panels:
    """One map per field, each with its own colour bar.  With slice_y, each map is followed by a line plot
    of that field along y = slice_y (the grid line nearest it), whose vertical range matches the colour bar.
    With slice_x instead, the line plot is along x = slice_x and stands upright next to the map: y runs up it
    as on the map, and the field's value across.

    sides = (width, height) of a sheet that is not the unit square: the axes then run from 0 to those, and the
    maps have that shape.

    style = {name: {...}} sets how each field is drawn; every key is optional:
        "cmap":  colour map (default: magma, viridis, ... in field order)
        "gamma": colour stretch; 1 is linear, 0.5 a square root, which brings out small values
        "edge":  draw a line on the map where the field equals this value (e.g. a wet edge)
        "marks": {y: colour}: draw a line across the map at each of these heights (a pencil line, a water level);
                 a mix can have them too

    A style entry with "mix" draws several fields as one picture of dyes on white paper instead:
        "mix":     {colour: [field, ...]}: each dye's colour (any matplotlib colour) and the fields that add up
                   to its amount; these fields get no panels of their own, and the picture takes the place of
                   the first of them
        "scale":   the amount that shows a dye at full strength (default 1); with rescale_colors, each
                   picture uses its own largest amount of each dye instead
        "gamma":   colour stretch, as above
        "absorbs": True: the amounts are absorbances, and the picture is what the paper would look like: a dye
                   lets through 10^(-amount) of the light its colour doesn't reflect (so a dye that absorbs red
                   light is given as "cyan").  scale then only sets the range of the slice plot, gamma is not
                   used, and the picture is the same with or without rescale_colors
        "labels":  {colour: name}: what to call each dye in the slice plot (default: its colour)
        "outline": (field, value): draw a line on the picture where that field equals the value
        "title":   what to call the picture in its title (default: the style entry's name)
    The slice plot of a mix has one line per dye, in (a darker shade of) its colour.

    only = [panel, ...] draws just those panels (a field's name, or a mix's style name); size is the height
    of the figure in inches.
    """

    def __init__(self, fields, t=0.0, clims=None, style=None, slice_y=None, only=None, size=4.0, sides=None, slice_x=None):
        style = style or {}
        if slice_x is not None and slice_y is not None:
            raise ValueError("the line plots are along x = slice_x or along y = slice_y: give one of the two, not both")
        self.mixes = {name: look for name, look in style.items() if "mix" in look}
        mixed = {}
        for name, look in self.mixes.items():
            for parts in look["mix"].values():
                for part in parts:
                    if part not in fields:
                        raise ValueError(f"style {name!r} mixes field {part!r}, which is not one of the fields {list(fields)}")
                    mixed.setdefault(part, name)
        self.names = []                                             # the panels, in field order
        for field in fields:
            panel = mixed.get(field, field)
            if panel not in self.names:
                self.names.append(panel)
        if only is not None:
            unknown = [name for name in only if name not in self.names]
            if unknown:
                raise ValueError(f"no panel called {unknown}; the panels are {self.names}")
            self.names = [name for name in self.names if name in only]
        self.edge_levels = {name: style.get(name, {}).get("edge") for name in self.names}
        self.edges = {name: None for name in self.names}           # the current edge line of each field
        self.outlines = {name: None for name in self.mixes}         # the current outline of each mix
        self.slice_y, self.slice_x = slice_y, slice_x
        sliced = slice_x is not None or slice_y is not None
        per_field = 2 if sliced else 1
        nx, ny = _square(fields[next(iter(fields))]).shape
        a, b = sides or (1.0, 1.0)
        self.x, self.y = np.linspace(0, a, nx), np.linspace(0, b, ny)
        self.extent = [0, a, 0, b]
        self.i = None if slice_x is None else int(np.argmin(np.abs(self.x - slice_x)))     # the slice is along x = x[i]
        self.j = None if slice_y is None else int(np.argmin(np.abs(self.y - slice_y)))     #   or along y = y[j]
        wide = 1.0 if a == b else max(a / b, 0.4)    # a map's width over its height (a narrow one still needs room for its labels)
        beside = 1.125 if slice_x is None else 0.6   # a slice plot's: an upright one is narrower
        widths = [width for name in self.names
                  for width in [wide if name in self.mixes else wide + 0.125] + ([beside] if sliced else [])]    # a colour bar adds 0.125
        self.fig, axes = plt.subplots(1, len(widths), squeeze=False, constrained_layout=True, figsize=(size * sum(widths), size),
                                      gridspec_kw=None if a == b else {"width_ratios": widths})
        axes = axes[0]

        self.maps, self.map_axes, self.lines, self.line_axes = {}, {}, {}, {}
        for k, name in enumerate(self.names):
            ax = axes[per_field * k]
            if name in self.mixes:
                self._add_mix(name, ax, axes[per_field * k + 1] if sliced else None)
                continue
            look = style.get(name, {})
            cmap = look.get("cmap", DEFAULT_CMAPS[k % len(DEFAULT_CMAPS)])
            gamma = look.get("gamma", 1)
            self.maps[name] = ax.imshow(_square(fields[name]).T, origin="lower", extent=self.extent, cmap=cmap,
                                        norm=None if gamma == 1 else PowerNorm(gamma))
            self.fig.colorbar(self.maps[name], ax=ax, shrink=0.85)
            self._finish_map(ax, look)
            self.map_axes[name] = ax
            if sliced:
                lax = axes[per_field * k + 1]
                self._start_slice(ax, lax)
                self.lines[name] = self._plot_slice(lax, self._cut(_square(fields[name])), color="C0")
                self.line_axes[name] = lax
        self.show(fields, t, clims)

    def _finish_map(self, ax, look):
        ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        for height, colour in look.get("marks", {}).items():
            ax.axhline(height, color=colour, lw=0.8)

    # The slice plots.  Along y = y[j] they are ordinary: x across, the field up.  Along x = x[i] they stand upright
    # next to the map: y up, as on the map, and the field across.
    def _cut(self, w):
        """The field along the slice."""
        return w[:, self.j] if self.i is None else w[self.i, :]

    def _start_slice(self, ax, lax):
        if self.i is None:
            ax.axhline(self.y[self.j], color="0.5", lw=0.8, ls="--")       # where the slice is taken
            lax.set_xlim(0, self.x[-1]); lax.set_xlabel("$x$")
        else:
            ax.axvline(self.x[self.i], color="0.5", lw=0.8, ls="--")
            lax.set_ylim(0, self.y[-1]); lax.set_ylabel("$y$")
        lax.grid(alpha=0.3)

    def _plot_slice(self, lax, values, **how):
        return lax.plot(self.x, values, **how)[0] if self.i is None else lax.plot(values, self.y, **how)[0]

    def _show_slice(self, lax, lines, values, lo, hi):
        """Put new values (one set per line) on a slice plot whose field axis runs from lo to hi."""
        for line, v in zip(lines, values):
            line.set_ydata(v) if self.i is None else line.set_xdata(v)
        lax.set_ylim(lo, hi) if self.i is None else lax.set_xlim(lo, hi)

    @property
    def _slice_at(self):
        return f"y = {self.y[self.j]:.3g}" if self.i is None else f"x = {self.x[self.i]:.3g}"

    def _add_mix(self, name, ax, lax):
        look = self.mixes[name]
        self.maps[name] = ax.imshow(np.ones((len(self.y), len(self.x), 3)), origin="lower", extent=self.extent,
                                    interpolation="bilinear")    # smooth between grid points, like paper
        self._finish_map(ax, look)
        self.map_axes[name] = ax
        if lax is not None:
            self._start_slice(ax, lax)
            nothing = 0 * (self.x if self.i is None else self.y)
            self.lines[name] = [self._plot_slice(lax, nothing, color=0.75 * np.asarray(to_rgb(colour)),
                                                 label=look.get("labels", {}).get(colour, str(colour))) for colour in look["mix"]]
            lax.legend(fontsize="small")
            self.line_axes[name] = lax

    def _show_mix(self, name, fields, t, rescale):
        look = self.mixes[name]
        amounts = [sum(_square(fields[part]) for part in parts) for parts in look["mix"].values()]
        scale = look.get("scale", 1.0)
        scales = [(a.max() if a.max() > 0 else 1.0) if rescale else scale for a in amounts]
        colours = [to_rgb(c) for c in look["mix"]]
        rgb = _absorb_colours(amounts, colours) if look.get("absorbs") else mix_colours(amounts, colours, scales, look.get("gamma", 1))
        self.maps[name].set_data(rgb.transpose(1, 0, 2))
        self.map_axes[name].set_title(f"{look.get('title', name)}, t = {t:g}")
        if self.outlines[name] is not None:
            self.outlines[name].remove()
            self.outlines[name] = None
        if "outline" in look:
            field, level = look["outline"]
            w = _square(fields[field])
            if w.min() < level < w.max():
                self.outlines[name] = self.map_axes[name].contour(self.x, self.y, w.T, levels=[level],
                                                                  colors="k", linewidths=0.8)
        if name in self.line_axes:
            hi = max(scales) if not rescale else max(a.max() for a in amounts) or 1.0
            self._show_slice(self.line_axes[name], self.lines[name], [self._cut(a) for a in amounts], -0.05 * hi, 1.05 * hi)
            self.line_axes[name].set_title(f"dye along {self._slice_at}, t = {t:g}")

    def show(self, fields, t, clims=None):
        """Draw the fields at time t on the colour scales clims ({name: (lo, hi)}; None: rescale to these fields)."""
        rescale = clims is None
        clims = clims or field_limits(fields)
        for name in self.names:
            if name in self.mixes:
                self._show_mix(name, fields, t, rescale)
                continue
            w = _square(fields[name])
            lo, hi = clims[name]
            self.maps[name].set_data(w.T)
            self.maps[name].set_clim(lo, hi)
            self.map_axes[name].set_title(f"${name}(x, y, t={t:g})$")
            level = self.edge_levels[name]
            if self.edges[name] is not None:
                self.edges[name].remove()                               # the previous frame's edge line
                self.edges[name] = None
            if level is not None and w.min() < level < w.max():        # only if the field crosses the level
                self.edges[name] = self.map_axes[name].contour(self.x, self.y, w.T, levels=[level],
                                                               colors="k", linewidths=0.8)
            if name in self.line_axes:
                pad = 0.05 * (hi - lo) or 0.05 * abs(hi) or 0.05     # never a zero-height range
                self._show_slice(self.line_axes[name], [self.lines[name]], [self._cut(w)], lo - pad, hi + pad)
                at = f"x, {self.y[self.j]:.3g}" if self.i is None else f"{self.x[self.i]:.3g}, y"
                self.line_axes[name].set_title(f"${name}({at}, t={t:g})$")


class LiveView(Panels):
    """Panels shown below the running cell; update() redraws them in place."""

    def __init__(self, fields, t=0.0, clims=None, style=None, slice_y=None, sides=None, slice_x=None, size=4.0):
        super().__init__(fields, t, clims, style, slice_y, None, size, sides, slice_x)
        plt.close(self.fig)                      # keep the inline backend from also printing a static copy
        from IPython.display import display
        self.handle = display(self.fig, display_id=True)    # None outside Jupyter (e.g. a plain script)

    def update(self, fields, t, clims=None):
        self.show(fields, t, clims)
        if self.handle is not None:
            self.handle.update(self.fig)


STILLS, VIDEOS = (".gif", ".png", ".webp"), (".mp4", ".mkv")


def _several(runs):
    """What the caller gave, one run or several, as a list."""
    runs = list(runs) if isinstance(runs, (list, tuple)) else [runs]
    if not runs:
        raise ValueError("there is no run to draw")
    return runs


def _drawn(run, times, only, slices, size, rescale_colors, clims=None):
    """The pixels (height, width, 3) of the run's kept frames nearest each of times (None: of all of them), one by one."""
    rescale = run.rescale_colors if rescale_colors is None else rescale_colors
    clims = clims or (None if rescale else field_limits(run.frames))
    ks = range(len(run.times)) if times is None else [int(np.argmin(np.abs(np.asarray(run.times) - t))) for t in times]
    state = lambda k: {name: frames[k] for name, frames in run.frames.items()}

    def laid_out(k):
        """The panels, their layout found and then fixed: matplotlib's own creeps by a pixel or so with every drawing."""
        panels = Panels(state(k), run.times[k], clims, run.style, run.slice_y if slices else None, only, size or run.size,
                        run.sides, run.slice_x if slices else None)
        panels.fig.canvas.draw(); panels.fig.canvas.draw()
        panels.fig.set_layout_engine("none")
        return panels

    panels = laid_out(0)
    try:
        for k in ks:
            if clims is None:                # its own colour scale, whose numbers may need more room: its own layout
                plt.close(panels.fig)
                panels = laid_out(k)
            panels.show(state(k), run.times[k], clims)
            panels.fig.canvas.draw()
            yield np.asarray(panels.fig.canvas.buffer_rgba())[..., :3].copy()
    finally:
        plt.close(panels.fig)


def _finished(pixels, file):
    picture = Image.fromarray(pixels)
    if file:
        picture.save(file)
    return picture


def frame(what, t=None, file=None, *, only=None, slices=None, size=None, rescale_colors=None, clims=None,
          style=None, slice_y=None, slice_x=None, sides=None):
    """One state as an image: a run's kept frame nearest t (default: its last), or several runs' next to each other.
    what can also be plain fields {name: array}, at time t (default 0); style, slice_y, slice_x and sides then say how
    they are drawn, as in simulate (a run has its own), each on its own colour scale unless rescale_colors is False.
    clims = {name: (lo, hi)} sets the colour scales."""
    if isinstance(what, dict):
        t = 0.0 if t is None else t
        what = SimpleNamespace(times=[t], frames={name: _array(field)[None] for name, field in what.items()}, style=style or {},
                               slice_y=slice_y, slice_x=slice_x, sides=sides, size=4.0, rescale_colors=True)
    runs = _several(what)
    slices = len(runs) == 1 if slices is None else slices
    each = [next(_drawn(run, [run.times[-1] if t is None else t], only, slices, size, rescale_colors, clims)) for run in runs]
    return _finished(np.concatenate(each, axis=1), file)


def panel(runs, times, file=None, *, only=None, slices=None, size=None, rescale_colors=None):
    """A still comparison, as an image: a row for each run and a column for each of times (each run's kept frame nearest
    it).  Styles can say which run is which (a mix's "title")."""
    runs = _several(runs)
    slices = len(runs) == 1 if slices is None else slices
    rows = [np.concatenate(list(_drawn(run, times, only, slices, size, rescale_colors)), axis=1) for run in runs]
    return _finished(np.concatenate(rows, axis=0), file)


def movie(runs, file, fps=10, *, only=None, slices=None, size=None, rescale_colors=None):
    """Every kept frame, saved to file; several runs (which must have kept the same frames) next to each other.
    The file's extension picks the format.  All but GIF keep every pixel exactly as drawn:
        .png   animated PNG: plays in browsers and in JupyterLab (some image viewers show only the first frame)
        .webp  the same, in a smaller file
        .mp4   H.264 video kept in RGB, for video players such as mpv and VLC (needs ffmpeg; browsers may refuse it)
        .mkv   FFV1 video, likewise
        .gif   plays everywhere, but holds 256 colours per frame, which bands smooth colours"""
    ext = os.path.splitext(file)[1].lower()
    if ext not in STILLS + VIDEOS:
        raise ValueError(f"cannot write a {ext or 'no-extension'} movie: use one of {', '.join(STILLS + VIDEOS)}")
    runs = _several(runs)
    times = runs[0].times
    if any(len(run.times) != len(times) or not np.allclose(run.times, times) for run in runs[1:]):
        raise ValueError("a movie of several runs needs runs that kept the same frames (same dt, T and n_frames)")
    slices = len(runs) == 1 if slices is None else slices
    each = zip(*(_drawn(run, None, only, slices, size, rescale_colors) for run in runs))
    pictures = (np.concatenate(tiles, axis=1) for tiles in each)
    if ext in STILLS:
        images = [Image.fromarray(picture) for picture in pictures]
        options = {"lossless": True} if ext == ".webp" else {}
        images[0].save(file, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0, **options)
    else:
        _save_video(pictures, file, fps, ext)
    print(f"saved {len(times)} frames{f' of {len(runs)} runs' if len(runs) > 1 else ''} to {file}")


def _save_video(pictures, file, fps, ext):
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"{ext} movies need ffmpeg, which isn't installed here: use .png or .webp")
    first = next(pictures)
    height, width = first.shape[:2]
    codec = ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"] if ext == ".mp4" else ["-c:v", "ffv1", "-pix_fmt", "bgr0"]
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", *codec, file],
                              stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    ffmpeg.stdin.write(first.tobytes())
    for picture in pictures:
        ffmpeg.stdin.write(picture.tobytes())
    _, complaint = ffmpeg.communicate()
    if ffmpeg.returncode:
        raise RuntimeError(f"ffmpeg could not write {file}: {complaint.decode()[-500:]}")
