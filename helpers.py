"""Shared plumbing for the diffusion notebooks: the grid, the time loop with stored frames, pictures,
the live view, and GIFs.  The notebooks supply the physics: initial fields and a step function.

Fields are dicts of name -> array on the grid, e.g. {"u": u, "v": v} or {"w": w}.  An array can have
shape (N, N), indexed [i, j] for (x_i, y_j), or be flattened to length N*N in the same order.

    run = simulate({"w": w0}, step, dt, T)   # step(fields) -> fields advances one time step
    plot_fields({"w": w0})                   # a picture before any run
    run.plot()                               # final state
    run.plot(1000)                           # the kept frame closest to t = 1000
    run.save_gif("drop.gif")                 # small, but a GIF holds only 256 colours per frame
    run.save_movie("drop.png")               # every pixel exactly as drawn (animated PNG; also .webp, .mp4, .mkv)
    side_by_side([run_a, run_b], "ab.png")   # two or more runs next to each other, as a movie or (with times) a panel
    run.frames["w"]                          # every kept frame, shape (n_frames, N, N)
"""
import os, shutil, subprocess
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from IPython.display import display

DEFAULT_CMAPS = ("magma", "viridis", "cividis", "plasma")

# white at 0 (dry paper), darker blue for wetter: unlike "Blues", whose lowest colour is already a pale blue
PAPER = LinearSegmentedColormap.from_list("paper", ["white", "#c6dbef", "#2171b5", "#08306b"])


def make_grid(N):
    """N points per direction on [0, 1], edges included.  Returns x, h, X, Y with X[i, j] = x_i, Y[i, j] = y_j."""
    x = np.linspace(0, 1, N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return x, x[1] - x[0], X, Y


def field_limits(fields):
    """{name: (min, max)} over everything in each entry: one snapshot, or all frames of a run."""
    return {name: (float(np.min(w)), float(np.max(w))) for name, w in fields.items()}


def _square(w):
    """(N, N) or (N*N,) -> (N, N), indexed [i, j] for (x_i, y_j)."""
    n = int(round(np.sqrt(np.size(w))))
    return np.reshape(w, (n, n))


def _mix_colours(amounts, colours, scales, gamma):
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

    style = {name: {...}} sets how each field is drawn; every key is optional:
        "cmap":  colour map (default: magma, viridis, ... in field order)
        "gamma": colour stretch; 1 is linear, 0.5 a square root, which brings out small values
        "edge":  draw a line on the map where the field equals this value (e.g. a wet edge)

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

    def __init__(self, fields, t=0.0, clims=None, style=None, slice_y=None, only=None, size=4.0):
        style = style or {}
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
        self.slice_y = slice_y
        per_field = 1 if slice_y is None else 2
        width = sum((1.0 if name in self.mixes else 1.125) + (1.125 if slice_y is not None else 0) for name in self.names)
        self.fig, axes = plt.subplots(1, per_field * len(self.names), squeeze=False, constrained_layout=True,
                                      figsize=(size * width, size))    # a map with a colour bar is 1.125 times as wide
        axes = axes[0]
        n = _square(fields[next(iter(fields))]).shape[0]
        self.x = np.linspace(0, 1, n)
        self.j = None if slice_y is None else int(np.argmin(np.abs(self.x - slice_y)))

        self.maps, self.map_axes, self.lines, self.line_axes = {}, {}, {}, {}
        for k, name in enumerate(self.names):
            ax = axes[per_field * k]
            if name in self.mixes:
                self._add_mix(name, ax, axes[per_field * k + 1] if slice_y is not None else None)
                continue
            look = style.get(name, {})
            cmap = look.get("cmap", DEFAULT_CMAPS[k % len(DEFAULT_CMAPS)])
            gamma = look.get("gamma", 1)
            self.maps[name] = ax.imshow(_square(fields[name]).T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap,
                                        norm=None if gamma == 1 else PowerNorm(gamma))
            self.fig.colorbar(self.maps[name], ax=ax, shrink=0.85)
            ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
            self.map_axes[name] = ax
            if slice_y is not None:
                y_j = self.x[self.j]
                ax.axhline(y_j, color="0.5", lw=0.8, ls="--")          # where the slice is taken
                lax = axes[per_field * k + 1]
                (self.lines[name],) = lax.plot(self.x, _square(fields[name])[:, self.j], color="C0")
                lax.set_xlim(0, 1)
                lax.set_xlabel("$x$")
                lax.grid(alpha=0.3)
                self.line_axes[name] = lax
        self.show(fields, t, clims)

    def _add_mix(self, name, ax, lax):
        look = self.mixes[name]
        self.maps[name] = ax.imshow(np.ones((len(self.x), len(self.x), 3)), origin="lower", extent=[0, 1, 0, 1],
                                    interpolation="bilinear")    # smooth between grid points, like paper
        ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        self.map_axes[name] = ax
        if lax is not None:
            ax.axhline(self.x[self.j], color="0.5", lw=0.8, ls="--")
            self.lines[name] = [lax.plot(self.x, 0 * self.x, color=0.75 * np.asarray(to_rgb(colour)), label=look.get("labels", {}).get(colour, str(colour)))[0]
                                for colour in look["mix"]]
            lax.set_xlim(0, 1); lax.set_xlabel("$x$"); lax.grid(alpha=0.3); lax.legend(fontsize="small")
            self.line_axes[name] = lax

    def _show_mix(self, name, fields, t, rescale):
        look = self.mixes[name]
        amounts = [sum(_square(fields[part]) for part in parts) for parts in look["mix"].values()]
        scale = look.get("scale", 1.0)
        scales = [(a.max() if a.max() > 0 else 1.0) if rescale else scale for a in amounts]
        colours = [to_rgb(c) for c in look["mix"]]
        rgb = _absorb_colours(amounts, colours) if look.get("absorbs") else _mix_colours(amounts, colours, scales, look.get("gamma", 1))
        self.maps[name].set_data(rgb.transpose(1, 0, 2))
        self.map_axes[name].set_title(f"{look.get('title', name)}, t = {t:g}")
        if self.outlines[name] is not None:
            self.outlines[name].remove()
            self.outlines[name] = None
        if "outline" in look:
            field, level = look["outline"]
            w = _square(fields[field])
            if w.min() < level < w.max():
                self.outlines[name] = self.map_axes[name].contour(self.x, self.x, w.T, levels=[level],
                                                                  colors="k", linewidths=0.8)
        if self.slice_y is not None:
            for line, a in zip(self.lines[name], amounts):
                line.set_ydata(a[:, self.j])
            hi = max(scales) if not rescale else max(a.max() for a in amounts) or 1.0
            self.line_axes[name].set_ylim(-0.05 * hi, 1.05 * hi)
            self.line_axes[name].set_title(f"dye along y = {self.x[self.j]:.3g}, t = {t:g}")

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
                self.edges[name] = self.map_axes[name].contour(self.x, self.x, w.T, levels=[level],
                                                               colors="k", linewidths=0.8)
            if self.slice_y is not None:
                pad = 0.05 * (hi - lo) or 0.05 * abs(hi) or 0.05     # never a zero-height range
                self.lines[name].set_ydata(w[:, self.j])
                self.line_axes[name].set_ylim(lo - pad, hi + pad)
                self.line_axes[name].set_title(f"${name}(x, {self.x[self.j]:.3g}, t={t:g})$")


def plot_fields(fields, t=0.0, clims=None, style=None, slice_y=None):
    """Plot some fields once, e.g. the initial condition before a run (after a run, use run.plot)."""
    Panels(fields, t, clims, style, slice_y)
    plt.show()


class LiveView(Panels):
    """Panels shown below the running cell; update() redraws them in place."""

    def __init__(self, fields, t=0.0, clims=None, style=None, slice_y=None):
        super().__init__(fields, t, clims, style, slice_y)
        plt.close(self.fig)                      # keep the inline backend from also printing a static copy
        self.handle = display(self.fig, display_id=True)    # None outside Jupyter (e.g. a plain script)

    def update(self, fields, t, clims=None):
        self.show(fields, t, clims)
        if self.handle is not None:
            self.handle.update(self.fig)


class Run:
    """The result of simulate(): kept frames plus ways to look at them.

    All pictures share one colour scale over the whole run (clims) unless rescale_colors is True,
    in which case each picture rescales to its own min and max."""

    def __init__(self, times, frames, n_steps, elapsed, rescale_colors, style, slice_y):
        self.times = times                      # 1D array, times[0] = 0, times[-1] = final time
        self.frames = frames                    # {name: array (n_frames, N, N)}, frames[name][k] at times[k]
        self.n_steps = n_steps
        self.elapsed = elapsed                  # wall-clock seconds spent in the time loop
        self.rescale_colors = rescale_colors
        self.style = style                      # how each field is drawn (see Panels)
        self.slice_y = slice_y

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

    def plot(self, t=None, rescale_colors=None):
        """Plot the kept frame closest to t (default: the final state).  rescale_colors overrides the run's setting."""
        fields, tk = self.at(self.times[-1] if t is None else t)
        rescale = self.rescale_colors if rescale_colors is None else rescale_colors
        plot_fields(fields, tk, None if rescale else field_limits(self.frames), self.style, self.slice_y)

    def save_gif(self, filename="movie.gif", fps=10, only=None, slices=True, size=4.0):
        """One GIF frame per kept frame, drawn like plot().  only = [panel, ...] keeps just those panels,
        slices=False leaves out the slice plots, and size is the picture's height in inches (100 pixels each)."""
        clims = self.clims
        first, t0 = self.at(self.times[0])
        panels = Panels(first, t0, clims, self.style, self.slice_y if slices else None, only, size)

        def update(k):
            panels.show({name: fr[k] for name, fr in self.frames.items()}, self.times[k], clims)
            lines = [l for ls in panels.lines.values() for l in (ls if isinstance(ls, list) else [ls])]
            return list(panels.maps.values()) + lines

        FuncAnimation(panels.fig, update, frames=len(self.times)).save(filename, writer=PillowWriter(fps=fps))
        plt.close(panels.fig)
        print(f"saved {len(self.times)} frames to {filename}")


    def pictures(self, times=None, only=None, slices=True, size=4.0):
        """The kept frames as the pixels plot() would draw: a list of arrays (height, width, 3).  times = [t, ...]
        gives just the kept frames nearest those times; only, slices and size are as in save_gif."""
        clims = self.clims
        ks = range(len(self.times)) if times is None else [int(np.argmin(np.abs(self.times - t))) for t in times]
        first, t0 = self.at(self.times[0])
        panels = Panels(first, t0, clims, self.style, self.slice_y if slices else None, only, size)
        try:
            out = []
            for k in ks:
                panels.show({name: fr[k] for name, fr in self.frames.items()}, self.times[k], clims)
                panels.fig.canvas.draw()
                out.append(np.asarray(panels.fig.canvas.buffer_rgba())[..., :3].copy())
        finally:
            plt.close(panels.fig)
        return out

    def save_movie(self, filename, fps=10, only=None, slices=True, size=4.0):
        """Like save_gif, but lossless: every pixel is saved exactly as drawn (a GIF has only 256 colours per
        frame, which bands smooth colours).  The file's extension picks the format:
            .png   animated PNG: plays in browsers and in JupyterLab (some image viewers show only the first frame)
            .webp  the same, in a smaller file
            .mp4   H.264 video kept in RGB, for video players such as mpv and VLC (needs ffmpeg; browsers may refuse it)
            .mkv   FFV1 video, likewise"""
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".png", ".webp", ".mp4", ".mkv"):
            raise ValueError(f"cannot write a {ext or 'no-extension'} movie: use .png, .webp, .mp4 or .mkv (or save_gif for a GIF)")
        clims = self.clims
        first, t0 = self.at(self.times[0])
        panels = Panels(first, t0, clims, self.style, self.slice_y if slices else None, only, size)

        def drawn():                                      # each kept frame as the pixels on the canvas
            for k, t in enumerate(self.times):
                panels.show({name: fr[k] for name, fr in self.frames.items()}, t, clims)
                panels.fig.canvas.draw()
                yield np.asarray(panels.fig.canvas.buffer_rgba())[..., :3].copy()

        try:
            if ext in (".png", ".webp"):
                from PIL import Image
                images = [Image.fromarray(frame) for frame in drawn()]
                options = {"lossless": True} if ext == ".webp" else {}
                images[0].save(filename, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0, **options)
            else:
                if not shutil.which("ffmpeg"):
                    raise RuntimeError(f"{ext} movies need ffmpeg, which isn't installed here: use .png or .webp")
                width, height = panels.fig.canvas.get_width_height()
                codec = ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"] if ext == ".mp4" else ["-c:v", "ffv1", "-pix_fmt", "bgr0"]
                ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", *codec, filename],
                                          stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                for frame in drawn():
                    ffmpeg.stdin.write(frame.tobytes())
                _, complaint = ffmpeg.communicate()
                if ffmpeg.returncode:
                    raise RuntimeError(f"ffmpeg could not write {filename}: {complaint.decode()[-500:]}")
        finally:
            plt.close(panels.fig)
        print(f"saved {len(self.times)} frames to {filename}")


def side_by_side(runs, filename=None, times=None, fps=10, only=None, slices=False, size=4.0):
    """Several runs in one picture, to compare them.  Each run is drawn as in its own movie (only, slices and size
    are as in save_gif), so give the runs styles that say which is which (a mix's "title").

    times = [t, ...]: a still panel with a row for each run and a column for each time.  It is returned (a PIL image,
    which a notebook shows) and also saved if there is a filename.
    No times: a movie with the runs next to each other, saved to filename (.png or .webp, lossless like save_movie).
    The runs must have kept the same frames."""
    from PIL import Image
    for run in runs[1:]:
        if len(run.times) != len(runs[0].times) or not np.allclose(run.times, runs[0].times):
            raise ValueError("side_by_side needs runs that kept the same frames (same dt, T and n_frames)")
    if times is not None:
        rows = [np.concatenate(run.pictures(times, only, slices, size), axis=1) for run in runs]
        picture = Image.fromarray(np.concatenate(rows, axis=0))
        if filename:
            picture.save(filename)
        return picture
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in (".png", ".webp"):
        raise ValueError("a side-by-side movie needs a filename ending in .png or .webp (or give times for a still panel)")
    each = [run.pictures(None, only, slices, size) for run in runs]
    images = [Image.fromarray(np.concatenate(tiles, axis=1)) for tiles in zip(*each)]
    options = {"lossless": True} if ext == ".webp" else {}
    images[0].save(filename, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0, **options)
    print(f"saved {len(images)} frames of {len(runs)} runs to {filename}")


def _array(field):
    """A field as a numpy array of floats, and a copy: what the pictures are made from.  The water notebooks' solver
    (paper.py) computes with PyTorch tensors, perhaps on a GPU: those are brought back to the processor here."""
    if hasattr(field, "detach"):                          # a tensor
        field = field.detach().cpu().numpy()
    return np.array(field, dtype=float)


def simulate(fields0, step, dt, T, n_frames=100, live_view=False, rescale_colors=False, style=None, slice_y=None):
    """Run from t = 0 to t = T with step(fields) -> fields, and return a Run.

    About n_frames frames are kept, evenly spaced; the first is t = 0 and the last is the final state, so the
    last GIF frame and run.plot() always show the same thing.  Frames are copies, so a step may work in place.
    The fields are arrays or PyTorch tensors, whichever step takes and gives; the frames kept are always arrays.
    style and slice_y say how the pictures are drawn (see Panels).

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
    view = LiveView(fields, 0.0, None, style, slice_y) if live_view else None

    start = perf_counter()
    for n in range(1, n_steps + 1):
        fields = step(fields)
        if n % keep_every == 0 or n == n_steps:
            times.append(n * dt)
            frame = {name: _array(fields[name]) for name in names}     # copies
            for name in names:
                kept[name].append(frame[name])
            seen = {name: (min(seen[name][0], lo), max(seen[name][1], hi))
                    for name, (lo, hi) in field_limits(frame).items()}
            if view and (len(times) % 5 == 0 or n == n_steps):         # redraw about every 5th kept frame
                view.update(frame, n * dt, None if rescale_colors else seen)
    elapsed = perf_counter() - start

    frames = {name: np.array(kept[name]) for name in names}
    return Run(np.array(times), frames, n_steps, elapsed, rescale_colors, style or {}, slice_y)
