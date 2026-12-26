"""Tests of the three ways to draw a run: diffusion.frame, panel and movie.  Run from anywhere: python tests/test_render.py"""
import os, shutil, subprocess, sys, tempfile, warnings
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from diffusion import PAPER, Panels, field_limits, frame, make_grid, make_sheet, movie, panel, simulate

HOW = dict(only=["dyes"], slices=False, size=2)       # one square picture of 200 pixels a side


def a_run(cyan=1.0, T=4.0, **options):
    """Dyes that fade by a fifth a step, on damp paper."""
    x, h, X, Y = make_grid(16)
    fields = {"w": X, "c": cyan * (X < 0.5) * (Y < 0.5), "y": 1.0 * (X < 0.5) * (Y < 0.25)}
    style = {"dyes": {"mix": {"cyan": ["c"], "yellow": ["y"]}, "outline": ("w", 0.3)}}
    return simulate(fields, lambda f: {k: 0.8 * v for k, v in f.items()}, 1.0, T, slice_y=0.1, style=style, **options)


def file(ext):
    return os.path.join(tempfile.mkdtemp(), "t" + ext)


def frames_of(path):
    im, out = Image.open(path), []
    for k in range(im.n_frames):
        im.seek(k); out.append(np.asarray(im.convert("RGB")))
    return np.array(out)


def refused(call, *words):
    try:
        call()
    except ValueError as e:
        assert all(word in str(e) for word in words), e
    else:
        raise AssertionError("should have been refused")


def test_frame_is_the_last_state_or_the_kept_one_nearest_a_time():
    run = a_run()
    assert frame(run, **HOW).size == (200, 200)
    assert np.array_equal(frame(run, **HOW), frame(run, 4.0, **HOW)) and not np.array_equal(frame(run, **HOW), frame(run, 0, **HOW))
    assert np.array_equal(frame(run, 2.2, **HOW), frame(run, 2.0, **HOW))
    path = file(".png")
    assert np.array_equal(frame(run, 1.0, path, **HOW), np.asarray(Image.open(path).convert("RGB")))


def test_frame_draws_plain_fields_before_there_is_a_run():
    x, h, X, Y = make_grid(16)
    assert frame({"w": X * Y}, size=2, slices=False).size == (225, 200)                     # a map and its colour bar
    assert frame({"w": X * Y}, size=2, slice_y=0.5).size[0] > 400                           # and its slice
    assert not np.array_equal(frame({"w": X}, size=2), frame({"w": X}, size=2, clims={"w": (0.0, 2.0)}))
    x, y, X, Y = make_sheet((5, 21), (2.0, 10.0))
    tall = frame({"w": X + Y}, sides=(2.0, 10.0), size=5)
    assert tall.size[1] == 500 and tall.size[0] < 400                                       # a strip is drawn as a strip


def test_plain_fields_are_drawn_on_their_own_scale_unless_given_one():
    x, h, X, Y = make_grid(16)
    style = {"dyes": {"mix": {"cyan": ["c"]}}}
    faint = lambda **how: np.asarray(frame({"c": 0.25 + 0 * X}, size=2, style=style, slices=False, **how))[100, 100].tolist()
    assert faint() == [0, 255, 255]                                                         # the most there is: full strength
    assert faint(rescale_colors=False) == faint(clims={"c": (0.0, 1.0)}) == [191, 255, 255]     # a quarter of it


def test_frame_is_what_panels_draws():
    run = a_run()                                                                           # drawn here by hand, without frame's own code
    state = lambda k: {name: frames[k] for name, frames in run.frames.items()}
    panels = Panels(state(0), 0.0, run.clims, run.style, None, ["dyes"], 2)
    panels.fig.canvas.draw(); panels.fig.canvas.draw(); panels.fig.set_layout_engine("none")
    panels.show(state(3), 3.0, run.clims); panels.fig.canvas.draw()
    assert np.array_equal(np.asarray(panels.fig.canvas.buffer_rgba())[..., :3], frame(run, 3.0, **HOW))
    plt.close(panels.fig)


def test_colours_are_the_whole_runs_unless_asked_otherwise():
    x, h, X, Y = make_grid(16)
    run = simulate({"w": X}, lambda f: {"w": 0.5 * f["w"]}, 1.0, 3.0, style={"w": {"cmap": "gray"}})
    middle = lambda t, **how: int(np.asarray(frame(run, t, size=2, **how))[100, 96].astype(int).sum())     # a point inside the map, 0 to 765
    assert middle(0) > 200 and middle(3) < 60                                               # an eighth of the water: nearly black
    assert middle(3, rescale_colors=True) > 200                                             # on its own scale: as light as at the start


def test_panel_has_a_row_per_run_and_a_column_per_time():
    a, b, times = a_run(), a_run(cyan=0.0), [0.0, 2.0, 4.0]
    path = file(".png")
    picture = np.asarray(panel([a, b], times, path, **HOW))
    assert picture.shape == (400, 600, 3) and np.array_equal(picture, np.asarray(Image.open(path).convert("RGB")))
    for row, run in enumerate((a, b)):
        for col, t in enumerate(times):
            assert np.array_equal(picture[200 * row:200 * (row + 1), 200 * col:200 * (col + 1)], frame(run, t, **HOW)), (row, col)
    assert panel(a, times, **HOW).size == (600, 200)                                        # one run: one row


def test_movie_keeps_every_pixel_as_drawn_and_shows_runs_next_to_each_other():
    a, b = a_run(), a_run(cyan=0.0)
    for ext in (".png", ".webp"):
        for runs in (a, [a, b]):
            path = file(ext)
            movie(runs, path, fps=5, **HOW)
            want = np.array([np.asarray(frame(runs, t, **HOW)) for t in a.times])
            assert want.shape == (5, 200, 200 if runs is a else 400, 3) and np.array_equal(frames_of(path), want), ext
            assert ext != ".png" or Image.open(path).info["duration"] == 200                # 5 frames a second


def test_videos_are_lossless_too():
    if not shutil.which("ffmpeg"):
        print("    (no ffmpeg here: skipped)"); return
    runs = [a_run(), a_run(cyan=0.0)]
    want = np.array([np.asarray(frame(runs, t, **HOW)) for t in runs[0].times])
    for ext in (".mp4", ".mkv"):
        path = file(ext)
        movie(runs, path, **HOW)
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        assert np.array_equal(np.frombuffer(raw, np.uint8).reshape(want.shape), want), ext


def test_gifs_have_a_frame_per_kept_time():
    run = a_run()
    path = file(".gif")
    movie(run, path, fps=5, **HOW)
    im = Image.open(path)
    assert im.n_frames == len(run.times) == 5 and im.size == (200, 200) and im.info["duration"] == 200


def test_what_cannot_be_drawn_is_refused():
    run = a_run()
    refused(lambda: movie(run, file(".avi")), ".avi", ".png")
    refused(lambda: movie([run, a_run(T=6.0)], file(".png")), "same frames")
    refused(lambda: panel([], [0.0]), "run")
    refused(lambda: frame(run, only=["paper"]), "paper", "dyes")


# ---- the panels every picture is made of ----

def test_panels_constant_field_with_slice_has_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = Panels({"u": np.ones((8, 8)), "v": np.zeros(64)}, t=3.0, slice_y=0.5)   # flat input works too
        p.show({"u": np.ones((8, 8)), "v": np.zeros(64)}, 4.0, clims={"u": (1.0, 1.0), "v": (0.0, 0.0)})
    assert len(p.fig.axes) >= 4                     # map + slice per field (plus colour bars)


def test_live_view_draws_while_it_runs():
    x, h, X, Y = make_grid(16)
    run = simulate({"u": X, "v": Y}, lambda f: {"u": 0.5 * f["u"], "v": f["v"] + 1}, dt=1.0, T=20.0,
                   n_frames=10, live_view=True, style={"u": {"cmap": "magma"}, "v": {"cmap": "viridis"}})
    assert run.style == {"u": {"cmap": "magma"}, "v": {"cmap": "viridis"}} and run.elapsed >= 0


def test_style_gamma_gives_a_power_colour_scale():
    from matplotlib.colors import PowerNorm
    x, h, X, Y = make_grid(16)
    p = Panels({"w": X, "u": Y}, style={"w": {"gamma": 0.5, "cmap": PAPER}})
    assert isinstance(p.maps["w"].norm, PowerNorm) and p.maps["w"].norm.gamma == 0.5
    assert not isinstance(p.maps["u"].norm, PowerNorm)           # unstyled fields stay linear
    assert p.maps["w"].get_cmap() is PAPER and PAPER(0.0)[:3] == (1.0, 1.0, 1.0)   # dry paper is pure white


def test_style_edge_line_follows_the_field():
    x, h, X, Y = make_grid(16)
    p = Panels({"w": X}, style={"w": {"edge": 0.5}}, clims={"w": (0.0, 1.0)})
    assert p.edges["w"] is not None
    seg = np.concatenate(p.edges["w"].allsegs[0])
    assert np.allclose(seg[:, 0], 0.5)                              # the line is at x = 0.5, where w = X = 0.5
    p.show({"w": 0.25 * X}, 1.0, clims={"w": (0.0, 1.0)})          # max 0.25: below the level, so no line
    assert p.edges["w"] is None
    p.show({"w": X}, 2.0)
    assert len(p.map_axes["w"].collections) == 1                    # old lines are removed, not piled up


def test_style_constant_field_with_gamma_and_edge_has_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = Panels({"w": np.zeros((8, 8))}, style={"w": {"gamma": 0.5, "edge": 1e-3}}, slice_y=0.5)
        p.show({"w": np.ones((8, 8))}, 1.0, clims={"w": (1.0, 1.0)})


def test_gif_with_style_redraws_the_edge_every_frame():
    from PIL import Image
    x, h, X, Y = make_grid(16)
    run = simulate({"w": X}, lambda f: {"w": 0.8 * f["w"]}, dt=1.0, T=4.0, slice_y=0.5,
                   style={"w": {"cmap": PAPER, "gamma": 0.5, "edge": 0.3}})
    path = os.path.join(tempfile.mkdtemp(), "t.gif")
    movie(run, path)
    assert Image.open(path).n_frames == len(run.times) == 5


def dyed_paper(N=16):
    x, h, X, Y = make_grid(N)
    cyan = np.where(X < 0.5, 1.0, 0.0) * np.where(Y < 0.5, 1.0, 0.0)       # bottom-left quarter, full strength
    yellow = np.where(X < 0.5, 1.0, 0.0) * np.where(Y < 0.25, 1.0, 0.0)    # overlaps cyan in the bottom strip
    fields = {"w": 0.5 + 0 * X, "c": 0.5 * cyan, "c bound": 0.5 * cyan, "y": yellow, "y bound": 0 * X}
    style = {"dyes": {"mix": {"cyan": ["c", "c bound"], "yellow": ["y", "y bound"]}},
             "w": {"cmap": PAPER}}
    return fields, style, X, Y


def test_mix_draws_the_dyes_as_one_picture_of_the_paper():
    fields, style, X, Y = dyed_paper()
    p = Panels(fields, style=style, slice_y=0.1)
    assert list(p.maps) == ["w", "dyes"]                     # the mixed fields get no panels of their own
    rgb = np.asarray(p.maps["dyes"].get_array()).transpose(1, 0, 2)     # back to [i, j] = (x_i, y_j)
    white = (X > 0.5)
    assert np.allclose(rgb[white], 1.0)                                 # no dye: white paper
    only_cyan = (X < 0.5) & (Y > 0.25) & (Y < 0.5)                      # dissolved 0.5 + bound 0.5 = full strength
    assert np.allclose(rgb[only_cyan], [0.0, 1.0, 1.0])
    both = (X < 0.5) & (Y < 0.25)
    assert np.allclose(rgb[both], [0.0, 1.0, 0.0])                      # cyan over yellow: green, like inks
    assert len(p.lines["dyes"]) == 2                                    # one slice line per dye
    assert p.maps["dyes"].get_interpolation() == "bilinear"            # smooth like paper, not blocks of grid cells
    assert p.maps["w"].get_interpolation() != "bilinear"               # the field maps keep showing the grid


def test_mix_scale_gamma_and_rescale():
    fields, style, X, Y = dyed_paper()
    fields = {k: 0.25 * v if k != "w" else v for k, v in fields.items()}  # a quarter strength
    style["dyes"].update(gamma=0.5)
    p = Panels(fields, style=style, clims=field_limits(fields))
    rgb = np.asarray(p.maps["dyes"].get_array()).transpose(1, 0, 2)
    only_cyan = (X < 0.5) & (Y > 0.25) & (Y < 0.5)
    assert np.allclose(rgb[only_cyan], [1 - 0.25**0.5, 1.0, 1.0])       # scale 1 (default), square-root stretch
    p.show(fields, 1.0, None)                                           # rescale_colors: this picture's own maximum
    rgb = np.asarray(p.maps["dyes"].get_array()).transpose(1, 0, 2)
    assert np.allclose(rgb[only_cyan], [0.0, 1.0, 1.0])


def on_screen(light):
    """The standard (sRGB) curve from an amount of light, 0 to 1, to the number a screen takes for it."""
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)


def test_mix_can_draw_dyes_by_the_light_they_absorb():
    fields, style, X, Y = dyed_paper()                                  # an amount of 1 of each dye where it is
    style["dyes"].update(absorbs=True, labels={"cyan": "the blue dye"})
    p = Panels(fields, style=style, slice_y=0.1, clims=field_limits(fields))
    picture = lambda: np.asarray(p.maps["dyes"].get_array()).transpose(1, 0, 2)
    only_cyan, both = (X < 0.5) & (Y > 0.25) & (Y < 0.5), (X < 0.5) & (Y < 0.25)
    tenth = float(on_screen(0.1))
    assert np.allclose(picture()[X > 0.5], 1.0)                         # no dye: white paper
    assert np.allclose(picture()[only_cyan], [tenth, 1.0, 1.0])         # 1 of cyan lets a tenth of the red light through
    assert np.allclose(picture()[both], [tenth, 1.0, tenth])            # and yellow over it a tenth of the blue
    assert 0.3 < tenth < 0.4                                            # (a tenth of the light is not a tenth of the number)
    assert [line.get_label() for line in p.lines["dyes"]] == ["the blue dye", "yellow"]
    double = {k: 2 * v if k != "w" else v for k, v in fields.items()}
    for clims in (field_limits(double), None):                          # twice the dye: a hundredth of the light,
        p.show(double, 1.0, clims)                                      #   whether or not the colours are rescaled
        assert np.allclose(picture()[only_cyan], [float(on_screen(0.01)), 1.0, 1.0])


def test_equal_absorbances_of_cyan_magenta_and_yellow_make_grey_and_plenty_makes_black():
    N = 8
    x, h, X, Y = make_grid(N)
    for amount, darkest in ((0.3, 1.0), (1.5, 0.21), (4.0, 0.002)):
        fields = {name: amount + 0 * X for name in ("b", "r", "y")}
        style = {"ink": {"mix": {"cyan": ["b"], "magenta": ["r"], "yellow": ["y"]}, "absorbs": True}}
        rgb = np.asarray(Panels(fields, style=style).maps["ink"].get_array())
        assert np.allclose(rgb, rgb[0, 0, 0]) and rgb.max() < darkest, amount       # the same in red, green and blue


def test_mix_outline_follows_another_field():
    fields, style, X, Y = dyed_paper()
    style["dyes"]["outline"] = ("w", 0.5)
    fields["w"] = X
    p = Panels(fields, style=style)
    seg = np.concatenate(p.outlines["dyes"].allsegs[0])
    assert np.allclose(seg[:, 0], 0.5)                                  # drawn where w = X = 0.5
    p.show({**fields, "w": 0.25 * X}, 1.0)
    assert p.outlines["dyes"] is None                                   # w no longer crosses 0.5: no line
    p.show(fields, 2.0)
    assert len(p.map_axes["dyes"].collections) == 1                     # old lines removed


def test_mix_missing_field_is_an_error():
    fields, style, X, Y = dyed_paper()
    del fields["y bound"]
    try:
        Panels(fields, style=style)
    except ValueError as e:
        assert "y bound" in str(e)
    else:
        raise AssertionError("a mix naming a field that isn't there must say so")


def test_gif_and_plot_with_a_mix():
    from PIL import Image
    fields, style, X, Y = dyed_paper()
    style["dyes"]["outline"] = ("w", 0.3)
    run = simulate(fields, lambda f: {k: 0.8 * v for k, v in f.items()}, dt=1.0, T=4.0, slice_y=0.1, style=style)
    frame(run); frame(run, 2.0, rescale_colors=True)
    path = os.path.join(tempfile.mkdtemp(), "t.gif")
    movie(run, path)
    assert Image.open(path).n_frames == len(run.times) == 5


def test_a_mix_can_have_its_own_title():
    fields, style, X, Y = dyed_paper()
    style["dyes"]["title"] = "cyan binds"
    panels = Panels(fields, 3.0, None, style, only=["dyes"])
    assert panels.map_axes["dyes"].get_title() == "cyan binds, t = 3"
    plt.close(panels.fig)


def test_panels_only_draws_the_named_panels():
    fields, style, X, Y = dyed_paper()
    p = Panels(fields, style=style, slice_y=0.1, only=["w"])
    assert list(p.maps) == ["w"] and list(p.lines) == ["w"]
    try:
        Panels(fields, style=style, only=["paper"])
    except ValueError as e:
        assert "paper" in str(e) and "dyes" in str(e)
    else:
        raise AssertionError("an unknown panel name must say what the panels are")


def strip_fields(N=(5, 21), sides=(2.0, 10.0)):
    x, y, X, Y = make_sheet(N, sides)
    return x, y, {"w": X + 10 * Y, "ink": np.exp(-((X - 1)**2 + (Y - 4)**2)), "ink bound": 0.5 * np.exp(-((X - 1)**2 + (Y - 6)**2))}


STRIP_STYLE = {"dyes": {"mix": {"cyan": ["ink", "ink bound"]}, "outline": ("w", 50.0), "marks": {2.0: "0.6", 1.0: "tab:blue"}},
               "w": {"edge": 50.0, "marks": {2.0: "0.6"}}}


def test_pictures_of_a_sheet_that_is_not_square_have_its_shape_and_its_axes():
    x, y, fields = strip_fields()
    panels = Panels(fields, style=STRIP_STYLE, sides=(2.0, 10.0), size=5.0)
    try:
        assert panels.names == ["w", "dyes"]
        for name in panels.names:
            assert list(panels.maps[name].get_extent()) == [0, 2, 0, 10]
            assert panels.maps[name].get_array().shape[:2] == (21, 5)             # rows up the strip, columns across it
            assert panels.map_axes[name].get_aspect() == 1.0                       # a cm across is a cm up
        assert np.array_equal(np.asarray(panels.maps["w"].get_array()), fields["w"].T)
        assert np.allclose(panels.x, x) and np.allclose(panels.y, y)
        assert panels.edges["w"] is not None and panels.outlines["dyes"] is not None    # the level lines are drawn on such a grid too
        width, height = panels.fig.get_size_inches()
        assert height == 5.0 and width < 1.5 * height                              # two narrow maps, not two squares
    finally:
        plt.close(panels.fig)


def test_a_slice_along_x_stands_upright_next_to_the_map():
    x, y, fields = strip_fields()
    panels = Panels(fields, t=3.0, style=STRIP_STYLE, sides=(2.0, 10.0), slice_x=1.4)
    try:
        assert panels.i == 3 and x[3] == 1.5 and panels.j is None                 # the grid line nearest x = 1.4
        line, lax = panels.lines["w"], panels.line_axes["w"]
        assert np.array_equal(line.get_xdata(), fields["w"][3, :]) and np.array_equal(line.get_ydata(), y)   # the field across, y up
        assert lax.get_ylim() == (0, 10) and lax.get_ylabel() == "$y$"
        lo, hi = fields["w"].min(), fields["w"].max()
        assert lax.get_xlim()[0] < lo and lax.get_xlim()[1] > hi
        assert lax.get_title() == "$w(1.5, y, t=3)$"
        ink_line, = panels.lines["dyes"]
        assert np.allclose(ink_line.get_xdata(), (fields["ink"] + fields["ink bound"])[3, :])
        assert panels.line_axes["dyes"].get_title() == "dye along x = 1.5, t = 3"
        other = {name: 2 * f for name, f in fields.items()}
        panels.show(other, 4.0, {"w": (0.0, 300.0)})
        assert np.array_equal(line.get_xdata(), other["w"][3, :]) and np.array_equal(line.get_ydata(), y)
        assert lax.get_xlim() == (-15.0, 315.0) and lax.get_ylim() == (0, 10)
        assert np.allclose(ink_line.get_xdata(), 2 * (fields["ink"] + fields["ink bound"])[3, :])
    finally:
        plt.close(panels.fig)


def test_a_slice_along_y_works_on_a_sheet_that_is_not_square():
    x, y, fields = strip_fields()
    panels = Panels(fields, style=STRIP_STYLE, sides=(2.0, 10.0), slice_y=4.1)
    try:
        assert panels.j == 8 and y[8] == 4.0 and panels.i is None
        line = panels.lines["w"]
        assert np.array_equal(line.get_xdata(), x) and np.array_equal(line.get_ydata(), fields["w"][:, 8])
        assert panels.line_axes["w"].get_xlim() == (0, 2) and panels.line_axes["w"].get_title() == "$w(x, 4, t=0)$"
    finally:
        plt.close(panels.fig)


def test_slices_along_both_x_and_y_are_refused():
    x, y, fields = strip_fields()
    try:
        Panels(fields, sides=(2.0, 10.0), slice_x=1.0, slice_y=4.0)
    except ValueError as e:
        assert "slice_x" in str(e) and "slice_y" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_marks_are_lines_across_the_map_at_their_heights():
    x, y, fields = strip_fields()
    panels = Panels(fields, style=STRIP_STYLE, sides=(2.0, 10.0))
    try:
        across = lambda ax: sorted(float(l.get_ydata()[0]) for l in ax.lines if len(set(l.get_ydata())) == 1)
        assert across(panels.map_axes["dyes"]) == [1.0, 2.0] and across(panels.map_axes["w"]) == [2.0]
    finally:
        plt.close(panels.fig)


def test_a_square_sheet_is_drawn_as_before():
    fields = {"w": np.arange(16.0).reshape(4, 4), "flat": np.arange(16.0)}        # a grid, and one flattened
    panels = Panels(fields, slice_y=0.5, size=4.0)
    try:
        assert tuple(panels.fig.get_size_inches()) == (4.0 * 4 * 1.125, 4.0)
        assert all(list(panels.maps[name].get_extent()) == [0, 1, 0, 1] for name in fields)
        assert np.array_equal(np.asarray(panels.maps["flat"].get_array()), fields["w"].T)
        assert np.array_equal(panels.lines["w"].get_ydata(), fields["w"][:, panels.j])
    finally:
        plt.close(panels.fig)


def test_a_run_on_a_sheet_that_is_not_square_draws_itself_that_way():
    x, y, fields = strip_fields()
    grow = lambda f: {name: 1.1 * a for name, a in f.items()}
    run = simulate(fields, grow, 1.0, 3.0, style=STRIP_STYLE, sides=(2.0, 10.0), slice_x=1.0, size=5.0)
    assert run.frames["w"].shape == (4, 5, 21)
    first, last = frame(run, 0, only=["dyes"]), frame(run, only=["dyes"])
    assert first.size == (500, 500)                                                # 5 inches high: the map (0.4) and its slice (0.6)
    assert not np.array_equal(first, last)
    assert frame(run, 3.0, only=["dyes"], slices=False, size=4.0).size == (160, 400)
    with tempfile.TemporaryDirectory() as folder:
        name = os.path.join(folder, "strip.png")
        movie(run, name, only=["dyes"])
        from PIL import Image
        saved = Image.open(name)
        assert saved.n_frames == 4 and saved.size == (500, 500)
    assert frame(fields, style=STRIP_STYLE, sides=(2.0, 10.0), slice_x=1.0, size=5.0).size[1] == 500
    plt.close("all")


if __name__ == "__main__":
    import contextlib, io
    warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                t()
            print("PASS", t.__name__)
        except Exception as e:
            failed += 1; print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(failed > 0)
