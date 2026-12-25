"""Tests for helpers.py.  Run from anywhere: python tests/test_helpers.py"""
import os, sys, warnings, tempfile
import numpy as np, matplotlib
matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo root
import matplotlib.pyplot as plt
from helpers import make_grid, field_limits, Panels, simulate, plot_fields, PAPER, side_by_side

def add_one_in_place(f):                   # a careless step: modifies its input
    f["w"] += 1.0
    return f

def add_one(f):
    return {"w": f["w"] + 1.0}

def test_make_grid():
    x, h, X, Y = make_grid(5)
    assert np.allclose(x, [0, .25, .5, .75, 1]) and h == 0.25
    assert X.shape == (5, 5) and X[3, 1] == 0.75 and Y[3, 1] == 0.25

def test_frames_are_copies_even_if_step_works_in_place():
    run = simulate({"w": np.zeros((4, 4))}, add_one_in_place, dt=1.0, T=5.0, n_frames=100)
    assert list(run.times) == [0, 1, 2, 3, 4, 5]
    assert [fr[0, 0] for fr in run.frames["w"]] == [0, 1, 2, 3, 4, 5]

def test_final_state_is_last_frame_when_T_is_not_a_multiple_of_the_spacing():
    run = simulate({"w": np.zeros((4, 4))}, add_one, dt=2.0, T=1002.0, n_frames=100)
    assert run.times[0] == 0 and run.times[-1] == 1002.0 and run.n_steps == 501
    assert run.final["w"][0, 0] == 501 and run.frames["w"][-1][0, 0] == 501

def test_field_limits_and_run_clims():
    run = simulate({"w": np.zeros((4, 4))}, add_one, dt=1.0, T=10.0, n_frames=5)
    assert field_limits(run.frames) == {"w": (0.0, 10.0)}
    assert run.clims == {"w": (0.0, 10.0)}
    run2 = simulate({"w": np.zeros((4, 4))}, add_one, dt=1.0, T=10.0, n_frames=5, rescale_colors=True)
    assert run2.clims is None

def test_at_returns_nearest_kept_time():
    run = simulate({"w": np.zeros((4, 4))}, add_one, dt=2.0, T=1002.0, n_frames=100)
    fields, tk = run.at(999)
    assert tk == 1000.0 and fields["w"][0, 0] == 500

def test_panels_constant_field_with_slice_has_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = Panels({"u": np.ones((8, 8)), "v": np.zeros(64)}, t=3.0, slice_y=0.5)   # flat input works too
        p.show({"u": np.ones((8, 8)), "v": np.zeros(64)}, 4.0, clims={"u": (1.0, 1.0), "v": (0.0, 0.0)})
    assert len(p.fig.axes) >= 4                     # map + slice per field (plus colour bars)

def test_save_gif_writes_one_frame_per_kept_time():
    from PIL import Image
    x, h, X, Y = make_grid(16)
    run = simulate({"w": X * Y}, lambda f: {"w": 0.9 * f["w"]}, dt=1.0, T=6.0, n_frames=100, slice_y=0.5)
    path = os.path.join(tempfile.mkdtemp(), "t.gif")
    run.save_gif(path, fps=5)
    assert Image.open(path).n_frames == len(run.times) == 7

def test_plot_and_live_view_run():
    x, h, X, Y = make_grid(16)
    run = simulate({"u": X, "v": Y}, lambda f: {"u": 0.5 * f["u"], "v": f["v"] + 1}, dt=1.0, T=20.0,
                   n_frames=10, live_view=True, style={"u": {"cmap": "magma"}, "v": {"cmap": "viridis"}})
    run.plot(); run.plot(7.0); run.plot(7.0, rescale_colors=True)
    assert run.style == {"u": {"cmap": "magma"}, "v": {"cmap": "viridis"}} and run.elapsed >= 0

def test_plot_fields_before_a_run():
    x, h, X, Y = make_grid(16)
    plot_fields({"w": X * Y}, t=0, style={"w": {"cmap": "Blues"}}, slice_y=0.5)
    plot_fields({"w": X * Y}, clims={"w": (0.0, 2.0)})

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
    run.save_gif(path)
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
    run.plot(); run.plot(2.0, rescale_colors=True)
    path = os.path.join(tempfile.mkdtemp(), "t.gif")
    run.save_gif(path)
    assert Image.open(path).n_frames == len(run.times) == 5

def test_gif_can_show_just_one_panel_bigger():
    from PIL import Image
    fields, style, X, Y = dyed_paper()
    style["dyes"]["outline"] = ("w", 0.3)
    run = simulate(fields, lambda f: {k: 0.8 * v for k, v in f.items()}, dt=1.0, T=4.0, slice_y=0.1, style=style)
    path = os.path.join(tempfile.mkdtemp(), "t.gif")
    run.save_gif(path, only=["dyes"], slices=False, size=6)
    im = Image.open(path)
    assert im.n_frames == len(run.times) == 5
    assert im.size == (600, 600)                       # one square panel, 6 inches at 100 dpi, nothing else

def drawn_frames(run, **how):
    """Every kept frame as the pixels matplotlib draws for it, shape (frames, height, width, 3)."""
    panels = Panels({n: f[0] for n, f in run.frames.items()}, run.times[0], run.clims, run.style,
                    run.slice_y if how.get("slices", True) else None, how.get("only"), how.get("size", 4.0))
    out = []
    for k, t in enumerate(run.times):
        panels.show({n: f[k] for n, f in run.frames.items()}, t, run.clims)
        panels.fig.canvas.draw()
        out.append(np.asarray(panels.fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(panels.fig)
    return np.array(out)

def movie_run():
    fields, style, X, Y = dyed_paper()
    style["dyes"]["outline"] = ("w", 0.3)
    return simulate(fields, lambda f: {k: 0.8 * v for k, v in f.items()}, dt=1.0, T=4.0, slice_y=0.1, style=style)

def test_movies_keep_every_pixel_exactly_as_drawn():
    from PIL import Image
    run = movie_run()
    how = dict(only=["dyes"], slices=False, size=3)
    want = drawn_frames(run, **how)
    assert len(np.unique(want[0].reshape(-1, 3), axis=0)) > 256        # more colours than a GIF can hold
    for ext in (".png", ".webp"):
        path = os.path.join(tempfile.mkdtemp(), "t" + ext)
        run.save_movie(path, fps=5, **how)
        im = Image.open(path)
        assert im.n_frames == len(run.times) == 5, ext
        got = []
        for k in range(im.n_frames):
            im.seek(k); got.append(np.asarray(im.convert("RGB")))
        assert np.array_equal(np.array(got), want), ext
        if ext == ".png":
            assert im.info["duration"] == 200                           # 5 frames a second

def test_video_movies_are_lossless_too():
    import shutil, subprocess
    if not shutil.which("ffmpeg"):
        print("    (no ffmpeg here: skipped)"); return
    run = movie_run()
    want = drawn_frames(run, only=["dyes"], slices=False, size=3)
    for ext in (".mp4", ".mkv"):
        path = os.path.join(tempfile.mkdtemp(), "t" + ext)
        run.save_movie(path, only=["dyes"], slices=False, size=3)
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        assert np.array_equal(np.frombuffer(raw, np.uint8).reshape(want.shape), want), ext

def test_movie_format_must_be_one_it_can_write():
    try:
        movie_run().save_movie(os.path.join(tempfile.mkdtemp(), "t.avi"))
    except ValueError as e:
        assert ".png" in str(e) and ".avi" in str(e)
    else:
        raise AssertionError("an unknown movie format must be refused")

def test_a_mix_can_have_its_own_title():
    fields, style, X, Y = dyed_paper()
    style["dyes"]["title"] = "cyan binds"
    panels = Panels(fields, 3.0, None, style, only=["dyes"])
    assert panels.map_axes["dyes"].get_title() == "cyan binds, t = 3"
    plt.close(panels.fig)

def test_pictures_are_what_the_movie_shows():
    run = movie_run()
    how = dict(only=["dyes"], slices=False, size=3)
    assert np.array_equal(np.array(run.pictures(**how)), drawn_frames(run, **how))
    some = run.pictures(times=[0.0, 2.2, 4.0], **how)                  # the kept frames nearest those times
    assert np.array_equal(np.array(some), drawn_frames(run, **how)[[0, 2, 4]])

def test_side_by_side_panel_has_a_row_per_run_and_a_column_per_time():
    from PIL import Image
    a, b = movie_run(), movie_run()
    b.frames["c"] *= 0.0                                               # the second run has no cyan
    how = dict(only=["dyes"], slices=False, size=2)
    path = os.path.join(tempfile.mkdtemp(), "panel.png")
    picture = side_by_side([a, b], path, times=[0.0, 2.0, 4.0], **how)
    assert picture.size == (3 * 200, 2 * 200) and Image.open(path).size == picture.size
    got = np.asarray(picture)
    for row, run in enumerate((a, b)):
        for col, tile in enumerate(run.pictures(times=[0.0, 2.0, 4.0], **how)):
            assert np.array_equal(got[200 * row:200 * (row + 1), 200 * col:200 * (col + 1)], tile), (row, col)

def test_side_by_side_movie_shows_the_runs_next_to_each_other():
    from PIL import Image
    a, b = movie_run(), movie_run()
    b.frames["c"] *= 0.0
    how = dict(only=["dyes"], slices=False, size=2)
    path = os.path.join(tempfile.mkdtemp(), "both.png")
    side_by_side([a, b], path, fps=5, **how)
    im = Image.open(path)
    assert im.n_frames == len(a.times) and im.size == (400, 200) and im.info["duration"] == 200
    want = np.concatenate([np.array(a.pictures(**how)), np.array(b.pictures(**how))], axis=2)
    for k in range(im.n_frames):
        im.seek(k)
        assert np.array_equal(np.asarray(im.convert("RGB")), want[k]), k

def test_side_by_side_needs_runs_with_the_same_frames_and_a_file_for_a_movie():
    a = movie_run()
    fields, style, X, Y = dyed_paper()
    longer = simulate(fields, lambda f: f, dt=1.0, T=6.0, style=style)
    for call in (lambda: side_by_side([a, longer], os.path.join(tempfile.mkdtemp(), "x.png"), only=["dyes"]),
                 lambda: side_by_side([a, a], only=["dyes"]),
                 lambda: side_by_side([a, a], os.path.join(tempfile.mkdtemp(), "x.gif"), only=["dyes"])):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("should have been refused")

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

if __name__ == "__main__":
    import io, contextlib
    warnings.filterwarnings("ignore", "FigureCanvasAgg is non-interactive")
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            with contextlib.redirect_stdout(io.StringIO()):   # LiveView's display() prints reprs outside Jupyter
                t()
            print("PASS", t.__name__)
        except Exception as e:
            failed += 1; print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(failed > 0)
