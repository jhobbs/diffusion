"""Tests for helpers.py.  Run from anywhere: python tests/test_helpers.py"""
import os, sys, warnings, tempfile
import numpy as np, matplotlib
matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo root
from helpers import make_grid, field_limits, Panels, simulate, plot_fields, PAPER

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
