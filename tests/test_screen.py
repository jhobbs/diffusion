"""Tests for screen.py, the on-screen accuracy measures.  Run from anywhere: python tests/test_screen.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from screen import Picture, colour_errors, boundary_shift, edge_shift, compare, TARGETS
from diffusion import make_grid, Run

def two_dyes(N, x0):                                   # two dyes meeting at x = x0, on water that is a disc
    x, h, X, Y = make_grid(N)
    a = 0.5 / (1 + np.exp((X - x0) / 0.02))
    return [a, 0.5 - a]

def test_picture_is_white_paper_without_dye_and_the_dye_colour_at_full_strength():
    p = Picture(8, ["cyan", "magenta"], 40)
    assert np.all(p([np.zeros((8, 8))] * 2) == 255)
    assert np.all(p([np.ones((8, 8)), np.zeros((8, 8))]) == [0, 255, 255])
    assert p([np.zeros((8, 8))] * 2).shape == (40, 40, 3)
    p.close()

def test_colour_errors_of_known_pictures():
    white, black = np.full((10, 10, 3), 255, np.uint8), np.zeros((10, 10, 3), np.uint8)
    assert colour_errors(white, white) == (0, 0, 0)
    mean, top, rms = colour_errors(black, white)
    assert abs(mean - 100) < 1e-6 and abs(top - 100) < 1e-6 and rms == 255     # black against white: dE00 = 100
    one = white.copy(); one[..., 1] -= 1                                        # every green level one too low
    assert abs(colour_errors(one, white)[2] - np.sqrt(1 / 3)) < 1e-12 and 0 < colour_errors(one, white)[0] < 1

def test_boundary_shift_is_the_distance_the_boundary_moved_in_pixels():
    pixels = 500
    for N, N_ref in ((65, 65), (65, 129)):                                      # also across different grids
        mean, largest = boundary_shift(two_dyes(N, 0.5), two_dyes(N_ref, 0.5 + 0.004), pixels)
        print(f"    N = {N} against {N_ref}: moved 2 pixels, measured mean {mean:.3f}, largest {largest:.3f}")
        assert abs(mean - 2.0) < 0.1 and abs(largest - 2.0) < 0.2
    assert boundary_shift(two_dyes(65, 0.5), two_dyes(65, 0.5), pixels) == (0.0, 0.0)

def test_edge_shift_is_the_distance_the_wet_edge_moved_in_pixels():
    x, h, X, Y = make_grid(129)
    disc = lambda R: np.minimum(1.0, 1e-3 * np.exp((R - np.hypot(X - .5, Y - .5)) / 0.05))   # w = 0.001 at radius R
    mean, largest = edge_shift(disc(0.30), disc(0.31), 500)
    print(f"    moved 5 pixels, measured mean {mean:.3f}, largest {largest:.3f}")
    assert abs(mean - 5.0) < 0.15 and abs(largest - 5.0) < 0.3

def test_compare_is_zero_for_a_run_against_itself_and_sees_a_moved_boundary():
    N, pixels = 65, 300
    def run(x0):
        a, b = two_dyes(N, x0)
        frames = {"red": np.array([a, a]), "blue": np.array([b, b]), "w": np.array([a + b + 0 * a, a + b])}
        return Run(np.array([0.0, 1.0]), frames, 1, 0.0, False, {}, None)
    mix = {"red": ["red"], "blue": ["blue"]}
    same = compare(run(0.5), run(0.5), mix, pixels)
    assert same["frames"] == 2 and all(same[name] == 0 for name in TARGETS)
    moved = compare(run(0.5), run(0.51), mix, pixels)
    assert abs(moved["dye boundary shift, pixels"] - 3.0) < 0.15 and moved["mean dE00"] > 0 and moved["RMS RGB, levels"] > 0

def test_the_notebook_can_be_loaded_on_another_grid():
    from test_notebooks import load
    ns = load("three dyes.ipynb", N=24)
    assert ns["N"] == 24 and ns["fields0"]["w"].shape == (24, 24)

if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print("PASS", t.__name__)
        except Exception as e:
            failed += 1; print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(failed > 0)
