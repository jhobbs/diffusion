"""Tests of grids and the time loop: diffusion.make_grid, make_sheet, simulate and Run.  Run from anywhere: python tests/test_run.py"""
import sys
import numpy as np
from diffusion import field_limits, make_grid, make_sheet, simulate


def add_one_in_place(f):                   # a careless step: modifies its input
    f["w"] += 1.0
    return f


def add_one(f):
    return {"w": f["w"] + 1.0}


def test_make_grid():
    x, h, X, Y = make_grid(5)
    assert np.allclose(x, [0, .25, .5, .75, 1]) and h == 0.25
    assert X.shape == (5, 5) and X[3, 1] == 0.75 and Y[3, 1] == 0.25


def test_make_sheet_gives_a_grid_on_a_sheet_that_is_not_square():
    x, y, X, Y = make_sheet((3, 5), (0.02, 0.10))
    assert np.allclose(x, [0, 0.01, 0.02]) and np.allclose(y, [0, 0.025, 0.05, 0.075, 0.10])
    assert X.shape == Y.shape == (3, 5) and X[2, 1] == x[2] and Y[2, 1] == y[1]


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


def test_a_run_stops_early_when_stop_says_so_and_keeps_the_state_it_stopped_at():
    asked = []
    def stop(fields):
        asked.append(fields["w"][0, 0])
        return fields["w"][0, 0] >= 7
    run = simulate({"w": np.zeros((4, 4))}, add_one, dt=0.5, T=100.0, n_frames=50, stop=stop)     # keeps every 4th step
    assert asked == [1, 2, 3, 4, 5, 6, 7]                                         # asked after every step
    assert list(run.times) == [0, 2.0, 3.5] and run.n_steps == 7
    assert [fr[0, 0] for fr in run.frames["w"]] == [0, 4, 7] and run.final["w"][0, 0] == 7
    never = simulate({"w": np.zeros((4, 4))}, add_one, dt=0.5, T=3.0, stop=lambda fields: False)
    assert list(never.times) == [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] and never.n_steps == 6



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
