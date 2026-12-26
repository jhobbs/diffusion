"""The equation jump (experiments/equation_jump/): a network for constant D that is trained on the equation alone and gives
the field a time tau = D t / side^2 after any starting field, in one evaluation.  Everything is checked from outside:
against the solver, against exact solutions, and for what must hold whatever the network has learned.
Run from anywhere: .venv/bin/python tests/test_equation_jump.py"""
import math, os, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from diffusion import cell_areas, make_grid, make_stepper
from equation_jump import physics

N = 33
x, h, X, Y = make_grid(N)
X, Y = torch.as_tensor(X), torch.as_tensor(Y)
mode = torch.cos(math.pi * X) * torch.cos(2 * math.pi * Y)
RATE = 4 / h**2 * (math.sin(math.pi * h / 2)**2 + math.sin(math.pi * h)**2)     # the grid's own decay rate of this pattern
START = (0.5 + 0.3 * mode).expand(3, N, N)


# --- the equation on the grid ---------------------------------------------------------------------------------------

def fading(c):
    """A jump that is exact on the grid for c = 1, and too slow for c < 1."""
    return lambda w0, tau: 0.5 + (w0 - 0.5) * torch.exp(-c * RATE * tau)[:, None, None]


def test_the_laplacian_is_the_solvers_and_lets_nothing_through_the_walls():
    w, tau = START[:1], 1e-7
    rate = (make_stepper(N, tau, lambda w: 1 + 0 * w)({"w": w[0]})["w"] - w[0]) / tau
    assert (physics.laplacian(w)[0] - rate).abs().max() < 1e-3 * rate.abs().max()
    assert torch.allclose(physics.laplacian(w), -RATE * (w - 0.5), rtol=1e-10, atol=1e-9)
    noise = torch.rand((2, N, N), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    assert (cell_areas(N) * physics.laplacian(noise)).sum(dim=(1, 2)).abs().max() < 1e-9


def test_the_time_scale_runs_from_0_to_1_and_back():
    tau = torch.tensor([0.0, 1e-6, 0.003, 0.05], dtype=torch.float64)
    s = physics.place(tau, N)
    assert s[0] == 0 and abs(float(s[-1]) - 1) < 1e-12 and (s[1:] > s[:-1]).all()
    assert torch.allclose(physics.time_at(s, N), tau, rtol=1e-12, atol=1e-18)


def test_the_residual_is_zero_for_an_exact_jump_and_known_for_a_slow_one():
    tau = torch.tensor([0.0, 0.003, 0.05], dtype=torch.float64)
    w, scaled = physics.residual(fading(1.0), START, tau)
    assert scaled.abs().max() < 1e-10 and torch.allclose(w[0], START[0], rtol=0, atol=1e-15)
    w, scaled = physics.residual(fading(0.9), START, tau)
    assert torch.allclose(scaled, (tau + h**2)[:, None, None] * 0.1 * RATE * (w - 0.5), rtol=1e-9, atol=1e-12)


def test_the_bound_is_above_the_true_error_and_not_far_above():
    tau = torch.tensor([0.005, 0.02, 0.05], dtype=torch.float64)
    error = physics.rms(fading(0.9)(START, tau) - fading(1.0)(START, tau))
    bound = physics.bound(fading(0.9), START, tau, steps=64)
    assert (error <= bound).all() and (bound < 5 * error).all()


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
