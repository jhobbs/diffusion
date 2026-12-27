"""The equation jump (experiments/equation_jump/): a network for constant D that is trained on the equation alone and gives
the field a time tau = D t / side^2 after any starting field, in one evaluation.  Everything is checked from outside:
against the solver, against exact solutions, and for what must hold whatever the network has learned.
Run from anywhere: .venv/bin/python tests/test_equation_jump.py"""
import math, os, resource, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from diffusion import cell_areas, make_grid, make_stepper
from equation_jump import fields, model, physics, score, train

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


def test_a_small_step_in_time_gives_nearly_the_same_residual_as_the_exact_derivative():
    tau = torch.tensor([0.0, 0.003, 0.05], dtype=torch.float64)
    w, scaled = physics.residual(fading(0.9), START, tau)
    near_w, near = physics.residual(fading(0.9), START, tau, step=5e-4)
    assert (near - scaled).abs().max() < 1e-3 * scaled.abs().max() and (near_w - w).abs().max() < 1e-6
    assert physics.residual(fading(1.0), START, tau, step=5e-4)[1].abs().max() < 1e-3 * scaled.abs().max()


def test_the_bound_is_above_the_true_error_and_not_far_above():
    tau = torch.tensor([0.005, 0.02, 0.05], dtype=torch.float64)
    error = physics.rms(fading(0.9)(START, tau) - fading(1.0)(START, tau))
    bound = physics.bound(fading(0.9), START, tau, steps=64)
    assert (error <= bound).all() and (bound < 5 * error).all()
    # the residual of this jump is known, and so is its sum over time
    known = 0.1 / 0.9 * physics.rms(START - 0.5) * (1 - torch.exp(-0.9 * RATE * tau))
    assert torch.allclose(physics.bound(fading(0.9), START, tau, steps=256), known, rtol=1e-4, atol=0)
    assert torch.allclose(bound, known, rtol=2e-3, atol=0) and torch.allclose(physics.bound(fading(0.9), START, tau), known, rtol=2e-2, atol=0)


# --- the network ------------------------------------------------------------------------------------------------------

def fresh():
    return model.EquationJump.fresh(width=8, N=N, seed=0).to(dtype=torch.float64)


FIELDS = torch.rand((4, N, N), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
water = lambda w: (cell_areas(N) * w).sum(dim=(1, 2))


def test_no_time_gives_the_start_exactly():
    assert torch.equal(fresh()(FIELDS, 0.0), FIELDS)


def test_an_untrained_network_already_moves_water_and_keeps_all_of_it():
    tau = torch.tensor([1e-9, 0.0005, 0.005, 0.05])
    out = fresh()(FIELDS, tau)
    assert torch.isfinite(out).all()
    assert (out[0] - FIELDS[0]).abs().max() < 1e-3 and (out[1:] - FIELDS[1:]).abs().max() > 1e-6
    assert (water(out) / water(FIELDS) - 1).abs().max() < 1e-12


def test_an_untrained_network_already_levels_the_sheet_at_long_times():
    out = fresh()(FIELDS, 0.05)
    level = water(FIELDS)[:, None, None]                 # (the unit square: the water is the mean level)
    assert (out - level).abs().max() < 0.5 * (FIELDS - level).abs().max()


def test_the_answer_is_linear_in_the_start_and_an_even_sheet_stays_as_it_is():
    op, (a, b) = fresh(), (FIELDS[:1], FIELDS[1:2])
    assert (op(0.3 * a - 2 * b + 0.7, 0.01) - (0.3 * op(a, 0.01) - 2 * op(b, 0.01) + 0.7)).abs().max() < 1e-12
    for tau in (0.0005, 0.05):
        assert (op(torch.full((N, N), 0.7, dtype=torch.float64), tau) - 0.7).abs().max() < 1e-14


def test_turning_or_flipping_the_sheet_turns_or_flips_the_answer():
    op = fresh()
    for change in (lambda w: w.flip(1), lambda w: w.flip(2), lambda w: w.transpose(1, 2)):
        assert (op(change(FIELDS), 0.01) - change(op(FIELDS, 0.01))).abs().max() < 1e-12


def test_one_field_or_many_and_one_time_or_one_each():
    op = fresh()
    many = op(FIELDS, 0.01)
    assert many.shape == (4, N, N) and op(FIELDS[0], 0.01).shape == (N, N)
    assert torch.allclose(op(FIELDS[0], 0.01), many[0], rtol=0, atol=1e-12)
    assert torch.allclose(op(FIELDS.numpy(), [0.01] * 4), many, rtol=0, atol=1e-12)


def test_what_it_was_not_made_for_is_refused():
    op, bad = fresh(), FIELDS.clone()
    bad[0, 0, 0] = float("nan")
    for w, tau in ((torch.zeros(N + 1, N + 1), 0.01), (bad, 0.01), (FIELDS, -0.01), (FIELDS, 0.06),
                   (FIELDS, float("nan")), (FIELDS, [0.01] * 3)):
        try:
            op(w, tau)
        except ValueError:
            continue
        raise AssertionError(f"not refused: field {tuple(w.shape)}, tau {tau}")
    try:
        model.EquationJump.fresh(width=8, N=17)
    except ValueError:
        pass
    else:
        raise AssertionError("a grid the network cannot halve must be refused")


def test_saved_weights_give_the_same_answers():
    op = fresh()
    path = os.path.join(tempfile.mkdtemp(), "w.pt")
    op.save(path)
    again = model.EquationJump.load(path).to(dtype=torch.float64)
    assert again.N == N and torch.equal(again(FIELDS, 0.02), op(FIELDS, 0.02))


def test_its_own_bound_and_the_time_for_a_real_sheet():
    b = fresh().bound(FIELDS, torch.full((4,), 0.01, dtype=torch.float64))
    assert b.shape == (4,) and torch.isfinite(b).all() and (b > 0).all()
    assert abs(model.tau_of(D=1e-7, t=600.0, sheet=0.05) - 0.024) < 1e-15


# --- starting fields and training -------------------------------------------------------------------------------------

def test_starting_fields_are_valid_and_reproducible_on_any_grid():
    kinds = set()
    for seed in range(40):
        w, kind = fields.random_field(seed, N); kinds.add(kind)
        assert w.shape == (N, N) and w.dtype == torch.float64 and 0 <= float(w.min()) and float(w.max()) <= 1
        assert float(water(w[None])) > 0.002 and torch.equal(w, fields.random_field(seed, N)[0])
    assert kinds == {"drops", "shapes", "noise"} and fields.random_field(0, 129)[0].shape == (129, 129)


def test_a_short_training_run_lowers_the_residual_and_keeps_its_best_weights():
    out = tempfile.mkdtemp()
    r = train.train("tiny", steps=60, width=8, batch=8, N=N, device="cpu", out_dir=out)
    assert math.isfinite(r["last_loss"]) and r["last_loss"] < r["first_loss"]
    op = model.EquationJump.load(r["best_path"])
    assert op.N == N and abs(train.validation(op) / r["best_val"] - 1) < 1e-4
    assert os.path.exists(os.path.join(out, "tiny", "log.txt"))


# --- scoring against exact solutions ----------------------------------------------------------------------------------

def test_the_scored_cases_are_the_agreed_ones_and_start_from_their_exact_solutions():
    cs = score.cases(129)
    count = lambda family: sum(c.family == family for c in cs)
    assert [count(f) for f in ("gaussian", "cosine", "sums", "flat")] == [12, 20, 40, 3]
    for c in cs:
        assert c.start.shape == c.answer.shape == (129, 129) and 0 < c.tau <= 0.05
        assert 0 <= float(c.start.min()) and float(c.start.max()) <= 1
    assert max(float(c.start.max()) for c in cs if c.family == "gaussian") > 0.99


def test_the_solver_meets_the_targets_so_they_can_be_met():
    rows = score.score(score.solver_jump)
    v = score.verdict(rows)
    print(f"    the solver: largest {v['largest']:.2%}, average {v['average']:.3%}")
    assert v["met"] and 0.002 < v["largest"] < 0.006 and v["average"] < 2e-4 and v["bound_holds"] is None
    assert all(-1e-9 < r["lowest"] and r["highest"] < 1 + 1e-9 for r in rows)


def test_a_jump_that_does_nothing_fails_and_a_bound_that_is_too_small_is_caught():
    nothing = lambda w0, tau: w0
    solver = score.score(score.solver_jump)
    zero = lambda w0, tau: torch.zeros(len(w0), dtype=torch.float64)
    v = score.verdict(score.score(nothing, bound=zero), solver)
    assert not v["met"] and v["largest"] > 0.05 and v["bound_holds"] is False
    assert score.verdict(score.score(score.solver_jump, bound=zero), solver)["bound_holds"] is True


def test_a_long_run_does_not_use_more_and_more_memory():
    out = tempfile.mkdtemp()
    run = lambda name, steps: train.train(name, steps=steps, width=8, batch=2, N=33, device="cpu", out_dir=out)
    used = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024       # the most held so far, in MB (Linux)
    run("short", 20)
    before = used()
    run("long", 600)
    assert used() - before < 8, f"600 more steps took {used() - before:.0f} MB more"


def test_a_bound_that_is_a_few_percent_too_small_is_caught():
    row = lambda rms, bound: [{"largest": 0.0, "average": 0.0, "rms": rms, "bound": bound}]
    exact_grid = [{"rms": 0.0}]
    assert score.verdict(row(1.0, 1.0), exact_grid)["bound_holds"] is True
    assert score.verdict(row(1.01, 1.0), exact_grid)["bound_holds"] is True          # (the bound is sampled in time)
    assert score.verdict(row(1.05, 1.0), exact_grid)["bound_holds"] is False
    assert score.verdict(row(1e-8, 0.0), exact_grid)["bound_holds"] is True          # (rounding, in single precision)
    assert score.verdict(row(1e-5, 0.0), exact_grid)["bound_holds"] is False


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
