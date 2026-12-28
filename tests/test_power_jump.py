"""The power-law jump (experiments/power_jump/): a network for D = D0 w^p, trained on the equation alone, that gives the
field a time tau = D0 t / side^2 after any starting field.  Checked from outside: against the solver, exact solutions,
and what must hold whatever the network has learned.
Run from anywhere: .venv/bin/python tests/test_power_jump.py"""
import math, os, sys, tempfile
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from diffusion import cell_areas, exact, make_grid, make_stepper
from equation_jump import physics as linear_physics
from power_jump import fields, model, muon, physics, score, train

N = 33
x, h, X, Y = make_grid(N)
X, Y = torch.as_tensor(X), torch.as_tensor(Y)
FIELDS = torch.rand((4, N, N), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
water = lambda w: (cell_areas(N) * w).sum(dim=(1, 2))


# --- the equation on the grid ---------------------------------------------------------------------------------------

def test_the_right_hand_side_is_the_solvers():
    w = 0.5 + 0.3 * torch.cos(math.pi * X) * torch.cos(2 * math.pi * Y)
    rate = (make_stepper(N, 1e-7, lambda w: w)({"w": w})["w"] - w) / 1e-7
    mine = linear_physics.laplacian(physics.potential(w[None], 1))[0]
    assert (mine - rate).abs().max() < 1e-3 * rate.abs().max()


def test_the_potential_never_decreases_even_below_zero():
    w = torch.linspace(-0.1, 1, 500, dtype=torch.float64)
    for p in (1, 1.5, 2):
        F = physics.potential(w, p)
        assert torch.isfinite(F).all() and (F.diff() >= 0).all() and abs(float(F[-1]) - 1 / (p + 1)) < 1e-12


def test_for_p_0_it_is_the_equation_with_constant_D():
    jump = lambda w0, tau: w0 * torch.exp(-3 * tau)[:, None, None]
    tau = torch.tensor([0.0, 0.001, 0.01, 0.05], dtype=torch.float64)
    for step in (None, 5e-4):
        assert torch.allclose(physics.residual(jump, FIELDS, tau, 0, step)[1], linear_physics.residual(jump, FIELDS, tau, step)[1], rtol=1e-12, atol=1e-12)


def test_the_bound_is_above_the_true_average_error():
    w0 = exact.barenblatt(X, Y, 0.0, 1, 1.0, (0.5, 0.5), 0.3)[None]
    nothing = lambda w0, tau: w0 + 0 * tau[:, None, None]
    step, w, t = make_stepper(N, 1e-4, lambda w: w.clip(min=0)), w0[0], 0
    for tau in (0.002, 0.01):
        while t < round(tau / 1e-4):
            w = step({"w": w})["w"]; t += 1
        error = float(physics.average(w0 - w))
        bound = float(physics.bound(nothing, w0, torch.tensor([tau], dtype=torch.float64), 1, steps=64))
        assert error <= 1.02 * bound and bound < 10 * error, (tau, error, bound)


# --- the network ------------------------------------------------------------------------------------------------------

def networks():
    for p in (1, 2):
        op = model.PowerJump.fresh(width=8, N=N, p=p, seed=0).to(dtype=torch.float64)
        with torch.no_grad():                                # as far from its starting weights as training would take it
            noise = torch.Generator().manual_seed(3)
            for w in op.net.parameters():
                w += 0.05 * torch.randn(w.shape, dtype=w.dtype, generator=noise)
        yield op


TAUS = torch.tensor([1e-9, 0.0005, 0.005, 0.05])


def test_the_start_is_exact_and_the_water_is_kept():
    for op in networks():
        assert torch.equal(op(FIELDS, 0.0), FIELDS)
        out = op(FIELDS, TAUS)
        assert torch.isfinite(out).all() and (out[0] - FIELDS[0]).abs().max() < 1e-2 and (out[1:] - FIELDS[1:]).abs().max() > 1e-3
        assert (water(out) / water(FIELDS) - 1).abs().max() < 1e-12


def test_an_even_sheet_stays_even_and_a_dry_one_dry():
    for op in networks():
        assert (op(torch.full((N, N), 0.7, dtype=torch.float64), 0.05) - 0.7).abs().max() < 1e-12
        assert op(torch.zeros(N, N), 0.05).abs().max() < 1e-12


def test_a_start_half_as_wet_does_the_same_more_slowly():
    for op in networks():
        assert (op(0.5 * FIELDS, 0.04) - 0.5 * op(FIELDS, 0.5**op.p * 0.04)).abs().max() < 1e-12
        assert torch.isfinite(op(0.01 * FIELDS, 0.05)).all()


def test_a_long_jump_is_two_shorter_ones_and_its_bound_the_sum_of_theirs():
    for op in networks():
        w = FIELDS / FIELDS.amax(dim=(1, 2), keepdim=True)
        between = op(w, 0.01)
        rest = torch.full((4,), 0.04, dtype=torch.float64)       # (as one jump, however high the untrained network left the peak)
        assert torch.allclose(op(w, 0.05), op.raw(between, rest), rtol=0, atol=1e-12)
        assert torch.allclose(op.bound(w, 0.05), op.bound(w, 0.01) + physics.bound(op.raw, between, rest, op.p).detach(), rtol=1e-10, atol=0)
        mixed = op(w, [0.05, 0.001, 0.05, 0.02])                # each field by its own time
        assert all(torch.allclose(mixed[i], op(w[i], t), rtol=0, atol=1e-12) for i, t in enumerate((0.05, 0.001, 0.05, 0.02)))


def test_the_answer_depends_on_more_than_a_linear_network_could():
    for op in networks():
        a, b = FIELDS[:1], FIELDS[1:2]
        assert (op((a + b) / 2, 0.01) - (op(a, 0.01) + op(b, 0.01)) / 2).abs().max() > 1e-4


def test_turning_or_flipping_the_sheet_turns_or_flips_the_answer():
    for op in networks():
        for change in (lambda w: w.flip(1), lambda w: w.flip(2), lambda w: w.transpose(1, 2)):
            assert (op(change(FIELDS), 0.01) - change(op(FIELDS, 0.01))).abs().max() < 1e-11


def test_what_it_was_not_made_for_is_refused():
    op, bad = next(networks()), FIELDS.clone()
    bad[0, 0, 0] = float("nan")
    for w, tau in ((torch.zeros(N + 1, N + 1), 0.01), (bad, 0.01), (FIELDS, -0.01), (FIELDS, 0.06), (FIELDS, [0.01] * 3),
                   (3 * FIELDS, 0.05)):                      # (three times as wet is three times as fast: beyond its times)
        try:
            op(w, tau)
        except ValueError:
            continue
        raise AssertionError(f"not refused: field {tuple(w.shape)}, tau {tau}")


def test_saved_weights_remember_p_and_give_the_same_answers():
    for op in networks():
        path = os.path.join(tempfile.mkdtemp(), "w.pt")
        op.to(dtype=torch.float32).save(path)
        again = model.PowerJump.load(path)
        assert again.p == op.p and again.N == N and torch.equal(again(FIELDS, 0.02), op(FIELDS, 0.02))


# --- training ---------------------------------------------------------------------------------------------------------

def test_starting_fields_are_valid_and_some_are_bands():
    kinds = set()
    for seed in range(60):
        w, kind = fields.random_field(seed, N); kinds.add(kind)
        assert w.shape == (N, N) and 0 <= float(w.min()) and float(w.max()) <= 1 and torch.equal(w, fields.random_field(seed, N)[0])
    assert kinds == {"drops", "shapes", "noise", "bands"}


def test_a_lasting_residual_counts_for_more_than_one_that_soon_fades():
    pattern = lambda k: torch.cos(k * math.pi * X)[None]
    early, late = torch.tensor([0.0], dtype=torch.float64), torch.tensor([0.05], dtype=torch.float64)
    for k in (1, 6, 20):                                     # its rms when nothing has had time to fade
        assert abs(float(physics.lasting(pattern(k), early) / linear_physics.rms(pattern(k))) - 1) < 1e-10
    sizes = [float(physics.lasting(pattern(k), late)) for k in (0, 1, 6, 20)]
    assert abs(sizes[0] - 1) < 1e-10 and sizes[0] > sizes[1] > 2 * sizes[2] > 4 * sizes[3] > 0


def test_muon_fits_a_convolution_it_is_shown():
    noise = torch.Generator().manual_seed(0)
    truth, w = torch.randn((8, 8, 3, 3), generator=noise), torch.nn.Parameter(torch.zeros(8, 8, 3, 3))
    shift = torch.nn.Parameter(torch.zeros(8))
    optimiser = muon.Muon([w, shift], lr=0.01)
    x = torch.randn((4, 8, 16, 16), generator=noise)
    aim = torch.nn.functional.conv2d(x, truth) + 0.5
    for _ in range(400):
        loss = ((torch.nn.functional.conv2d(x, w) + shift[:, None, None] - aim)**2).mean()
        optimiser.zero_grad(); loss.backward(); optimiser.step()
    assert float(loss.detach()) < 0.02 * float((aim**2).mean())
    w = torch.nn.Parameter(torch.zeros(4, 4))
    optimiser = muon.Muon([w, shift], lr=0.01)
    w.grad = torch.eye(4); optimiser.step()
    before = w.detach().clone()
    w.grad = torch.zeros(4, 4); optimiser.step()
    assert (w - before).abs().max() > 0.01                   # it keeps moving the way it was going


def test_training_weighs_a_residual_by_how_long_its_error_lasts():
    class Jump:                                              # its residual is one pattern, everywhere 1 / k as strong as the start
        N = 33
        def __init__(self, k): self.k = k
        def residual(self, w0, tau, step=None): return w0, 0.1 * torch.cos(self.k * math.pi * X).expand(w0.shape)
    late = torch.full((4,), 0.05, dtype=torch.float64)
    assert train.loss(Jump(1), FIELDS, late) > 4 * train.loss(Jump(6), FIELDS, late) > 0


def test_a_short_training_run_lowers_the_residual_and_keeps_its_best_weights():
    out = tempfile.mkdtemp()
    r = train.train("tiny", p=2, steps=60, width=8, batch=8, N=N, device="cpu", out_dir=out)
    assert math.isfinite(r["last_loss"]) and r["last_loss"] < r["first_loss"]
    op = model.PowerJump.load(r["best_path"])
    assert op.p == 2 and abs(train.validation(op) / r["best_val"] - 1) < 1e-4
    again = train.train("other", p=1, steps=2, batch=2, device="cpu", out_dir=out, init=r["best_path"])      # from one p to another
    assert model.PowerJump.load(again["best_path"]).p == 1


# --- scoring ----------------------------------------------------------------------------------------------------------

def test_the_scored_cases_are_exact_solutions_clear_of_the_walls():
    for p in (1, 2):
        for cs in (score.cases(p), score.unseen(p)):
            assert {c.family for c in cs} >= {"drop", "stripe", "pair"} and len(cs) > 60
            for c in cs:
                assert c.start.shape == c.answer.shape == (129, 129) and 0 < c.tau <= 0.05
                assert abs(float(c.answer.mean() / c.start.mean()) - 1) < 0.05
                if c.family != "flat":
                    ends = [c.answer[0], c.answer[-1]] + ([] if c.family == "stripe" else [c.answer[:, 0], c.answer[:, -1]])
                    assert max(float(e.max()) for e in ends) == 0, c.name


def test_another_seed_draws_other_unseen_cases():
    names = [{c.name for c in score.unseen(1, each=5, seed=seed)} for seed in (2027, 2028)]
    assert len(names[0]) == len(names[1]) == 15 and not names[0] & names[1]


def test_the_solver_runs_every_start_from_its_own_field():
    w0 = torch.stack([exact.barenblatt(X, Y, 0.0, 1, 1.0, (0.5, 0.5), r) for r in (0.2, 0.2, 0.35)])
    tau = torch.tensor([0.001, 0.002, 0.003], dtype=torch.float64)
    together = score.solver_jump(w0, tau, 1)
    for i in range(3):
        assert (together[i] - score.solver_jump(w0[i:i + 1], tau[i:i + 1], 1)[0]).abs().max() < 1e-3


def test_the_solver_meets_the_targets_and_doing_nothing_does_not():
    rows = score.score(lambda w0, tau: score.solver_jump(w0, tau, 1), 1)
    v = score.verdict(rows, 1)
    print(f"    the solver: largest {v['largest']:.2%}, average {v['average']:.3%}")
    assert v["met"] and v["bound_holds"] is None
    zero = lambda w0, tau: torch.zeros(len(w0), dtype=torch.float64)
    nothing = score.verdict(score.score(lambda w0, tau: w0, 1, bound=zero), 1, rows)
    assert not nothing["met"] and nothing["average"] > 0.02 and nothing["bound_holds"] is False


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
