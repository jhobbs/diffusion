"""The flow operator (experiments/flow/): a network, learned from solver runs, that gives the water any time up to 600 s
after any starting field, for LETd on a 5 cm sheet.  Checked from outside, on what must hold whatever it has learned, and
the scoring on the solver itself.  Run from anywhere: .venv/bin/python tests/test_flow.py"""
import math, os, sys, tempfile, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from diffusion import Diffusivity, cell_areas, make_stepper
from flow import data, fields, model, polish, score, train

N = 33
FIELDS = torch.rand((4, N, N), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
water = lambda w: (cell_areas(N) * w).sum(dim=(1, 2))


def fresh():
    op = model.FlowJump.fresh(width=8, N=N, seed=0).to(dtype=torch.float64)
    with torch.no_grad():
        noise = torch.Generator().manual_seed(3)
        for w in op.net.parameters():
            w += 0.05 * torch.randn(w.shape, dtype=w.dtype, generator=noise)
    return op


def folder(count=6):
    out = tempfile.mkdtemp()
    for split in ("train", "seen", "val", "test", "odd"):
        data.build(split, count, out, workers=1, N=N)
    return out


def test_a_run_is_the_solvers_from_its_start():
    frames = data.run(5, [0.0, 10.0, 50.0], N)
    whole = make_stepper(N, 50.0, Diffusivity("LETd"), 0.05, tol=1e-5)({"w": frames[0]})["w"]
    assert frames.shape == (3, N, N) and (frames[2] - whole).abs().max() < 1e-4 < (frames[1] - frames[0]).abs().max()


def test_a_sheet_that_has_evened_out_is_not_solved_any_further():
    wet = torch.ones((129, 129), dtype=torch.float64)
    wet[40:43, 60:62] = 0.0                                            # evens out within seconds; solved to the end it takes a minute
    began = time.perf_counter()
    frames = data.follow(wet, [0.0, 0.5, 2.0, 10.0, 50.0, 200.0, 600.0])
    assert time.perf_counter() - began < 20
    level = (cell_areas(129) * wet).sum()
    assert (frames[-1] - level).abs().max() < 1e-5 and all(abs((cell_areas(129) * f).sum() - level) < 1e-9 for f in frames)
    assert (frames[1] - level).abs().max() > 1e-5


def test_kept_runs_come_back_and_the_splits_share_no_start():
    out = folder(3)
    starts = []
    for split in ("train", "val", "test", "odd"):
        frames, times = data.load(split, out)
        assert frames.shape[:2] == times.shape and frames.shape[0] == 3 and (times[:, 0] == 0).all() and (times.diff(dim=1) > 0).all() and times.max() <= 600
        starts += list(data.unpack(frames[:, 0]).double())
    assert all((a - b).abs().max() > 0.01 for i, a in enumerate(starts) for b in starts[:i])
    assert (data.unpack(data.pack(FIELDS)).double() - FIELDS).abs().max() < 1e-5


def test_training_starts_include_sharp_saturated_and_thin_ones_and_never_the_held_out_kinds():
    some = [fields.random_field(seed, 129) for seed in range(300)]
    w = torch.stack([field for field, _ in some])
    assert w.min() >= 0 and w.max() <= 1 and (w.amax(dim=(1, 2)) > 0).all()
    assert torch.equal(fields.random_field(7, 129)[0], some[7][0])                                    # the same again from its seed
    steepest = torch.maximum(w.diff(dim=1).abs().amax(dim=(1, 2)), w.diff(dim=2).abs().amax(dim=(1, 2)))
    assert (steepest > 0.95).double().mean() > 0.15                                                   # a step from dry to full between neighbours
    assert ((w > 0.99).double().mean(dim=(1, 2)) > 0.1).double().mean() > 0.1                         # a tenth of the sheet saturated
    odd = [fields.odd_field(seed, 129) for seed in range(60)]
    assert len({kind for _, kind in odd}) >= 4 and not {kind for _, kind in odd} & {kind for _, kind in some}
    assert all(0 <= field.min() and 0.2 < field.max() <= 1 for field, _ in odd)


def test_the_seen_runs_are_training_runs_at_the_times_of_the_others():
    out = folder(3)
    (seen, at), (some, _), (_, val) = (data.load(split, out) for split in ("seen", "train", "val"))
    assert torch.equal(seen[:, 0], some[:, 0]) and torch.equal(at, val)


def test_short_times_are_learned_from_and_scored():
    _, times = data.load("train", folder(6))
    first = times[:, 1:].flatten()
    assert first.min() >= 0.1 and (first < 1).double().mean() > 0.1 and times.diff(dim=1).min() > 0.099
    assert {0.1, 1.0} <= set(data.JUMPS)
    op = fresh()
    for t in (0.01, 0.09):
        try:
            op(FIELDS, t)
        except ValueError:
            continue
        raise AssertionError(f"a jump of {t} s is shorter than any it learned from, and was not refused")


def test_rings_are_drawn_by_no_kind_that_is_called_held_out():
    assert set(fields.ODD) == {"letters", "spirals", "stars", "checkers"}


def test_the_second_jump_goes_on_from_the_first_ones_answer():
    asked = []
    class Notes:                                                       # stands in for the network: adds the time to the field
        def raw(self, w0, t):
            asked.append((w0, t)); return w0 + t[:, None, None] * RIPPLE
    g = torch.arange(N, dtype=torch.float64) / (N - 1)
    RIPPLE = 1e-3 * torch.cos(math.pi * g).expand(N, N)
    a = FIELDS * 0.5 + 0.25
    a[:, 16, 16], a[:, 17, 16] = 0.1, 0.9                               # the extremes, where the ripple is 0
    t = [torch.full((4,), s, dtype=torch.float64) for s in (10.0, 30.0, 70.0)]
    true = [a, a + 20 * RIPPLE, a + 60 * RIPPLE]
    assert train.loss(Notes(), true, t, 1.0) < 1e-12                   # a perfect flow costs nothing
    for k in (1, 2):
        off = list(true); off[k] = off[k] + 0.01 * RIPPLE / RIPPLE.max()
        assert train.loss(Notes(), off, t, 1.0) > 1e-3
    lengths = sorted({round(float(s), 6) for _, some in asked for s in some})
    assert lengths == [20.0, 40.0, 60.0]


def test_scores_are_the_errors_of_95_in_100_runs():
    times = torch.tensor([data.TIMES], dtype=torch.float64).expand(100, -1)
    frames = data.pack(torch.full((100, len(data.TIMES), N, N), 0.5))
    size = torch.arange(100, dtype=torch.float64) / 1000                # run i is off by i / 1000 everywhere
    calls = iter(range(10**6))
    def off(w0, t):
        k = next(calls) % 4
        return w0 + size[25 * k:25 * k + 25, None, None]
    rows = score.score(off, frames, times)
    assert all(abs(r["average_95"] - 0.09405) < 1e-4 and abs(r["largest_95"] - 0.09405) < 1e-4 and abs(r["average_median"] - 0.0495) < 1e-4 for r in rows)
    fine = {"average_95": 1e-4, "largest_95": 1e-3}
    row = lambda **changed: [{"begin": 0, "jump": 6, "first": 6, **fine, **changed}]
    assert score.verdict(row(), row())["met"]
    for bad in ({"average_95": 6e-4}, {"largest_95": 0.02}):
        assert not score.verdict(row(**bad), row())["met"] and not score.verdict(row(), row(**bad))["met"]


def test_the_time_and_the_wetness_matter_to_the_network():
    op = fresh()
    assert (op(FIELDS, 6.0) - op(FIELDS, 60.0)).abs().max() > 1e-4 and (op(FIELDS, 0.1) - op(FIELDS, 1.0)).abs().max() > 1e-4


def test_the_start_is_exact_the_water_kept_and_an_even_sheet_stays():
    op = fresh()
    assert torch.equal(op(FIELDS, 0.0), FIELDS)
    out = op(FIELDS, [0.1, 6.0, 60.0, 600.0])
    assert torch.isfinite(out).all() and (out - FIELDS).abs().max() > 1e-3 and (water(out) / water(FIELDS) - 1).abs().max() < 1e-12
    for level in (0.0, 0.7, 1.0):
        assert (op(torch.full((N, N), level, dtype=torch.float64), 600.0) - level).abs().max() < 1e-12


def test_no_answer_is_drier_or_wetter_than_the_start_ever_was():
    op = fresh()
    with torch.no_grad():
        op.net.last.weight *= 300                                      # a network that wants to go far outside
    out = op(FIELDS * 0.6 + 0.2, [6.0, 60.0, 300.0, 600.0])
    low, high = 0.2 + 0.6 * FIELDS.amin(dim=(1, 2)), 0.2 + 0.6 * FIELDS.amax(dim=(1, 2))
    assert (out.amin(dim=(1, 2)) >= low - 1e-12).all() and (out.amax(dim=(1, 2)) <= high + 1e-12).all()
    assert (water(out) / water(FIELDS * 0.6 + 0.2) - 1).abs().max() < 1e-12 and (op(out, 60.0) - out).abs().max() > 0


def test_a_run_that_died_goes_on_as_if_nothing_had_happened(optimiser="muon"):
    out = folder()
    options = dict(data_dir=out, steps=30, width=8, batch=2, device="cpu", out_dir=out, check_every=10, optimiser=optimiser)
    whole = train.train("whole", **options)
    real, calls = train.loss, []
    def dies(*a):
        calls.append(1)
        if len(calls) == 25:
            raise KeyboardInterrupt
        return real(*a)
    train.loss = dies
    try:
        train.train("cut", **options)
    except KeyboardInterrupt:
        pass
    finally:
        train.loss = real
    rest = train.train("cut", resume=True, **options)
    assert rest["steps"] == 30 and "goes on from step 20" in open(os.path.join(out, "cut", "log.txt")).read()
    assert abs(rest["best_val"] / whole["best_val"] - 1) < 1e-5
    a, b = (model.FlowJump.load(os.path.join(out, n, "last.pt")) for n in ("whole", "cut"))
    assert (a(FIELDS, 60.0) - b(FIELDS, 60.0)).abs().max() < 1e-5
    try:
        train.train("cut", resume=True, **{**options, "batch": 3})      # not the run it was
    except ValueError:
        return
    raise AssertionError("went on with other settings")


def test_the_log_tells_the_size_of_the_gradient_how_often_it_was_cut_and_the_unaveraged_error():
    out = folder()
    options = dict(data_dir=out, steps=200, width=8, batch=2, device="cpu", out_dir=out)
    train.train("cut", clip=1e-9, **options)
    train.train("free", clip=0, **options)
    cut, free = (open(os.path.join(out, name, "log.txt")).read() for name in ("cut", "free"))
    assert "grad " in cut and "clipped 100%" in cut and "clipped 0%" in free and "RAW " in cut


def test_early_examples_are_the_first_moments_of_a_run():
    out = folder()
    _, times = data.load("train", out)
    real, latest = train.loss, []
    def spy(op, w, t, *more):
        latest.append(float(t[2].max()))
        return real(op, w, t, *more)
    train.loss = spy
    try:
        for early in (1.0, 0.0):
            latest.clear()
            train.train("e", data_dir=out, steps=30, width=8, batch=4, device="cpu", out_dir=out, early=early)
            assert (max(latest) <= float(times[:, train.EARLY - 1].max()) + 1e-3) == (early == 1.0)       # (the times are kept in single precision)
    finally:
        train.loss = real


def test_the_other_ways_to_train_run_and_an_unknown_one_is_refused():
    out = folder()
    options = dict(data_dir=out, steps=12, width=8, batch=2, device="cpu", out_dir=out)
    for other in ({"optimiser": "adamw"}, {"optimiser": "soap"}, {"amp": True}, {"peak": 0.0, "weight_decay": 0.0}):
        assert math.isfinite(train.train("other", **options, **other)["last_loss"])
    try:
        train.train("other", optimiser="sgd", **options)
    except ValueError:
        return
    raise AssertionError("an unknown optimiser was not refused")


def test_a_run_with_soap_that_died_goes_on_as_if_nothing_had_happened():
    test_a_run_that_died_goes_on_as_if_nothing_had_happened("soap")


def test_polishing_lowers_the_error_on_its_examples_and_never_gives_back_worse_on_unseen_runs():
    out = folder()
    start = train.train("rough", data_dir=out, steps=20, width=8, batch=2, device="cpu", out_dir=out)["best_path"]
    got = polish.polish(start, "polished", data_dir=out, examples=6, rounds=2, device="cpu", out_dir=out)
    assert got["last_loss"] < 0.9 * got["first_loss"] and got["best_val"] <= got["first_val"]
    kept = train.validation(model.FlowJump.load(got["best_path"]), *data.load("val", out))
    assert abs(kept - got["best_val"]) < 1e-6 * kept
    again = polish.polish(start, "polished", data_dir=out, examples=6, rounds=2, device="cpu", out_dir=out)
    assert again["last_loss"] == got["last_loss"]                      # the same examples for the same seed


def test_an_even_sheet_among_the_runs_does_not_spoil_training():
    op = model.FlowJump.fresh(width=8, N=N, seed=0)
    w = [torch.stack([torch.ones(N, N), FIELDS[0].float()]) for _ in range(3)]
    train.loss(op, w, [torch.tensor([a, a]) for a in (0.0, 5.0, 50.0)], 1.0).backward()
    assert all(torch.isfinite(p.grad).all() for p in op.net.parameters())


def test_turning_or_flipping_the_sheet_turns_or_flips_the_answer():
    op = fresh()
    for change in (lambda w: w.flip(1), lambda w: w.flip(2), lambda w: w.transpose(1, 2)):
        assert (op(change(FIELDS), 100.0) - change(op(FIELDS, 100.0))).abs().max() < 1e-11


def test_what_it_was_not_made_for_is_refused():
    op, bad = fresh(), FIELDS.clone()
    bad[0, 0, 0] = math.nan
    for w, t in ((torch.zeros(N + 1, N + 1), 6.0), (bad, 6.0), (FIELDS, -1.0), (FIELDS, 700.0), (FIELDS, math.nan), (FIELDS, [6.0] * 3), (FIELDS + 0.5, 6.0)):
        try:
            op(w, t)
        except ValueError:
            continue
        raise AssertionError(f"not refused: {tuple(w.shape)}, t {t}")


def test_training_lowers_the_error_and_keeps_its_best_weights():
    out = folder()
    r = train.train("tiny", data_dir=out, steps=200, width=8, batch=8, device="cpu", out_dir=out)
    op = model.FlowJump.load(r["best_path"])
    assert r["last_loss"] < 0.7 * r["first_loss"] and op.N == N
    assert abs(train.validation(op, *data.load("val", out)) / r["best_val"] - 1) < 1e-3


def test_a_run_that_no_longer_improves_stops_and_the_log_shows_both_errors():
    out = folder()
    r = train.train("stuck", data_dir=out, steps=60, width=8, batch=2, lr=0.0, device="cpu", out_dir=out, check_every=5, patience=3)
    log = open(os.path.join(out, "stuck", "log.txt")).read()
    assert r["steps"] <= 25 and "stopped" in log and "TRAINED ON" in log
    r = train.train("going", data_dir=out, steps=60, width=8, batch=2, device="cpu", out_dir=out, check_every=20, patience=3)
    assert r["steps"] == 60


def test_the_solver_passes_its_own_scoring_and_doing_nothing_does_not():
    frames, times = data.load("test", folder(4))
    solver = lambda w0, t: torch.stack([make_stepper(N, float(s), Diffusivity("LETd"), 0.05, tol=1e-4)({"w": w.double()})["w"] if s else w for w, s in zip(w0, t)])
    rows, split = score.score(solver, frames, times), score.semigroup(solver, frames, times)
    assert {r["jump"] for r in rows} >= {6, 30, 60, 120, 300, 600} and score.verdict(rows, split)["met"]
    nothing = lambda w0, t: w0
    assert not score.verdict(score.score(nothing, frames, times), split)["met"]
    halving = lambda w0, t: w0 * (1 - 0.5 * (torch.as_tensor(t)[:, None, None] > 100))       # not a semigroup
    assert not score.verdict(rows, score.semigroup(halving, frames, times))["met"]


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
