"""The water jump (experiments/jump/): one evaluation from any water field to the field a time Δt later, the classical methods it
is compared with, and the data and measures they share.  Everything is checked from outside: against the solver,
against exact solutions, and for what must hold for any field (the water is kept, w stays in range).
Run from anywhere: .venv/bin/python tests/test_jump.py"""
import math, os, sys, tempfile
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from diffusion import Diffusivity, make_grid, make_stepper
from jump import common, data, dmd, evaluate, linear, metrics, model, physics, pod, solver, train


# --- starting fields and the dataset ------------------------------------------------------------------------------

def test_fields_are_valid_and_reproducible():
    kinds = set()
    for seed in range(60):
        w, kind = data.random_field(seed); kinds.add(kind)
        assert w.shape == (128, 128) and w.dtype == torch.float64
        assert 0 <= float(w.min()) and float(w.max()) <= 1 and float(common.water(w[None])) > 0.002
        assert torch.equal(w, data.random_field(seed)[0])
    assert kinds == {"drops", "shapes", "noise"}
    assert not torch.equal(data.random_field(0)[0], data.random_field(1)[0])


def test_out_of_distribution_fields():
    named = data.ood_fields()
    assert len(named) == 10 and "big drop" in named
    for i in range(40):
        w, name = data.ood_field(i)
        assert w.shape == (128, 128) and 0 <= float(w.min()) and float(w.max()) <= 1


def test_a_trajectory_is_the_solvers_run():
    w0, _ = data.random_field(3)
    f = data.trajectory(w0)
    assert f.shape == (101, 128, 128) and f.dtype == torch.float32
    assert float((f[0] - w0).abs().max()) < 1e-6
    m = common.water(f.double())
    assert float((m / m[0] - 1).abs().max()) < 1e-5                       # water is kept
    peak = f.amax(dim=(1, 2))
    assert float((peak[1:] - peak[:-1]).max()) < 1e-6 and float(f.min()) > -1e-7   # no new maximum, nothing below dry
    one = make_stepper(128, 60.0, common.PAPER, common.SHEET, tol=common.TOL)({"w": w0})["w"]
    assert float((f[10].double() - one).abs().max()) < 1e-4               # frame 10 is t = 60 s


def test_dataset_files_round_trip():
    with tempfile.TemporaryDirectory() as d:
        data.build("val", count=3, out_dir=d, workers=1)
        frames, meta = data.load("val", out_dir=d)
        assert frames.shape == (3, 101, 128, 128) and len(meta["seeds"]) == 3 and meta["seeds"][0] == 200000
        first = np.array(frames[1])
        data.build("val", count=3, out_dir=d, workers=1)
        assert np.array_equal(first, data.load("val", out_dir=d)[0][1])


def test_pairs_cover_short_and_long_jumps():
    i, a, m = data.pairs(50, 20000, seed=0)
    assert i.min() >= 0 and i.max() < 50 and (a + m).max() <= 100 and m.min() >= 1
    assert 0.45 < (a == 0).mean() < 0.55 and (m == 1).mean() > 0.05 and (m >= 50).mean() > 0.05


def test_finish_keeps_the_water_and_the_range():
    w0, _ = data.random_field(5); w0 = w0[None]
    out = common.finish(w0 * 1.3 - 0.05, w0)
    assert float(out.min()) >= 0 and abs(float(common.water(out) / common.water(w0)) - 1) < 1e-12
    assert torch.equal(common.finish(torch.zeros_like(w0) - 1, w0), w0)   # nothing left to scale: the start comes back


# --- error measures -----------------------------------------------------------------------------------------------

def test_error_measures():
    x, h, X, Y = make_grid(128); X, Y = torch.tensor(X), torch.tensor(Y)
    disc = lambda r: 0.5 * (((X - 0.5)**2 + (Y - 0.5)**2) < r**2).double()[None]
    true = disc(0.2)
    e = metrics.errors(true, true, start=true)
    assert all(float(v) == 0 for v in e.values())
    e = metrics.errors(true + 0.01, true, start=true)
    assert abs(float(e["max"]) - 0.01) < 1e-12 and abs(float(e["mean"]) - 0.01) < 1e-12 and abs(float(e["above"]) - 0.01) < 1e-12
    e = metrics.errors(disc(0.25), true)
    assert abs(float(e["edge"]) - math.pi * (0.25**2 - 0.2**2)) < 0.005
    assert float(metrics.errors(true - 0.02, true)["below"]) == 0.02
    s = metrics.summarise([{"max": v} for v in (1.0, 2.0, 3.0, 4.0, 100.0)])
    assert s["max"]["median"] == 3.0 and s["max"]["worst"] == 100.0 and 4.0 < s["max"]["p95"] <= 100.0


# --- the solver as a method, and the linear jump ------------------------------------------------------------------

def test_linear_jump_is_exact_for_constant_diffusivity():
    w0, _ = data.random_field(7); w0 = w0[None]; D = 2e-6
    lin = linear.LinearJump(D=D)
    step = make_stepper(128, 60.0, Diffusivity("power", D0=D, m=0), common.SHEET)
    assert float((lin(w0, 60.0)[0] - step({"w": w0[0]})["w"]).abs().max()) < 1e-8
    assert abs(float(common.water(lin(w0, 600.0)) / common.water(w0)) - 1) < 1e-10
    assert float((lin(lin(w0, 100.0), 200.0) - lin(w0, 300.0)).abs().max()) < 1e-10      # jumps compose


def test_solver_jump_reproduces_the_stored_frames():
    w0, _ = data.random_field(3); f = data.trajectory(w0)
    out = solver.SolverJump()(w0[None], 300.0)
    assert float((out[0] - f[50].double()).abs().max()) < 1e-4                # one call of 300 s against fifty of 6 s
    coarse = solver.SolverJump(n=64, tol=1e-3)(w0[None], 300.0)
    assert coarse.shape == (1, 128, 128) and float((coarse[0] - f[50].double()).abs().max()) < 0.05


# --- POD basis ----------------------------------------------------------------------------------------------------

def test_pod_basis():
    x, h, X, Y = make_grid(128); X, Y = torch.tensor(X), torch.tensor(Y)
    g = torch.Generator().manual_seed(0)
    modes = torch.stack([torch.cos(p * math.pi * X) * torch.cos(q * math.pi * Y) for p, q in ((0, 0), (1, 0), (0, 1), (2, 1), (3, 3))])
    snaps = torch.einsum("sk,kij->sij", torch.rand(200, 5, generator=g, dtype=torch.float64), modes)
    frames = snaps.reshape(2, 100, 128, 128).numpy().astype(np.float32)        # shaped like two trajectories
    basis = pod.PODBasis.fit(frames, n_snapshots=150, r_max=8, seed=0)
    w = snaps[:7]
    assert float((basis.project(w, 5) - w).abs().max()) < 1e-5                  # five modes hold all of it
    errs = [float((basis.project(w, r) - w).abs().max()) for r in (1, 2, 3, 4, 5)]
    assert all(b <= a + 1e-9 for a, b in zip(errs, errs[1:]))                  # never worse with more modes
    a = basis.coefficients(basis.reconstruct(torch.eye(5, dtype=torch.float64)), 5)
    assert float((a - torch.eye(5, dtype=torch.float64)).abs().max()) < 1e-8   # orthonormal under the area weights


# --- DMD, extended DMD, the best linear map -----------------------------------------------------------------------

def test_dmd_recovers_linear_diffusion():
    lin = linear.LinearJump(D=2e-6)
    smooth = lambda seeds: lin(torch.stack([data.noise_field(s) for s in seeds]), 60.0)   # few modes left: r = 64 holds them
    starts = smooth(range(40))
    frames = torch.stack([starts] + [lin(starts, 6.0 * k) for k in range(1, 101)], dim=1).numpy().astype(np.float32)   # (40, 101, N, N)
    basis = pod.PODBasis.fit(frames, n_snapshots=2000, r_max=64, seed=0)
    model = dmd.DMD(basis, 64).fit(frames)
    w0 = smooth(range(100, 104))
    for dt in (6.0, 45.0, 600.0):                                              # 45 s is between frames
        assert float((model(w0, dt) - lin(w0, dt)).abs().max()) < 2e-3
    best = dmd.LinearMap(basis, 64).fit(frames)
    assert float((best(w0, 300.0) - lin(w0, 300.0)).abs().max()) < 2e-3


def test_kirchhoff_variable():
    w = torch.linspace(0, 1, 11, dtype=torch.float64)
    k = dmd.kirchhoff(w)
    assert float(k[0]) == 0 and abs(float(k[-1]) - 1) < 1e-12 and bool((k[1:] > k[:-1]).all())
    eps = 1e-4; mid = torch.tensor([0.5], dtype=torch.float64)
    slope = (dmd.kirchhoff(mid + eps) - dmd.kirchhoff(mid - eps)) / (2 * eps)
    total = float(torch.trapezoid(common.PAPER(torch.linspace(0, 1, 100001, dtype=torch.float64)), dx=1e-5))
    assert abs(float(slope) * total / float(common.PAPER(mid)) - 1) < 1e-3     # its slope is D


def test_extended_dmd_and_saved_fits():
    frames = data.trajectory(data.random_field(3)[0])[None].numpy()
    basis = pod.PODBasis.fit(frames, r_max=8)
    lifted = pod.PODBasis.fit(frames, r_max=8, transform=dmd.kirchhoff)
    w0 = torch.tensor(frames[0, :1], dtype=torch.float64)
    with tempfile.TemporaryDirectory() as d:
        for fitted in (dmd.DMD(basis, 8, lift=lifted).fit(frames), dmd.LinearMap(basis, 8).fit(frames)):
            out = fitted(w0, 60.0)
            assert out.shape == w0.shape and bool(torch.isfinite(out).all())
            assert abs(float(common.water(out) / common.water(w0)) - 1) < 1e-10
            fitted.save(os.path.join(d, "fit.pt"))
            again = type(fitted).load(os.path.join(d, "fit.pt"))
            assert again.name == fitted.name and torch.equal(again(w0, 60.0), out)
    try: fitted(w0, 45.0); raise AssertionError("the map per jump accepted a jump it has no map for")
    except ValueError as e: assert "45" in str(e)


# --- the network --------------------------------------------------------------------------------------------------

def small_operator():
    torch.manual_seed(0)
    op = model.JumpOperator(model.JumpNet(width=8))
    for p in op.net.parameters():                       # the last layer starts at zero; give it something to do
        if float(p.detach().abs().max()) == 0: torch.nn.init.normal_(p, std=0.05)
    return op


def test_operator_keeps_water_and_range():
    op = small_operator()
    w0 = torch.stack([data.random_field(s)[0] for s in range(4)])
    out = op(w0, 60.0)
    assert out.shape == (4, 128, 128) and float(out.min()) >= 0 and bool(torch.isfinite(out).all())
    assert float((common.water(out.double()) / common.water(w0) - 1).abs().max()) < 1e-5
    assert float((op(w0, torch.tensor([6.0, 60.0, 60.0, 600.0]))[1] - out[1]).abs().max()) < 1e-6   # a Δt per field
    assert float((out - op(w0, 600.0)).abs().max()) > 1e-6                                           # Δt matters
    fresh = model.JumpOperator(model.JumpNet(width=8))
    assert float((fresh(w0, 60.0) - w0).abs().max()) < 1e-6                    # untrained: the input comes back


def test_awkward_inputs():
    op = small_operator()
    w0, _ = data.random_field(2)
    assert float(op(torch.zeros(128, 128), 60.0).abs().max()) == 0             # dry stays dry, no NaN
    for bad in (0.0, -6.0, 5.9, 601.0):
        try: op(w0, bad); raise AssertionError(f"accepted Δt = {bad}")
        except ValueError as e: assert "600" in str(e)
    try: op(torch.zeros(64, 64), 60.0); raise AssertionError("accepted a 64 grid")
    except ValueError as e: assert "128" in str(e)
    try: op(torch.full((128, 128), float("nan")), 60.0); raise AssertionError("accepted NaN")
    except ValueError: pass
    a = op(w0, 60.0); assert a.shape == (128, 128)                             # single field in, single field out
    assert float((op(w0.numpy(), 60.0) - a).abs().max()) < 1e-6                # an array
    assert torch.equal(op(torch.where(w0 <= 0, w0 - 1e-12, w0), 60.0), a)      # rounding below dry is clamped
    wet = torch.ones(128, 128)
    assert torch.equal(op(wet + 1e-9, 60.0), op(wet, 60.0))                    # and above saturated


def test_operator_saves_and_loads():
    op = small_operator(); w0, _ = data.random_field(2)
    with tempfile.TemporaryDirectory() as d:
        op.save(os.path.join(d, "net.pt"))
        again = model.JumpOperator.load(os.path.join(d, "net.pt"))
    assert torch.equal(op(w0, 120.0), again(w0, 120.0))


# --- training -----------------------------------------------------------------------------------------------------

def test_training_learns():
    with tempfile.TemporaryDirectory() as d:
        data.build("train", count=3, out_dir=d, workers=1); data.build("val", count=2, out_dir=d, workers=1)
        out = train.train("t", steps=150, width=8, batch=8, lr=2e-3, device="cpu", data_dir=d, out_dir=d, seed=0)
        assert out["last_loss"] < 0.8 * out["first_loss"]                      # averaged over the first and last ten steps
        op = model.JumpOperator.load(out["path"])
        frames, _ = data.load("train", out_dir=d)
        w0 = torch.tensor(np.array(frames[0, 0]))
        assert float((op(w0, 60.0) - w0).abs().max()) > 1e-3                   # it no longer returns its input


# --- the discrete equation ----------------------------------------------------------------------------------------

def test_space_operator_is_the_solvers():
    x, h, X, Y = make_grid(128)
    w0 = torch.tensor(0.3 + 0.1 * np.cos(np.pi * X) * np.cos(2 * np.pi * Y))
    tau = 1e-3
    w1 = make_stepper(128, tau, common.PAPER, common.SHEET)({"w": w0})["w"]
    rate = (w1 - w0) / tau
    L = physics.space_operator(w0[None])[0]
    assert float((L - rate).abs().max()) < 0.01 * float(rate.abs().max())
    assert abs(float(common.water(L[None]))) < 1e-12 * float(L.abs().max())    # it moves water, never makes any
    assert float((physics.space_operator(w0[None], floor=1e-4) - L).abs().max()) < 1e-4 * float(L.abs().max())


# --- the evaluation -----------------------------------------------------------------------------------------------

def test_evaluation_harness():
    class Unchanged:
        name = "unchanged"
        def __call__(self, w0, dt): return w0
    with tempfile.TemporaryDirectory() as d:
        data.build("val", count=2, out_dir=d, workers=1); data.build("test", count=2, out_dir=d, workers=1)
        res = evaluate.evaluate([solver.SolverJump(), Unchanged()], "val", data_dir=d)
        assert res["solver N=128 tol=0.0001"]["from 0, 300 s"]["max"]["worst"] < 1e-4    # frames and times line up
        assert res["unchanged"]["from 0, 300 s"]["max"]["median"] > 1e-3
        assert res["unchanged"]["from 0, 300 s"]["water"]["worst"] < 1e-5
        assert "from 60 s, 300 s" in res["unchanged"]
        try: evaluate.evaluate([Unchanged()], "test", data_dir=d); raise AssertionError("opened the test set")
        except ValueError as e: assert "final" in str(e)


# --- POD-Galerkin -------------------------------------------------------------------------------------------------

def test_galerkin_model_on_linear_diffusion():
    lin = linear.LinearJump(D=2e-6)
    smooth = lambda seeds: lin(torch.stack([data.noise_field(s) for s in seeds]), 60.0)
    starts = smooth(range(40))
    frames = torch.stack([starts] + [lin(starts, 6.0 * k) for k in range(1, 101)], dim=1).numpy().astype(np.float32)
    basis = pod.PODBasis.fit(frames, n_snapshots=2000, r_max=64, seed=0)
    rom = pod.PODGalerkin(basis, 64, steps=40, diffusivity=lambda w: torch.full_like(w, 2e-6))
    w0 = smooth(range(100, 103))
    assert float((rom(w0, 300.0) - lin(w0, 300.0)).abs().max()) < 2e-3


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
