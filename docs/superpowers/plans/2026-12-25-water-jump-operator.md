# Water Jump Operator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a network that takes any water field on the sheet and a time jump Δt and returns the field Δt later in one evaluation, and measure it against the solver and against the non-neural constant-cost methods (linear jump, reduced basis, DMD/Koopman).

**Architecture:** The solver (`paper.make_stepper`) generates trajectories from random initial fields; every pair of frames of a trajectory is a training example (field, Δt) → field. A Δt-conditioned U-Net learns that map, with water conservation and the range of w imposed on its output. The classical competitors are fitted to the same training trajectories and every method is scored by one evaluation harness on held-out fields.

**Tech Stack:** Python 3.14 in `/home/jason/diffusion/.venv`, PyTorch 2.16 (XPU build: Intel Arc GPU as `device="xpu"`), numpy, matplotlib. No new dependencies.

**Spec:** There is no separate spec document. The section "Spec" below is the spec; it records what was decided with the user on 2026-12-25.

---

## Spec

### The problem

`paper.py` solves `w_t = div(D_w(w) grad w)` on a square sheet with no-flux edges, w in [0, 1]. The diffusivity is LETd (`Diffusivity("LETd")`), which varies about 10,000-fold between dry and saturated paper. The solver reaches a time by stepping through all earlier times.

We want `G(w0, Δt) ≈ w(Δt)` for **any** starting field `w0`, in one evaluation whose cost does not depend on Δt. For this nonlinear equation there is no classical closed form for that. For a constant diffusivity there is (a cosine transform), which is why the linear jump is a baseline here and not the goal.

A previous attempt (`pinn/`, `water drop pinn.ipynb`) learned one fixed initial condition. The user judged that not useful. Do not extend it; this is a separate thing.

### Fixed for this work

| Quantity | Value |
|---|---|
| Grid | N = 128 points per side, edges included (`helpers.make_grid(128)`) |
| Sheet | 0.05 m (`sheet=0.05`) |
| Paper | `Diffusivity("LETd")` |
| Truth | `make_stepper(128, 6.0, PAPER, 0.05, tol=1e-4)`, CPU, float64 |
| Frame spacing | 6 s; 101 frames per trajectory, t = 0 … 600 s |
| Supported jump | 6 s ≤ Δt ≤ 600 s, any real value in that range |
| Starting fields | any field in [0, 1], including a frame from the middle of a trajectory |

The truth is the N = 128 solver's own answer, not the continuum solution. Its time-stepping error at tol = 1e-4 was measured at ≤ 2.5e-5, well below the errors expected of any method here.

### What is compared

| Name | Kind | Constant cost in Δt? |
|---|---|---|
| Jump network | learned, neural | yes |
| Solver, tol 1e-4 (the truth), tol 1e-3, and N = 64 upsampled | classical | no |
| Linear jump, one effective D | classical | yes |
| Linear jump, D from a fitted table | classical, fitted | yes |
| DMD in POD coordinates, r = 64, 256, 1024 | fitted, non-neural | yes |
| Extended DMD (Koopman) with the Kirchhoff variable, r = 256, 1024 | fitted, non-neural | yes |
| Best linear map per Δt in POD coordinates | fitted bound | only at six Δt |
| POD projection of the true answer | bound, not a method | n/a |
| POD-Galerkin reduced model | classical reduced basis | no (it steps) |

The last three exist to make the comparison decisive: no reduced-basis method with r modes can beat the POD projection of the truth, and no DMD variant with a linear read-out can beat the best linear map.

### How a result is judged (fixed before any training)

Primary number: on the `test` split, starting from t = 0, for each Δt in 6, 30, 60, 120, 300, 600 s, the **median over fields of the largest absolute error**.

- **C1, accuracy:** primary ≤ 1e-2 and 95th percentile ≤ 3e-2 at every Δt.
- **C2, beats classical constant-cost methods:** primary ≤ one third of the best of {both linear jumps, every DMD and extended DMD} at every Δt.
- **C3, speed:** at Δt = 600 s, a batch of 256 fields on the GPU is ≥ 20× faster than the solver (tol 1e-4, on whichever device it is fastest); one field on the CPU is faster than the solver.
- **C4, physics:** total water kept to 1e-5; 95th percentile of overshoot above the starting maximum ≤ 1e-3; median semigroup defect (two 300 s jumps against one 600 s jump) ≤ 2× the primary number at 600 s.

Failing a criterion is a result to report with its numbers, not a reason to retune. Out-of-distribution fields are reported without a criterion.

### Test-set discipline

In the previous attempt the designer steered by the same reference the accuracy was reported against. Here:

- `train` fits everything. `val` is for early stopping, hyperparameters, ablation decisions and every gate in this plan.
- `test` and `ood` are generated once in Task 1 and not opened again until Task 10. `evaluate.py` refuses those splits without `--final` and appends every such run to `jump/results/final_runs.log`.
- If anything is changed after a `--final` run, the report says what and why.

---

## Global Constraints

- Run everything with `/home/jason/diffusion/.venv/bin/python`. `python` is not on PATH. No pip in the venv: packages are managed with `uv pip install -p .venv/bin/python`, and none are needed.
- Tests are plain scripts, not pytest: `tests/test_jump.py`, run as `.venv/bin/python tests/test_jump.py`, ending with the same `__main__` runner as `tests/test_paper.py` (prints `PASS`/`FAIL` per test and `k/n passed`).
- Tests are black box: call public functions as a user would. Never import underscore names from `paper.py`, and add no accessor to product code for a test's benefit.
- Do not modify `paper.py`, `helpers.py`, any existing notebook, anything under `pinn/`, or the existing tests. The working tree has unrelated uncommitted changes from other work.
- Do not commit unless the user has said to. Each task ends with a **Checkpoint** step; if commits were authorised, stage only that task's files.
- The package directory is `jump/`. Do not name anything `operator` (it shadows the standard library).
- `jump/.gitignore` ignores `data/`, `runs/`, `fitted/`, `__pycache__/`. The final weights `jump/jump_net.pt` and `jump/results/*.json` are kept.
- Float32 on `xpu`; float64 only on the CPU (float64 on this GPU is about as slow as the CPU). Metrics are always computed on the CPU in float64.
- On `xpu` the first call of each operation compiles for tens of seconds. Warm up before timing, call `torch.xpu.synchronize()` before reading the clock, and report the best of 5.
- Jobs longer than two minutes run in the background with `nohup … > log 2>&1 &` and are checked at long intervals.
- Every random choice takes a seed. Seeds: train `1000 + i`, val `200000 + i`, test `300000 + i`, ood `400000 + i`.
- Write code in the repository's style: module docstring saying what the file is for, plain names, comments that explain why.
- `jump/` is a package. Modules import each other as `from jump import common`; each file that is also run as a script puts the repository root on `sys.path` first, as `pinn/benchmark.py` does. `tests/test_jump.py` starts like `tests/test_pinn.py` and imports `from jump import common, data, metrics, …` as tasks add them, plus `math, os, tempfile, numpy as np, torch`, `from helpers import make_grid`, `from paper import Diffusivity, make_stepper`.
- The numeric thresholds in this plan's tests were chosen by reasoning and were not run when the plan was written. If one misses narrowly, find out why and report it at the checkpoint; do not loosen it silently.

### Measured on this machine (2026-12-25)

- One 600 s trajectory (100 calls of a dt = 6 stepper): 1.04 s on the CPU in float64, 318 substeps. On `xpu` float32: 1.17 s.
- One call of a dt = 600 stepper: 0.83 s, 266 substeps; differs from the 100-call run by 5e-7.
- 14 cores, 30 GB RAM, 183 GB disk free. A stepper uses one thread at N ≤ 256, so trajectories parallelise across processes.

## Review Focus

Inputs no task's main tests exercise, most likely first. Each has a test in Task 6 (`test_awkward_inputs`).

1. **A completely dry field** (all zeros): returns all zeros; no NaN from dividing by zero water.
2. **Δt outside 6–600 s, zero or negative:** `ValueError` naming the supported range, not a silent extrapolation.
3. **A field that is not 128 × 128:** `ValueError` saying the grid it was trained for.
4. **Values slightly outside [0, 1] or NaN:** rounding excursions are clamped; NaN raises `ValueError`.
5. **A numpy array, a float64 tensor, or a tensor on another device, single (N, N) or batched (B, N, N):** accepted, and the result has the input's batch shape.

---

## File Structure

| File | Responsibility |
|---|---|
| `jump/common.py` | Constants, total water, the output fix-up shared by all approximate methods, input checking |
| `jump/data.py` | Random and named starting fields, trajectories from the solver, dataset files, pair sampling |
| `jump/metrics.py` | Error measures and their summaries |
| `jump/solver.py` | The solver wrapped as a jump method (truth off the frame grid, timing, cheaper solver settings) |
| `jump/linear.py` | Constant-diffusivity jump with a fitted effective D |
| `jump/pod.py` | POD basis, projection, POD-Galerkin model |
| `jump/dmd.py` | DMD, extended DMD, best linear map per Δt |
| `jump/physics.py` | The discrete `div(D grad w)` used by the Galerkin model and the residual loss |
| `jump/model.py` | The network and its wrapper |
| `jump/train.py` | Training script |
| `jump/evaluate.py` | One harness scoring every method; timing |
| `tests/test_jump.py` | All tests |
| `water jump.ipynb` | The result, in the style of `water drop.ipynb` |

**The method interface** (every method in `solver.py`, `linear.py`, `pod.py`, `dmd.py`, `model.py`): an object with `name: str` and `__call__(w0: Tensor (B, N, N), dt: float) -> Tensor (B, N, N)`. It may compute on any device and precision; the harness moves results to CPU float64.

---

### Task 1: Starting fields and the dataset

**Files:**
- Create: `jump/common.py`, `jump/data.py`, `jump/.gitignore`, `jump/__init__.py` (empty)
- Test: `tests/test_jump.py`

**Interfaces:**
- Produces, in `jump/common.py`:
  - `N = 128`, `SHEET = 0.05`, `DT = 6.0`, `FRAMES = 101`, `T_MAX = 600.0`, `TOL = 1e-4`, `PAPER = Diffusivity("LETd")`, `EVAL_STEPS = (1, 5, 10, 20, 50, 100)`, `MID_CASES = ((10, 10), (10, 50), (50, 10), (50, 50))` (start frame, steps)
  - `water(w: Tensor (B, N, N)) -> Tensor (B,)`: cell-area-weighted total, using `paper.cell_areas`
  - `finish(w, w0) -> Tensor`: clamp `w` to [0, 1], then scale it so `water(w) == water(w0)`; where the clamped field holds less than 1e-12 water, return `w0` for that item
  - `as_batch(w, device, dtype) -> (Tensor (B, N, N), single: bool)`: accepts arrays or tensors, (N, N) or (B, N, N); raises `ValueError` for another grid or NaN; clamps to [0, 1]
  - `check_dt(dt) -> float`: raises `ValueError` outside [6, 600]
- Produces, in `jump/data.py`:
  - `drops_field(seed) -> Tensor (N, N) float64`, `shapes_field(seed)`, `noise_field(seed)`, `random_field(seed) -> (Tensor, kind: str)`
  - `ood_fields() -> dict[str, Tensor]` (10 named fields), `ood_field(i) -> (Tensor, name)` for i in 0…39
  - `trajectory(w0) -> Tensor (101, N, N) float32`
  - `build(split, count=None, out_dir="jump/data", workers=6)`, `load(split, out_dir="jump/data") -> (np.memmap (n, 101, N, N) float32, meta: dict)`
  - `pairs(n_traj, count, seed, fresh=0.5) -> (i, a, m)`: three integer arrays, trajectory, start frame, steps

**Decisions:**
- `drops_field`: 1 to 6 domes (`paper.dome`), centres uniform in [0.1, 0.9]², radius uniform in [0.04, 0.2], peak uniform in [0.3, 1.0], summed and capped at 1 (as `water drop.ipynb` does).
- `shapes_field`: 1 to 3 of {bar: rotated rectangle, half-widths uniform in [0.02, 0.3]; ring: radius in [0.1, 0.3], thickness in [0.02, 0.08]}, level uniform in [0.3, 1.0], edges softened over two grid spacings, summed and capped at 1.
- `noise_field`: `g = Σ c_pq cos(pπx) cos(qπy)` for p, q in 0…8 with `c_pq ~ Normal(0, 1/(1 + p² + q²))`, standardised to zero mean and unit deviation; `w = clip(a (g − b), 0, 1)` with a uniform in [0.3, 1.5] and b uniform in [0, 1.5].
- `random_field`: drops with probability 0.6, shapes 0.2, noise 0.2; whatever the kind, redraw until `water(w) ≥ 0.002` (a single faint small drop holds less).
- `ood_fields`: "half sheet" (0.8 where x < 0.4), "big drop" (dome, radius 0.35, centre), "ten small drops" (radius 0.03), "checkerboard" (4 × 4 squares at 0.6), "letter L", "corner drop" (dome at (0, 0), radius 0.3), "edge stripe" (1 where y < 0.05), "damp sheet with a drop" (0.05 everywhere plus a dome), "wet frame" (1 within 0.08 of an edge), "ramp" (0.5 x). `ood_field(i)`: the ten named ones, then 30 drop fields from ranges outside training: either radius in [0.2, 0.35], or 8 to 12 drops of radius in [0.02, 0.04].
- `trajectory`: a fresh `make_stepper(N, DT, PAPER, SHEET, tol=TOL)` per call, 100 calls, frames stored as float32.
- `build`: sizes train 1600, val 100, test 200, ood 40 (about 13 GB in all). One process pool with the `spawn` context; each trajectory is written straight into the memmap `jump/data/{split}.npy`; `{split}.json` records seed, kind or name per trajectory. A rebuild skips trajectories already written.
- `pairs`: with probability `fresh` the start frame is 0, otherwise uniform in 0…99; steps `m` are log-uniform over 1…(100 − a).

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run `.venv/bin/python tests/test_jump.py`.** Expected: every test FAILs on import.
- [ ] **Step 3: Implement `jump/common.py` and `jump/data.py`** to the interfaces and decisions above. `data.py` run as a script: `.venv/bin/python jump/data.py SPLIT [--count n] [--workers 6]`.
- [ ] **Step 4: Run the tests.** Expected: `6/6 passed`.
- [ ] **Step 5: Build all four splits** in the background, `train` first. Expected: about 6 minutes for `train` with 6 workers; `ls -la jump/data` shows `train.npy` of about 10.6 GB.
- [ ] **Step 6: Checkpoint.** Report the build times and the count of each kind in `train.json`.

---

### Task 2: Error measures

**Files:**
- Create: `jump/metrics.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `common.water`, `paper.cell_areas`
- Produces:
  - `errors(pred, true, start=None) -> dict[str, Tensor (B,)]` with keys `max` (largest absolute error), `mean` (area-weighted mean absolute error), `rel_l2` (area-weighted, relative to `true`), `edge` (area of the sheet where exactly one of `pred`, `true` exceeds 1e-3: the wet edge the notebooks draw), `water` (`water(pred)/water(true) − 1`), `below` (`max(0, −min pred)`), and, when `start` is given, `above` (`max(0, max pred − max start)`)
  - `summarise(rows: list[dict[str, float]]) -> dict[str, dict]`: per key, `median`, `p95`, `worst` of the absolute values

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run the tests.** Expected: `test_error_measures` FAILs, the rest pass.
- [ ] **Step 3: Implement `jump/metrics.py`.**
- [ ] **Step 4: Run the tests.** Expected: `7/7 passed`.
- [ ] **Step 5: Checkpoint.**

---

### Task 3: The solver as a method, and the linear jump

**Files:**
- Create: `jump/solver.py`, `jump/linear.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `common.*`, `data.load`, `data.pairs`, `metrics.errors`
- Produces:
  - `SolverJump(n=128, tol=1e-4, device="cpu", precision="float64")`, `name = f"solver N={n} tol={tol:g}"` (so `"solver N=128 tol=0.0001"`). One fresh stepper with `dt=Δt` and one call per field. For `n != 128`: bicubic resampling with `align_corners=True` down and back up, then `common.finish`.
  - `LinearJump(D=None)`, `name` `"linear, one D"` or `"linear, D table"`; `fit(frames, table=False, seed=0) -> self`; `save(path)`, `LinearJump.load(path)`. Files under `jump/fitted/`.

**Decisions:**
- The jump is `w(Δt) = P w Pᵀ` with `P = matrix_exp(D Δt / SHEET² · S)`, `S` the 128 × 128 second difference with mirrored ends over `h² = 1/127²`. Computed in float64 on the CPU. It keeps the water exactly and needs no fix-up.
- `fit(table=False)`: one D minimising the mean absolute error over 2,000 training pairs from `data.pairs`, searched over 60 log-spaced values between `PAPER(1e-6)` and `PAPER(1.0)`.
- `fit(table=True)`: a 12 × 6 table of D over (log Δt in [6, 600], max of the starting field in [0, 1]), each cell searched the same way on the pairs that fall in it (cells with fewer than 20 pairs copy the nearest filled cell), looked up bilinearly.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests.** Expected: the two new tests FAIL.
- [ ] **Step 3: Implement `jump/solver.py` and `jump/linear.py`.**
- [ ] **Step 4: Run the tests.** Expected: `9/9 passed`.
- [ ] **Step 5: Fit both linear jumps on `train`** and save `jump/fitted/linear_one.pt`, `jump/fitted/linear_table.pt`. Print each one's median largest error on `val` from t = 0 at the six `EVAL_STEPS`.
- [ ] **Step 6: Checkpoint.** Report those twelve numbers; they are the bar the network's smoke run must clear in Task 7.

---

### Task 4: POD basis and the projection bound

**Files:**
- Create: `jump/pod.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `common.*`, `paper.cell_areas`
- Produces:
  - `PODBasis.fit(frames, n_snapshots=8000, r_max=1024, seed=0, transform=None) -> PODBasis`; `transform` is applied to each snapshot first (Task 5 passes the Kirchhoff variable)
  - `basis.coefficients(w (B, N, N), r) -> Tensor (B, r)`, `basis.reconstruct(a (B, r)) -> Tensor (B, N, N)`, `basis.project(w, r)`, `basis.values` (singular values), `basis.save(path)`, `PODBasis.load(path)`
  - `R_VALUES = (64, 256, 1024)`
  - `PODProjection(basis, r)`, `name = f"POD projection of the truth r={r}"`, `oracle = True`: called with the **true** answer in place of `w0`, returns its projection. The harness (Task 10) recognises `oracle`.

**Decisions:**
- Snapshots are drawn uniformly over training trajectories and frames. No mean is subtracted (the methods built on this are linear).
- The inner product is weighted by the cell areas, so "orthonormal" and "closest" mean the same thing as the `mean`/`rel_l2` error measures.
- Method of snapshots in float64 on the CPU: eigen-decompose the 8000 × 8000 weighted Gram matrix, keep the top `r_max`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run the tests.** Expected: `test_pod_basis` FAILs.
- [ ] **Step 3: Implement `PODBasis` in `jump/pod.py`.**
- [ ] **Step 4: Run the tests.** Expected: `10/10 passed`.
- [ ] **Step 5: Fit on `train`,** save `jump/fitted/pod_w.pt`, and print for each r in `R_VALUES` the median largest error of projecting the **true** `val` frames at the six `EVAL_STEPS`, and of projecting the frames at t = 0.
- [ ] **Step 6: Checkpoint.** Report that table and the singular-value decay (values at index 1, 16, 64, 256, 1024).

---

### Task 5: DMD, extended DMD, best linear map

**Files:**
- Create: `jump/dmd.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `PODBasis`, `common.finish`, `common.PAPER`
- Produces:
  - `kirchhoff(w) -> Tensor`: `∫₀ʷ D(s) ds / ∫₀¹ D(s) ds`, from a cumulative trapezoid over 100,001 uniform points of `PAPER`, interpolated linearly
  - `DMD(basis, r, lift=None, ridge=1e-6)`, `fit(frames) -> self`, `name` like `"DMD r=256"` / `"extended DMD (Kirchhoff) r=256"`; `lift` is `None` or a second `PODBasis` fitted with `transform=kirchhoff`
  - `LinearMap(basis, r, ridge=1e-6)`, `fit(frames) -> self`, `name` like `"best linear map r=256"`; raises `ValueError` for a Δt that is not one of the six `EVAL_STEPS × 6 s`
  - `save(path)` / `load(path)` on both

**Decisions:**
- One operator for all fields: `K` is fitted on every consecutive pair of frames (6 s apart) of every training trajectory, by ridge regression in coordinates `z`. Accumulate `Σ z₀z₀ᵀ` and `Σ z₁z₀ᵀ` in chunks; the ridge is `ridge × trace/dim`.
- `z` is the r POD coefficients of w; with `lift`, the r coefficients of w followed by the r coefficients of `kirchhoff(w)` in the lifted basis. The equation is `w_t = Δ Φ(w)` with Φ the Kirchhoff variable, which is why that is the dictionary.
- A jump of any Δt is `z(Δt) = V Λ^(Δt/6) V⁻¹ z₀` from the eigen-decomposition of `K`, with eigenvalues of modulus above 1 scaled back to 1 and the real part taken. The answer is the first r coefficients, reconstructed, then `common.finish`.
- `LinearMap` fits one matrix per `m` in `EVAL_STEPS` on pairs `(k, k + m)` over all k, at most 200,000 pairs each. It is a bound on linear methods at those Δt, not an arbitrary-time method.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests.** Expected: the two new tests FAIL.
- [ ] **Step 3: Implement `jump/dmd.py`.**
- [ ] **Step 4: Run the tests.** Expected: `12/12 passed`.
- [ ] **Step 5: Fit on `train`:** `DMD` for r in (64, 256, 1024); extended DMD for r in (256, 1024) with a lifted basis saved as `jump/fitted/pod_kirchhoff.pt`; `LinearMap` for r in (256, 1024). Save under `jump/fitted/`. Print each one's median largest error on `val` at the six `EVAL_STEPS` from t = 0.
- [ ] **Step 6: Checkpoint.** Report that table beside Task 3's and Task 4's.

---

### Task 6: The network

**Files:**
- Create: `jump/model.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `common.as_batch`, `common.check_dt`, `common.finish`, `common.PAPER`
- Produces:
  - `JumpNet(width=32, attention=True)`: `forward(features (B, 3, N, N), s (B,)) -> Tensor (B, N, N)`, the raw change in w
  - `JumpOperator(net)`, `name = "jump network"`: `__call__(w0, dt) -> Tensor`; `dt` a number or a tensor (B,); `raw(w0, dt)` is the same without input checking, for training; `save(path)`, `JumpOperator.load(path, device="cpu")`; `.to(device)`

**Decisions:**
- Input channels: `w`, `sqrt(w + 1e-6)` (the offset keeps its slope finite at dry paper, which Task 8's composed jumps differentiate through), and `(log10 PAPER(clamp(w, 1e-6, 1)) + 7.5) / 4.2` (the diffusivity the field implies, scaled to about [0, 1]).
- Time input: `s = log(Δt / 6) / log(100)`, in [0, 1] over the supported range; 16 sinusoidal frequencies, then a two-layer MLP of width 128, giving a per-channel scale and shift in every block.
- U-Net over 128, 64, 32, 16, 8 with channels `width × (1, 2, 4, 6, 8)`. Each level: two 3 × 3 convolutions with `padding_mode="reflect"` (the mirror about the edge points, which is the no-flux edge on this grid), GroupNorm(8), SiLU. Down by a stride-2 convolution, up by bilinear upsampling and a convolution, skips concatenated. One 4-head self-attention block at 8 × 8 when `attention=True`. The last convolution is zero-initialised, so an untrained operator returns its input.
- Output: `finish(w0 + net(features, s), w0)`.
- If an operation is unsupported or far slower on `xpu`, replace GroupNorm with a channel LayerNorm or pass `attention=False`, and say so in the checkpoint.

- [ ] **Step 1: Write the failing tests**

```python
def small_operator():
    torch.manual_seed(0)
    op = model.JumpOperator(model.JumpNet(width=8))
    for p in op.net.parameters():                       # the last layer starts at zero; give it something to do
        if float(p.abs().max()) == 0: torch.nn.init.normal_(p, std=0.05)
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
```

- [ ] **Step 2: Run the tests.** Expected: the three new tests FAIL.
- [ ] **Step 3: Implement `jump/model.py`.**
- [ ] **Step 4: Run the tests.** Expected: `15/15 passed`.
- [ ] **Step 5: Measure on `xpu`:** forward time for batches of 1 and 256 at width 32, and training steps per second at batch 32 (forward, loss, backward, optimiser step). If training is below 40 fields per second, use width 24 from here on.
- [ ] **Step 6: Checkpoint.** Report the parameter count, those timings and the width chosen.

---

### Task 7: Training

**Files:**
- Create: `jump/train.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `data.load`, `data.pairs`, `JumpOperator`, `metrics.errors`, `common.EVAL_STEPS`
- Produces:
  - `train(name, hours=6.0, steps=None, width=32, batch=32, lr=3e-4, device="xpu", data_dir="jump/data", out_dir="jump/runs", init=None, semigroup=0.0, residual=0.0, seed=0) -> dict` with keys `first_loss`, `last_loss`, `best_val`, `path`
  - Script: `.venv/bin/python jump/train.py NAME [--hours 6] [--width 32] …`
  - Files: `jump/runs/NAME/log.txt`, `jump/runs/NAME/best.pt` (a `JumpOperator.save` file), `jump/runs/NAME/last.pt`

**Decisions:**
- Loss on the finished output: `mean|ŵ − w| + 0.3 · mean|sqrt(ŵ + 1e-4) − sqrt(w + 1e-4)|`. The second term weighs the wet edge, where w is small.
- Each batch: `data.pairs` with `fresh=0.5`, then one of the eight symmetries of the square (flips, transpose) applied to input and target alike.
- AdamW, learning rate `lr` with warm-up over the first 1,000 steps (or the first tenth of `steps`, if fewer) and cosine decay to `lr / 100`, weight decay 1e-4, gradient clipping at norm 1. An exponential moving average of the weights is what is validated and saved, with decay `min(0.999, (1 + step) / (10 + step))` so that it follows a short run too.
- Validation every 2,000 steps on all `val` trajectories from t = 0 at the six `EVAL_STEPS`. The validation number is the mean over the six of the median largest error. `best.pt` is the lowest.
- The training loop stops at `hours` or `steps`, whichever comes first. `semigroup` and `residual` are loss weights used in Task 8 and are 0 here.

- [ ] **Step 1: Write the failing test**

```python
def test_training_learns():
    with tempfile.TemporaryDirectory() as d:
        data.build("train", count=3, out_dir=d, workers=1); data.build("val", count=2, out_dir=d, workers=1)
        out = train.train("t", steps=150, width=8, batch=8, lr=2e-3, device="cpu", data_dir=d, out_dir=d, seed=0)
        assert out["last_loss"] < 0.8 * out["first_loss"]                      # averaged over the first and last ten steps
        op = model.JumpOperator.load(out["path"])
        frames, _ = data.load("train", out_dir=d)
        w0 = torch.tensor(np.array(frames[0, 0]))
        assert float((op(w0, 60.0) - w0).abs().max()) > 1e-3                   # it no longer returns its input
```

- [ ] **Step 2: Run the tests.** Expected: `test_training_learns` FAILs.
- [ ] **Step 3: Implement `jump/train.py`.**
- [ ] **Step 4: Run the tests.** Expected: `16/16 passed`.
- [ ] **Step 5: Smoke run:** `jump/train.py smoke --hours 0.25 --width 16`. **Gate:** its validation number must be below the fitted-table linear jump's from Task 3. If not, stop and find out why before spending the full budget. Check in this order: the pair's frame indices against Δt, the symmetry applied to input and target alike, the time input reaching every block, the learning rate.
- [ ] **Step 6: Full run:** `jump/train.py full --hours 6` in the background.
- [ ] **Step 7: Checkpoint.** Report the validation curve (every 20,000 steps), the best validation number, and the six per-Δt medians beside the baselines' from Tasks 3 to 5.

---

### Task 8: Two ablations, decided on validation

**Files:**
- Create: `jump/physics.py`
- Modify: `jump/train.py` (the `semigroup` and `residual` terms)
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `train.train(…, init=…, semigroup=…, residual=…)`, `common.PAPER`
- Produces:
  - `physics.frozen_operator(D (B, N, N), v (B, N, N)) -> Tensor (B, N, N)`: the discrete `div(D grad v)` in 1/s for a given diffusivity field in m²/s. Flux form; D on a face is the mean of D at its two points; mirrored ends; grid spacing `SHEET / 127`.
  - `physics.space_operator(w (B, N, N), floor=0.0, diffusivity=PAPER) -> Tensor (B, N, N)`: `frozen_operator(diffusivity(w), w)`. With `floor > 0`, LETd's `w^L` is taken of `sqrt(w² + floor²)`.

**Decisions:**
- **Semigroup term** (`semigroup=0.5`): for each batch draw a split `Δt = a + b` in multiples of 6 s and add `0.5 · mean|G(G(w0, a), b) − G(w0, Δt)|`. It needs no solver data and targets the one thing a network does not guarantee.
- **Residual term** (`residual=0.1`): add `0.1 · mean|Δt · (∂G/∂Δt − space_operator(G, floor=1e-4))|`, the time derivative from `torch.func.jvp` through the Δt input. The factor Δt keeps the first seconds, where rates are thousands of times larger, from dominating. The floor is required: without it LETd's `w^L` has a slope like 1/w at dry paper and the term is erratic (this stalled the earlier single-drop training).
- Each ablation starts from Task 7's `best.pt` and trains for one more hour at `lr=1e-4`; so does a control with neither term. **Keep rule:** an ablation is kept only if its validation number is at least 5% below the control's; the semigroup one is also kept if the validation semigroup defect (300 s + 300 s against 600 s, median largest difference) falls by 30% or more while the validation number rises by no more than 5%. If both qualify, train one more hour with both and keep that only if it beats each alone.
- Whatever is kept becomes `jump/jump_net.pt`. All three outcomes go in the report, kept or not.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run the tests.** Expected: `test_space_operator_is_the_solvers` FAILs.
- [ ] **Step 3: Implement `jump/physics.py`** and the two loss terms in `jump/train.py`.
- [ ] **Step 4: Run the tests.** Expected: `17/17 passed`.
- [ ] **Step 5: Run control, semigroup and residual** (one hour each, one after another, in the background), apply the keep rule, and write `jump/jump_net.pt`.
- [ ] **Step 6: Checkpoint.** Report the three validation numbers, the three semigroup defects, and which was kept.

---

### Task 9: POD-Galerkin reduced model (conditional)

**Files:**
- Modify: `jump/pod.py`
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: `PODBasis`, `physics.space_operator`, `common.finish`
- Consumes also: `physics.frozen_operator`
- Produces: `PODGalerkin(basis, r, steps=40, diffusivity=PAPER)`, `name` like `"POD-Galerkin r=64, 40 steps"`

**Decisions:**
- **Gate:** build and run it for an r only if the POD projection bound of Task 4 at that r (median largest error on `val`, mean over the six Δt) is below twice the network's validation number. Otherwise record in the report "not run for r = …: the projection alone gives X against the network's Y", which already settles the comparison.
- The model: coefficients `a`; each step freezes the diffusivity at the current state, forms the r × r matrix `A = Φ W L_D Φᵀ` (`L_D` the linear operator `v ↦ div(D grad v)` with that frozen D, applied to the r modes), and sets `a ← matrix_exp(τ A) a`. Step lengths are geometric with ratio 1.25 and sum to Δt. Output `finish(reconstruct(a), w0)`.
- It steps in time, so its cost grows with the step count. It is in the table as the classical reduced-basis method, with its time beside its error.

- [ ] **Step 1: Apply the gate** with the numbers reported in Tasks 4 and 7. If no r passes, go to Step 6.
- [ ] **Step 2: Write the failing test**

```python
def test_galerkin_model_on_linear_diffusion():
    lin = linear.LinearJump(D=2e-6)
    smooth = lambda seeds: lin(torch.stack([data.noise_field(s) for s in seeds]), 60.0)
    starts = smooth(range(40))
    frames = torch.stack([starts] + [lin(starts, 6.0 * k) for k in range(1, 101)], dim=1).numpy().astype(np.float32)
    basis = pod.PODBasis.fit(frames, n_snapshots=2000, r_max=64, seed=0)
    rom = pod.PODGalerkin(basis, 64, steps=40, diffusivity=lambda w: torch.full_like(w, 2e-6))
    w0 = smooth(range(100, 103))
    assert float((rom(w0, 300.0) - lin(w0, 300.0)).abs().max()) < 2e-3
```

- [ ] **Step 3: Run the tests.** Expected: the new test FAILs.
- [ ] **Step 4: Implement `PODGalerkin`.**
- [ ] **Step 5: Run the tests.** Expected: `18/18 passed`.
- [ ] **Step 6: Checkpoint.** Report the gate's numbers and, if built, the model's validation medians and time per jump for each r that passed.

---

### Task 10: Evaluation, once

**Files:**
- Create: `jump/evaluate.py`, `jump/results/` (JSON files)
- Test: `tests/test_jump.py`

**Interfaces:**
- Consumes: every method's `name` and `__call__`; `data.load`; `metrics.errors`, `metrics.summarise`; `PODBasis.project`
- Produces:
  - `evaluate(methods, split, data_dir="jump/data", final=False, off_grid=False) -> dict`: `{method name: {case label: summary}}`, case labels `"from 0, 6 s"` … `"from 0, 600 s"`, `"from 60 s, 60 s"` etc. for `MID_CASES` (start time, then jump), and with `off_grid` also Δt = 9, 45, 100, 450 s from t = 0 (truth from `SolverJump()`). A method with `oracle = True` is given the true answer. A method that raises `ValueError` for a Δt is recorded as `None` for that case.
  - `consistency(op, split, …) -> dict`: semigroup defects for (6 + 6), (60 + 60), (300 + 300), (6 + 594) against the single jump; and the error at 600 s of a 100-step rollout of 6 s jumps beside the single jump's
  - `timing(methods, device) -> dict`: seconds per jump at Δt = 6, 60, 600 s for batches of 1 and 256. The solver is not batched: time it on 8 fields and report 32 times that for 256, labelled as such.
  - Script: `.venv/bin/python jump/evaluate.py val|test|ood|timing [--final]`; writes `jump/results/{split}.json` and prints the table
- `evaluate` raises `ValueError` for `test` or `ood` without `final=True`, and appends date, split and the weights file's hash to `jump/results/final_runs.log`.

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run the tests.** Expected: `test_evaluation_harness` FAILs.
- [ ] **Step 3: Implement `jump/evaluate.py`.**
- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Run `jump/evaluate.py val`** with every method, as a rehearsal. Fix anything that breaks. This is the last point at which anything may be changed.
- [ ] **Step 6: Run `jump/evaluate.py test --final`, then `ood --final`** (both with the off-grid times and with `consistency` for the network), **then `timing`** (CPU and `xpu`; solver on both devices; nothing else heavy running, and say what `uptime` showed).
- [ ] **Step 7: Check C1 to C4** from the Spec against `jump/results/test.json` and write each as met or not met with its numbers into `jump/results/verdict.json`.
- [ ] **Step 8: Checkpoint.** Report the full table and the verdict.

---

### Task 11: The notebook

**Files:**
- Create: `water jump.ipynb`
- Modify: `tests/test_jump.py` (tests on the trained weights)

**Interfaces:**
- Consumes: `JumpOperator.load("jump/jump_net.pt")`, `jump/results/*.json`, `helpers.make_grid`, `helpers.plot_fields`, `helpers.Run`, `paper.make_stepper`, `paper.dome`

**Decisions:**
- Same shape as `water drop.ipynb`: a parameters cell with a list of drops `(x, y, radius)` and a time, then the network's answer, the solver's answer, their difference, and the times each took.
- Sections after that: jumping to several times from one start; a rollout against a single jump; one out-of-distribution field where it does badly, shown as it is; the results table and the verdict on C1 to C4 read from the JSON files; what is fixed (grid, sheet, paper, 6 to 600 s) and that it was trained on solver output.
- State plainly that the baselines were fitted on the same training trajectories and that test fields were opened once.
- Tests on the trained weights, with thresholds set from **validation** numbers (twice the validation 95th percentile), skipped with a printed notice if `jump/jump_net.pt` is absent: agrees with the solver on the notebook's drop `(0.5, 0.5, 0.1)` at 60 and 600 s; keeps the water; flipping the input flips the output to within the threshold.

- [ ] **Step 1: Write the tests on the trained weights** as described, with the thresholds computed from `jump/results/val.json`.
- [ ] **Step 2: Run the tests.** Expected: all pass (they exercise weights that already exist; a failure here is a finding to report, not a threshold to loosen).
- [ ] **Step 3: Write `water jump.ipynb`** and execute it: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace "water jump.ipynb"`. Expected: no error outputs.
- [ ] **Step 4: Look at every figure** in the executed notebook and check each against the numbers printed beside it.
- [ ] **Step 5: Checkpoint.** Final report: the verdict, the table, what the network cannot do, and anything changed after a `--final` run.

---

## Compute budget

| Step | Time |
|---|---|
| Dataset (Task 1) | about 10 minutes |
| Baseline fits (Tasks 3 to 5) | under 1 hour in all |
| Smoke run, full run (Task 7) | 0.25 h + 6 h |
| Ablations (Task 8) | 3 to 4 h |
| Evaluation (Task 10) | under 1 hour |

About 12 hours of machine time, most of it unattended on the GPU, and about 13 GB of disk under `jump/data/`.
