# Constant-D Equation Jump Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A network `jump(w0, tau)` for constant D, trained on the equation alone, scored only against exact solutions, with a verdict against fixed targets.

**Architecture:** A U-Net takes the starting field and the time and gives the water moved across each face between grid points; the answer is the start plus what arrives minus what leaves. Training lowers the residual `dw/dtau - laplacian(w)` on random fields, with the time derivative from forward-mode differentiation. Scoring compares with `diffusion.exact`, with the solver beside it.

**Tech Stack:** Python 3.14 in `.venv` (run as `.venv/bin/python`), PyTorch 2.16 (`device="xpu"` is the Intel GPU), the `diffusion` package (installed editable).

**Spec:** `docs/superpowers/specs/2026-12-26-constant-d-pinn-design.md`

## Global Constraints

- Training uses no solver output: `fields.py`, `physics.py`, `model.py` and `train.py` do not import `make_stepper`. Only `score.py` and the tests may.
- One grid for the trained network: 129 x 129. Time: `tau = D t / side^2`, from 0 to `TAU_MAX = 0.05`.
- Targets, in the worst scored case: largest error at most 1% of the answer's peak (`LARGEST = 0.01`), average at most 0.1% (`AVERAGE = 0.001`); the residual bound holds in every scored case.
- Training budget: 3 hours in all, counting every run longer than 2 minutes. When it is spent, stop and report.
- Tests are plain scripts ending in the usual `__main__` runner (`PASS`/`FAIL` lines, `k/n passed`); run as `.venv/bin/python tests/test_x.py`. They use only public names (no leading underscore) and add no accessors for testing.
- PyTorch for all arithmetic in new code (numpy only for seeded random numbers, as `experiments/jump/data.py` does).
- Heavy jobs (training, scoring on the GPU, the full test suite) run one at a time.
- Commit on `main` after each task (the first commit also adds this plan and its spec). Never branch, never push. End each commit message with `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`.
- Wording in code and reports: LETd is a diffusivity model, not a paper; edges are no-flux walls with ghost points.
- `experiments/jump/` is not changed (its saved data depend on it).

## Review Focus

1. **A field of the wrong size, with NaN, or a time outside 0 to 0.05:** refused with a `ValueError` that says what is allowed (Task 3).
2. **`tau = 0` and a tiny `tau` (1e-9):** the start exactly, and nearly the start, never NaN (Task 3).
3. **A flat field:** must stay flat. Nothing builds this in, so it is scored: the family `flat` (Task 5). A dry sheet has no peak to take a share of, so it is reported in absolute terms (Task 6).
4. **Values below 0 or above 1:** not prevented (clamping would lose water). Every scored row carries the answer's lowest and highest value, and the report gives the worst (Tasks 5, 6).
5. **One time for many fields, one per field, or a mismatched count:** the first two work, the third is refused (Task 3).

## Files

| File | Holds |
|---|---|
| `diffusion/exact.py` (modify) | `cosines`: a sum of cosine patterns |
| `experiments/equation_jump/__init__.py` | empty |
| `experiments/equation_jump/physics.py` | the time scale, the grid's Laplacian, the residual, the error bound |
| `experiments/equation_jump/model.py` | `FluxNet`, `EquationJump`, `tau_of` |
| `experiments/equation_jump/fields.py` | random starting fields on any grid |
| `experiments/equation_jump/train.py` | the training loop and its validation number |
| `experiments/equation_jump/score.py` | the scored cases, the solver as a jump, scores, verdict |
| `experiments/equation_jump/.gitignore` | `runs/`, `*.pt`, `__pycache__/` |
| `tests/test_exact.py` (modify), `tests/test_equation_jump.py` | tests |

`tests/test_equation_jump.py` starts like `tests/test_jump.py`: it puts `experiments/` on `sys.path` and imports `from equation_jump import fields, model, physics, score, train`.

---

### Task 1: Sums of cosine patterns

**Files:** Modify `diffusion/exact.py`; Test `tests/test_exact.py`

**Interfaces:**
- Produces: `exact.cosines(X, Y, t, D, amplitudes, mean=0.5)` with `amplitudes = {(k, l): a}`; arrays or tensors, like `exact.cosine`.

- [ ] **Step 1: Write the failing test** (it uses the file's `X`, `Y`, `T`, `rate`, `laplacian`)

```python
def test_cosines_is_the_sum_of_its_patterns_and_solves_the_equation():
    amplitudes = {(1, 0): 0.2, (2, 3): -0.1, (0, 4): 0.05}
    f = lambda t: exact.cosines(X, Y, t, D=0.01, amplitudes=amplitudes, mean=0.4)
    parts = sum(exact.cosine(X, Y, T, 0.01, m, 0.0, a) for m, a in amplitudes.items())
    assert np.allclose(f(T), 0.4 + parts, rtol=0, atol=1e-15)
    assert np.abs(rate(f) - 0.01 * laplacian(f(T))).max() < 1e-3 * np.abs(rate(f)).max()
    assert isinstance(exact.cosines(torch.as_tensor(X), torch.as_tensor(Y), T, 0.01, amplitudes), torch.Tensor)
```

- [ ] **Step 2: Run** `.venv/bin/python tests/test_exact.py`. Expected: FAIL, `module 'diffusion.exact' has no attribute 'cosines'`.
- [ ] **Step 3: Implement `cosines`**, and name it in the module docstring's list.
- [ ] **Step 4: Run** the same. Expected: `5/5 passed`.
- [ ] **Step 5: Commit** `exact: sums of cosine patterns`.

---

### Task 2: The equation on the grid

**Files:** Create `experiments/equation_jump/__init__.py`, `.gitignore`, `physics.py`; Test `tests/test_equation_jump.py`

**Interfaces:**
- Produces, all in `physics`, for fields `(B, N, N)` and times `(B,)`, in the precision and on the device of what they are given:
  - `TAU_MAX = 0.05`; `spacing2(N) -> float`, `h^2 = 1 / (N - 1)^2`.
  - `place(tau, N)`: the time on a log scale, `log1p(tau / h^2) / log1p(TAU_MAX / h^2)`, 0 to 1. `time_at(s, N)`: its inverse.
  - `moved(across, up) -> (B, N, N)`: the change of `w` when `across` `(B, N-1, N)` is the water moved from each point to its neighbour in `x`, and `up` `(B, N, N-1)` in `y`, in units of a whole cell. An edge point owns half a cell, as in `frozen_operator` of `experiments/jump/physics.py`.
  - `laplacian(w) -> (B, N, N)`: on the unit square, per unit of `tau`. It is `moved` of the differences between neighbours, divided by `h^2`.
  - `rms(v) -> (B,)`: root mean square over the sheet, weighted by `diffusion.cell_areas`.
  - `residual(jump, w0, tau) -> (w, scaled)`: `w = jump(w0, tau)` and `scaled = (tau + h^2) * (dw/dtau - laplacian(w))`, the derivative by `torch.func.jvp` (as `_step_loss` in `experiments/jump/train.py`). `jump` is any differentiable callable `(w0, tau) -> w`.
  - `bound(jump, w0, tau, steps=16) -> (B,)`: `log1p(TAU_MAX / h^2)` times the integral of `rms(scaled)` over the log-scale time from 0 to `place(tau, N)`, by the midpoint rule with `steps` points. This is the integral of the residual's rms over `tau`, which bounds the rms error against the grid's exact answer.

- [ ] **Step 1: Write the failing tests**

```python
N = 33
x, h, X, Y = make_grid(N)
X, Y = torch.as_tensor(X), torch.as_tensor(Y)
mode = torch.cos(math.pi * X) * torch.cos(2 * math.pi * Y)
RATE = 4 / h**2 * (math.sin(math.pi * h / 2)**2 + math.sin(math.pi * h)**2)     # the grid's own decay rate of this pattern
START = (0.5 + 0.3 * mode).expand(3, N, N)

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
```

- [ ] **Step 2: Run** `.venv/bin/python tests/test_equation_jump.py`. Expected: fails on `import physics` (no module).
- [ ] **Step 3: Implement `physics.py`** to the Interfaces above.
- [ ] **Step 4: Run** the same. Expected: `4/4 passed`.
- [ ] **Step 5: Commit** `equation jump: the equation on the grid, its residual and error bound`.

---

### Task 3: The network

**Files:** Create `experiments/equation_jump/model.py`; Test `tests/test_equation_jump.py`

**Interfaces:**
- Consumes: `physics.place`, `physics.moved`, `physics.spacing2`, `physics.bound`, `physics.TAU_MAX`.
- Produces, in `model`:
  - `GHOSTS = 16`.
  - `FluxNet(width=24)`, `forward(w0 (B, N, N), s (B,)) -> (across (B, N-1, N), up (B, N, N-1))`. The blocks, time features and attention of `JumpNet` in `experiments/jump/model.py`, with these differences. The input is the field alone, extended once by `GHOSTS` ghost points on every side (the mirror image about the edge points), and every convolution pads with zeros. Sizes halve as `2n - 1 -> n` (161, 81, 41, 21, 11 for N = 129) and grow back by bilinear interpolation to the kept size with `align_corners=True`. The last layer has two channels and small random weights (std 0.01), not zeros. The result is cropped to the sheet; `across` is channel 0 without its last row in `x`, `up` channel 1 without its last column in `y`.
  - `EquationJump`: `fresh(width, N, seed=0)` (class method; `(N - 1) % 16 == 0` or `ValueError`), `.N`, `.net`, `.device`, `.to(device=None, dtype=None)` (returns itself), `.raw(w0, tau)`, `__call__(w0, tau)`, `.bound(w0, tau, steps=16)`, `.save(path)`, `load(path, device="cpu")` (class method; the file holds width, N and weights).
  - `raw(w0, tau) = w0 + moved(*(gate * flux for flux in net(w0, place(tau, N))))` with `gate = tau / (tau + h^2)`: exactly `w0` at `tau = 0`. No checks; gradients flow, through `tau` too.
  - `__call__`: `w0` is `(N, N)` or `(B, N, N)`, anything `torch.as_tensor` takes; `tau` a number or one per field. Returns a tensor on the network's device in its precision, `(N, N)` for a single field. No gradients. Refusals: see the test.
  - `tau_of(D, t, sheet=1.0) -> float`: `D * t / sheet**2`.

- [ ] **Step 1: Write the failing tests**

```python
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
        model.EquationJump.fresh(width=8, N=30)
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
```

- [ ] **Step 2: Run** `.venv/bin/python tests/test_equation_jump.py`. Expected: fails on `import model`.
- [ ] **Step 3: Implement `model.py`** to the Interfaces above.
- [ ] **Step 4: Run** the same. Expected: `10/10 passed`.
- [ ] **Step 5: Commit** `equation jump: a network that moves water between points`.

---

### Task 4: Starting fields and training

**Files:** Create `experiments/equation_jump/fields.py`, `train.py`; Test `tests/test_equation_jump.py`

**Interfaces:**
- Consumes: `model.EquationJump`, `physics.residual`, `physics.time_at`, `physics.rms`.
- Produces:
  - `fields.random_field(seed, N) -> (w (N, N) float64, kind)`: the recipes of `_drops`, `_shapes`, `_noise` and `random_field` in `experiments/jump/data.py` (kinds `"drops"`, `"shapes"`, `"noise"` at 0.6, 0.2, 0.2; at least 0.002 of the sheet's water), on the grid of `N` points.
  - `train.validation(op) -> float`: the rms of `scaled` (`physics.residual`) over 32 fixed fields (seeds 900000 to 900031) at four fixed times each, `place = 0.125, 0.375, 0.625, 0.875`. No solver, no exact answers.
  - `train.train(name, hours=None, steps=None, width=24, batch=16, lr=3e-4, N=129, device="xpu", out_dir="experiments/equation_jump/runs", init=None, seed=0) -> {"first_loss", "last_loss", "best_val", "best_path"}`. Each step: `batch` fresh fields (seeds `1000 + seed * 10**7 + step * batch + i`, made one batch ahead in a thread), times `time_at(u, N)` with `u` uniform in 0 to 1, loss = mean of `scaled**2`. Everything else as `train` in `experiments/jump/train.py`: AdamW, warm-up, cosine decay, gradients clipped at 1, averaged weights kept and judged, a log line every 200 steps, `log.txt`, `best.pt` (lowest `validation`, checked every 500 steps and at the end) and `last.pt`. `first_loss` and `last_loss` are means over ten steps.
  - Command line: `train.py NAME [--hours h] [--steps n] [--width 24] [--batch 16] [--lr 3e-4] [--device xpu] [--init weights.pt] [--seed 0]`.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run** `.venv/bin/python tests/test_equation_jump.py`. Expected: fails on `import fields`.
- [ ] **Step 3: Implement `fields.py` and `train.py`** to the Interfaces above.
- [ ] **Step 4: Run** the same. Expected: `12/12 passed`, in under a minute.
- [ ] **Step 5: Commit** `equation jump: random starting fields and training on the residual`.

---

### Task 5: Scoring against exact solutions

**Files:** Create `experiments/equation_jump/score.py`; Test `tests/test_equation_jump.py`

**Interfaces:**
- Consumes: `diffusion.exact` (`gaussian`, `cosine`, `cosines`, all with `D = 1`, `t = tau`), `diffusion.make_stepper`, `physics.rms`, `model.EquationJump`.
- Produces, in `score`:
  - `LARGEST, AVERAGE = 0.01, 0.001`; `TIMES = (0.0005, 0.002, 0.005, 0.02, 0.05)`.
  - `Case(family, name, start, tau, answer)`: tensors `(N, N)` float64; `start` is the exact solution at `t = 0`.
  - `cases(N=129) -> [Case]`:
    - `"gaussian"`: widths 0.03, 0.05, 0.08; places (0.5, 0.5), (0.4, 0.6); times 0.0005, 0.002, 0.005; kept only if the nearest edge is at least 4.5 standard deviations away at that time (`sigma^2 = width^2 + 2 tau`). 12 cases.
    - `"cosine"`: modes (1, 0), (1, 2), (3, 2), (5, 4); mean 0.5, amplitude 0.3; every time of `TIMES`. 20 cases.
    - `"sums"`: seeds 0 to 7; six different modes `(k, l)` with `k, l` in 0 to 8, not (0, 0); amplitudes normal over `sqrt(1 + k^2 + l^2)`, scaled so their absolute values add up to 0.4; mean 0.5; every time of `TIMES`. 40 cases.
    - `"flat"`: 0.7 everywhere; times 0.0005, 0.005, 0.05. 3 cases.
  - `solver_jump(w0, tau)`: the solver as a jump, one step of `make_stepper(N, tau, lambda w: 1 + 0 * w)` per field (exact in time for constant D).
  - `score(jump, N=129, bound=None) -> [row]`: one dict per case: `family`, `name`, `tau`, `largest` and `average` (the largest, and the area-weighted mean, absolute error over the answer's largest absolute value), `rms` (absolute), `lowest`, `highest` (of the jump's answer), and `bound` if a `bound(w0, tau)` callable is given. `jump` gets float64 tensors `(B, N, N)` and `(B,)` on the processor; what it returns is brought back to them.
  - `verdict(rows, solver_rows=None) -> {"largest", "average", "bound_holds", "met"}`: the worst `largest` and `average`; `bound_holds` is `None` without bounds or solver rows, else whether `rms <= 1.1 * (bound + the solver's rms)` in every case (the bound is against the grid's exact answer, the solver's error is the grid's, and 10% allows for the bound's sampling in time); `met` needs both targets and `bound_holds is not False`.
  - Command line: `score.py WEIGHTS [--device xpu]` prints, per family, the worst `largest` and `average` for the network and for the solver, the widest bound, the lowest and highest value, and the verdict; writes `experiments/equation_jump/results.json` (rows for both, and the verdict).

- [ ] **Step 1: Write the failing tests**

```python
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
```

(Measured beforehand: the solver's worst `largest` on these cases is 0.43%, on the narrowest Gaussian; its worst `average` is 0.011%.)

- [ ] **Step 2: Run** `.venv/bin/python tests/test_equation_jump.py`. Expected: fails on `import score`.
- [ ] **Step 3: Implement `score.py`** to the Interfaces above.
- [ ] **Step 4: Run** the same. Expected: `15/15 passed`. Then run every test file of `tests/` (in parallel, one thread each) and expect each to pass.
- [ ] **Step 5: Commit** `equation jump: scores against exact solutions, and the verdict`.

---

### Task 6: Train, score, report

**Files:** Create `experiments/equation_jump/RESULTS.md`, `results.json` (written by `score.py`)

**Interfaces:**
- Consumes: `train.py` and `score.py` command lines.

- [ ] **Step 1: Smoke run** (9 minutes): `.venv/bin/python experiments/equation_jump/train.py smoke --hours 0.15 --width 16`, then `score.py experiments/equation_jump/runs/smoke/best.pt`.
  Expected: the validation number at the end is under half its first value, and the worst `largest` is below that of a jump that does nothing (print it from `score.score(lambda w0, tau: w0)`).
  If not: find the cause (superpowers:systematic-debugging) and repeat the smoke run once, within the budget. If that fails too, go to Step 4 with what there is.
- [ ] **Step 2: The main run**, alone on the machine, in the background: `train.py main --hours 2.5 --width 24`. Expected: `runs/main/best.pt`, and a log whose validation number falls.
- [ ] **Step 3: Score it**: `score.py experiments/equation_jump/runs/main/best.pt`. Expected: the table and `results.json`.
- [ ] **Step 4: Write `RESULTS.md`**, from `results.json` and the logs, with no number that was not measured:
  - what was trained (width, weights, steps, hours, device) and that no solver output was used;
  - per family, the worst `largest` and `average` error for the network and for the solver, and the case where the network is worst;
  - the bound: whether it held in every case, and how far above the true error it was (smallest and largest ratio);
  - the lowest and highest value in any answer; a dry sheet's largest absolute value at `tau = 0.05`;
  - seconds per jump, the network on the GPU and the solver on the processor;
  - the verdict against the targets, and the training hours used of 3;
  - if the targets were missed: where it fails (family, time, place on the sheet), and what the logs suggest.
- [ ] **Step 5: Commit** `equation jump: results of the first run` (code, `RESULTS.md`, `results.json`; weights stay out of git).

---

### Task 7: Hand back

- [ ] **Step 1: Report to the user** the verdict and the table of Task 6.
- [ ] **Step 2: If the targets were met**, ask before promoting. The user's decision (2026-12-26): the weights (about 13 MB) never go into the git history; they may go to GitHub only through its storage for large files (Git LFS, or a file attached to a release). Promotion to `diffusion/networks/` with a row in `docs/models.md`, if wanted, gets its own short plan.
- [ ] **Step 3: If they were not met**, propose the next step from the evidence (more training, the spec's fallback output, or a change of loss), and wait.
