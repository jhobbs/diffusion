# Power-Law Jump Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A network `jump(w0, tau)` for `D = D0 w^p`, trained on the equation alone and scored on exact solutions, p = 1 first.

**Architecture:** `experiments/power_jump/` reuses the time scale, grid operators, starting fields and convolution of `experiments/equation_jump/`. The new parts are the nonlinear residual, a bound on the average error, and a U-Net whose channel factors depend on time and local wetness.

**Tech Stack:** Python 3.14 in `.venv`, PyTorch 2.16 (`xpu`), the `diffusion` package.

**Spec:** `docs/superpowers/specs/2026-12-27-power-law-pinn-design.md`

## Global Constraints

- No solver output and no exact solution in training; only `score.py` and tests may use them.
- p = 1 targets in the worst scored case: `AVERAGE = 0.002`, `LARGEST = 0.03`, bound holds. p = 2: `AVERAGE` only.
- Training budget for p = 1: 3 hours, trials included.
- Tests are black-box plain scripts. PyTorch for arithmetic. Heavy jobs one at a time.
- Work on `main`, no branches. Push only when asked. No weights in git (`runs/`, `*.pt` ignored).
- `experiments/equation_jump/` keeps its behaviour and its tests pass.

## Review Focus

1. Dry sheet: no division by its peak of 0; the answer is 0, not NaN (Task 2).
2. Slightly negative values, in the start or the answer: `F` finite and non-decreasing for p = 1, 2 and 1.5 (Task 1).
3. Faint start (peak 0.01) and `tau = 0`: finite; the start exactly (Task 2).
4. Weights trained for one p used for another: p is saved with them, and `jump.p` says which (Task 2).
5. Wrong size, NaN, `tau` out of range: refused as for constant D (Task 2).

---

### Task 1: Exact stripe and the equation

**Files:** Modify `diffusion/exact.py`, `tests/test_exact.py`; create `experiments/power_jump/{__init__,physics}.py`, `.gitignore`, `tests/test_power_jump.py`

**Interfaces — produces:**
- `exact.stripe(X, t, p, D0, at=0.5, radius=0.2, peak=1.0)`: `age = p radius^2 / (2 D0 (p+2) peak^p)`, `s = (1 + t/age)^(-1/(p+2))`, `w = peak s (1 - (X-at)^2 s^2 / radius^2)_+^(1/p)`.
- `physics.potential(w, p)`: F of the spec. `physics.residual(jump, w0, tau, p, step=None) -> (w, scaled)` as in `equation_jump.physics`, with `laplacian(potential(w, p))`.
- `physics.average(v) -> (B,)`: area-weighted mean of `|v|`. `physics.bound(jump, w0, tau, p, steps=16) -> (B,)`: the sum over time of `average(residual)`.

- [ ] **Tests first:** `stripe` keeps its water to 1e-3 and solves the equation away from its edge (as the Barenblatt test does); `laplacian(potential(w, 1))` equals the solver's rate for `D = w` on a smooth positive field to 1e-3; `potential` is finite and non-decreasing on [-0.1, 1] for p = 1, 1.5, 2; for the jump "do nothing" from a drop, the true average error against the solver is at most 1.02 x the bound with 64 steps; for p = 0 the residual equals `equation_jump.physics.residual`.
- [ ] Run, see them fail; implement; run, see them pass.

### Task 2: The network

**Files:** Create `experiments/power_jump/model.py`; test `tests/test_power_jump.py`

**Interfaces — produces:** `PowerJump.fresh(width, N, p, seed=0, kind="wetness")`, `.p`, `.N`, `.raw`, `__call__`, `.bound`, `.save`, `.load`, `.to`, with `EquationJump`'s meanings and refusals.
- `raw`: `m` = the start's highest value (at least 1e-6), `u0 = w0 / m`, `T = tau m^p`; `u = u0 + g (field - mean(field) - d)`, `d = u0 - mean(u0)`, `g = T / (T + h^2)`; answer `m u`.
- `kind="wetness"`: `LinearNet`'s layout on `d`; at each level the factors come from a 1 x 1 layer on `silu(conv(u0 at this level) + layer(time))`. `u0` at a level is every second point of the one above. No constant terms on the field's path.
- `kind="general"`: the same layout and convolutions with `silu` on the field's path, `d` and `u0` as input, its output multiplied by the rms of `d`.

- [ ] **Tests first, both kinds:** start exact at `tau = 0`; water to 1e-12; even sheet stays to 1e-12; dry sheet gives 0; `jump(0.5 w0, tau) = 0.5 jump(w0, 0.5^p tau)` to 1e-12; flips and turns; refusals; a peak of 0.01 gives finite values; save and load keep `p`, `kind` and the answers.
- [ ] Run, see them fail; implement; run, see them pass.

### Task 3: Training

**Files:** Create `experiments/power_jump/train.py`; test `tests/test_power_jump.py`

**Interfaces — produces:** `train(name, p=1, kind="wetness", ...)` and `validation(op)`, otherwise `equation_jump/train.py`'s options, relative loss, seeds and files.

- [ ] **Test first:** 60 steps at N = 33, width 8 on the processor lower the loss, and the best weights load with the same validation number.
- [ ] Run, see it fail; implement; run, see it pass.

### Task 4: Scoring

**Files:** Create `experiments/power_jump/score.py`; test `tests/test_power_jump.py`

**Interfaces — produces:** `cases(p, N=129)`, `unseen(p, N=129)` (seed 2027, 40 per family), `solver_jump(w0, tau, p)` (steps of at most 1e-4), `score`, `verdict`, and a command line like `equation_jump/score.py`'s with `--unseen`.
- `cases`: drops of radius 0.1, 0.15, 0.2, peaks 1 and 0.5, at (0.5, 0.5) and (0.4, 0.6); stripes of the same radii and peaks at 0.5 and 0.4; three pairs of drops; even sheets 0.3 and 0.7; `tau` 0.0005, 0.002, 0.005, 0.02, 0.05. Kept only while the water's edge is at least two spacings from the walls and, for pairs, from the other drop.

- [ ] **Tests first:** every case is clear of the walls at its time and the pairs do not overlap; the solver meets p = 1's targets; doing nothing fails.
- [ ] Run, see them fail; implement; run, see them pass; run the full suite, files in parallel.

### Task 5: Trials, training, report

- [ ] Trials: both kinds at N = 65 and p = 1, 4 minutes each; then the better one at N = 129, 10 minutes. If neither beats 5% average, find out why before training longer.
- [ ] Main run within what is left of the 3 hours; score; then `--unseen` once.
- [ ] If p = 1 meets its targets: train p = 2 the same way, at most 1.5 hours.
- [ ] `RESULTS.md`: the scores of both sets, the solver's beside them, the bound, the trials, and what failed.
- [ ] Independent review of the whole change; fix what matters; report to the user.
