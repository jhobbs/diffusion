# A jump network trained on the equation alone: constant D first

Draft for approval, 2026-12-26. Nothing is built yet.

## Why

The jump network in `experiments/jump` learned from solver runs. Its worst cases were bad (largest error 13 to 33% of the range in
one field in twenty), and it could only be scored against the solver. The aim now is a network that learns from the equation itself,
with the solver as a checker only, and that is scored only where an exact answer exists.

Constant D is the first step because it is the simplest case:

- The equation is linear: `w_t = D laplacian(w)`, no-flux edges.
- One number describes every case: `tau = D t / (sheet side)^2`. One network covers every D, sheet size and time.
- Every starting field has an exact answer, so every score is against the truth.

It is also a case where the network is of no practical use: the solver already takes any constant-D jump exactly in time, in one step.
This step proves the training method. The cases that matter come after it: `D0 w^p` (scored on Barenblatt), then LETd.

## Goals

- A network `jump(w0, tau)`: any starting field on the grid, and a time, to the field that much later, in one evaluation.
- Trained with no solver output at all: only random starting fields and the equation.
- Scored only against exact solutions, reporting the worst case, not only the average.

Not goals: beating the solver's speed here; dyes; any D that depends on w (next steps); other grids than the one it is trained on.

## Approaches

1. **The equation's residual in time (chosen).** The network gives `w(tau)`. Training asks that its rate of change with `tau` equals the
   grid's Laplacian of its own answer, at random times, for random starting fields. The rate comes from automatic differentiation (the
   jump experiment's training code already does this). No answer is ever shown to it.
2. Consistency between jumps: one long jump must equal two shorter ones, the last made by one small solver step. This leans on the
   solver's step, errors pile up along the chain, and the similar "semigroup" term did not help the earlier network.
3. A classic PINN, a function of (x, y, t) for one starting field, like the water drop's. It needs new training for every field, which
   was judged not useful.

## Design

**What the network is.** A U-Net like the jump experiment's (convolutions, the time fed to every block, attention at the coarsest
level), on one grid, 129 x 129, the grid `docs/models.md` scores the solver on. Inputs: the starting field and `tau`, from 0 to 0.05
(by 0.05 a pattern of one half wave across the sheet has faded to 0.6 of its height, and fine detail is gone).

**Built in, not learned:**
- *The start.* The answer is the starting field plus a change that is zero at `tau = 0`.
- *The water and the walls.* The network does not give the change itself. It gives the water moved across each face between
  neighbouring grid points, and there are no faces beyond the sheet's edge. So no water crosses the walls and the total is kept, both to
  rounding, whatever the network says. (This replaces rescaling the answer afterwards, which the earlier network needed.)
- *Ghost points, once.* Where a layer needs values beyond the edge, the input is extended once by 16 ghost points and the result
  cropped. The earlier network re-made them in every layer, which gave it the wrong slope at the walls.

**Training.** Each step draws fresh random starting fields (the jump experiment's generator: drops, shapes, noise; no solver runs
behind them) and random times, and lowers the residual `dw/dtau - laplacian(w)` on the grid, with the solver's own Laplacian (flux
form, half cells at the edges). On this laptop's GPU.

**A check that needs no exact answer.** For this equation the error cannot grow faster than the residual feeds it: the
root-mean-square error at `tau` is at most the residual's root-mean-square size added up from 0 to `tau`. So the network can report a
bound on its own error for any field. The design tests that bound against the true error wherever the truth is known.

**Scoring: only against exact solutions**, all from `diffusion.exact`:
- Gaussians of several widths and places, while they are clear of the edges (`tau` up to about 0.005).
- Cosine patterns, over the whole range of `tau`.
- Sums of cosine patterns: also exact, because the equation is linear. This gives exact answers for fields as varied as the ones it
  trains on. (An addition to the two cases named so far.)

Reported for each: the largest and the average error as shares of the peak, the worst case over all scored fields and times, and the
solver's error on the same grid beside it. The network is trained on the grid's equation, so it cannot be more accurate than the grid:
the solver's 0.14% largest error on the Gaussian is the floor.

**Targets (proposed; unknown whether they can be met).** In the worst scored case: largest error at most 1% of the peak, average at
most 0.1%. The residual bound must hold in every scored case. Training budget: 3 hours in all on the laptop. If the targets are not
met by then, stop and report what it reached and where it fails.

**Where it goes.** `experiments/equation_jump/` while it is unproven, with tests in `tests/` that use it only from outside. If it
meets the targets it moves to `diffusion/networks/` and gets a row in `docs/models.md`, measured by `benchmarks/performance.py`.

## Left to the builder

The exact form of the change's dependence on `tau` near 0; how times are drawn; width, batch size and learning rate; the exact
extension of `diffusion.exact` for sums of cosine patterns.

## Risks

- Residual training is known to be harder to optimise than fitting data. That is the question this step answers, on the case where
  the answer is cheapest to check.
- The face-flux output is new here and untested. The fallback is the earlier form (the change itself, rescaled to keep the water).

## Changed during the build (2026-12-26)

Two things were changed after short trials, before the timed training began.

- **What the network gives.** Not the water moved across each face, but a field that is blended with the start:
  `w = (1 - g) w0 + g (field - its mean + the start's mean)`, `g = tau / (tau + h^2)`. The answer is still the start
  exactly at `tau = 0`, and the sheet's water is still kept to rounding, so none crosses the walls. What is given up is
  keeping water point by point. Reason: at long times the face amounts are large and depend on the whole sheet, and
  they were learned far more slowly. In a trial of 100 seconds each on a 65 x 65 grid the validation residual was
  1.07 for the face amounts, 0.43 for the fallback named above (the change, less its mean) and 0.07 for the blend.
- **The rate of change in training.** A difference between two answers a small step in time apart (5e-4 of the log
  scale of time) instead of automatic differentiation: 1.5 s per training step instead of 2.65 s, and the two residuals
  differ by 1e-5 of their size. The validation number, the bound and the scores use the exact derivative.

## Second design (2026-12-26, evening)

The first run missed the targets. The network was replaced by one that is linear in the starting field and the same
under the square's flips and turns, as the equation is for constant D, and the loss counts each field's residual as a
share of how far the field is from level. It meets the targets on the scored cases after one hour of training. It
cannot be carried over to a diffusivity that depends on w. Details: `experiments/equation_jump/RESULTS.md`.
