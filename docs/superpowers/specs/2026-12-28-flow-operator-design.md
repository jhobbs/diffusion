# A neural solution operator for the water drop (LETd), learned from the solver

**Why.** The solver reaches a time by stepping through all earlier ones. We want its answer at any time in one
evaluation, much faster, for any starting field. LETd has no exact solutions, so this one learns from solver runs
(the user's decision, 2026-12-28; the PINNs stay trained on the equation alone).

**What.** `flow(w0, t)`: the water `t` seconds after `w0`, 0 to 600 s, on the 129 x 129 grid of a 5 cm sheet, LETd
diffusivity, water only.

**Semigroup.** `flow(flow(w0, s), t) = flow(w0, s + t)`, to within a measured error, not by construction (approved). It
is trained for: two jumps in a row must match one long jump and the solver.

## Approaches

1. **One network told the time, trained on single and double jumps (chosen).** The power-law jump's U-Net, which has the
   start at t = 0, the sheet's water, the walls, even sheets, flips and turns exact.
2. **Exact by construction:** an invertible network, a linear decay in its hidden variables, and the inverse. The
   earlier linear methods in `experiments/jump` were 3 to 15% wrong. One short trial.
3. **One short step, repeated.** Exact for whole steps only, slower for long jumps, errors add up. Not tried.

## Data

Solver runs at N = 129, tol 1e-4 (within 4e-6 of tol 1e-5). About 10,000 to train on: drops, shapes, noise, bands; each
kept at its start and 25 random times up to 600 s, any two of which make an example. 100 to validate, 200 to test, at
fixed times; the test runs are scored once a design is chosen.

## Targets, on the test runs

Errors against the solver, in units of w (1 = saturated), for jumps of 6, 30, 60, 120, 300 and 600 s from the start and
from the middle of a run:

- average over the sheet at most 0.0005, and largest at most 0.01, each in 95% of the runs at every jump;
- two jumps against one: the same two limits;
- at least 20 times faster than the solver for 600 s, on the same machine.

**Changed on the way:** the starts now include hard ones (sharp, saturated, thin), some kinds are held out, times go down to 0.1 s and
answers stay within the start's range. Results: `experiments/flow/RESULTS.md`.

Lambda: at most $20, with a watchdog that ends the machine. Weights and data never go into git.
