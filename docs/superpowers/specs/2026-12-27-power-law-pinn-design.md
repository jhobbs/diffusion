# A jump network for D = D0 w^p, trained on the equation alone

**Why.** Constant D is done (`experiments/equation_jump/RESULTS.md`), but it owes most of its accuracy to the equation
being linear. LETd is not linear. `D0 w^p` is the simplest diffusivity that depends on wetness and has exact solutions,
so it is where to learn whether this kind of network works without linearity.

**What.** `jump(w0, tau)` for any starting field on the 129 x 129 grid; `tau = D0 t / side^2`, 0 to 0.05. `D0` is the
diffusivity at `w = 1`, a constant; it only sets the clock. One training per `p`: p = 1 first, p = 2 after it.

## The equation

`dw/dtau = laplacian(F(w))`, `F(w) = w^(p+1) / (p+1)`, on the unit square with no-flux walls. For w below 0,
`F(w) = w max(w, 0)^p / (p+1)`, so F never decreases.

## Built in

- The start at `tau = 0`, the sheet's water, the walls, and the square's flips and turns: as for constant D.
- The peak: `jump(a w0, tau) = a jump(w0, a^p tau)`. The start is divided by its highest value first.
- An evenly wet sheet stays as it is, and a dry sheet stays dry.

## Error bound

The equation never makes the average difference between two fields larger (constant D had this for the rms). So the
**average** error is at most the residual's average size added up over time, and that is one of the scored numbers.

## Approaches

1. **Wetness-controlled (chosen).** The network that worked for constant D, with its channel factors set by the local
   wetness as well as the time. The field it works on is still the start less its mean.
2. **General U-Net** with activations and the same built-in facts. More flexible; the first constant-D design was of
   this kind and did badly. Tried against 1 in short runs before any long run.
3. **Many small learned steps.** Most like a solver; slower, and errors add up. Not tried.

## Scoring: exact solutions only

Drops (Barenblatt), stripes (the same solution in one direction), two drops until they touch, and an evenly wet sheet;
all only while clear of the walls. The solver is scored beside the network. No exact case has water reaching a wall or
drops merging: there only the bound speaks.

Solver at 129 x 129, worst largest / average error: p = 1: 1.6% / 0.027%; p = 2: 10% / 0.11%. The error is the
grid's, at the drop's sharp edge.

## Targets

- p = 1, worst scored case: average at most 0.2%, largest at most 3%; the bound holds.
- p = 2: average only, at most 0.2%.
- Also reported: a second set of cases, fixed by a seed now and scored once, after the design is chosen.
- Budget: 3 hours of training for p = 1, trials included. Then stop and report.

Weights never go into git history.

## What came of it (2026-12-28)

- The general U-Net (2) beat the wetness-controlled network (1) in the short trials and was kept; 1 was removed.
- Added: a residual weighed by how long the error it causes lasts, the Muon optimiser, bands among the starting fields,
  and long jumps made in two.
- p = 1 meets its targets on the scored cases, after 7.35 hours of training instead of 3. p = 2 misses its target
  in 20 of 135 cases (the solver in 6). Results: `experiments/power_jump/RESULTS.md`.
