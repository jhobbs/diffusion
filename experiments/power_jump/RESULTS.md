# Power-law jump, D = D0 w^p: results (2026-12-28)

A network that takes any starting field on a 129 x 129 grid and gives it a time `tau = D0 t / side^2` later (0 to 0.05).
Trained on the equation alone: no solver output, no exact solution.

- **p = 1 meets its targets on the scored cases.** On fresh cases one largest error of 120 is just over (3.04%, target 3%).
- **p = 2 does not meet its target**: 20 of 135 scored cases miss it. The solver misses it in 6 of them.

Errors are shares of the answer's peak, in the worst case. "Fresh" cases were drawn at random (`--unseen 2028`) and had
no part in choosing anything (the first such set, 2027, was used up on an earlier p = 1 network); counts leave out the evenly wet sheets, which are exact.

| | Cases | Network: average | Network: largest | Over 0.2% average | Solver: average | Solver: largest | Solver over 0.2% |
|---|---|---|---|---|---|---|---|
| p = 1, scored | 130 | 0.17% | 2.5% | 0 | 0.051% | 2.3% | 0 |
| p = 1, fresh | 120 | 0.15% | 3.04% | 0 | 0.046% | 2.8% | 0 |
| p = 2, scored | 135 | 0.34% | 11.7% | 20 | 0.24% | 11.4% | 6 |
| p = 2, fresh | 120 | 0.29% | 12.0% | 8 | 0.19% | 13.4% | 0 |

Targets: average 0.2% for both; largest 3% for p = 1 only. The median case has an average error of 0.06% (p = 1) and
0.10% (p = 2) on the scored cases. The large errors at one point sit at the drop's sharp edge, where the solver has them
too.

For p = 2 the misses are mostly the network's own. The solver passes 14 of the 20 scored cases it misses, and all 8 of
the fresh ones. All 20 are stripes, half of them wide ones that the solver has within 0.05% to 0.16%; the fresh misses
include a pair of drops (0.28%, solver 0.10%). In the other 6 the solver misses too, up to 0.24%: there the target was
set too low for this grid, from wider stripes on which the solver reaches 0.11%.

**Not covered by any exact case:** water reaching a wall, and drops merging. There only the bound speaks.

## Error bound

The bound is on the average error against the *grid's* exact answer, not the true one. The check therefore adds the
solver's error, which is the grid's own (and 2% for sampling in time), and so tested it held in all 517 cases. Taken
alone it is no limit on the true error: it is below it in 119 of the 505 uneven cases, down to 0.33 of it, mostly for
p = 2, where the grid's error is large. At the other end it is up to 55 times the true error.

## Speed

One jump to `tau = 0.05`, on this laptop: the network on the built-in GPU, the solver on the processor, p = 1, over the
23 scored cases of that length:

| | Median time | Worst average error |
|---|---|---|
| Network (p = 2's wider one: 48 ms) | 28 ms | 0.14% |
| Solver, 25 steps | 232 ms | 2.1% |
| Solver, 50 steps | 315 ms | 0.065% |
| Solver, 100 steps | 432 ms | 0.033% |

## The network

- An ordinary U-Net with activations, the same under the square's flips and turns, that sees a no-flux wall's ghost
  points. The start, the sheet's water, even sheets, and the effect of the peak (half as wet, `2^p` times slower) are
  exact whatever it learned.
- A jump longer than 0.02 (for a peak of 1) is made in two: a fifth of it, then the rest, when the peak is lower and
  the water slower. Chosen on the scored cases for p = 1, where it takes the worst average from 0.30% to 0.17%. For
  p = 2 it makes little difference.

| | Weights | Training |
|---|---|---|
| p = 1 | 395,264 (width 32) | 1.35 + 3 + 3 hours on the laptop, plus about 1.6 hours of trials |
| p = 2 | 1,277,696 (width 64) | 1 hour 40 minutes on a rented A100, from scratch |

p = 1 was planned for 3 hours and was extended twice. The A100 made a training step about 20 times faster than the laptop;
the session, with other p = 2 runs, took 3.3 hours and cost about $6.60.

## What helped, and what did not

p = 1, 4 minutes each on a 65 x 65 grid (solver: 4.6% / 0.19%), worst largest / average error:

| Variant | Largest | Average |
|---|---|---|
| Channel factors set by the local wetness, no activations (the design's choice) | 19.7% | 6.8% |
| Ordinary U-Net | 11.1% | 3.4% |
| Both together | 15.8% | 6.2% |
| U-Net, bands added to the starting fields | 13.6% | 3.4% |
| ... and the residual weighed by how long its error lasts | 9.3% | 3.1% |
| ... and the Muon optimiser | 5.8% | 0.78% |
| ... and width 32 | 6.8% | 0.72% |

- The weighing (`physics.lasting`) and Muon made the difference; Muon without the weighing did not (3.6%, though in that
  trial a mistake gave it a third of the steps).
- Stronger weighing (1.9%), batches of 8 (0.93%) and both networks together with the new recipe (0.99%) were worse.

p = 2: starting from the p = 1 weights, 3 hours on the laptop gave 0.43%; larger batches on the A100, 70 minutes, 0.34%
with 21 misses and a higher median (0.12%) than the wide network. The wide network's validation number stopped
improving in the last fifth of its run, so more of the same is unlikely to help much.

## To make them again

    .venv/bin/python experiments/power_jump/train.py main_p1 --p 1 --hours 1.35
    .venv/bin/python experiments/power_jump/train.py more_p1 --p 1 --hours 3 --seed 1 --init experiments/power_jump/runs/main_p1/best.pt
    .venv/bin/python experiments/power_jump/train.py third_p1 --p 1 --hours 3 --seed 2 --lr 5e-4 --init experiments/power_jump/runs/more_p1/best.pt
    .venv/bin/python experiments/power_jump/train.py wide_p2 --p 2 --hours 1.67 --width 64 --batch 32 --device cuda
    .venv/bin/python experiments/power_jump/score.py WEIGHTS [--unseen 2028]

A start's `tau` times its highest value to the power p must be at most 0.05; more is refused. The validation number that
picks the best weights is measured on fields without bands.

The weights are not in the repository. Each is one training run; other seeds were not tried.
