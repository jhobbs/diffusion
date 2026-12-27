# Equation jump, constant D: results of the first run (2026-12-26)

**Verdict: the targets are not met.** In the worst scored case the largest error is 10.6% of the peak (target 1%)
and the average error is 3.5% (target 0.1%). The error bound held in all 75 cases. Drops on dry paper do best: 0.88%
largest, which is inside its target, and 0.25% average, which is 2.5 times its target. They are scored only up to
`tau = 0.005`, and their error rises with time. Patterns that wet the whole sheet are far off.

Every number here was measured; the per-case rows are in `results.json`.

## What was trained

- A network of 1,558,577 weights (width 16) for the 129 x 129 grid, giving the field a time `tau = D t / side^2`
  after any starting field, `tau` from 0 to 0.05, in one evaluation.
- Trained on the equation alone: random starting fields (drops, shapes, smooth landscapes), random times, and the
  loss is how far the answer is from obeying `dw/dtau = laplacian(w)`. No solver was run and no exact solution used.
- 730 steps (9 minutes) and then 13,431 more (2.5 hours), 16 fields per step, on the laptop's Intel Arc GPU.
- Training time used: 2.83 of the 3 hours allowed (2.65 in the two runs, 0.18 in six trials under two minutes each).

## Scores against exact solutions

Errors are shares of the answer's peak, in the worst case of each family. The solver's error is the grid's own.

| Family | Cases | Network: largest | Network: average | Solver: largest | Solver: average |
|---|---|---|---|---|---|
| Gaussian drops, clear of the walls | 12 | 0.88% | 0.25% | 0.43% | 0.006% |
| Cosine patterns | 20 | 7.2% | 3.3% | 0.018% | 0.008% |
| Sums of cosine patterns | 40 | 10.6% | 3.5% | 0.042% | 0.011% |
| An evenly wet sheet (0.7) | 3 | 1.2% | 0.20% | 0 | 0 |

For comparison, a jump that does nothing scores 1111% largest and 24% average.

The worst case is a sum of cosine patterns (seed 6) at `tau = 0.0005`: 10.6%, at a corner of the sheet; 7.7% when the
eight points nearest each wall are left out.

By time, worst largest / average error:

| tau | 0.0005 | 0.002 | 0.005 | 0.02 | 0.05 |
|---|---|---|---|---|---|
| Gaussian | 0.44% / 0.03% | 0.51% / 0.10% | 0.88% / 0.25% | | |
| Cosine | 7.2% / 3.3% | 6.3% / 3.1% | 5.0% / 2.3% | 3.3% / 1.8% | 3.2% / 1.6% |
| Sums | 10.6% / 3.4% | 6.8% / 3.5% | 5.5% / 2.9% | 3.6% / 2.0% | 2.9% / 1.6% |

## Where it fails

The network has learned how fast patterns fade, but on a sheet that is wet everywhere it makes them too strong, and
by how much depends on the level and on the pattern's size. The share of a cosine pattern (amplitude 0.3 about a
level of 0.5, as scored) that is left:

| Pattern | | tau 0.0001 | 0.0005 | 0.002 | 0.005 | 0.02 | 0.05 |
|---|---|---|---|---|---|---|---|
| (1, 0) | network | 1.10 | 1.13 | 1.10 | 1.04 | 0.89 | 0.67 |
| | exact | 1.00 | 1.00 | 0.98 | 0.95 | 0.82 | 0.61 |
| (3, 2) | network | 1.14 | 1.12 | 0.91 | 0.60 | 0.09 | 0.00 |
| | exact | 0.99 | 0.94 | 0.77 | 0.53 | 0.08 | 0.00 |
| (5, 4) | network | 1.12 | 0.97 | 0.52 | 0.15 | 0.00 | 0.00 |
| | exact | 0.96 | 0.82 | 0.45 | 0.13 | 0.00 | 0.00 |

After 9 minutes of training the same table showed every pattern fading at one rate whatever its wavelength; after
2.5 hours the rates differ as they should.

The excess is not one factor. For the pattern (1, 0) at other levels and sizes (these are not scored cases):

| Level and amplitude | Reaches dry paper | Share left at tau 0.0005 (exact 1.00) | at tau 0.05 (exact 0.61) |
|---|---|---|---|
| 0.3 +- 0.3 | yes | 1.01 | 0.64 |
| 0.5 +- 0.5 | yes | 1.02 | 0.60 |
| 0.5 +- 0.3 | no | 1.13 | 0.67 |
| 0.7 +- 0.3 | no | 1.28 | 0.72 |
| 0.5 +- 0.1 | no | 1.36 | 0.70 |
| 0.5 +- 0.02 | no | 1.45 | 0.78 |

So the exact equation's rule, that twice the pattern gives twice the answer and a raised level only raises the
answer, has not been learned: the error grows as the sheet gets wetter and as the pattern gets smaller. An evenly
wet sheet shows the same thing. Its largest change at `tau = 0.005`, where it should not change at all, is 0.0007
at level 0, 0.003 at 0.3 and 0.5, 0.008 at 0.7 (the scored level) and 0.019 at 1.0.

Two things about the scores follow. The scored level of 0.7 is not the worst evenly wet sheet. And an error counted
as a share of the peak is kind to a small pattern on a high level: 0.5 +- 0.02 is 45% too strong, but that is under
2% of its peak.

The cause was not tested. Two candidates:

- **What it was trained on.** Six in ten training fields are drops on dry paper, two in ten are shapes on dry paper,
  and the smooth landscapes are cut off at zero, so a field that is wet everywhere is rare in training. Patterns
  that reach dry paper are within a few percent, which fits this.
- **How the network is built.** Its first layers rescale what they are given, and there is no path that carries the
  starting field through unchanged in proportion, so nothing makes the answer follow the level and size of the start.

## The error bound

The bound (the residual's rms added up over time, found without the answer) held in every case: the true rms error
was at most 0.98 of the bound plus the grid's own error. (The check allows the bound to be 2% too small, because it
is a sum over 16 times; with 256 times it changes by less than 1%.) The bound was between 1.02 and 69 times the true error, so
it is safe but can be far too cautious, mostly at long times.

## Other measurements

- Water: kept to rounding in every case (the mean level changes by less than 1e-7, in single precision).
- Range: the lowest value in any answer was -0.0008 and the highest 0.9327 (nothing is clamped).
- A dry sheet stays dry to within 4.5e-4 after `tau = 0.05`.
- Speed: one jump takes 12 to 14 ms on the GPU; the solver takes 26 to 27 ms on the processor for the same field.

## How the training went

Validation residual (the exact residual on 32 fields never trained on): 0.036 at the start of the main run, 0.0125
at step 2,000, 0.0071 at 4,000, 0.0044 at 6,000, 0.0032 at 8,000, 0.0025 at 10,000, 0.0021 at 12,000, 0.0020 at the
end. It was still falling when the time ran out. The learning rate is lowered to nearly zero at the end of a run,
which probably explains part of the flattening; that was not tested.

The main run used the same seed as the 9-minute run, so its first 730 steps saw the same fields again.

## What was changed during the build

Both changes followed short trials, and both are in the design document.

- The network gives a field that is blended with the start, with its mean set to the start's, instead of the water
  moved across each face. In trials of 100 seconds each on a 65 x 65 grid the validation residual was 1.07 for the
  face amounts, 0.43 for the change less its mean, and 0.07 for the blend.
- Training takes the rate of change between two answers a small step in time apart: 1.5 s per step at width 24
  instead of 2.65 s with the exact derivative, with residuals that differ by 1e-5 of their size.
- The main run was width 16 continued from the 9-minute run, not width 24 from scratch: 0.67 s per step, so twice
  the steps.

## After the review

An independent review re-measured the scores and found them as reported. Three things were fixed afterwards, none of
which changes a score: the averaged weights no longer hold on to memory during training (about 0.85 GB over the main
run), the check of the bound allows 2% instead of 10%, and this report no longer says the excess is one factor.
