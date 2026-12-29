# Training notes: what we learned, for the next and bigger models

A running notebook across the network experiments. Each line says how sure it is: **(tested)** = compared with everything else
the same, **(once)** = seen in one run or with other things changed too, **(guess)** = not tested. Details are in each
experiment's RESULTS.md. Add to it after every stage, failures included.

## Building the network

- Make exact whatever can be exact: the start at t = 0, the total water, no-flux walls (ghost points), flips and turns, an even
  sheet. It holds at any accuracy, and the tests can check it before any training. (once, in all three networks)
- Use the equation's own structure. Constant D is linear in the start, and a network linear in the start met targets that a general
  one missed. For w^p the general U-Net beat a cleverer one steered by the local wetness, 3.4% against 6.8%. (tested)
- First guess: LETd water moves slowly, so predict the *change* from the start, not the blend with an even sheet: 40% lower loss and
  20% lower validation error at N = 33. (tested, small)
- Give the network the log of the local diffusivity when it varies ten-thousand-fold. Floor it: LETd's D is exactly 0 at w = 0, and
  its log made every output NaN. (guess that it helps; the NaN was real)
- Width 64 is enough so far. 96 learns more per step but is half as fast: worse in equal time at 6 minutes. (tested, short runs)

- Bring answers into the start's own range (water never gets drier or wetter than its extremes), water kept: without it a network can
  leave 0 to 1 on odd starts, and its own answer is then refused for a second jump. (the failure was real)
- The gradient of a root mean square is infinite at an all-zero field: one perfectly even sheet in a batch made everything NaN.

## Loss

- Semigroup: jump a to b to c and a to c, compare all with the solver and the two with each other. It made single jumps better too:
  0.0008 against 0.0012 average; the largest error did not change. (tested, 6 minutes)
- PINNs: weigh the residual by how long the error it causes lasts; with Muon, 3.4% fell to 0.8%. (tested; the weighing alone gave 3.1%, Muon alone 3.6% but with a third of the steps)
- A little of the largest error in the loss (0.02 x) beside the rms. (guess)

- Time as log(t + 0.02 s): 12% lower error than with 1 s once jumps down to 0.1 s are learned. Saturated LETd paper moves water across a grid
  spacing in under a millisecond. (tested, N = 33, one seed)

## Optimiser and schedule

- Muon at 5 x the base rate (0.005) for the matrices, AdamW for the rest; 2 x and 10 x were worse. (tested, power law)
- Cosine to 1% of the rate. Much of the gain comes in the last third, so a run cut short looks worse than it is, and trials of
  different lengths cannot be compared by step. (once)
- Averaged weights (0.999) for validation and for use. (guess)
- Six minutes gave 0.0008, 45 minutes 0.00035 (7.7 x the steps). (once)

## Data

- **The training starts decide what it can do.** With soft-edged, rarely saturated starts it met every target on such starts and was
  up to 50 x worse on sharp or saturated ones. Try odd shapes on the first good network, before calling it finished. (tested)
- **Varied hard starts carry over to kinds never seen**: with sharp solids, strokes, stripes, blots, specks and ramps in the data, held-out letters,
  spirals and checkerboards went from 0.025 to 0.0023 average and 0.48 to 0.021 largest, and soft starts got no worse. (once)
- 12,000 runs, half hard: hard validation starts ended 56% worse than trained-on ones, soft ones no worse. Next: more runs, mostly hard. (guess)
- 24,000 runs, two thirds hard, 92,000 steps: hard starts from 0.0027 to 0.0011 on the same validation runs, and the gap to trained-on runs down to
  16%. The trained-on error is now close to the unseen one: a bigger network is the next thing to try. (guess)
- Check that held-out kinds are really absent: read every generator, the reused ones too. Rings hid among the old "shapes".
- **The times are baked into the data.** The first two networks never saw a jump under 1 s and were useless there. Decide the whole range first.
- Keep some *kinds* of start out of training altogether, and score them apart from the test runs. (since 2026-12-28)
- 10,000 runs of 26 times each: no overtraining at 57,000 steps (validation 1.4% above trained-on). (once)
- With 3,000 runs a gap opened within 8 minutes (validation 48% above trained-on; from scratch 21%): too few for the harder starts. (once)
- Moving on to harder starts: continuing from the trained network beat starting afresh in 8 minutes, 0.0028 against 0.0040. (tested)
- Let half the examples begin at a run's start, where the errors are; picked at random only 1 in 9 does: 20 to 30% lower error. (tested, N = 33)
- Build it on the rented machine: 10.4 GB takes longer to upload from home than to compute there. Overlap it with trials on a small set.
- Kept as 16-bit whole numbers: 8.7 GB, all on the GPU, no loader needed.
- The solver's own error (4e-6) must be far below the network's; it is, by 20 x.

## Judging

- At every check, the validation error and the same error on trained-on runs, *at the same times and by kind of start*: the gap is overtraining.
- Score easy and hard starts apart: a mixed 95% hides the hard ones.
- Break the code on purpose and see if a test notices: 12 of 18 breakages passed the first tests.
- An independent review before a big run found four things that would have spoiled it.
- State targets before scoring; 95% of runs *and* the worst run; the test runs once, for a chosen design.
- Speed: compare with the solver *loosened to the network's accuracy* as well (25 x, not 75 x).
- Check that a target is reachable: the p = 2 one was below the solver's own error on some cases.

## Renting GPUs

The skill `cloud-gpu-training` (~/.claude/skills) has the procedure, helpers and shell traps.

| Machine | $/h | Step, width 64, batch 32, N = 129, three frames | Notes |
|---|---|---|---|
| GH200 | 2.59 | 45 ms (70 without compiling) | 64 cores: 10,000 solver runs in 6 minutes |
| A100 SXM4 | 1.99 | 88 ms (about 120 while the cores build data) | 30 cores: 12,000 solver runs in 17 minutes. Per step it costs 1.5 x a GH200 |

- `net.compile()`: 1.5 x faster steps. (tested)
- Batches of 64 take 1.8 x as long as 32: little to gain. (tested)

- A GH200 went silent 20-odd minutes into a session (2026-12-28), restart included: everything on it was lost, about $2.
- Rehearse the real scripts with a handful of *real-size* runs and time them: harder starts had made a solver run 12 s instead of 2,
  mostly nearly saturated sheets that were even within seconds and solved on for a minute.

- Checkpoint everything needed to go on, not only the best weights, and copy it home as it appears; `flow/train.py --resume` does. (tested)

## Next, for more complex models

- Dyes: more fields in and out, each conserved, dye never without water; the same semigroup loss. The solver is slower with dyes, so
  the speed-up should be larger. (guess)
- Other papers or sheets: LETd's numbers as inputs, so that one network serves many. (guess)
- Bigger grids: cost grows with N^2; the network is tied to its grid for now.
