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
- A little of the largest error in the loss (0.02 x) beside the rms: without it the validation error was 6% higher, at the edge of
  the noise, and the largest errors no clearer. Harmless, hardly needed. (tested, one seed)
- The semigroup weight cannot buy agreement between two jumps and one. At 3 x everything was 30% worse, *the agreement too*
  (0.0041 against 0.0032); at 0.3 x the validation error was 6% lower and the agreement the same within noise. Agreement follows
  accuracy. (tested, 3,000 steps)

- Time as log(t + 0.02 s): 12% lower error than with 1 s once jumps down to 0.1 s are learned. Saturated LETd paper moves water across a grid
  spacing in under a millisecond. (tested, N = 33, one seed)

## Optimiser and schedule

- Muon at 5 x the base rate (0.005) for the matrices, AdamW for the rest; 2 x and 10 x were worse. (tested, power law)
- Cosine to 1% of the rate. Much of the gain comes in the last third, so a run cut short looks worse than it is, and trials of
  different lengths cannot be compared by step. (once)
- Averaged weights (0.999): 30% better than the weights as they are in the middle of a run (0.0064 against 0.0089 at a third), no
  different at the end of a cosine schedule. They are for the checks along the way and for early stopping. (tested)
- Rate 0.001 from scratch: 0.0003 gave 88% more error and 0.003 39% more. (tested, 3,000 steps)
- **Continuing a trained network: a tenth of the rate or less.** At 0.001 the validation error doubled in 2,000 steps and took 40,000
  to come back (40% of a 75-minute run); at 0.0003 the weights were still 2.3 x worse after 1,000 steps; at 0.0001 and 0.00003 nothing was lost.
  The 500-step warm-up does not protect it. (tested)
- **SOAP beat Muon by a third, and Muon beat AdamW by half**, each at the best of three rates, on the flow operator: validation error
  0.0017 (SOAP at 0.003; two seeds 0.00168, 0.00161), 0.0025 (Muon at 0.001; four runs 0.00244 to 0.00253), 0.0054 (AdamW at 0.001).
  SOAP's steps take 13% longer. Soft starts gained most: the 95% average error fell from 0.0017 to 0.00075, hard starts from 0.0037 to 0.0030,
  and two jumps against one from 0.0033 to 0.0025. (tested, 3,000 steps; not yet in a long run)
  **In a long run it held**: 45,000 steps from scratch with SOAP (60 minutes) ended at 0.00042, where 92,000 steps with Muon on top of
  two earlier trainings had ended at 0.00045; the worst hard run's error halved and two jumps agree with one better (0.0006 against 0.0007,
  held-out kinds 0.00075 against 0.0013). The gain is smaller than the trials' third, or the comparison too uneven to say. (once)
  On a GH200 SOAP's step took 77 ms against Muon's 56: 1.4 x, not the A100's 1.13 x; its GPU was 70% busy.
  With SOAP the averaged weights matter more: half the error of the weights as they are for most of the long run (0.0010 against 0.0023 at 20,000 steps).
  SOAP: `pytorch-optimizer`, its defaults but our weight decay. Its rates: 0.0003 gave 0.0040, 0.001 0.0023, 0.003 0.0017, 0.01 0.0019.
  AdamW: 0.0003 gave 0.0077, 0.003 0.0245.
- An optimiser's best rate is its own: at Muon's 0.001 SOAP looked only 7% better than Muon, at its own 0.003 33%. Give each
  a sweep of at least three before comparing. (tested)
- **L-BFGS to polish the trained network learns its examples by heart** (`flow/polish.py`). On the laptop's GPU, 256 fixed examples, 40 steps:
  the loss on them fell 11%, the validation error *rose* 9%, and the error on the same runs at other times rose 3%. On the rented GPU,
  with 1,024 examples, it stalled instead: 0.3% in thirty steps, then nothing (not understood; the compiled network or the GPU's
  convolutions not giving the same number twice are suspects). It needs the same examples at every step, and a set small enough for that is
  small enough to memorise. (tested, once each)
- Clipping the gradient at 1: it cut 10 to 20% of the first steps and none of the last (the gradient falls from 0.6 to 0.2),
  and without it the result was the same. (tested)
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

## Checking the training itself (2026-12-30)

Twenty-nine trials of 3,000 steps on 3,000 runs, one change each, five minutes each, most on an A100 ($6.25 in two sessions, three more beside the long SOAP run); lists in
`flow/cloud/study/`, `flow/cloud/table.py` makes the table from the logs. Validation error, lower is better:

| Trial | Validation | Against the standard |
|---|---|---|
| Standard, seeds 0, 1, 2 | 0.00247, 0.00253, 0.00244 | noise: 2% |
| Rate 0.0003 / 0.003 | 0.00463 / 0.00342 | 88% / 39% worse |
| AdamW at 0.001 (0.0003 / 0.003) | 0.00542 (0.0077 / 0.0245) | 2.2 x |
| SOAP at 0.003, two seeds (0.0003 / 0.001 / 0.01) | 0.00168, 0.00161 (0.0040 / 0.0023 / 0.0019) | 33% better, steps 13% slower |
| SOAP with 30% early examples and semigroup weight 0.3 | 0.00161 | as SOAP alone; short jumps better, long ones worse |
| SOAP with 30% early examples | 0.00174 | 5% worse; the same trade |
| SOAP, width 96 | 0.00162 | the same: with SOAP the width bought nothing |
| Trained network continued with SOAP at 0.0001 | 0.00046 | from 0.00045: nothing, as with Muon |
| No clipping | 0.00249 | the same |
| 30% of examples from a run's first moments | 0.00237 | 4% better; hard starts' jumps up to 6 s 23 to 37% better |
| 16-bit arithmetic | 0.00258 | 4% worse, steps 1.55 x faster |
| Width 96 | 0.00228 | 8% better, steps 1.6 x slower |
| Batch 16, twice the steps | 0.00229 | 8% better, 1.3 x the time |
| No largest-error term | 0.00262 | 6% worse |
| Semigroup weight 0.3 / 3 | 0.00233 / 0.00323 | 6% better / 30% worse |
| Trained network continued at 0.0003 / 0.0001 / 0.00003 | 0.00051 / 0.00046 / 0.00046 | from 0.00045 |

- **Measure the noise first**: three seeds cost 15 minutes and say what every other trial means. Here 2% on the validation error,
  so 5% is a difference; but up to 30% between seeds on one jump length's 95% figure, so those need more than one seed. (tested)
- **Short trials say what is better early, not what is better at the end.** 16-bit arithmetic looked free at an error of 0.0025.
  The trained network (average error 0.0002) run in 16-bit is 2 to 11 x worse, 0.0006 to 0.0018: its rounding is a floor far above
  the target. Before trusting a trial's verdict, test the change at the accuracy aimed for. (tested, on the laptop, free)
- **A longer run beats a wider network or a smaller batch, per dollar, at this stage.** Error falls roughly as steps^-0.67
  (0.0025 at 3,000 steps, 0.0013 at 7,700), so 1.6 x the time buys about 27%; width 96 bought 8% for it. Whether width lifts the
  floor of a long run is not settled by this. (once; the exponent is from two runs on different data)
- **Learning 16 runs by heart did not work in 3,000 steps**: loss 0.0022, against 0.0028 on 3,000 runs. Training here is limited by
  how fast it optimises, not by the data; that fits unseen runs being only 16% worse than trained-on ones after 92,000 steps. (once)
- **Train on the hard end of the input on purpose.** With 30% of examples from the first six seconds, hard starts were 34% better at
  0.1 s, 37% at 1 s and 23% at 6 s, and between 5% better and 14% worse beyond 30 s (within noise for one seed). The overall number hardly moved:
  score what you care about, by jump length. (tested, one seed)
- With SOAP the same sampling moved more: hard starts' error at 0.1 s fell from 0.0043 to 0.0028 and at 1 s from 0.0035 to 0.0023, but
  at 30 s and beyond it rose from 0.0022 to 0.0030 and soft starts' at 600 s from 0.00075 to 0.0013. (The semigroup weight was 0.3 in
  that run too; early examples alone gave the same picture, hard starts a quarter better up to 6 s and 20 to 40% worse from 30 s on.)
  It is a trade between short and long jumps, not a gain. (tested, one seed each)
- A continued run on 3,000 of the 24,000 runs never improved the trained network, at any rate or with either optimiser: to go on, use all the data. (tested)
- Log the gradient's size and the share of steps clipped: it took one trial to show clipping was idle. (tested)
- What was not tried: weight decay, warm-up length, a continued run on *all* the data at a low rate, any of this
  at the end of a long run.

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

- `net.compile()`: 1.5 x faster steps. (tested) It takes 10 s on idle cores and 75 s while they build data.
- 16-bit arithmetic (`--amp`): 1.55 x faster steps, and useless below an error of about 0.001 (see the study). (tested)
- A speed test that compiles five variants took over a minute each with the GPU idle: time variants on the laptop, or in the trials themselves.
- 3,000 solver runs took 6 minutes on the A100's 30 cores; no GH200 was free that day.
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
