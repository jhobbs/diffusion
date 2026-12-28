# Flow operator (LETd water, 0 to 600 s): results (2026-12-28)

`flow(w0, t)`: the water t seconds after any start, in one evaluation of 20 ms, learned from solver runs. Errors are against the
solver (tol 1e-4), in units of w (1 = saturated).

**The second network (`any_w64`) meets every target on soft starts. On hard ones, held-out kinds included, it is 1.8 to 5 times over them. It
fails on single wet or dry points, and on jumps shorter than about 1 s, which it never learned.**

| 95% of runs, at the hardest jump | Target | Soft starts (200) | Test (300) | Its hard starts (145) | Held-out kinds (157) |
|---|---|---|---|---|---|
| Average error | 0.0005 | 0.00033 | 0.0012 | 0.0018 | 0.0023 |
| Largest error | 0.01 | 0.0060 | 0.016 | 0.027 | 0.021 |
| Two jumps against one, average | 0.0005 | 0.00032 | 0.0009 | 0.0015 | 0.0014 |
| Two jumps against one, largest | 0.01 | 0.0045 | 0.011 | 0.014 | 0.018 |
| The first network: average / largest | | 0.00032 / 0.0077 | 0.0136 / 0.33 | | 0.0253 / 0.48 (with rings) |

- Hard starts: sharp edges, saturated, thin or tiny. Held-out kinds, never trained on: letters, spirals, checkerboards.
  Rings were meant to be held out too, but about 5% of the training runs have one; they are left out here.
- One wet point in the middle of dry paper: largest error 0.32 at 6 s, 0.16 at 600 s. One dry point in saturated paper: 0.73 at 6 s.
- Shorter jumps, 60 test starts, average / largest: 0.018 / 0.57 at 0.1 s, 0.0024 / 0.044 at 1 s.
- Worst single run: 0.0045 average, 0.076 at one point (test). The shortest jump, 6 s from a sharp start, is the hardest: for 600 s the
  test runs are within 0.0008 / 0.0071, and the held-out ones within 0.0012 / 0.0074.
- Hardest kinds: checkerboards (median 0.0015), sharp stripes and blots (0.0010): much water behind long sharp edges.
- Speed, 600 s: 20 ms on the laptop's GPU, solver 1.5 to 2.0 s on its processor: 74 to 96 times. Loosened to about the network's
  accuracy (tol 0.01), the solver is some 2.7 times faster: then roughly 30 times.

## The second network

The first network continued on 12,000 runs, half of them hard, half of all examples beginning at the start: 48,741 steps, 75 minutes on an
A100. Exact by build, new since the first: no answer is drier or wetter than the start's extremes. Overtraining, all of it on the
hard starts: scored at the same times, unseen runs were 54% worse than trained-on ones (hard 56%, soft none). Both were still falling when it ended. Cloud: 113 minutes, about $3.75.

    python experiments/flow/data.py train 12000        (val 200, test 300, odd 200)
    python experiments/flow/train.py any_w64 --hours 1.25 --width 64 --init FIRST_NETWORK
    python experiments/flow/score.py WEIGHTS --split test       (or odd)

The first network's runs were made with the starts of that day's code (seeds from 70,000,000 for its test); `fields.py` has since changed.

# The first network (`long_w64`), soft starts only

`flow(w0, t)` learned from 10,000 solver runs. **It meets every target on fresh starts of the kinds it was trained on, and
fails on some it was not: sharp-edged, fully saturated or very thin shapes.**

Errors are against the solver (tol 1e-4), in units of w (1 = saturated).

## The 200 test runs, scored once

| | Target | Hardest jump, 95% of runs | Worst single run |
|---|---|---|---|
| Average error | 0.0005 | 0.00032 | 0.0008 |
| Largest error | 0.01 | 0.0077 | 0.0149 |
| Two jumps against one, average | 0.0005 | 0.00028 | 0.0006 |
| Two jumps against one, largest | 0.01 | 0.0057 | 0.0140 |
| Speed, 600 s, against the solver | 20 x | 75 x (20 ms against 1.5 s) | |

The network ran on the laptop's built-in GPU, the solver on its processor. The solver can be hurried: with tol 0.01 it takes
560 ms, with an average error like the network's (12 test runs). Against that the network is 25 times faster.

## Starts unlike the training ones (against the solver at tol 1e-3)

| Start (w = 1 inside, dry outside, sharp edge, unless said) | Average, 600 s | Largest, 600 s |
|---|---|---|
| Ramp from dry to saturated | 0.0003 | 0.0007 |
| Tiny drop | 0.0005 | 0.15 |
| Corner square | 0.0007 | 0.05 |
| One wet point | 0.0003 | 0.86 |
| Half the sheet | 0.0044 | 0.035 |
| Thin ring | 0.0043 | 0.09 |
| Huge drop | 0.0069 | 0.09 |
| Checkerboard | 0.016 | 0.49 |
| Thin lines | 0.017 | 0.08 |

## Training

- 1,278,272 weights (width 64); 45 minutes on a rented GH200, 57,038 steps of 32 runs.
- No overtraining: the last validation error was 1.4% above the same error on runs it trained on.
- Training on two jumps in a row (the semigroup) helped ordinary jumps as well: 6 minutes with it 0.0008 average, without 0.0012.
- Width 96 did worse than 64 in 6 minutes (0.0013): better per step, half as fast.
- The design with an exact semigroup was not tried: this one met its targets.
- Cloud: 85 minutes, about $3.70, some 10 of them wasted on setup mistakes.

    python experiments/flow/data.py train 10000 --workers 60        (and val 100, test 200)
    python experiments/flow/train.py long_w64 --hours 0.75 --width 64
    python experiments/flow/score.py WEIGHTS --split test
