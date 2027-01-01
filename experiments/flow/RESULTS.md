# Flow operator (LETd water, 0 to 600 s): results (2026-12-28)

`flow(w0, t)`: the water t seconds after any start, in one evaluation of 20 ms, learned from solver runs. Errors are against the
solver (tol 1e-4), in units of w (1 = saturated).

**The fourth network (`soap_w64`), trained from scratch with SOAP in 60 minutes, is the best so far. It meets every target on soft starts;
on hard ones and held-out kinds it is 1.7 to 2.1 times over the average target and 1.2 to 1.3 times over the largest-error one, and
two jumps agree with one to within the largest-error target everywhere.** (2027-01-01)

| 95% of runs, at the hardest jump from 6 s up | Target | Soft (92) | Hard (208) | Held-out kinds (200) | Third network: hard / held out |
|---|---|---|---|---|---|
| Average error | 0.0005 | 0.00025 | 0.00086 | 0.0011 | 0.00090 / 0.0012 |
| Largest error | 0.01 | 0.0039 | 0.012 | 0.013 | 0.014 / 0.013 |
| Two jumps against one, average | 0.0005 | 0.00023 | 0.00060 | 0.00075 | 0.00071 / 0.0013 |
| Two jumps against one, largest | 0.01 | 0.0031 | 0.0075 | 0.0072 | 0.0087 / 0.0082 |
| Worst single run, average / largest | | 0.0004 / 0.010 | 0.0017 / 0.027 | 0.0014 / 0.020 | 0.0040 / 0.053, 0.0024 / 0.018 |

The same test runs and held-out kinds as for the third network, so used a second time (`results_soap_w64_test.json`, `results_soap_w64_odd.json`).

- Against the third network: the worst hard run's error halved, checkerboards went from 0.0021 to 0.0013 and sharp stripes from 0.0017 to 0.0010 on average,
  specks from 0.036 to 0.020 at one point. Solids at one point are no better (0.018), and soft starts' largest error is a little higher (0.0039 against 0.0033).
- Jumps of 0.1 s and 1 s, hard starts: 0.0016 / 0.065 and 0.0013 / 0.024 (average / largest).
- One dry point in saturated paper: largest error 0.08 from 6 s on, where it was 0.2. One wet point in dry paper: 0.13 at 6 s and 0.08 at 600 s, worse than the
  third network's 0.07 and 0.03.
- Speed is the third network's: the same network, other weights.

Training: 45,020 steps from scratch on the same 24,000 runs, SOAP at rate 0.003, everything else as before. Validation error 0.00042 against the third
network's 0.00045, which had 92,402 steps with Muon on top of two earlier trainings. Unseen runs were 9% worse than trained-on ones, and the error
was still falling when the schedule ended. Cloud: 91 minutes on a GH200, about $3.95, of which 20 minutes built the runs.

    bash experiments/flow/cloud/stages.sh 3000 24000 62 60
    python experiments/flow/train.py soap_w64 --hours 1.0 --optimiser soap --lr 3e-3

# The third network (`all_w64`)

**It meets every target on soft starts. On hard ones and on held-out kinds it is about twice over the average
target and 1.3 to 1.4 times over the largest-error one.** It learned jumps from 0.1 s up and refuses shorter ones.

| 95% of runs, at the hardest jump from 6 s up | Target | Soft (92) | Hard (208) | Held-out kinds (200) |
|---|---|---|---|---|
| Average error | 0.0005 | 0.00025 | 0.00090 | 0.0012 |
| Largest error | 0.01 | 0.0033 | 0.014 | 0.013 |
| Two jumps against one, average | 0.0005 | 0.00024 | 0.00071 | 0.0013 |
| Two jumps against one, largest | 0.01 | 0.0026 | 0.0087 | 0.0082 |
| Worst single run, average / largest | | 0.0004 / 0.006 | 0.0040 / 0.053 | 0.0024 / 0.018 |

Fresh test runs, scored once (`results_all_w64_test.json`, `results_all_w64_odd.json`). Hard: sharp solids, strokes, stripes, blots, specks,
ramps. Held out, never trained on: letters, spirals, stars, checkerboards.

- The middle hard run is at 0.0002 for every jump; a few kinds make the 95%. Meeting all targets: every soft kind, ramps, strokes. Worst: checkerboards
  (0.0021) and sharp stripes (0.0017) on average; specks (0.036), checkerboards (0.020) at one point.
- Jumps of 0.1 s and 1 s have no targets. Hard starts: 0.0021 / 0.073 and 0.0014 / 0.026 (average / largest).
- One wet point in dry paper: largest error 0.07 at 6 s, 0.03 at 600 s. One dry point in saturated paper: still 0.2 at every time.
- Speed, 600 s: 19 ms on the laptop's GPU. The solver on its processor: 1.2 to 2.2 s at its usual setting. Loosened to tol 0.01 it takes 0.38 s and
  is about as accurate as the network or somewhat better: against that the network is 20 times faster.

Training: the second network continued for 7,728 steps on 5,000 runs, then 92,402 steps (75 minutes) on 24,000, two thirds of them hard, at times
from 0.1 s. At the end unseen runs were 16% worse than trained-on ones at the same times, so the network's size now limits it more
than the data. Cloud: 107 minutes on a GH200, about $4.60; one before it died after some 20 minutes, about $1.75.

    bash experiments/flow/cloud/stages.sh 5000 24000 60
    python experiments/flow/train.py warm --hours 0.13 --data_dir small --init SECOND_NETWORK
    python experiments/flow/train.py all_w64 --hours 1.25 --init experiments/flow/runs/warm/best.pt

# The second network (`any_w64`)

**It meets every target on soft starts. On hard ones, held-out kinds included, it is 1.8 to 5 times over them. It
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

## Its training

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
