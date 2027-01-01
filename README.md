# diffusion

Water and dyes spreading in paper: a solver, a physics-informed network, exact solutions to check them with, and pictures.

<p align="center">
  <img src="docs/images/three_dyes.webp" width="400" alt="Animation: cyan, magenta and yellow drops spread through paper and meet along three seams">
  <img src="docs/images/mixed_drop.webp" width="400" alt="Animation: a drop of black ink comes apart into a pink centre and a green ring">
</p>

**Left:** three drops, each with its own dye, on a 5 cm sheet of filter paper, over 450 s. The line is the edge of the wet paper.
**Right:** one drop of black ink over 600 s. Its blue, yellow and red dyes bind to the fibres differently, so the water pulls them apart.

<p align="center">
  <img src="docs/images/paper_strip.webp" width="560" alt="Animation: water climbs a paper strip and draws a black spot apart into red, yellow and blue bands">
</p>

**Paper chromatography:** a spot of the same ink on a 2 x 10 cm strip standing in water, over 21 minutes, with each dye's amount up the strip beside it.

<p align="center">
  <img src="docs/images/cross_diffusion.png" width="820" alt="Four rows of pictures: no cross-diffusion; magenta and yellow repel; cyan is drawn to yellow; water is drawn to magenta">
</p>

**Species that push and pull each other:** the three drops with cross-diffusion. Times are in seconds. The strengths are chosen to show the effect, not measured.

The water's spreading is fitted to real paper (Whatman No. 1); the dyes' properties are estimates. The notebooks `three dyes`, `mixed drop`, `paper strip` and
`dye effects` make these.

## Using it

```python
from diffusion import Diffusivity, dome, frame, make_grid, make_stepper, movie, panel, report, simulate

N, sheet = 128, 0.05                                   # grid points per side; the sheet's side, m
x, h, X, Y = make_grid(N)
D_w = Diffusivity("LETd")                              # fitted to Whatman No. 1 filter paper
step = make_stepper(N, 6.0, D_w, sheet, tol=1e-4)      # a fresh one for every run
run = simulate({"w": dome(X, Y, 0.5, 0.5, 0.1)}, step, 6.0, 600.0)
report(run, D_w, sheet, 6.0, step)
```

## Pictures

```python
frame(run, 60)                                         # one state (no time: the last)
panel([run, other], [0, 60, 600])                      # a row for each run, a column for each time
movie(run, "drop.png")                                 # .png .webp .mp4 .mkv: exactly as drawn; .gif: 256 colours
```

Each takes one run or several, and `only`, `slices`, `size` and `rescale_colors`. `frame` and `panel` return an image, which a notebook shows, and
save it if given a file. `frame({"w": w0})` draws fields before there is a run. How a field looks is its `style`: see `help(diffusion.Panels)`.

## Networks trained on the equation

Three physics-informed networks (PINNs). All learn from the equation alone: no solver output, no measured data.

- **The drop network** (`diffusion.networks.WaterDropPINN`) knows one particular drop, with LETd diffusivity, at any point and time.
- **The equation jump** (`experiments/equation_jump/`) takes *any* starting field on a 129 x 129 grid and gives the field a time later in one evaluation, for constant D only. Checked against exact solutions, its worst largest error is 0.43% of the peak and its worst average 0.083% on the 75 scored cases (0.37% and 0.131% on 180 further ones). The solver is more accurate still; the network takes 12 ms on a laptop GPU where the solver takes 27 ms on the processor. Its weights are not in the repository: `train.py` makes them in about an hour. Details: [RESULTS.md](experiments/equation_jump/RESULTS.md).
- **The power-law jump** (`experiments/power_jump/`) does the same for a diffusivity that grows with the wetness, `D = D0 w^p`, one training per `p`. Worst average error on the scored exact cases: 0.17% for p = 1, which meets its targets there, and 0.34% for p = 2, which does not. For p = 1 the longest jump takes 28 ms on a laptop GPU; the solver takes about 315 ms on the processor to do better. Details: [RESULTS.md](experiments/power_jump/RESULTS.md).

## A network trained on the solver

<p align="center">
  <img src="docs/images/flow_operator.png" width="700" alt="Three rows of pictures at the start, 6, 60 and 600 s: the letter X spreading by the solver, the same by the network, and their difference magnified 100 times">
</p>

**The flow operator** (`experiments/flow/`) is a neural solution operator: `flow(w0, t)` takes *any* starting field of water on a 5 cm sheet with LETd
diffusivity, on a 129 x 129 grid, and gives the field `t` seconds later, 0.1 to 600 s, in one evaluation. Two jumps in a row give nearly what one long jump does;
the network is trained for that. It never trained on letters; of the test sheets with letters, the picture shows the one with the middle error.

For jumps of 6 s and longer, 95% of the test runs stay within these errors against the solver (1 = saturated paper):

| | Target | Soft starts | Hard starts: sharp, saturated or thin | Kinds it never trained on |
|---|---|---|---|---|
| Average error | 0.0005 | 0.0003 | 0.0009 | 0.0011 |
| Largest error | 0.010 | 0.004 | 0.012 | 0.013 |
| Two jumps against one, average | 0.0005 | 0.0002 | 0.0006 | 0.0008 |

It takes 19 ms on a laptop GPU, whatever the time. For 600 s the solver takes 1.2 to 2.2 s on the processor, or 0.38 s when loosened to an accuracy like the network's or
a little better. Weak spots: a single wet or dry point, and the first second after a sharp start. It was trained with the SOAP optimiser, which
beat Muon and AdamW here. Its weights are not in the
repository. Details: [RESULTS.md](experiments/flow/RESULTS.md); what all these trainings taught: [NOTES.md](experiments/NOTES.md).

## Where things are

| | |
|---|---|
| `diffusion/` | the package: `grid`, `diffusivity`, `solver`, `run`, `render`, `exact`, `networks` |
| [`docs/models.md`](docs/models.md) | which model for which situation: accuracy, convergence and cost |
| `*.ipynb` | the notebooks: `water drop`, `three dyes`, `mixed drop`, `dye effects`, `paper strip`, `water drop pinn`, and `diffusion stuff` (Gray–Scott) |
| `benchmarks/` | `convergence.py`, the ladder of test problems; `performance.py`, which writes the tables of `docs/models.md` |
| `experiments/` | not part of the package: the jump networks, the flow operator, and the training of the drop network |
| `tests/` | plain scripts: `python tests/test_solver.py` |

## Install

```
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt    # everything, with PyTorch for Intel GPUs
```

or `uv pip install -e .` for the package alone (extras: `notebooks`, `tests`, `accelerators`).
