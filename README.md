# diffusion

Water and dyes spreading in paper: a solver, a physics-informed network, exact solutions to check them with, and pictures.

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

## Where things are

| | |
|---|---|
| `diffusion/` | the package: `grid`, `diffusivity`, `solver`, `run`, `render`, `exact`, `networks` |
| [`docs/models.md`](docs/models.md) | which model for which situation: accuracy, convergence and cost |
| `*.ipynb` | the notebooks: `water drop`, `three dyes`, `mixed drop`, `dye effects`, `paper strip`, `water drop pinn`, and `diffusion stuff` (Gray–Scott) |
| `benchmarks/` | `convergence.py`, the ladder of test problems; `performance.py`, which writes the tables of `docs/models.md` |
| `experiments/` | not part of the package: the jump network, and the training of the drop network |
| `tests/` | plain scripts: `python tests/test_solver.py` |

## Install

```
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt    # everything, with PyTorch for Intel GPUs
```

or `uv pip install -e .` for the package alone (extras: `notebooks`, `tests`, `accelerators`).
