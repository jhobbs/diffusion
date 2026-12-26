# The `diffusion` package: design and plan

Approved 2026-12-26.

**Why.** The project grew as two modules, `helpers.py` and `paper.py`, that every notebook, test and script imports
through path patches. It should be a proper package with one standard way to draw things, and a document that says which
model to use when, and how accurate and how expensive each is.

**Goals.** One importable package, `diffusion`. Three drawing functions: `frame`, `panel`, `movie`. `docs/models.md`, with its
numbers measured by a script. **Not goals:** any change to the solver's mathematics; a new network.

## Approaches
1. **Move the code and update every caller, delete the old modules (chosen).** More edits once, one way to do things after.
2. Keep `helpers.py` and `paper.py` as wrappers. Fewer edits, but two ways to do everything for good.

## Layout
| Place | What |
|---|---|
| `diffusion/grid.py` | grids, areas, total water |
| `diffusion/diffusivity.py` | LETd, power law, dyes' diffusivities |
| `diffusion/solver.py` | `make_stepper` |
| `diffusion/run.py` | `simulate`, `Run`, `report` |
| `diffusion/render.py` | `frame`, `panel`, `movie`, and what they draw with |
| `diffusion/exact.py` | the exact solutions: Gaussian, Barenblatt, cosine |
| `diffusion/networks/` | the single-drop PINN and its weights |
| `benchmarks/` | the convergence ladder; `performance.py` writes the tables in `docs/models.md` |
| `experiments/` | not in the package: the jump network (learned from solver data; wrong at the sheet's edge), the PINN's training |

## Drawing
`frame(run, t)`, `panel(runs, times)`, `movie(runs, file)`. Each takes a run or a list of runs, and the same options (`only`, `slices`,
`size`, `rescale_colors`). `frame` also takes plain fields, for a picture before a run. `frame` and `panel` return an image, which a
notebook shows, and save it if given a file. They replace `plot_fields`, `Run.plot`, `Run.pictures`, `Run.save_gif`, `Run.save_movie` and `side_by_side`.

## The performance document
Accuracy and order of convergence come only from exact solutions. LETd has none: for it the tables give cost, water kept, and how
much the answer changes under refinement, and say that this is not accuracy.

## Steps
1. All tests as a baseline; reference runs and pictures saved. Commit the paper strip as it stands; new branch `package`.
2. The package's modules, with tests of the drawing functions written first.
3. Tests, benchmarks, experiments and notebooks moved over; `helpers.py`, `paper.py` deleted.
4. All tests again; reference runs and pictures identical bit for bit; every notebook executed.
5. `docs/models.md`, a README, a review.
