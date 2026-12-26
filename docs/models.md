# Which model for which situation, and how well each performs

The water in paper obeys `w_t = div(D_w(w) grad w)`, with no flux through the sheet's edges and `w` from 0 (dry) to 1 (saturated).
Two things solve it here: the **solver** (`make_stepper`), for everything, and one **network** (`WaterDropPINN`), for one particular drop.
What differs between situations is mostly the diffusivity `D_w(w)`.

## Choosing

| Situation | Use | Remarks |
|---|---|---|
| Water in real filter paper | solver, `Diffusivity("LETd")` | fitted to Whatman No. 1 (Gerlero et al. 2022). No exact solution to check against |
| Checking a method against exact answers | solver, a constant or `Diffusivity("power", D0, m)` | see `diffusion.exact`; `m = 0` is ordinary diffusion |
| Dyes carried by the water | `dyes={name: {"D_d": ..., "k_a": ..., "k_r": ...}}` | diffusing (`D_d`), binding (`k_a`) and coming loose (`k_r`) |
| A dye molecule in paper's pores | `pore_diffusivity(D_open, porosity)` as `D_d` | slower in drier paper |
| Dyes that compete for the fibres | `sites=` | bound dye never exceeds it |
| Ink that thickens the water | `thickened(D_w, thicken)` | |
| One species pushed by another | `cross=` | |
| A strip standing in water | a sheet `(a, b)`, a grid `(Nx, Ny)`, `held=` | the held points supply water, so its total grows |
| The one 5 mm drop on a 5 cm sheet, first 600 s, at any point and time | `diffusion.networks.WaterDropPINN` | LETd; trained on the equation alone. Any other drop, sheet or paper needs new training |
| Not possible yet | | a different `D` along the fibres than across them; a source of water (so no manufactured solutions) |

`experiments/jump` is not a supported model. It is a network, learned from solver runs, that jumps from any field to a later one. It
is wrong at the sheet's edge, and has not been scored against any exact solution.

**Settings.** Give the stepper a `tol` (1e-4; 1e-3 is enough for strips) and let it choose its steps. Then refine the grid until the answer
stops changing: the grid, not the time step, sets the error in nearly all the runs below.

<!-- measured -->
<!-- /measured -->
`python benchmarks/performance.py` measures all the tables again and writes them here.

## Accuracy and convergence: against exact solutions

Errors are shares of the answer's peak, with `tol = 1e-4`; with several dyes, the worst of them. The orders are for the average error: 2 means
that halving the step or the spacing makes it four times smaller. "exact" means that the time step adds no error at all.
At a sharp wet edge the largest error, a point or two wide, falls more slowly than the average.

<!-- exact -->
<!-- /exact -->

`python benchmarks/convergence.py` prints the whole ladder, including the cases without an exact answer, and `tests/test_convergence.py` checks its orders.

## LETd: cost, conservation and refinement, **not** accuracy

LETd has no exact solution, so nothing here says how far these runs are from the truth. The last column is how much the answer still changes
from this grid to the next, as a share of its peak: a hint of the grid's error, not a measurement of it. "Drifts by" is the relative change
of the total over the run. Times are for a whole run on the processor.

<!-- letd -->
<!-- /letd -->

### Processor or GPU

<!-- devices -->
<!-- /devices -->

In `float32` the totals drift more over a run, and a `tol` much below 1e-5 cannot be met.

## The drop network: cost and conservation

It takes no time steps, so any one frame costs the same, and the solver has to run up to it. Its problem uses LETd, so it has no exact answer
either: it is not scored here. The equation, the start and the edges are what it was trained on or built to meet;
`tests/test_pinn.py` checks the last two, the water, and that it and the solver agree more closely as the solver's grid is refined.

<!-- network -->
<!-- /network -->
