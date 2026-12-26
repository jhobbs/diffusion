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
stops changing: with these settings the grid, not the time step, sets the error. (With a `tol` of 1e-5 the largest errors against the Barenblatt
solutions below stay the same to within 1%.)

<!-- measured -->
Measured on 2026-12-26 on a laptop (Linux, 14 logical cores), PyTorch 2.16.0+xpu.
<!-- /measured -->
`python benchmarks/performance.py` measures all the tables again and writes them here.

## Accuracy and convergence: against exact solutions

Errors are shares of the answer's peak, with `tol = 1e-4`; with several dyes, the worst of them. The orders are for the average error: 2 means
that halving the step or the spacing makes it four times smaller. "exact" means that the time step adds no error at all.
At a sharp wet edge the largest error, a point or two wide, falls more slowly than the average.

<!-- exact -->
| exact solution (case) | D_w | largest error, N = 65 | average error, N = 65 | largest error, N = 129 | average error, N = 129 | order in time | order in space | steps, N = 129 | time, N = 129 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cosine pattern, no-flux edges (`heat`) | constant | 0.0082% | 0.0033% | 0.002% | 0.00083% | exact | 2.00 | 74 | 0.60 s |
| Gaussian (`gaussian`) | constant | 0.58% | 0.016% | 0.14% | 0.0039% | exact | 2.00 | 98 | 0.20 s |
| Barenblatt, into dry paper (`dome`) | D0 w | 0.99% | 0.042% | 0.54% | 0.011% | 1.91 | 2.00 | 426 | 1.62 s |
| Barenblatt, into dry paper (`steep dome`) | D0 w² | 8.7% | 0.19% | 5.4% | 0.069% | 2.00 | 1.45 | 594 | 1.83 s |
| dye carried by the dome, not diffusing (`dome dye`) | D0 w | 1.1% | 0.044% | 0.57% | 0.012% | 1.93 | 1.88 | 426 | 3.69 s |
| three dyes, even in the dome (`dome dyes`) | D0 w | 0.99% | 0.047% | 0.54% | 0.013% | 1.95 | 1.85 | 426 | 9.36 s |
| three dyes in still, evenly wet paper (`still dyes`) | D0 w | 0.6% | 0.016% | 0.15% | 0.0039% | exact | 2.00 | 5 | 0.14 s |
| a dye that also binds, in still paper (`still dye`) | D0 w | 0.0092% | 0.0037% | 0.0023% | 0.00093% | exact | 2.00 | 9 | 0.74 s |
| a dye with D_d ~ its concentration (`dye dome`) | none | 0.99% | 0.042% | 0.54% | 0.011% | 1.70 | 1.96 | 430 | 4.22 s |
<!-- /exact -->

`python benchmarks/convergence.py` prints the whole ladder, including the cases without an exact answer, and `tests/test_convergence.py` checks its orders.

## LETd: cost, conservation and refinement, **not** accuracy

LETd has no exact solution, so nothing here says how far these runs are from the truth. The last column is how much the answer still changes
from this grid to the next, as a share of its peak, in the frame where it changes most (every 6 s): a hint of the grid's error, not a measurement of it. "Drifts by" is the relative change
of the total over the run. Times are for a whole run on the processor.

<!-- letd -->
| run (LETd) | grid | time | steps | water drifts by | dyes drift by | change on the next grid, largest / average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a drop of water, 600 s | 65 x 65 | 0.4 s | 324 | 7e-15 |  | 1.1% / 0.026% |
| a drop of water, 600 s | 129 x 129 | 1.1 s | 323 | 2e-14 |  | 0.17% / 0.0034% |
| a drop of water, 600 s | 257 x 257 | 4.0 s | 324 | 6e-14 |  | (finest) |
| a drop of thick ink: 3 dyes, binding, shared sites, 600 s | 65 x 65 | 2.2 s | 340 | 8e-15 | 6e-15 | 2.1% / 0.072% |
| a drop of thick ink: 3 dyes, binding, shared sites, 600 s | 129 x 129 | 5.9 s | 339 | 1e-14 | 9e-15 | (finest) |
| a strip in water, 1 dye, 120 s | 11 x 51 | 2.4 s | 800 | held | 9e-15 | 38% / 0.41% |
| a strip in water, 1 dye, 120 s | 21 x 101 | 6.5 s | 1068 | held | 1e-14 | (finest) |
<!-- /letd -->

The strip is the least resolved of these: its spot of ink has a radius of 2 mm, which is two points at 1 mm spacing (11 x 51). The bands' averages
settle much sooner than the value at any one point. Its finest grid here, 0.5 mm, is the one `paper strip.ipynb` uses.

### Processor or GPU

<!-- devices -->
| a drop of water, 600 s | processor, float64 | processor, float32 | GPU, float32 |
| --- | ---: | ---: | ---: |
| 129 x 129 | 1.3 s | 0.9 s | 1.1 s |
| 257 x 257 | 3.5 s | 3.5 s | 3.4 s |
<!-- /devices -->

On this laptop the GPU gains little or nothing on grids up to 257 x 257; the times above vary by a third or so between measurements.

In `float32` the totals drift more over a run, and a `tol` much below 1e-5 cannot be met.

## The drop network: cost and conservation

It takes no time steps, so any one frame costs the same, and the solver has to run up to it. Its problem uses LETd, so it has no exact answer
either: it is not scored here. The equation, the start and the edges are what it was trained on or built to meet;
`tests/test_pinn.py` checks the last two, the water, and that it and the solver agree more closely as the solver's grid is refined.

<!-- network -->
| grid | one frame | 101 frames | water drifts by |
| --- | ---: | ---: | ---: |
| 129 x 129 | 20 ms | 1.8 s | 5e-05 |
| 257 x 257 | 54 ms | 6.7 s | 5e-05 |
<!-- /network -->
