"""Water and dyes spreading in paper: models, a solver, exact solutions to check it with, and pictures.

    from diffusion import Diffusivity, dome, frame, make_grid, make_stepper, movie, simulate

    x, h, X, Y = make_grid(128)
    step = make_stepper(128, 6.0, Diffusivity("LETd"), 0.05, tol=1e-4)      # a 5 cm sheet of Whatman No. 1
    run = simulate({"w": dome(X, Y, 0.5, 0.5, 0.1)}, step, 6.0, 600.0)
    frame(run, 60)
    movie(run, "drop.png")

docs/models.md says which model is for which situation, and how accurate and how expensive each is."""
from . import exact
from .diffusivity import Diffusivity, pore_diffusivity, thickened
from .grid import cell_areas, dome, field_limits, make_grid, make_sheet, total_water
from .render import PAPER, Panels, frame, movie, panel
from .run import Run, gif_name, report, simulate
from .solver import LIMITERS, make_stepper

__all__ = ["Diffusivity", "LIMITERS", "PAPER", "Panels", "Run", "cell_areas", "dome", "exact", "field_limits", "frame", "gif_name",
           "make_grid", "make_sheet", "make_stepper", "movie", "panel", "pore_diffusivity", "report", "simulate", "thickened", "total_water"]
