"""Exact solutions of the equations, to measure a solver or a network against.

    w = exact.gaussian(X, Y, t, D=0.01)              constant D, a spot that stays clear of the edges
    w = exact.cosine(X, Y, t, D=0.01)                constant D, with no-flux edges
    w = exact.cosines(X, Y, t, D=0.01, amplitudes={(1, 0): 0.2, (2, 3): -0.1})    the same, a sum of such patterns
    w = exact.barenblatt(X, Y, t, p=1, D0=0.01)      D = D0 w^p, spreading into dry paper, clear of the edges

Each takes the grid (X, Y, arrays or tensors) and a time t since a start the other arguments describe (t = 0 gives that
start), and returns w there.  Lengths are in the units of X and Y, so D is in those units squared per unit of t: on a sheet of side s whose
grid runs from 0 to 1, D = D_w / s^2.

Two more follow from these.  Dyes spread evenly through the water stay so: each remains its share of w, whatever the
water does.  And in evenly wet, still paper each dye obeys constant diffusion by itself: a Gaussian or a cosine.
There is no exact solution for LETd."""
import math

import numpy as np


def _exp(x):
    return x.exp() if hasattr(x, "exp") else np.exp(x)      # a tensor's own, or numpy's


def _cos(x):
    return x.cos() if hasattr(x, "cos") else np.cos(x)


def gaussian(X, Y, t, D, at=(0.5, 0.5), width=0.05, peak=1.0):
    """w_t = D laplacian(w): a Gaussian around the point `at`, of this width (standard deviation) and peak at t = 0."""
    grown = 1 + 2 * D * t / width**2                    # its width squared, over what it was
    return peak / grown * _exp(-((X - at[0])**2 + (Y - at[1])**2) / (2 * width**2 * grown))


def cosine(X, Y, t, D, modes=(1, 2), mean=0.5, amplitude=0.3):
    """w_t = D laplacian(w) on the unit square with no-flux edges: a pattern of modes[0] and modes[1] half waves across
    and up the sheet, which keeps its shape and fades."""
    k, l = modes
    return mean + amplitude * math.exp(-D * math.pi**2 * (k**2 + l**2) * t) * _cos(k * math.pi * X) * _cos(l * math.pi * Y)


def cosines(X, Y, t, D, amplitudes, mean=0.5):
    """w_t = D laplacian(w) on the unit square with no-flux edges: a sum of cosine patterns, amplitudes = {(k, l): a},
    each fading at its own rate (the equation is linear, so their sum is a solution too)."""
    return mean + sum(cosine(X, Y, t, D, modes, 0.0, a) for modes, a in amplitudes.items())


def barenblatt(X, Y, t, p, D0, at=(0.5, 0.5), radius=0.2, peak=1.0):
    """w_t = div(D0 w^p grad w), p > 0: a drop around the point `at` that reaches exactly to `radius` at t = 0, where it
    is peak (1 - r^2 / radius^2)^(1/p), and spreads into dry paper with a sharp edge.  p = 1 is the dome (grid.dome)."""
    age = p * radius**2 / (4 * D0 * (p + 1) * peak**p)     # how long ago all its water was at the one point
    s = (1 + t / age)**(-1 / (p + 1))                      # its height now, over what it was; its area grows as 1 / s
    r2 = (X - at[0])**2 + (Y - at[1])**2
    return peak * s * (1 - r2 * s / radius**2).clip(min=0)**(1 / p)


def stripe(X, t, p, D0, at=0.5, radius=0.2, peak=1.0):
    """The same equation as barenblatt, for a stripe across the whole sheet: the water spreads in x only, from the line
    x = at, and reaches exactly to `radius` on both sides at t = 0."""
    age = p * radius**2 / (2 * D0 * (p + 2) * peak**p)
    s = (1 + t / age)**(-1 / (p + 2))                      # its height now, over what it was; its width grows as 1 / s
    return peak * s * (1 - (X - at)**2 * s**2 / radius**2).clip(min=0)**(1 / p)
