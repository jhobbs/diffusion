"""Grids on a sheet of paper, the area each grid point owns, and what a field holds in all.

A field is an array or a tensor of values at the grid points, indexed [i, j] for (x_i, y_j): (N, N) on a square sheet,
(Nx, Ny) on any other.  Points on an edge belong to the sheet, and own half a cell (a quarter at a corner)."""
import numpy as np
import torch


def make_grid(N):
    """N points per direction on [0, 1], edges included.  Returns x, h, X, Y with X[i, j] = x_i, Y[i, j] = y_j."""
    x = np.linspace(0, 1, N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return x, x[1] - x[0], X, Y


def make_sheet(N, sides):
    """A grid on a sheet that is not square: N = (points along x, points along y), edges included, on
    [0, sides[0]] x [0, sides[1]].  Returns x, y, X, Y with X[i, j] = x_i, Y[i, j] = y_j."""
    x, y = np.linspace(0, sides[0], N[0]), np.linspace(0, sides[1], N[1])
    X, Y = np.meshgrid(x, y, indexing="ij")
    return x, y, X, Y


def _shape(N):
    """The grid's shape (points along x, points along y) from N: one number for a square grid, or the two."""
    try:
        Nx, Ny = N
    except TypeError:
        Nx = Ny = N
    if int(Nx) != Nx or int(Ny) != Ny or Nx < 2 or Ny < 2:
        raise ValueError(f"N must be a whole number of grid points, 2 or more, or a pair of them, not {N!r}")
    return int(Nx), int(Ny)


def _sides(sheet):
    """The sheet's sides (along x, along y) from sheet: one length for a square, or the two."""
    try:
        a, b = sheet
    except TypeError:
        a = b = sheet
    if not (a > 0 and b > 0):
        raise ValueError(f"sheet must be a length above 0, or a pair of them, not {sheet!r}")
    return float(a), float(b)


def _edge_weights(n, dtype=torch.float64, device="cpu"):
    """1 for each of n points along a side, 1/2 for the two at its ends (they own half a cell)."""
    e = torch.ones(n, dtype=dtype, device=device)
    e[0] = e[-1] = 0.5
    return e


def cell_areas(N):
    """Area of paper each grid point owns, in units of the sheet's area: one cell inside, half of one on an edge,
    a quarter at a corner.  N is the number of points per direction, or the pair (along x, along y) for a sheet
    that is not square.  A tensor of that shape."""
    Nx, Ny = _shape(N)
    return torch.outer(_edge_weights(Nx), _edge_weights(Ny)) / ((Nx - 1) * (Ny - 1))


def total_water(w):
    """sum over the grid of (cell area) w, in units of the sheet's area: a number.  w is a field: a tensor, or a
    kept frame of a run (an array)."""
    w = torch.as_tensor(w).detach().to("cpu", torch.float64)
    return float((cell_areas(tuple(w.shape)) * w).sum())


def field_limits(fields):
    """{name: (min, max)} over everything in each entry: one snapshot, or all frames of a run."""
    return {name: (float(np.min(w)), float(np.max(w))) for name, w in fields.items()}


def _square(w):
    """A field as a grid indexed [i, j] for (x_i, y_j): (Nx, Ny) as it is, and (N*N,) -> (N, N)."""
    if np.ndim(w) == 2:
        return np.asarray(w)
    n = int(round(np.sqrt(np.size(w))))
    return np.reshape(w, (n, n))


def _array(field):
    """A field as a numpy array of floats, and a copy: what the pictures are made from.  The water notebooks' solver
    computes with PyTorch tensors, perhaps on a GPU: those are brought back to the processor here."""
    if hasattr(field, "detach"):                          # a tensor
        field = field.detach().cpu().numpy()
    return np.array(field, dtype=float)


def dome(X, Y, x0, y0, radius, peak=1.0):
    """A drop on the grid X, Y: w = peak at (x0, y0), falling as 1 - r^2 / radius^2 to exactly 0 (dry paper) from
    the radius outwards.  X, Y are tensors, or the arrays of make_grid: the drop is of the same kind."""
    return peak * (1 - ((X - x0)**2 + (Y - y0)**2) / radius**2).clip(min=0)
