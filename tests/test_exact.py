"""The exact solutions (diffusion/exact.py) solve their equations: checked by differences of the formulas alone, without
the solver.  (benchmarks/convergence.py then checks the solver against them.)  Run from anywhere: python tests/test_exact.py"""
import sys
import numpy as np
import torch
from diffusion import cell_areas, exact, make_grid

N, T, E = 401, 0.5, 1e-4
x, h, X, Y = make_grid(N)
INSIDE = (slice(1, -1), slice(1, -1))


def laplacian(f):
    return (f[2:, 1:-1] + f[:-2, 1:-1] + f[1:-1, 2:] + f[1:-1, :-2] - 4 * f[INSIDE]) / h**2


def rate(f):
    return ((f(T + E) - f(T - E)) / (2 * E))[INSIDE]


def test_gaussian_spreads_by_constant_diffusion_from_the_width_and_height_it_is_given():
    f = lambda t: exact.gaussian(X, Y, t, D=0.01, at=(0.4, 0.55), width=0.05, peak=0.8)
    assert np.abs(rate(f) - 0.01 * laplacian(f(T))).max() < 1e-3 * np.abs(rate(f)).max()
    r2 = (X - 0.4)**2 + (Y - 0.55)**2
    assert np.allclose(f(0.0), 0.8 * np.exp(-r2 / (2 * 0.05**2)))


def test_cosine_fades_by_constant_diffusion_and_meets_the_edges_level():
    f = lambda t: exact.cosine(X, Y, t, D=0.01, modes=(1, 2), mean=0.5, amplitude=0.3)
    assert np.abs(rate(f) - 0.01 * laplacian(f(T))).max() < 1e-3 * np.abs(rate(f)).max()
    w = f(T)
    assert max(np.abs(w[0] - w[1]).max(), np.abs(w[:, -1] - w[:, -2]).max()) < 1e-4         # no slope there, so no flux
    assert np.allclose(f(0.0), 0.5 + 0.3 * np.cos(np.pi * X) * np.cos(2 * np.pi * Y))


def test_cosines_is_the_sum_of_its_patterns_and_solves_the_equation():
    amplitudes = {(1, 0): 0.2, (2, 3): -0.1, (0, 4): 0.05}
    f = lambda t: exact.cosines(X, Y, t, D=0.01, amplitudes=amplitudes, mean=0.4)
    parts = sum(exact.cosine(X, Y, T, 0.01, m, 0.0, a) for m, a in amplitudes.items())
    assert np.allclose(f(T), 0.4 + parts, rtol=0, atol=1e-15)
    assert np.abs(rate(f) - 0.01 * laplacian(f(T))).max() < 1e-3 * np.abs(rate(f)).max()
    assert isinstance(exact.cosines(torch.as_tensor(X), torch.as_tensor(Y), T, 0.01, amplitudes), torch.Tensor)


def test_barenblatt_spreads_by_power_law_diffusion_into_dry_paper_and_keeps_its_water():
    A = cell_areas(N).numpy()
    for p in (1, 2):                                         # div(D0 w^p grad w) = D0 / (p + 1) laplacian(w^(p + 1))
        f = lambda t: exact.barenblatt(X, Y, t, p, D0=0.01, radius=0.2, peak=0.9)
        well_wet = f(T)[INSIDE] > 0.3 * f(T).max()           # (the front itself has a kink)
        off = np.abs(rate(f) - 0.01 / (p + 1) * laplacian(f(T)**(p + 1)))[well_wet].max()
        assert off < 1e-2 * np.abs(rate(f)[well_wet]).max(), p
        assert abs((A * f(10.0)).sum() / (A * f(0.0)).sum() - 1) < 1e-3, p
        r2 = (X - 0.5)**2 + (Y - 0.5)**2
        assert np.allclose(f(0.0), 0.9 * np.maximum(0, 1 - r2 / 0.2**2)**(1 / p)), p         # the radius and height it is given
        assert (f(10.0)[r2 > 0.45**2] == 0).all() and f(10.0).max() < f(0.0).max(), p        # wider and lower, dry beyond


def test_stripe_spreads_by_power_law_diffusion_and_keeps_its_water():
    for p in (1, 2):
        f = lambda t: exact.stripe(X, t, p, D0=0.01, at=0.45, radius=0.2)
        start, late = f(0.0), f(T)
        assert abs(start.max() - 1) < 1e-3 and late.max() < start.max() and np.ptp(late, axis=1).max() == 0
        assert abs(late[:, 0].sum() / start[:, 0].sum() - 1) < 1e-2
        inside = late[INSIDE] > 0.3 * late.max()             # (the front itself has a kink)
        off = np.abs(rate(f) - 0.01 / (p + 1) * laplacian(late**(p + 1)))[inside].max()
        assert off < 1e-2 * np.abs(rate(f)[inside]).max(), p


def test_tensors_give_the_same_as_arrays():
    U, V = torch.as_tensor(X), torch.as_tensor(Y)
    for f in (lambda X, Y: exact.gaussian(X, Y, 1.0, 0.01), lambda X, Y: exact.cosine(X, Y, 1.0, 0.01),
              lambda X, Y: exact.barenblatt(X, Y, 1.0, 2, 0.01)):
        assert isinstance(f(U, V), torch.Tensor) and np.allclose(f(U, V).numpy(), f(X, Y), rtol=1e-13, atol=1e-15)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print("PASS", t.__name__)
        except Exception as e:
            failed += 1; print("FAIL", t.__name__, "-", type(e).__name__, e)
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(failed > 0)
