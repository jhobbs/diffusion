"""'diffusion stuff.ipynb' (on helpers.py) must match the original hand-written loop exactly.
Run from anywhere: python tests/test_nb2.py [NOTEBOOK]"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
from scipy.sparse import diags
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)

nb = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "diffusion stuff.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
setup = [s for s in cells if "import" in s or "PATTERNS" in s or "u0 =" in s or "def make_stepper" in s]
ns = {}
for s in setup:
    exec("\n".join(l for l in s.splitlines() if not l.lstrip().startswith("%")), ns)
from helpers import simulate

def reference(u, v, N, dt, T, Du, Dv, a, b, reactions):
    """The original loop (Gray-Scott from 'diffusion stuff', diffusion from 'HW05 fast' with v frozen)."""
    h = 1/(N-1)
    S = diags([1, -2, 1], [-1, 0, 1], shape=(N, N), format="lil", dtype=float); S[0, 1] = 2; S[-1, -2] = 2
    lam, V = np.linalg.eig((S.tocsr()/h**2).toarray()); lam, V = lam.real, V.real; Vinv = np.linalg.inv(V)
    ls = lam[:, None] + lam[None, :]
    du = (1 + dt*(a+b) if reactions else 1) - dt*Du*ls
    dv = 1 + dt*a - dt*Dv*ls
    solve = lambda r, d: V @ ((Vinv @ r @ Vinv.T)/d) @ V.T
    for _ in range(int(round(T/dt))):
        if reactions:
            Q = u + dt*(u*u)*v; R = v - dt*(u*u)*v + dt*a
            u, v = solve(Q, du), solve(R, dv)
        else:
            u = solve(u, du)
    return u, v

u0, v0 = ns["u0"], ns["v0"]
ok = True
for reactions, pattern, T in [(False, "coral", 10000.0), (True, "coral", 2000.0), (True, "labyrinth", 2000.0)]:
    a, b = ns["PATTERNS"][pattern]; N, dt, Du, Dv = 64, 2.0, 1e-5, 2e-5
    step = ns["make_stepper"](N, dt, Du, Dv, a, b, reactions)
    run = simulate({"u": u0, "v": v0}, step, dt, T, 100)
    ur, vr = reference(u0, v0, N, dt, T, Du, Dv, a, b, reactions)
    eu = np.abs(run.final["u"] - ur).max()
    ev = np.abs(run.final["v"] - vr).max() if reactions else 0.0
    print(f"reactions={reactions!s:5} {pattern:9} T={T:g}: frames={len(run.times)}, t_end={run.times[-1]:g}, "
          f"max|u-u_ref|={eu:.2e}, max|v-v_ref|={ev:.2e}")
    ok &= run.times[-1] == T and eu == 0 and ev == 0
print("ALL OK" if ok else "FAILED")
sys.exit(not ok)
