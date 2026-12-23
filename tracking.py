#!/usr/bin/env python3
"""A separate step-halving test of finite-N Maxwell zero continuation in Section 8.

Run python3 tracking.py with NumPy. Newton seeds on a single sample give a
biased selection of zeros, useful for testing the integrator only.
"""
import os
for library in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[library] = "1"

import numpy as np
from numpy.linalg import norm, solve

N, SEED, STEPS = 100, 314159, 256
SHEETS, TRIES = 16, 8
X0 = np.array([.3+.5j, -.2+.3j, .1-.4j])
D = 1/np.sqrt(N)
rng = np.random.default_rng(SEED)


def ball():
    direction = rng.normal(size=(N, 3))
    return direction*(rng.random(N)**(1/3)/norm(direction, axis=1))[:, None]


a, beta = ball(), .9*ball()
q = rng.uniform(.5, 2., N)*rng.choice([-1, 1], N)
s = 1-(beta*beta).sum(axis=1)
mu = q*s
M = s[:, None, None]*np.eye(3) + beta[:, :, None]*beta[:, None, :]


def cone(x, t):
    z = x-a-t*beta
    mz = np.einsum("ijk,ik->ij", M, z)
    return z, mz, (z*mz).sum(axis=1)


def field(x, t, ref):
    """E, spatial derivative, minus time derivative, signed roots and residual."""
    z, mz, L = cone(x, t)
    r = np.sqrt(L)
    r[(r*ref.conj()).real < 0] *= -1
    w = mu/(r*L)
    E = w @ z
    H = z.T*(3*w/L)
    J = w.sum()*np.eye(3) - H @ mz
    b = w @ beta - H @ (mz*beta).sum(axis=1)
    residual = norm(E)/(abs(w) @ norm(z, axis=1))
    return E, J, b, r, residual


def root(x, t, ref, initial=False):
    """Newton iteration with the specified local lift of the distance roots."""
    for _ in range(32 if initial else 9):
        E, J, b, r, err = field(x, t, ref)
        dx = solve(J, E)
        if err < 1.e-12 and norm(dx) < 1.e-12:
            return x, r, solve(J, b), err
        if initial:
            ref = r
        x = x-dx
        if not np.all(np.isfinite(x)) or (initial and norm(x-X0) > 4*D):
            break
    return None


def starts():
    roots = []
    failed = rejected = repeated = 0
    principal = np.sqrt(cone(X0, 0.)[2])
    for _ in range(SHEETS):
        ref = principal*rng.choice([-1, 1], N)
        for _ in range(TRIES):
            x = X0 + .3*D*(rng.normal(size=3)+1j*rng.normal(size=3))/np.sqrt(6)
            sol = root(x, 0., ref, True)
            if sol is None:
                failed += 1
            elif norm(sol[0]-X0) > 2*D:
                rejected += 1
            elif any(norm(sol[0]-y) < 1.e-8 and
                     min(norm(sol[1]-r), norm(sol[1]+r)) < 1.e-7
                     for y, r, _, _ in roots):
                repeated += 1
            else:
                roots.append(sol)
    print(f"{SHEETS} random lifts x {TRIES} starts  Newton failures {failed}  "
          f"outside radius {rejected}  duplicates {repeated}  retained {len(roots)}")
    assert len(roots) + failed + rejected + repeated == SHEETS*TRIES
    return roots


def track(sol, steps):
    """Euler prediction, Newton correction, dyadic subdivision and branch guard."""
    path, lifts = [], []
    splits = 0
    worst = sol[3]

    def advance(cur, t, h, depth=0):
        nonlocal splits, worst
        x, r, velocity, _ = cur
        predicted = x+h*velocity
        nxt = root(predicted, t+h, r)
        if nxt is not None and norm(nxt[0]-predicted) <= .02*D:
            # L on the straight chord is r^2 + alpha*u + gamma*u^2, 0 <= u <= 1.
            # The disk test guarantees that its lift is the nearest square root.
            dz = nxt[0]-x-h*beta
            alpha = 2*(cone(x, t)[1]*dz).sum(axis=1)
            gamma = np.einsum("ij,ijk,ik->i", dz, M, dz)
            if np.all(abs(alpha)+abs(gamma) < .6*abs(r)**2):
                worst = max(worst, nxt[3])
                return nxt
        if depth >= 18:
            raise RuntimeError(f"subdivision limit at t={t}")
        splits += 1
        mid = advance(cur, t, h/2, depth+1)
        return advance(mid, t+h/2, h/2, depth+1)

    for k in range(steps):
        sol = advance(sol, k/steps, 1/steps)
        path.append(sol[0])
        lifts.append(sol[1])
    return np.array(path), np.array(lifts), splits, worst


def main():
    print(f"NumPy {np.__version__}  N {N}  seed {SEED}  radius {2*D:.4g}")
    roots = starts()
    print(f"Step caps 1/{STEPS} and 1/{2*STEPS}, real time 0 to 1.")
    print("path  initial radius  coarse/fine splits  max |dx|  |dx(1)|  max residual  sheet mismatches")
    failures = 0
    results = []
    for i, sol in enumerate(roots):
        try:
            x, r, sc, ec = track(sol, STEPS)
            y, s2, sf, ef = track(sol, 2*STEPS)
        except (RuntimeError, np.linalg.LinAlgError, FloatingPointError) as error:
            print(f"{i:4d}  failed  {error}")
            failures += 1
            continue
        error = norm(x-y[1::2], axis=1)
        mismatches = np.count_nonzero((r*s2[1::2].conj()).real <= 0)
        results.append((error.max(), error[-1], max(ec, ef), mismatches))
        print(f"{i:4d}    {norm(sol[0]-X0):.6f}       {sc:5d}/{sf:<5d}     "
              f"{error.max():.2e}  {error[-1]:.2e}   {max(ec,ef):.2e}         {mismatches}")
    print(f"Completed pairs {len(results)}  tracking failures {failures}")
    assert results
    ex, end, residual, bad = np.max(results, axis=0)
    print(f"Maxima  path difference {ex:.4e}  endpoint difference {end:.4e}  "
          f"relative field residual {residual:.4e}")
    assert not failures and not bad and ex < 1.e-8 and residual < 1.e-12


if __name__ == "__main__":
    np.seterr(divide="raise", invalid="raise", over="raise")
    main()
