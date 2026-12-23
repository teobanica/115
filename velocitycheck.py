#!/usr/bin/env python3
"""Sample the triple law from Section 3, at x^0 and times 0 and 1/2.

Run "python3 velocitycheck.py" with checks.py beside this file.
The 12 Sobol coordinates give three independent incidence parameters under
the proposal law. We integrate with the coarea and determinant weights.
The two times share nodes. The printed standard errors are estimated from
independent scramblings, not from individual samples. These computations
are for cone intersections only and carry no certified error bounds.
"""

from checks import X0, CircleQuadrature, dot, norm, np, qmc

THRESHOLDS = np.array([4., 8., 16., 32., 64.])
TIMES = (0., 0.5)


def sample_rows(u):
    Q = CircleQuadrature(u)
    e = Q.sqrt_matrix(X0.imag)
    R = norm(e)
    e = e/R[:, None]
    f = np.cross(e, [0., 0., 1.])
    f = f/norm(f)[:, None]
    Y = R[:, None]*(Q.ct*f + Q.st*np.cross(e, f))
    X = Q.inv_sqrt_matrix(Y)
    g = 2*Q.sqrt_matrix(Y + 1j*Q.sqrt_matrix(X0.imag))
    rhs = dot(g, Q.beta)
    weights = [(3/8)*(norm(X0.real-t*Q.beta-X) < 1)/(Q.s*R) for t in TIMES]
    return g, rhs, np.stack(weights)


def run(seed, power):
    sampler = qmc.Sobol(d=12, scramble=True, seed=seed)
    block = min(power, 14)
    mass = np.zeros(len(TIMES))
    mean = np.zeros((len(TIMES), 3), dtype=complex)
    energy = np.zeros(len(TIMES))
    tails = np.zeros((len(TIMES), len(THRESHOLDS)))
    for _ in range(2**(power-block)):
        u = sampler.random(2**block)
        rows = [sample_rows(u[:, j:j+4]) for j in (0, 4, 8)]
        (g1, b1, w1), (g2, b2, w2), (g3, b3, w3) = rows
        cofactor = np.cross(g2, g3)
        determinant = dot(g1, cofactor)
        numerator = (b1[:, None]*cofactor + b2[:, None]*np.cross(g3, g1)
                     + b3[:, None]*np.cross(g1, g2))
        # Integrate the moment numerators directly to avoid dividing by
        # tiny determinants. The threshold test is equally division-free.
        d2 = abs(determinant)**2
        n2 = np.sum(abs(numerator)**2, axis=1)
        w = w1*w2*w3
        mass += w @ d2
        mean += w @ (numerator*determinant.conj()[:, None])
        energy += w @ n2
        tails += (w*d2) @ (n2[:, None] > d2[:, None]*THRESHOLDS**2)
    assert np.all(mass > 0)
    mean /= mass[:, None]
    rms = np.sqrt(energy/mass - np.sum(abs(mean)**2, axis=1))
    return np.column_stack([mass/(8*2**power), mean.real, mean.imag,
                            rms, tails*THRESHOLDS**4/mass[:, None]])


if __name__ == "__main__":
    replicates, power = 8, 18
    values = np.stack([run(3400+j, power) for j in range(replicates)])
    mu = values.mean(axis=0)
    se = values.std(axis=0, ddof=1)/np.sqrt(replicates)
    labels = (["density"] + [f"{part} V{j}" for part in ("Re", "Im")
                             for j in range(1, 4)] + ["RMS"]
              + [f"u={u:g}" for u in THRESHOLDS])
    print(f"{replicates} scramblings of 2^{power} triples")
    print("Tail entries are u^4 P(|v|>u)")
    for i, t in enumerate(TIMES):
        print(f"\nt = {t:g}        estimate       SE")
        for label, estimate, error in zip(labels, mu[i], se[i]):
            print(f"{label:8s}    {estimate:9.5f}   {error:8.5f}")
