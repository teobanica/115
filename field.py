#!/usr/bin/env python3
"""Complex field check at (x^0,0). Compare the empirical characteristic
function with that of the limiting isotropic projection in Section 5.
"""
from checks import np, X0, CircleQuadrature, dot, norm, qmc
from math import gamma, pi, sin, sqrt

alpha = 4/3
seed = 44123


def prediction():
    # Project onto the real part of the first component. Its Levy measure
    # has mass c outside [-1,1]. Average over the uniform phase.
    sampler = qmc.Sobol(4, scramble=True, seed=seed)
    angular = gamma((alpha+1)/2)/(sqrt(pi)*gamma(1+alpha/2))
    qmoment = (2**(1+alpha)-.5**(1+alpha))/(1.5*(1+alpha))
    c = 0.
    for _ in range(32):
        Q = CircleQuadrature(sampler.random(2**15))
        e = Q.sqrt_matrix(X0.imag)
        R = norm(e)
        e /= R[:, None]
        f = np.cross(e, [0., 0., 1.])
        f /= norm(f)[:, None]
        X = Q.inv_sqrt_matrix(R[:, None]*(Q.ct*f + Q.st*np.cross(e, f)))
        weights = (3/8)*(norm(X0.real-X) < 1)/(Q.s*R)
        c += np.mean(weights*abs(Q.s*(X[:, 0]+1j*X0.imag[0]))**alpha)/32
    c *= pi*angular*qmoment
    exponent = c*pi/(2*gamma(alpha)*sin(pi*alpha/2))
    return np.exp(-exponent)


def simulate(n, count=8192):
    # Signs and magnitudes are sampled independently of positions.
    rng = np.random.default_rng(seed+n)

    def balls(m):
        X = rng.normal(size=(m, 3))
        return X*(rng.random(m)**(1/3)/norm(X))[:, None]

    outputs = []
    step = max(1, 120000//n)
    for k in range(0, count, step):
        m = n*min(step, count-k)
        z = X0-balls(m)
        beta = .9*balls(m)
        s = 1-dot(beta, beta)
        q = rng.uniform(.5, 2., m)*rng.choice([-1, 1], m)
        L = s*dot(z, z) + dot(z, beta)**2
        field = (q*s/(L*np.sqrt(L)))[:, None]*z
        outputs.append(field.reshape(-1, n, 3).sum(axis=1)/n**.75)
    fields = np.concatenate(outputs)
    cosine = np.cos(fields[:, 0].real)
    assert np.isfinite(fields).all() and len(cosine) == count
    print(f"{n:5d}  {np.median(np.linalg.norm(fields,axis=1)):.5f}     "
          f"{cosine.mean():.5f}      {cosine.std(ddof=1)/sqrt(count):.5f}")


if __name__ == "__main__":
    print(f"Seed base {seed}. Characteristic function of the real first coordinate at 1.")
    print(f"Limiting prediction (Sobol quadrature) {prediction():.6f}")
    print("8192 independent field samples per N.")
    print("    N  median norm  mean cosine  standard error")
    for N in [100, 1000, 10000]:
        simulate(N)

