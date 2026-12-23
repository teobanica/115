#!/usr/bin/env python3
"""Independent numerical checks of *Loss of memory in the dynamic Maxwell problem*.

Run with Python 3 and NumPy / SciPy. Reference environment:
    python3 -m pip install numpy==2.3.5 scipy==1.17.0
    python3 checks.py

The script evaluates the paper's continuum formulas directly. It does not need
the authors' programs or simulate finite-N zeros. The Sobol estimates and ODE
solutions are numerical checks. They do not give certified error bounds.
"""

import os

for library in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[library] = "1"

import platform
import numpy as np
import scipy
from scipy.optimize import brentq, root
from scipy.stats import qmc


SEED = 113
X0 = np.array([0.3 + 0.5j, -0.2 + 0.3j, 0.1 - 0.4j])
X1 = np.array([0.5 + 0.2j, 0.1 + 0.6j, -0.3 + 0.3j])


def fold():
    """Section 9. Solve the reduced fold equation, then check the full field."""
    y = brentq(lambda u: 1 - 2*u*u - (2*u)**1.5 * (1+u*u)**0.25,
               0, np.sqrt(0.5), xtol=1.e-15)
    h = y + (2*y/(1+y*y)**1.5)**(-0.5)
    fy = 2*(1-2*y*y)/(1+y*y)**2.5 - 2/(h-y)**3
    fh = 2/(h-y)**3
    fyy = 6*y*(2*y*y-3)/(1+y*y)**3.5 - 6/(h-y)**4
    charges = np.array([[-1., 0, 0], [1., 0, 0], [0., h, 0]])
    z = [0., y, 0.] - charges
    r = np.linalg.norm(z, axis=1)
    field = (z/r[:, None]**3).sum(axis=0)
    jacobian = np.eye(3)*np.sum(r**-3) - 3*z.T @ (z/r[:, None]**5)
    assert np.linalg.norm(field) < 1.e-12 and abs(fy) < 1.e-12
    assert fh > 0 and fyy < 0 and np.linalg.matrix_rank(jacobian, tol=1.e-10) == 2
    print("\nStatic fold and the plotted equilibria")
    print(f"y0 = {y:.14f}    h0 = {h:.14f}")
    print(f"f_h = {fh:.9f}    f_yy = {fyy:.9f}    f_y = {fy:.3e}")
    print("spatial Jacobian eigenvalues", np.linalg.eigvalsh(jacobian))

    # One representative of each pair related by reflection about x = 0.
    for height, starts in [(1.45, [(0.383, 0.627)]),
                           (h, [(0.320, 0.708)]),
                           (1.95, [(0, 0.163), (0, 0.804), (0.134, 0.830)])]:
        charges[2, 1] = height

        def field2d(point):
            delta = point - charges[:, :2]
            return (delta/np.linalg.norm(delta, axis=1)[:, None]**3).sum(axis=0)

        for start in starts:
            solution = root(field2d, start, tol=1.e-11)
            assert np.linalg.norm(solution.fun) < 1.e-10
            assert np.max(np.abs(solution.x - start)) < 0.0005
            print(f"h = {height:.8f}    equilibrium {solution.x}")


def dot(a, b):
    """The bilinear scalar product used in the paper."""
    return np.sum(a*b, axis=-1)


def norm(a):
    """Only for real vectors."""
    return np.sqrt(dot(a, a))


class CircleQuadrature:
    """One deterministic block of integration nodes for the coarea formula."""

    def __init__(self, u):
        # The first three Sobol coordinates give a uniform velocity in B(0,.9).
        r = 0.9 * u[:, 0]**(1/3)
        cosine = 2*u[:, 1] - 1
        sine = np.sqrt(1-cosine**2)
        phi = 2*np.pi*u[:, 2]
        self.n = np.stack((sine*np.cos(phi), sine*np.sin(phi), cosine), axis=1)
        self.beta = self.n*r[:, None]
        self.s = 1-r**2
        self.sq = np.sqrt(self.s)
        # The last coordinate chooses an angle on the incidence circle.
        theta = 2*np.pi*u[:, 3]
        self.ct = np.cos(theta)[:, None]
        self.st = np.sin(theta)[:, None]

    def sqrt_matrix(self, v):
        # M_beta has eigenvalues 1 along n and s on the orthogonal plane.
        return v*self.sq[:, None] + ((1-self.sq)*dot(self.n, v))[:, None]*self.n

    def inv_sqrt_matrix(self, v):
        return (v - ((1-self.sq)*dot(self.n, v))[:, None]*self.n)/self.sq[:, None]

    def integrals(self, x, t, with_tail=False):
        """Return the Gram matrix for (g,g.beta) and optional Levy tail mass."""
        # Time t is real for all the checks below.
        e = self.sqrt_matrix(x.imag)
        radius = norm(e)
        e = e/radius[:, None]
        f = np.cross(e, [0., 0., 1.])
        f = f/norm(f)[:, None]
        h = np.cross(e, f)
        Y = (f*self.ct + h*self.st)*radius[:, None]
        X = self.inv_sqrt_matrix(Y)
        a = x.real - t*self.beta - X

        # The position density is 3/(4*pi) within |a| < 1. Uniform angle
        # integration supplies 2*pi. The coarea factor is 1/(4*s*radius).
        w = (norm(a) < 1)*(3/8)/(self.s*radius)/len(radius)
        g = 2*self.sqrt_matrix(Y + 1j*self.sqrt_matrix(x.imag))
        rows = np.column_stack((g, dot(g, self.beta)))
        gram = rows.conj().T @ (w[:, None]*rows)
        tail = None
        if with_tail:
            # nu{|y|>1} = pi times the integral of |q*s*z|^(4/3) against m.
            # Average |q|^(4/3) analytically over the uniform law on [.5,2].
            qmoment = (2**(7/3) - 0.5**(7/3))/(1.5*7/3)
            z_norm = np.sqrt(dot(X, X) + x.imag @ x.imag)
            tail = np.pi*qmoment*np.sum(w*(self.s*z_norm)**(4/3))
        return gram, tail

    def velocity(self, x, t):
        gram, _ = self.integrals(x, t)
        return np.linalg.solve(gram[:3, :3], gram[:3, 3])


def check_moments(k=20):
    """Sections 3, 5 and 6. Split 2**k nodes into equal blocks to save RAM."""
    print(f"\nQuadrature at x0 with 2^{k} Sobol points")
    for t in (0., 0.5):
        sampler = qmc.Sobol(d=4, scramble=True, seed=SEED)
        gram = np.zeros((4, 4), dtype=complex)
        tail = 0.
        block_size = 2**min(15, k)
        blocks = 2**k // block_size
        for _ in range(blocks):
            nodes = CircleQuadrature(sampler.random(block_size))
            m, c = nodes.integrals(X0, t, with_tail=True)
            gram += m/blocks
            tail += c/blocks
        A = gram[:3, :3]
        V = np.linalg.solve(A, gram[:3, 3])
        sigma = (gram[3, 3] - gram[3, :3] @ V).real
        variance = sigma*np.trace(np.linalg.inv(A)).real
        density = 0.75*np.linalg.det(A).real
        assert np.all(np.linalg.eigvalsh(gram) > 0)
        print(f"t = {t:g}    density = {density:.8f}    Levy tail constant = {tail:.7f}")
        print("V =", V)
        print(f"RMS fluctuation = {np.sqrt(variance):.7f}    "
              f"mean squared speed = {variance+np.vdot(V,V).real:.7f}")


def check_flow(k=15, steps=24):
    """Section 8. Classical fourth-order Runge-Kutta with fixed Sobol nodes."""
    sampler = qmc.Sobol(d=4, scramble=True, seed=SEED)
    velocity = CircleQuadrature(sampler.random_base2(k)).velocity
    dt = 1/steps
    print(f"\nContinuum flow with 2^{k} Sobol points and {steps} RK4 steps")
    for name, start in (("x0", X0), ("second point", X1)):
        x = start.copy()
        for j in range(steps):
            t = j*dt
            k1 = velocity(x, t)
            k2 = velocity(x+dt*k1/2, t+dt/2)
            k3 = velocity(x+dt*k2/2, t+dt/2)
            k4 = velocity(x+dt*k3, t+dt)
            x += (dt/6)*(k1+2*k2+2*k3+k4)
        print(f"displacement from {name}", x-start)


if __name__ == "__main__":
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, scrambled Sobol seed {SEED}")
    fold()
    check_moments()
    check_flow()
    check_flow(k=16, steps=24)
