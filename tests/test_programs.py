"""The rows' programs on the polar grid: the physics, read through the grid's
Jacobian factors, against the same equations evaluated in world coordinates
(analytic derivatives of known fields); the Doppler, no-penetration and
censored residuals; the wrapped loss's period; the stopband loss's dead
zones. Host only (programs evaluated on numbers)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows import programs as P            # noqa: E402
from cardiacrows.grid import Polar               # noqa: E402

K = {'U': 1.0, 'L': 0.1, 'nu': 3e-3}


def fields(t, x, z):
    """v_x, v_z, p and their world derivatives (∂t, ∂x, ∂z, ∇²)."""
    a, b, w = 40.0, 30.0, 5.0
    vx = np.sin(a * x) * np.cos(b * z) * np.cos(w * t)
    vz = np.cos(a * x) * np.sin(b * z) * np.sin(w * t)
    p = x * z * np.cos(w * t)
    d = dict(
        vx=(vx, -w * np.sin(a * x) * np.cos(b * z) * np.sin(w * t),
            a * np.cos(a * x) * np.cos(b * z) * np.cos(w * t),
            -b * np.sin(a * x) * np.sin(b * z) * np.cos(w * t), -(a * a + b * b) * vx),
        vz=(vz, w * np.cos(a * x) * np.sin(b * z) * np.cos(w * t),
            -a * np.sin(a * x) * np.sin(b * z) * np.sin(w * t),
            b * np.cos(a * x) * np.cos(b * z) * np.sin(w * t), -(a * a + b * b) * vz),
        p=(p, -w * x * z * np.sin(w * t), z * np.cos(w * t), x * np.cos(w * t), 0.0 * p))
    return d


def slots(t, r, th, h=1e-4):
    """E[j][c] over the physics' slots (value, ∂t, ∂r, ∂θ, ∂rr, ∂rθ, ∂θθ),
    by central differences of the fields in (t, r, θ)."""
    def F(tt, rr, aa):
        w = Polar.to_world(tt, rr, aa)
        d = fields(w[..., 0], w[..., 1], w[..., 2])
        return np.stack([d['vx'][0], d['vz'][0], d['p'][0]])
    f0 = F(t, r, th)
    ft = (F(t + h, r, th) - F(t - h, r, th)) / (2 * h)
    hr, ha = h * 1e-1, h
    fr = (F(t, r + hr, th) - F(t, r - hr, th)) / (2 * hr)
    fa = (F(t, r, th + ha) - F(t, r, th - ha)) / (2 * ha)
    frr = (F(t, r + hr, th) - 2 * f0 + F(t, r - hr, th)) / hr ** 2
    faa = (F(t, r, th + ha) - 2 * f0 + F(t, r, th - ha)) / ha ** 2
    fra = (F(t, r + hr, th + ha) - F(t, r + hr, th - ha) - F(t, r - hr, th + ha)
           + F(t, r - hr, th - ha)) / (4 * hr * ha)
    return [f0, ft, fr, fa, frr, fra, faa]


class Physics(unittest.TestCase):

    def test_against_world_coordinates(self):
        """Continuity and momentum through the polar factors equal the same
        equations from world derivatives (finite-difference slots)."""
        rng = np.random.default_rng(0)
        n = 200
        t, r, th = rng.uniform(0, 1, n), rng.uniform(0.02, 0.08, n), rng.uniform(-0.8, 0.4, n)
        E = slots(t, r, th)
        pay = Polar.factors(r, th).T
        cont, mx, mz = P.PHYSICS(E, pay, K)
        w = Polar.to_world(t, r, th)
        d = fields(w[:, 0], w[:, 1], w[:, 2])
        (vx, vxt, vxx, vxz, vxl), (vz, vzt, vzx, vzz, vzl) = d['vx'], d['vz']
        _, _, px, pz, _ = d['p']
        L, U, nu = K['L'], K['U'], K['nu']
        np.testing.assert_allclose(cont, L / U * (vxx + vzz), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(mx, L / U ** 2 * (vxt + vx * vxx + vz * vxz + px - nu * vxl),
                                   rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(mz, L / U ** 2 * (vzt + vx * vzx + vz * vzz + pz - nu * vzl),
                                   rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(P.CONTINUITY(E, pay, K)[0], cont, rtol=1e-12)
        np.testing.assert_allclose(P.MOMENTUM_X(E, pay, K)[0], mx, rtol=1e-12)
        np.testing.assert_allclose(P.MOMENTUM_Z(E, pay, K)[0], mz, rtol=1e-12)

    def test_cartesian_factors(self):
        """With identity factors the same program is the Cartesian equations:
        the grid enters only through the payload."""
        E = [np.array([[1.0], [2.0], [0.0]]).repeat(1, 1)] + [np.zeros((3, 1))] * 6
        E[2] = np.array([[0.3], [0.0], [0.5]])               # ∂x of vx, vz, p
        E[3] = np.array([[0.0], [0.7], [0.0]])               # ∂z
        pay = np.array([[1.0], [0.0], [0.0], [1.0], [0.0], [0.0]])
        cont, mx, mz = P.PHYSICS(E, pay, K)
        self.assertAlmostEqual(float(cont[0]), 0.1 * (0.3 + 0.7))
        self.assertAlmostEqual(float(mx[0]), 0.1 * (1.0 * 0.3 + 0.5))
        self.assertAlmostEqual(float(mz[0]), 0.1 * (2.0 * 0.7))


class Data(unittest.TestCase):

    def test_doppler_and_wall(self):
        """Doppler reads b·v along the beam away from the probe; no-penetration
        n·v against the wall's normal speed; both in units of U."""
        th = np.array([0.0, 0.5, -0.3])
        b = Polar.beam(th)
        v = np.array([[0.2, -0.1, 0.4], [0.5, 0.3, -0.2]])
        s = np.array([0.1, 0.0, -0.2])
        E = [v]
        r = P.DOPPLER(E, [s, b[:, 0], b[:, 1]], {'U': 2.0})[0]
        np.testing.assert_allclose(r, (b[:, 0] * v[0] + b[:, 1] * v[1] - s) / 2.0)
        n = np.array([[0.6, 0.8], [1.0, 0.0], [0.0, -1.0]])
        r = P.NO_PENETRATION(E, [n[:, 0], n[:, 1], np.full(3, 0.05)], {'U': 1.0})[0]
        np.testing.assert_allclose(r, n[:, 0] * v[0] + n[:, 1] * v[1] - 0.05)

    def test_wrapped_period(self):
        """The loss is 0 at whole periods m and positive between."""
        k = {'m': 1.17, 'tau': 0.1}
        r = np.array([0.0, 1.17, -2.34, 0.3])
        rho = P.WRAPPED(r, [], k)
        np.testing.assert_allclose(rho[:3], 0.0, atol=1e-12)
        self.assertGreater(rho[3], 0.0)

    def test_censored(self):
        """The censored residual is b·v along the beam, in units of U."""
        th = np.array([0.0, 0.5, -0.3])
        b = Polar.beam(th)
        v = np.array([[0.2, -0.1, 0.4], [0.5, 0.3, -0.2]])
        r = P.CENSORED([v], [b[:, 0], b[:, 1]], {'U': 2.0})[0]
        np.testing.assert_allclose(r, (b[:, 0] * v[0] + b[:, 1] * v[1]) / 2.0)

    def test_stopband(self):
        """In units of vNyq (m = 2): zero within the cut of every multiple of
        2 vNyq, ½(|wrap| − cut)² between; above vNyq the descent direction
        is up, toward the next dead zone, not toward zero."""
        k = {'m': 2.0, 'cut': 0.27}
        r = np.array([0.2, 0.6, 1.4, 1.8, 2.0, -1.4, 4.1, 0.27])
        rho = P.STOPBAND(r, [], k)
        want = 0.5 * np.array([0.0, 0.33, 0.33, 0.0, 0.0, 0.33, 0.0, 0.0]) ** 2
        np.testing.assert_allclose(rho, want, atol=1e-12)
        h = 1e-6
        slope = (P.STOPBAND(r + h, [], k) - P.STOPBAND(r - h, [], k)) / (2 * h)
        np.testing.assert_allclose(slope[[1, 2, 5]], [0.33, -0.33, 0.33], atol=1e-6)
        self.assertEqual(P.STOPBAND(r, [], {'m': 2.0, 'cut': 0.0})[4], 0.0)    # no dead zone
        np.testing.assert_allclose(P.STOPBAND(np.array([0.5]), [], {'m': 2.0, 'cut': 0.0}),
                                   [0.125])


if __name__ == '__main__':
    unittest.main()
