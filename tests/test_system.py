"""The builder on a synthetic clip and a moving circular domain: the clip's
samples and quality, the domain's inside test and boundary, from_boundary
(even in grid coordinates, the domain's measure), the weights as quadrature
(independent of the sampling density), the RowSystem it makes, and a short
solve on the GPU ($GSVK_TEST_DEVICE, default 0)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                     # noqa: E402
import rowsolve                                                 # noqa: E402
from cardiacrows import (Clip, Domain, Polar, System, from_boundary,  # noqa: E402
                         polar_space)

R0, RC, RAD = 0.05, 0.004, 0.012       # the circle's centre (r, θ = RC rad), its radius


def clip(seed=0):
    """6 frames, 40 beams over ±0.5 rad, 60 ranges to 9 cm: coherent
    readings in a disc, noise outside."""
    rng = np.random.default_rng(seed)
    F, B, Rn = 6, 40, 60
    az = np.linspace(-0.5, 0.5, B)
    r = np.linspace(0.005, 0.09, Rn)
    A, Rr = np.meshgrid(az, r, indexing='ij')
    x, z = Rr * np.sin(A), Rr * np.cos(A)
    blood = np.hypot(x - R0 * np.sin(RC), z - R0 * np.cos(RC)) < 0.03
    v = 0.3 * np.sin(np.linspace(0, np.pi, F))[:, None, None] * np.ones((F, B, Rn))
    vNyq = 0.5
    rho0 = np.where(blood, 50.0, 1.0) * np.ones((F, 1, 1)) * rng.uniform(0.8, 1.2, (F, B, Rn))
    coh = np.where(blood, 0.9, 0.1)
    rho1 = coh * rho0 * np.exp(1j * np.pi * (-v) / vNyq)       # +angle: toward the probe
    return Clip('synthetic', rho1=rho1, rho0=rho0, times=np.arange(F) * 0.03, az=az, r=r,
                vNyq=vNyq)


def domain(c):
    """A circle of radius RAD around (r, θ) = (R0, RC), drifting in x."""
    T = np.array([0.0, 0.08, 0.15])
    a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    cx, cz = R0 * np.sin(RC), R0 * np.cos(RC)
    P = np.stack([np.stack([cx + 0.002 * k + RAD * np.cos(a), cz + RAD * np.sin(a)], 1)
                  for k in range(3)])
    N = np.stack([np.stack([np.cos(a), np.sin(a)], 1)] * 3)
    W = np.ones((3, len(a)), bool)
    W[:, :10] = False                                        # an open stretch
    return Domain(T, P, N, W, (0.0, c.t_span))


class ClipAndDomain(unittest.TestCase):

    def test_samples_and_quality(self):
        """Samples in (t, r, θ); the reading is away from the probe; q in
        (0, 1], against the clip's own blood coherence."""
        c = clip()
        g, s, mask = c.samples(0.5)
        self.assertEqual(g.shape[1], 3)
        self.assertTrue(np.all((g[:, 2] >= -0.5) & (g[:, 2] <= 0.5)))
        self.assertGreater(s.max(), 0.0)                         # v away > 0: s = -v_toward
        q, info = c.quality(mask)
        self.assertTrue(np.all((q > 0) & (q <= 1)))
        self.assertAlmostEqual(info['rho_s'], 0.9, places=6)     # the blood's coherence

    def test_domain(self):
        """Inside the circle at its time; the boundary records skip the open
        stretch and their lengths sum to the wall's length."""
        d = domain(clip())
        t = np.zeros(3)
        cx, cz = R0 * np.sin(RC), R0 * np.cos(RC)
        inside = d.inside(t, cx + np.array([0.0, 0.011, 0.013]), np.full(3, cz))
        self.assertEqual(inside.tolist(), [True, True, False])
        tb, x, n, v, ds = d.boundary(0.05)
        self.assertEqual(len(np.unique(tb)), len(np.arange(0, d.t_range[1] + 1e-9, 0.05)))
        per = ds[tb == 0].sum()
        self.assertAlmostEqual(per, 2 * np.pi * RAD * 110 / 120, delta=0.05 * per)
        self.assertTrue(np.allclose(v[tb == 0.05][:, 0], 0.002 / 0.08))   # the drift


class Collocation(unittest.TestCase):

    def test_even_in_grid_coordinates(self):
        """Points lie inside; their density in (t, r, θ) is even, so their
        density in area falls as 1/r; the measure is the circle's in the grid,
        ∫∫ dr dθ = ∫∫ dA / r."""
        c = clip()
        d = domain(c)
        co = from_boundary(d, 40000, seed=1)
        w = Polar.to_world(*co.points.T)
        self.assertTrue(d.inside(w[:, 0], w[:, 1], w[:, 2]).all())
        r = co.points[:, 1]
        lo, hi = np.histogram(r, bins=[R0 - 0.004, R0 - 0.002, R0 + 0.002, R0 + 0.004])[0][[0, 2]]
        self.assertGreater(lo / hi, 0.85)                        # even per dr, not ∝ r
        area = np.pi * RAD ** 2
        self.assertAlmostEqual(co.volume / c.t_span, area / R0, delta=0.05 * area / R0)

    def test_weights_do_not_depend_on_density(self):
        """Doubling the collocation points halves each point's weight: the
        family's total weight stays."""
        c = clip()
        d = domain(c)
        space = polar_space((0, c.t_span), (0.005, 0.09), (-0.55, 0.55), (4, 12, 10))
        totals = []
        for n in (5000, 10000):
            s = System(space)
            t = s.add_physics(from_boundary(d, n, seed=2), continuity=1.0, momentum=0.5, nu=1e-3)
            self.assertEqual(t.weight.shape, (1, 3))
            totals.append(float(t.weight[0, 0]) * n)
        self.assertAlmostEqual(totals[0], totals[1], delta=0.03 * totals[0])


class Builder(unittest.TestCase):

    def build(self):
        c = clip()
        d = domain(c)
        space = polar_space((0, c.t_span), (0.005, 0.09), (-0.55, 0.55), (4, 12, 10))
        s = System(space)
        s.add_doppler(1.0, c)
        s.add_physics(from_boundary(d, 3000, seed=3), continuity=0.5, momentum=0.25, nu=1e-3)
        s.add_no_penetration(1.0, d)
        return s

    def test_row_system(self):
        """The families as terms, with their weight shapes; the system saves
        and hashes; check() compiles every pass."""
        s = self.build()
        rs = s.row_system()
        self.assertEqual([t.name for t in rs.terms], ['doppler', 'physics', 'no_penetration'])
        self.assertEqual([t.weight.shape for t in rs.terms], [(rs.terms[0].n, 1), (1, 3),
                                                             (rs.terms[2].n, 1)])
        self.assertEqual(rs.n_ch, 3)
        self.assertEqual(rowsolve.RowSystem.from_arrays(s.numpy()).hash(), rs.hash())
        sizes = rs.check()
        self.assertEqual(set(sizes), {'doppler', 'physics', 'no_penetration'})
        with self.assertRaises(ValueError):
            s.add_doppler(1.0, clip())                           # the same family twice

    def test_solve(self):
        """A short solve on the GPU lowers the objective and reads back."""
        dev = gsvk.device(int(os.environ.get('GSVK_TEST_DEVICE', '0')))
        rs = self.build().row_system()
        sol = rowsolve.solve(rs, dev, budget=[(3, 20), (3, 20)])
        L = sol.diagnostics['stages'][-1]['losses']
        self.assertLess(L[-1], L[0])
        v = sol(np.array([[0.05, R0, RC]]))
        self.assertEqual(v.shape, (1, 3))
        self.assertTrue(np.isfinite(v).all())


if __name__ == '__main__':
    unittest.main()
