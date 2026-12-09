"""The builder on a synthetic clip and a moving circular domain: the clip's
samples and quality, its censored samples, the domain's inside test and
boundary, from_boundary (even in grid coordinates, the domain's measure), the
weights as quadrature (independent of the sampling density), the Gauss
points, the Doppler rows within the space, the censored and roughness rows,
the RowSystem it makes, and a short solve on the GPU
($GSVK_TEST_DEVICE, default 0)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                     # noqa: E402
import rowsolve                                                 # noqa: E402
from cardiacrows import (Clip, Domain, Polar, System, from_boundary,  # noqa: E402
                         gauss_points, polar_space)
from cardiacrows import programs as prog                        # noqa: E402

R0, RC, RAD = 0.05, 0.004, 0.012       # the circle's centre (r, θ = RC rad), its radius
CORE = 0.004                           # the filtered core's radius


def clip(seed=0):
    """6 frames, 40 beams over ±0.5 rad, 60 ranges to 9 cm: coherent
    readings in a disc around the circle's centre, noise outside it and in
    its core (CORE: flow the clutter filter removed)."""
    rng = np.random.default_rng(seed)
    F, B, Rn = 6, 40, 60
    az = np.linspace(-0.5, 0.5, B)
    r = np.linspace(0.005, 0.09, Rn)
    A, Rr = np.meshgrid(az, r, indexing='ij')
    x, z = Rr * np.sin(A), Rr * np.cos(A)
    d = np.hypot(x - R0 * np.sin(RC), z - R0 * np.cos(RC))
    blood = (d < 0.03) & (d >= CORE)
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

    def test_censored_samples(self):
        """Censored: no reading and noise-level power; the noise outside the
        disc and the filtered core, never a reading."""
        c = clip()
        g, mask = c.censored(0.5, 3.0)
        _, _, readings = c.samples(0.5)
        self.assertFalse((mask & readings).any())
        self.assertEqual(len(g), int(mask.sum()))
        self.assertAlmostEqual(c.noise_floor, 1.0, delta=0.05)
        x, z = c.positions()
        d = np.hypot(x - R0 * np.sin(RC), z - R0 * np.cos(RC))
        self.assertTrue(mask[:, (d < CORE) | (d > 0.03)].all())
        g, mask = c.censored(0.5, -20.0)                         # below the floor: none
        self.assertEqual(len(g), 0)

    def test_domain(self):
        """Inside the circle at its time; the boundary records skip the open
        stretch and their lengths sum to the wall's length, the closing
        segment included."""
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
        closed = Domain(d.times, d.positions, d.normals, np.ones_like(d.wall), d.t_range)
        P = closed.positions[0]
        polygon = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1).sum()
        tb, _, _, _, ds = closed.boundary(0.05)
        self.assertAlmostEqual(ds[tb == 0].sum(), polygon, places=12)   # the curve is closed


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
            t = s.add_physics(from_boundary(d, n, seed=2), continuity=1.0, momentum=0.5)
            self.assertEqual(t.weight.shape, (1, 3))
            totals.append(float(t.weight[0, 0]) * n)
        self.assertAlmostEqual(totals[0], totals[1], delta=0.03 * totals[0])


class GaussPoints(unittest.TestCase):

    def test_cells_inside_the_domain(self):
        """Eight points in a cell inside the domain, none outside it; the
        points' measure is the domain's (∫∫ dr dθ dt = t_span × area / R0)."""
        c = clip()
        d = domain(c)
        ranges = ((0.0, c.t_span), (R0 - 0.02, R0 + 0.02), (RC - 0.4, RC + 0.4))
        cells = (5, 40, 40)
        gp = gauss_points(d, ranges, cells)
        w = Polar.to_world(*gp.points.T)
        self.assertTrue(d.inside(w[:, 0], w[:, 1], w[:, 2]).all())
        idx = np.stack([np.floor((gp.points[:, a] - lo) / ((hi - lo) / n)).astype(int)
                        for a, ((lo, hi), n) in enumerate(zip(ranges, cells))], 1)
        _, counts = np.unique(idx, axis=0, return_counts=True)
        self.assertEqual(counts.max(), 8)
        mid = np.all(idx == [2, 20, 20], axis=1).sum()            # the circle's centre, mid-clip
        self.assertEqual(mid, 8)
        area = np.pi * RAD ** 2
        self.assertAlmostEqual(gp.volume / c.t_span, area / R0, delta=0.03 * area / R0)


class Builder(unittest.TestCase):

    SPACE = ((0.005, 0.09), (-0.55, 0.55), (4, 12, 10))

    def build(self):
        c = clip()
        d = domain(c)
        (r_range, th_range, cells) = self.SPACE
        ranges = ((0, c.t_span), r_range, th_range)
        s = System(polar_space(*ranges, cells))
        s.add_doppler(1.0, c, within=ranges)
        s.add_censored(0.5, c, d, cut=0.27)
        s.add_physics(from_boundary(d, 3000, seed=3), continuity=0.5, momentum=0.25)
        s.add_no_penetration(1.0, d)
        s.add_roughness(1.0, 8e-3, gauss_points(d, ranges, cells))
        return s

    def test_row_system(self):
        """The families as terms, with their weight shapes; the system saves
        and hashes; check() compiles every pass."""
        s = self.build()
        rs = s.row_system()
        self.assertEqual([t.name for t in rs.terms],
                         ['doppler', 'censored', 'physics', 'no_penetration', 'roughness'])
        self.assertEqual([t.weight.shape for t in rs.terms], [(rs.terms[0].n, 1), (1, 1), (1, 3),
                                                             (rs.terms[3].n, 1), (1, 1)])
        self.assertEqual(rs.n_ch, 3)
        self.assertEqual(rowsolve.RowSystem.from_arrays(s.numpy()).hash(), rs.hash())
        sizes = rs.check()
        self.assertEqual(set(sizes), {'doppler', 'censored', 'physics', 'no_penetration',
                                      'roughness'})
        with self.assertRaises(ValueError):
            s.add_doppler(1.0, clip())                           # the same family twice

    def test_censored_rows(self):
        """The censored rows are the core's samples (the noise outside the
        domain is not), each weighted scale × the scan cell's Δμ; the cut is
        stored as the fraction of vNyq it was given, and must lie in [0, 1)."""
        c = clip()
        d = domain(c)
        x, z = c.positions()
        core = np.hypot(x - R0 * np.sin(RC), z - R0 * np.cos(RC)) < CORE
        s = System(polar_space((0, c.t_span), (0.005, 0.09), (-0.55, 0.55), (4, 12, 10)))
        t = s.add_censored(0.5, c, d, cut=0.27)
        self.assertEqual(t.n, len(c.times) * int(core.sum()))
        w = Polar.to_world(*t.x.T)
        self.assertTrue(d.inside(w[:, 0], w[:, 1], w[:, 2]).all())
        dt, dr, dth = c.cell
        self.assertAlmostEqual(float(t.weight[0, 0]), 0.5 * dt * dr * dth / (0.1 * 0.1), places=12)
        self.assertEqual(t.consts['cut'], 0.27)
        self.assertEqual(t.consts['m'], c.modulus)
        np.testing.assert_allclose(t.payload, Polar.beam(t.x[:, 2]))
        for bad in (1.0, -0.1):
            with self.assertRaises(ValueError):
                System(s.space).add_censored(1.0, c, d, cut=bad)

    def test_doppler_within(self):
        """Within the space's ranges, the Doppler rows are the coherent
        samples inside them, with the qualities they have among all."""
        c = clip()
        every = System(polar_space((0, c.t_span), (0.005, 0.09), (-0.55, 0.55), (4, 12, 10)))
        t_all = every.add_doppler(1.0, c)
        ranges = ((0, c.t_span), (0.04, 0.06), (-0.2, 0.3))
        t = System(polar_space(*ranges, (4, 6, 6))).add_doppler(1.0, c, within=ranges)
        inside = np.ones(t_all.n, bool)
        for a, (lo, hi) in enumerate(ranges):
            inside &= (t_all.x[:, a] >= lo) & (t_all.x[:, a] <= hi)
        self.assertTrue(0 < t.n == inside.sum() < t_all.n)
        np.testing.assert_array_equal(t.x, t_all.x[inside])
        np.testing.assert_array_equal(t.weight, t_all.weight[inside])

    def test_roughness_rows(self):
        """Roughness rows: weight scale × Δμ (a Gauss point's eighth of its
        cell over L·T), ℓ³/U with ℓ = wavelength / 2π, the payload 1/h; a
        wavelength must be positive."""
        c = clip()
        d = domain(c)
        ranges, cells = ((0, c.t_span), (0.03, 0.07), (-0.3, 0.3)), (3, 10, 10)
        s = System(polar_space(*ranges, cells))
        t = s.add_roughness(0.5, 6e-3, gauss_points(d, ranges, cells))
        cell = c.t_span / 3 * 0.004 * 0.06
        self.assertAlmostEqual(float(t.weight[0, 0]), 0.5 * cell / 8 / (0.1 * 0.1), places=12)
        self.assertAlmostEqual(t.consts['f'], (6e-3 / (2 * np.pi)) ** 3 / prog.U, places=15)
        np.testing.assert_allclose(t.payload, Polar.inverse_scales(t.x[:, 1], t.x[:, 2]))
        self.assertEqual(t.slots, prog.ROUGHNESS_SLOTS)
        for bad in (0.0, -1e-3):
            with self.assertRaises(ValueError):
                System(s.space).add_roughness(1.0, bad, gauss_points(d, ranges, cells))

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
