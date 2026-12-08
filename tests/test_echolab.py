"""The ECHO LAB adapter without a service: the CFI to a Clip (axes, the
Doppler sign, the apex frame), the domain read from a sampled contour (the
shift by the pose's origin, the clock, the wall), and the published
velocity source (grid, clock, validity, provenance; validated by
echolab_data when it is importable)."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows import Polar                                  # noqa: E402
from cardiacrows.echolab import (PA_PER_MMHG, RHO_BLOOD, Cfi, pressure_as_vz,  # noqa: E402
                                  pressure_source, read_domain, velocity_source)

try:
    import echolab_data                                         # noqa: F401
    HAVE_ECHOLAB = True
except ImportError:
    HAVE_ECHOLAB = False

ORIGIN = [0.0, 0.0, -0.0006]


def cfi():
    """3 frames, 20 ranges, 16 beams; R1's phase +0.5π (toward the probe)."""
    F, R, A = 3, 20, 16
    radial, azimuth = np.linspace(0.01, 0.08, R), np.linspace(-0.4, 0.4, A)
    r0 = np.full((F, R, A), 10.0)
    r1 = (9.0 * np.exp(0.5j * np.pi) * np.ones((F, R, A))).astype(np.complex64)
    r1[:, 5, 3] *= -1                                          # one sample away from the probe
    geometry = {'type': 'polar', 'axes': ['radial', 'azimuth'], 'unit': 'm', 'frame': 'probe',
                'angle_unit': 'rad', 'pose': {'origin': ORIGIN, 'direction': np.eye(3).tolist()},
                'coordinates': {'radial': 'geometry/coordinates/radial',
                                'azimuth': 'geometry/coordinates/azimuth'}}
    return Cfi('cfi', 'rev', r0, r1, 10.0 + np.arange(F) * 0.03, radial, azimuth, 0.6, geometry)


class Contour:
    """A circle of radius 1.5 cm around (x, z) = (0, 5 cm) in the probe
    frame, as ECHO LAB's sample_curve returns it; the first 5 points open."""

    def __init__(self, T, points):
        a = np.linspace(0, 2 * np.pi, points, endpoint=False)
        ring = np.stack([0.015 * np.cos(a), 0.05 + 0.015 * np.sin(a)], 1)
        self.positions_m = np.broadcast_to(ring, (len(T), points, 2)).copy()
        self.normal_xz = np.broadcast_to(np.stack([np.cos(a), np.sin(a)], 1), (len(T), points, 2)).copy()
        self.weight = np.ones((len(T), points), np.uint8)
        self.weight[:, :5] = 0
        self.valid = np.ones((len(T), points), bool)
        self.domain_id, self.annotation_revision = 'd1', 7
        self.times = T


class Dataset:
    def __init__(self):
        self.calls = []
        self.domains = SimpleNamespace(list=lambda: [{'id': 'd1', 'name': 'LV cavity'}],
                                       get=lambda i: SimpleNamespace(sample_curve=self._sample))

    def _sample(self, T, points):
        self.calls.append((np.asarray(T), points))
        return Contour(np.asarray(T), points)


class Adapter(unittest.TestCase):

    def test_clip(self):
        """(time, radial, azimuth) becomes (frames, beams, ranges); +arg(R1)
        reads toward the probe, so the reading s (away) is negative; the
        apex is the pose's origin."""
        c = cfi()
        clip = c.clip()
        self.assertEqual(clip.rho1.shape, (3, 16, 20))
        self.assertEqual(clip.rho1[0, 3, 5], c.r1[0, 5, 3])
        g, s, mask = clip.samples(0.5)
        self.assertEqual(len(s), 3 * 20 * 16)
        np.testing.assert_allclose(np.sort(s)[[0, -1]], [-0.3, 0.3], atol=1e-6)
        away = (g[:, 1] == c.radial[5]) & (g[:, 2] == c.azimuth[3])
        np.testing.assert_allclose(s[away], 0.3, atol=1e-6)
        np.testing.assert_allclose(c.origin, [0.0, -0.0006])

    def test_domain(self):
        """Sampled every dt over the CFI's clock, moved into the apex frame,
        times from the first frame; open points are not wall."""
        c, ds = cfi(), Dataset()
        domain, info = read_domain(ds, 'LV cavity', c, dt=0.01, points=40)
        T, points = ds.calls[0]
        self.assertEqual(points, 40)
        np.testing.assert_allclose(T[[0, -1]], c.times[[0, -1]])
        self.assertLessEqual(np.diff(T).max(), 0.01 + 1e-12)
        np.testing.assert_allclose(domain.times, T - c.times[0])
        np.testing.assert_allclose(domain.positions[0, :, 1].mean(), 0.05 + 0.0006, atol=1e-12)
        self.assertFalse(domain.wall[:, :5].any())
        self.assertTrue(domain.wall[:, 5:].all())
        self.assertEqual((info['id'], info['annotation_revision']), ('d1', 7))
        with self.assertRaises(ValueError):
            read_domain(ds, 'RV cavity', c)

    @unittest.skipUnless(HAVE_ECHOLAB, 'echolab_data is not importable')
    def test_velocity_source(self):
        """The field on the CFI's grid and clock, NaN with validity 0 outside
        the domain; derived from the CFI only within its own dataset."""
        c, ds = cfi(), Dataset()
        domain, _ = read_domain(ds, 'LV cavity', c, dt=0.01, points=40)

        class Field:
            def grid(self, t, r, th):
                T, R, A = np.meshgrid(t, r, th, indexing='ij')
                return np.stack([R, A, T], -1)                 # v_x = r, v_z = θ, p = t
        src = velocity_source(Field(), c, domain, label='fit', processing={'algorithm': 'test/1'},
                              same_dataset=True)
        d, a = src.description, src.arrays
        self.assertEqual(a['data'].shape, (3, 20, 16, 2))
        self.assertEqual(d['geometry'], c.geometry)
        np.testing.assert_array_equal(a['time'], c.times)
        R, A = np.meshgrid(c.radial, c.azimuth, indexing='ij')
        w = Polar.to_world(0.0, R, A)
        inside = np.hypot(w[..., 1], w[..., 2] - 0.05 - 0.0006) < 0.015
        np.testing.assert_array_equal(a['validity'][0].astype(bool), inside)
        np.testing.assert_allclose(a['data'][0][inside][:, 0], R[inside], rtol=1e-6)
        self.assertTrue(np.isnan(a['data'][0][~inside]).all())
        self.assertEqual(d['derived_from'], ['cfi'])
        self.assertEqual(d['parameters']['processing'], {'algorithm': 'test/1'})
        alone = velocity_source(Field(), c, domain, label='fit', processing={}, same_dataset=False)
        self.assertNotIn('derived_from', alone.description)

    @unittest.skipUnless(HAVE_ECHOLAB, 'echolab_data is not importable')
    def test_pressure_source(self):
        """mmHg from the kinematic pressure, relative to the area-weighted
        mean inside the domain in each frame: a per-frame constant (here t)
        drops out; NaN with validity 0 outside the domain."""
        c, ds = cfi(), Dataset()
        domain, _ = read_domain(ds, 'LV cavity', c, dt=0.01, points=40)

        class Field:
            def grid(self, t, r, th):
                T, R, A = np.meshgrid(t, r, th, indexing='ij')
                return np.stack([R, A, 7.0 * T + R], -1)       # p/ρ = 7t + r (m²/s²)
        src = pressure_source(Field(), c, domain, label='p', processing={'algorithm': 'test/1'},
                              same_dataset=True)
        d, a = src.description, src.arrays
        self.assertEqual((d['type'], d['quantity'], d['arrays']['data']['unit'], d['role']),
                         ('scalar_field', 'pressure', 'mmHg', 'imaging.scalar'))   # the role ECHO LAB images
        self.assertEqual(a['data'].shape, (3, 20, 16))
        R, A = np.meshgrid(c.radial, c.azimuth, indexing='ij')
        w = Polar.to_world(0.0, R, A)
        inside = np.hypot(w[..., 1], w[..., 2] - 0.05 - 0.0006) < 0.015
        r_mean = np.sum(R[inside] ** 2) / np.sum(R[inside])           # Σ r·r / Σ r
        expect = (R[inside] - r_mean) * RHO_BLOOD / PA_PER_MMHG
        for f in range(3):
            np.testing.assert_array_equal(a['validity'][f].astype(bool), inside)
            np.testing.assert_allclose(a['data'][f][inside], expect, rtol=1e-5, atol=1e-6)
            self.assertTrue(np.isnan(a['data'][f][~inside]).all())
        self.assertEqual(d['parameters']['pressure']['density_kg_per_m3'], RHO_BLOOD)
        self.assertEqual(d['derived_from'], ['cfi'])

        # the display copy for the vector image: vz is the pressure (mmHg as m/s), vx is 0
        shown = pressure_as_vz(src, c, label='p_vz')
        e, b = shown.description, shown.arrays
        self.assertEqual((e['type'], e['role'], e['quantity'], e['arrays']['data']['unit']),
                         ('vector_field', 'ultrasound.vector_flow', 'pressure', 'm/s'))
        self.assertEqual(b['data'].shape, (3, 20, 16, 2))
        np.testing.assert_array_equal(b['data'][..., 1], a['data'])
        np.testing.assert_array_equal(b['data'][..., 0][inside[None].repeat(3, 0)], 0.0)
        self.assertTrue(np.isnan(b['data'][:, ~inside]).all())
        np.testing.assert_array_equal(b['validity'], a['validity'])


if __name__ == '__main__':
    unittest.main()
