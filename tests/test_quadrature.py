"""The explicit quadrature (frame.sector_quadrature, Quadrature): k nodes in
every cell of the grid, a Latin hypercube in each, the nodes outside the
wedge or past the span dropped; the physics families' rows are its nodes, at
one weight each, the family's mass in all."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows.frame import Quadrature, points_at, sector_quadrature   # noqa: E402

LO, HI = np.array([0.0, -0.05, -5e-3, 0.0]), np.array([1.2, 0.04, 5e-3, 0.1])
GRID, T_SPAN = (6, 9, 1, 10), 1.0
SECTOR = (-0.5, 0.39, 0.01, 0.099)


def inside(P, sector=SECTOR, t_span=T_SPAN):
    az0, az1, r_min, r_max = sector
    r, a = np.hypot(P[:, 1], P[:, 3]), np.arctan2(P[:, 1], P[:, 3])
    return (P[:, 0] < t_span) & (r > r_min) & (r < r_max) & (a > az0) & (a < az1)


class TestQuadrature(unittest.TestCase):

    def cells(self, P):
        h = (HI - LO) / np.array(GRID)
        return np.floor((P[:, [0, 1, 3]].astype(np.float64) - LO[[0, 1, 3]]) / h[[0, 1, 3]]).astype(int)

    def test_full_box_latin_hypercube(self):
        """With the whole box inside: k nodes in every cell, each axis's k
        nodes in k different strata."""
        for k in (1, 2, 3):
            P = sector_quadrature(LO, HI, GRID, HI[0], (-np.pi, np.pi, 0.0, 1.0), k, seed=4)
            self.assertEqual(len(P), np.prod(GRID) * k)
            self.assertTrue((P[:, 2] == 0).all())
            c = self.cells(P).reshape(-1, k, 3)
            self.assertTrue((c == c[:, :1]).all(), "a cell's nodes in one cell")
            self.assertEqual(len(np.unique(c[:, 0], axis=0)), np.prod(GRID), "every cell once")
            h = ((HI - LO) / np.array(GRID))[[0, 1, 3]]
            frac = (P[:, [0, 1, 3]].astype(np.float64) - LO[[0, 1, 3]]) / h - self.cells(P)
            strata = np.floor(frac * k).astype(int).reshape(-1, k, 3)
            self.assertTrue((np.sort(strata, axis=1) == np.arange(k)[None, :, None]).all(),
                            "each axis's nodes in k different strata")

    def test_wedge_and_span(self):
        """Only nodes inside the wedge and before the span; every cell wholly
        inside keeps its k nodes."""
        k = 2
        P = sector_quadrature(LO, HI, GRID, T_SPAN, SECTOR, k, seed=4)
        self.assertTrue(inside(P).all())
        full = sector_quadrature(LO, HI, GRID, HI[0], (-np.pi, np.pi, 0.0, 1.0), k, seed=4)
        self.assertTrue(np.array_equal(P, full[inside(full)]), "the box's nodes, those inside kept")
        h = (HI - LO) / np.array(GRID)
        cells, count = np.unique(self.cells(P), axis=0, return_counts=True)
        corners = []
        for c in cells:
            t0, x0, z0 = LO[0] + c[0] * h[0], LO[1] + c[1] * h[1], LO[3] + c[2] * h[3]
            corners.append(np.array([[t1, x1, 0, z1] for t1 in (t0, t0 + h[0] * (1 - 1e-9))
                                     for x1 in (x0, x0 + h[1]) for z1 in (z0, z0 + h[3])]))
        whole = np.array([inside(q).all() for q in corners])
        self.assertTrue(whole.any())
        self.assertTrue((count[whole] == k).all(), "a cell wholly inside keeps all k nodes")

    def test_seed(self):
        a = sector_quadrature(LO, HI, GRID, T_SPAN, SECTOR, 2, seed=1)
        self.assertTrue(np.array_equal(a, sector_quadrature(LO, HI, GRID, T_SPAN, SECTOR, 2, seed=1)))
        self.assertFalse(np.array_equal(a, sector_quadrature(LO, HI, GRID, T_SPAN, SECTOR, 2, seed=2)))

    def test_points_at(self):
        field = types.SimpleNamespace(lo=LO, hi=HI, grid=GRID, t_span=T_SPAN, sector=SECTOR)
        q = Quadrature(k=2, seed=3)
        self.assertTrue(np.array_equal(points_at(q, field),
                                       sector_quadrature(LO, HI, GRID, T_SPAN, SECTOR, 2, 3)))
        P = np.random.default_rng(0).uniform(0, 1, (7, 4)).astype(np.float32)
        self.assertTrue(np.array_equal(points_at(P, field), P))
        for bad in (np.zeros((7, 3)), np.zeros((0, 4))):
            with self.assertRaises(ValueError):
                points_at(bad, field)
        with self.assertRaises(ValueError):
            Quadrature(k=0)

    def test_family_rows(self):
        """A physics family's rows are its points, one weight each, the
        family's mass x the reference weight in all."""
        from cardiacrows.system import ContinuityFamily
        field = types.SimpleNamespace(lo=LO, hi=HI, grid=GRID, t_span=T_SPAN, sector=SECTOR, Lh=0.1)
        system = types.SimpleNamespace(field=field, reference_weight=1e3)
        fam = ContinuityFamily(0.3, at=Quadrature(k=2, seed=5))
        rows, ops = fam.build(system)
        P = points_at(fam.at, field)
        self.assertTrue(np.array_equal(rows["x"], P))
        self.assertTrue((rows["k"] == 0).all())
        self.assertTrue(np.allclose(rows["w"], rows["w"][0]))
        self.assertAlmostEqual(float(rows["w"].sum()), 0.3 * 1e3, places=2)
        with self.assertRaises(TypeError):
            ContinuityFamily(0.3)                      # `at` has no default


if __name__ == "__main__":
    unittest.main()
