"""Wall rows (no GPU):
  1. the no-penetration covector in the frame equals n . u for any in-plane u,
     and the no-slip covector equals t . u with t perpendicular to n
  2. the indicator forms: skeleton = 1 on the wall, 0 beyond the reach, nothing
     in between; tent falls linearly; band is flat
  3. Wall.from_mask on a translating disc: unit outward normals and
     v_n = the disc's normal speed
  4. the phantom loader lands the wall phases on the clip's periodic axis
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows.wall import (Wall, wall_image_rows, no_penetration_rows, no_slip_rows,  # noqa: E402
                              noslip_irls_weights)
from cardiacrows.frame import to_cartesian, CH_VR, CH_VT, CH_I                             # noqa: E402


def ring_wall(n=400, r0=0.05, cx=0.0, cz=0.05, t=0.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.stack([np.full(n, t), cx + r0 * np.cos(a), np.zeros(n), cz + r0 * np.sin(a)], 1)
    nrm = np.stack([np.cos(a), np.sin(a)], 1)
    return Wall.from_records(x, nrm, 0.0)


class TestWallRows(unittest.TestCase):
    def test_covectors_in_the_frame(self):
        rng = np.random.default_rng(0)
        w = ring_wall()
        u = rng.standard_normal((len(w.x), 2))                 # a Cartesian in-plane velocity
        vr, vt = w.frame_components(u)                          # its frame components
        ux, uz = to_cartesian(vr, vt, w.x[:, 1], w.x[:, 3])     # and back
        self.assertLess(np.abs(np.stack([ux, uz], 1) - u).max(), 1e-5)   # float32 points
        rows, _ = no_penetration_rows(w, 2.0)
        pred = rows["c"][:, CH_VR] * vr + rows["c"][:, CH_VT] * vt
        self.assertLess(np.abs(pred - (u * w.n).sum(1)).max(), 1e-5)
        self.assertTrue(np.all(rows["w"] == 2.0) and np.all(rows["s"] == 0.0))
        rows, _ = no_slip_rows(w, 1.0)
        pred = rows["c"][:, CH_VR] * vr + rows["c"][:, CH_VT] * vt
        self.assertLess(np.abs(pred - (u * w.tangents).sum(1)).max(), 1e-5)
        self.assertLess(np.abs((w.tangents * w.n).sum(1)).max(), 1e-12)
        # degenerate normals are dropped from both
        w2 = Wall.from_records(w.x, np.where(np.arange(len(w.x))[:, None] < 10, 0.0, w.n), 0.0)
        self.assertEqual(len(no_penetration_rows(w2, 1.0)[0]), len(w.x) - 10)

    def test_indicator_forms(self):
        w = ring_wall()
        rng = np.random.default_rng(1)
        P = np.stack([np.zeros(20000), rng.uniform(-0.1, 0.1, 20000), np.zeros(20000),
                      rng.uniform(0.0, 0.15, 20000)], 1)
        from scipy.spatial import cKDTree
        d_true = cKDTree(w.x[:, [1, 3]].astype(np.float64)).query(P[:, [1, 3]])[0]   # to the polygon
        reach = 3e-3
        rows, _ = wall_image_rows(w, P, reach, form="skeleton", weight=3.0)
        nw = len(w.x)
        self.assertTrue(np.all(rows["s"][:nw] == 1.0) and np.all(rows["c"][:, CH_I] == 1.0))
        self.assertTrue(np.all(rows["s"][nw:] == 0.0) and np.all(rows["w"] == 3.0))
        self.assertEqual(len(rows) - nw, int((d_true > reach).sum()))    # nothing inside the reach
        rows, _ = wall_image_rows(w, P, reach, form="tent")
        self.assertLess(np.abs(rows["s"][nw:] - np.maximum(0, 1 - d_true / reach)).max(), 2e-2)
        rows, _ = wall_image_rows(w, P, reach, form="band")
        self.assertEqual(int(rows["s"][nw:].sum()), int((d_true <= reach).sum()))

    def test_from_mask_translating_disc(self):
        X = np.linspace(-0.05, 0.05, 201); Z = np.linspace(0.0, 0.1, 201); T = np.linspace(0, 0.1, 6)
        speed = 0.2                                              # m/s along +z
        GX, GZ = np.meshgrid(X, Z, indexing="ij")
        mask = np.stack([np.hypot(GX, GZ - (0.04 + speed * t)) < 0.02 for t in T])
        w = Wall.from_mask(mask, T, X, Z)
        k = w.x[:, 0] == np.float32(T[2])
        c = np.array([0.0, 0.04 + speed * T[2]])
        rad = np.stack([w.x[k, 1] - c[0], w.x[k, 3] - c[1]], 1); rad /= np.linalg.norm(rad, axis=1, keepdims=True)
        self.assertLess(np.median(np.abs((w.n[k] * rad).sum(1) - 1.0)), 0.05)       # outward unit normals
        v_n_true = speed * rad[:, 1]                                                  # n . (0, speed)
        self.assertLess(np.median(np.abs(w.v_n[k] - v_n_true)), 0.03)

    def test_moving_wall_targets(self):
        """A moving wall's rows target its own speeds: no-penetration n . u = v_n,
        no-slip t . u = v_t (t = (-n_z, n_x)); a record without a normal is left
        out; v_t defaults to 0, the rigid wall."""
        rng = np.random.default_rng(3)
        n = 50
        x = np.column_stack([rng.uniform(0, 1, n), rng.uniform(-0.03, 0.03, n), np.zeros(n),
                             rng.uniform(0.02, 0.09, n)])
        nn = rng.normal(0, 1, (n, 2)); nn[7] = 0.0
        v_n, v_t = rng.normal(0, 0.05, n), rng.normal(0, 0.05, n)
        wall = Wall.from_records(x, nn, v_n, v_t=v_t)
        ok = np.ones(n, bool); ok[7] = False
        rows, _ = no_penetration_rows(wall, 1.0)
        np.testing.assert_allclose(rows["s"], v_n[ok], rtol=1e-6)
        rows, _ = no_slip_rows(wall, 1.0)
        np.testing.assert_allclose(rows["s"], v_t[ok], rtol=1e-6)
        rows, _ = no_slip_rows(Wall.from_records(x, nn, v_n), 1.0)
        self.assertTrue((rows["s"] == 0).all())

    def test_irls_weights(self):
        u_t = np.array([0.01, 0.02, 0.05, 0.5, 1.0])
        k = noslip_irls_weights(u_t, floor_pct=0.0)
        self.assertTrue(np.all(np.diff(k) < 0) and np.isclose(k[2], 1.0))   # (median sigma / sigma)^2

    def test_reg_data_loader(self):
        path = os.path.expanduser("~/Results/Paper 1/Invitro/reg_data.npz")
        if not os.path.exists(path):
            self.skipTest("phantom registration file not present")

        class C:
            times = np.array([18.75, 18.78])
        w = Wall.from_reg_data(path, C(), period=1.0)
        self.assertEqual(len(w.times), 49)          # 50 phases, the last one is phase 0 again
        self.assertTrue(np.all((w.x[:, 0] >= 0) & (w.x[:, 0] < 1.0)))
        self.assertGreater(w.valid.mean(), 0.7)          # ~19% of the records carry a zero normal


if __name__ == "__main__":
    unittest.main()
