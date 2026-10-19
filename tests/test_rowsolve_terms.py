"""scripts/fit_rowsolve.py states a row system as rowsolve Terms; the terms
must BE the rows. On synthetic rows from this package's own builders and
random coefficients, against vkjet's row oracle (r = <L, J> + J'QJ - s, loss
1/2 w r^2, wrapped rows w x wrapped_half_sq less its value at 0):
- k = 0 (nodes are the points): every residual, and the loss;
- k = 2: each node in its row's cell, k per row, at w/k with the frame at the
  node: the loss.
Needs vkjet, gsvk and rowsolve; GPU $GSVK_TEST_DEVICE (default 0)."""
import os
import sys
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
sys.path.insert(0, HERE)
import fit_rowsolve as F                                                  # noqa: E402
import gsvk                                                               # noqa: E402
import rowsolve                                                           # noqa: E402
from vkjet.data import merge_row_sets, make_rows, data_operator           # noqa: E402
from vkjet.eqrow import row_residuals_oracle, wrapped_half_sq             # noqa: E402
from cardiacrows.rows import doppler_rows, itoh_rows, physics_ops, physics_rows  # noqa: E402
from cardiacrows.frame import frame_payload, sector_colloc                # noqa: E402

LO, HI, GRID = np.array([0.0, -0.045, 0.0]), np.array([1.0, 0.04, 0.1]), (5, 6, 7)
LH, NU, M, TAU = 0.1, 1e-3, 1.17, 0.1
SLOTS = {0: (), 1: (0,), 2: (1,), 4: (2,), 6: (1, 1), 8: (2, 2)}    # vkjet slot -> derivative


def _points(n, seed):
    return sector_colloc(n, np.array([0, LO[1], 0, LO[2]]), np.array([HI[0], HI[1], 0, HI[2]]),
                         -0.5, 0.39, 0.01, 0.099, seed=seed)


def _system(k, n=3000):
    """Every family the recipe has, from the builders the recipe uses."""
    rng = np.random.default_rng(5)
    xd = _points(n, 1).astype(np.float64)
    s, w = rng.uniform(-0.58, 0.58, n), rng.uniform(0.01, 2.0, n)
    sets = [doppler_rows(xd, s, w, modulus=M), itoh_rows(xd, s, M, w, k=4, mass=20, verbose=False)]
    c = np.zeros((n, 5), np.float32); c[:, 4] = 1
    ops_b, did = data_operator(None)
    sets.append((make_rows(_points(n, 2), np.full(n, did, np.int32),
                           rng.uniform(0.5, 1.5, n).astype(np.float32),
                           rng.uniform(0, 1, n).astype(np.float32), c), ops_b))
    ops, ids = physics_ops(LH, NU)
    sets.append((physics_rows(_points(n, 3), ids, {"cont": .3, "momr": .4, "momt": .5}, 1e3, k=k), ops))
    sets.append((physics_rows(_points(n, 4), ids, {"of": 1.0}, 1e3, k=k), ops))
    rows, ops = merge_row_sets(*sets)
    return types.SimpleNamespace(build=lambda verbose=False: (rows, ops), tau=TAU,
                                 field=types.SimpleNamespace(Lh=LH),
                                 family=lambda name: types.SimpleNamespace(nu=NU))


class TestRowsolveTerms(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dev = gsvk.device(int(os.environ.get("GSVK_TEST_DEVICE", "0")))
        kvs = [gsvk.KnotVector(np.linspace(a, b, g + 1)).left_pad(3).right_pad(3)
               for a, b, g in zip(LO, HI, GRID)]
        cls.field = rowsolve.Field(kvs, order=4, levels=1, n_ch=4)
        rng = np.random.default_rng(7)
        cls.C = cls.dev.tensor(rng.normal(0, 0.3, cls.field.shape).astype(np.float32))

    def jet(self, x3):
        """vkjet's (n, 15, 5) jet of the field at (t, x, z) positions."""
        X = self.dev.tensor(np.asarray(x3, np.float32))
        J = np.zeros((len(x3), 15, 5))
        for slot, d in SLOTS.items():
            sp = self.field.space
            for a in d:
                sp = sp.dx(a)
            J[:, slot][:, F.CR_CH] = ((X @ sp) @ self.C).numpy()
        return J

    def oracle(self, rows, ops, x3=None, pay=None):
        """Row residuals at the rows' points, or at nodes x3 with payload pay."""
        x3 = rows["x"][:, F.TXZ] if x3 is None else x3
        pay = rows["c"] if pay is None else pay
        return row_residuals_oracle(self.jet(x3), ops, rows["op"], rows["w"], rows["s"], pay)

    def fit(self, system):
        ts = F.terms(system, self.field, LO, HI, GRID)
        return ts, rowsolve.Fit(self.C, [t.bind(self.field.space, self.dev) for t in ts])

    def test_k0_residuals_and_loss(self):
        system = _system(k=0)
        rows, ops = system.build()
        ts, fit = self.fit(system)
        got = dict(zip([t.name for t in ts], fit.residuals()))
        by = {name: rows[rows["op"] == i] for i, name in enumerate(ops.names)}
        data = by["data"]
        cases = [("doppler", data[data["nyquist"] > 0], 0), ("b-mode", data[data["nyquist"] == 0], 0),
                 ("itoh", by["itoh-vr"], 0), ("physics", by["continuity-polar"], 0),
                 ("physics", by["ns-polar-r"], 1), ("physics", by["ns-polar-theta"], 2),
                 ("optical-flow", by["optical-flow-polar"], 0)]
        loss = 0.0
        for name, r, j in cases:
            ref = self.oracle(r, ops)
            want = np.sqrt(r["w"].astype(np.float64)) * ref
            err = np.abs(got[name][:, j] - want).max() / np.abs(want).max()
            self.assertLess(err, 1e-6, f"{name} residual {j}: {err:.2e}")
            if name == "doppler":
                loss += float(np.sum(r["w"] * (wrapped_half_sq(ref, M, TAU)
                                               - wrapped_half_sq(0 * ref, M, TAU))))
            else:
                loss += float(np.sum(0.5 * r["w"] * ref ** 2))
        self.assertLess(abs(fit.loss() - loss) / loss, 1e-6)

    def test_k2_nodes_and_loss(self):
        system = _system(k=2)
        rows, ops = system.build()
        ts, fit = self.fit(system)
        T = {t.name: t for t in ts}
        h = (HI - LO) / np.array(GRID)
        loss = 0.0
        for name, keys in (("physics", ("continuity-polar", "ns-polar-r", "ns-polar-theta")),
                           ("optical-flow", ("optical-flow-polar",))):
            t = T[name]
            for key in keys:
                r = rows[rows["op"] == ops.names.index(key)]
                cell = np.floor((r["x"][:, F.TXZ] - LO) / h)
                node_cell = np.floor((t.x - LO) / h).reshape(len(r), 2, 3)
                self.assertTrue((node_cell == cell[:, None, :]).all(), f"{name}: a node off its cell")
                rk = np.repeat(r, 2)                       # each row's two nodes, w / 2 each
                x4 = np.insert(t.x, 2, 0.0, axis=1)
                pay = frame_payload(x4)                    # the frame at the node
                ref = self.oracle(rk, ops, x3=t.x, pay=pay)
                loss += float(np.sum(0.25 * rk["w"] * ref ** 2))
        for r in (rows[rows["nyquist"] > 0],):
            ref = self.oracle(r, ops)
            loss += float(np.sum(r["w"] * (wrapped_half_sq(ref, M, TAU) - wrapped_half_sq(0 * ref, M, TAU))))
        rest = rows[(rows["nyquist"] == 0) & (rows["k"] == 0)]
        loss += float(np.sum(0.5 * rest["w"] * self.oracle(rest, ops) ** 2))
        self.assertLess(abs(fit.loss() - loss) / loss, 1e-6)


if __name__ == "__main__":
    unittest.main()
