"""The polar operator table must evaluate to the polar residuals (numpy oracle)
at random points and coefficients: continuity, both momentum components and
optical flow, to float64 round-off. Needs vkjet on PYTHONPATH (no GPU)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows._solver import Axes, gather_fields_jet            # noqa: E402
from vkjet.eqrow import row_residuals_oracle                        # noqa: E402
from cardiacrows.rows import physics_ops                            # noqa: E402
from cardiacrows.frame import frame_payload, polar_residuals, sector_colloc   # noqa: E402


def test_polar_ops():
    lo = np.array([0.0, -0.05, -5e-3, 0.0]); hi = np.array([1.0, 0.05, 5e-3, 0.1]); grid = (6, 8, 1, 9)
    axes = Axes(lo, hi, grid, periodic=(True, False, False, False)); bases = axes.bases()
    ext = tuple(b.primal_extent for b in bases)
    C = np.random.default_rng(0).standard_normal(ext + (5,))
    P = sector_colloc(500, lo, hi, -0.6, 0.6, 0.01, 0.1, seed=3)
    iw = [grid[k] / (hi[k] - lo[k]) for k in range(4)]
    J = gather_fields_jet(bases, iw, axes.encode(P), C)
    Lh, nu = 0.1, 1e-3
    ops, ids = physics_ops(Lh, nu); pay = frame_payload(P)
    cont, momr, momt, of = polar_residuals(J, P, nu * Lh)
    for name, ref in (("cont", cont), ("momr", momr), ("momt", momt), ("of", of)):
        r = row_residuals_oracle(J, ops, np.full(len(P), ids[name], np.int32),
                                 np.ones(len(P)), np.zeros(len(P)), pay)
        rel = np.abs(r - Lh * ref).max() / np.sqrt(np.mean((Lh * ref) ** 2))
        print(f"  {name}: max |table - Lh*oracle| / rms = {rel:.2e}")
        assert rel < 1e-6, name
    print("POLAR OPS OK")


if __name__ == "__main__":
    test_polar_ops()
