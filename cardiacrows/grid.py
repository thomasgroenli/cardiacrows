"""The scan's own grid (rowsolve docs/ROWSYSTEM.md §4.1).

A sector scan's grid is polar, (t, r, θ), with its apex at the probe:
x = r sin θ, z = r cos θ. The solution lives on a space over these
coordinates. Its channels are Cartesian (v_x, v_z, p), so the physics reads
the grid only through the map's inverse Jacobian, which every collocation
point carries in its payload:

    A = ∂ξ/∂x   (rows ξ = (r, θ), columns (x, z))

The physics has first derivatives only, so A is all it needs. One physics
program then serves every grid (cardiacrows.programs).
"""

from __future__ import annotations

import numpy as np

import gsvk

__all__ = ['Polar', 'polar_space']


class Polar:
    """The polar grid of a sector scan: axes (t, r, θ), x = r sin θ,
    z = r cos θ (θ = 0 along the probe's axis)."""

    axes = ('t', 'r', 'theta')

    @staticmethod
    def to_grid(t, x, z):
        """World (t, x, z) -> grid (t, r, θ), as an (n, 3) array."""
        t, x, z = (np.asarray(a, np.float64) for a in (t, x, z))
        return np.stack(np.broadcast_arrays(t, np.hypot(x, z), np.arctan2(x, z)), -1)

    @staticmethod
    def to_world(t, r, theta):
        """Grid (t, r, θ) -> world (t, x, z), as an (n, 3) array."""
        t, r, th = (np.asarray(a, np.float64) for a in (t, r, theta))
        return np.stack(np.broadcast_arrays(t, r * np.sin(th), r * np.cos(th)), -1)

    @staticmethod
    def jacobian(r, theta):
        """|∂(x, z)/∂(r, θ)| = r: an area dx dz is r dr dθ."""
        return np.asarray(r, np.float64)

    @staticmethod
    def factors(r, theta) -> np.ndarray:
        """Per point, the payload the physics reads: (A_rx, A_rz, A_θx, A_θz)
        with ∂x = A_rx ∂r + A_θx ∂θ and ∂z = A_rz ∂r + A_θz ∂θ. For polar,
        A = [[sin θ, cos θ], [cos θ / r, −sin θ / r]]."""
        r, th = np.broadcast_arrays(np.asarray(r, np.float64), np.asarray(theta, np.float64))
        s, c = np.sin(th), np.cos(th)
        return np.stack([s, c, c / r, -s / r], -1)

    @staticmethod
    def inverse_scales(r, theta) -> np.ndarray:
        """Per point, the payload the roughness reads: (1/h_r, 1/h_θ), an
        arc length along axis i being h_i dξ_i. For polar, h = (1, r)."""
        r, _ = np.broadcast_arrays(np.asarray(r, np.float64), np.asarray(theta, np.float64))
        return np.stack([np.ones_like(r), 1.0 / r], -1)

    @staticmethod
    def beam(theta) -> np.ndarray:
        """The beam's unit direction away from the probe, (b_x, b_z) =
        (sin θ, cos θ): the Doppler reading is b · v."""
        th = np.asarray(theta, np.float64)
        return np.stack([np.sin(th), np.cos(th)], -1)


def polar_space(t_range, r_range, theta_range, cells, order=4) -> gsvk.Space:
    """The solution's space on (t, r, θ): clamped B-splines of ``order`` on
    every axis, ``cells = (n_t, n_r, n_θ)`` uniform intervals over each
    range. Each range is widened by 1e-3 of a cell at both ends, so that a
    point on the range's edge lies inside the knot vector's finite intervals
    (a knot vector reads x == hi on the left end's piece)."""
    dims = []
    for (lo, hi), n in zip((t_range, r_range, theta_range), cells):
        lo, hi, n = float(lo), float(hi), int(n)
        if not hi > lo or n < 1:
            raise ValueError(f'polar_space: range ({lo}, {hi}) with {n} cells')
        pad = 1e-3 * (hi - lo) / n
        kv = gsvk.KnotVector(np.linspace(lo - pad, hi + pad, n + 1))
        dims.append(gsvk.bspline(kv.left_pad(order - 1).right_pad(order - 1), order))
    return gsvk.Space(dims)
