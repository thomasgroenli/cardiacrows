"""The acquisition frame. Velocity channels are (v_r, v_theta) with

    e_r = (sin a, cos a)  along the beam, away;   e_theta = (cos a, -sin a)
    u = v_r sin a + v_theta cos a,   w = v_r cos a - v_theta sin a

so a Doppler row is the FIXED covector (1, 0, ...) and the lateral channel is
exactly unobserved by the data (bit-exact zero without physics): a per-channel
diagonal preconditioner then has nothing to amplify. Physics is written in
polar components with the jet in Cartesian derivatives,

    d_r = sin a d_x + cos a d_z,   (1/r) d_theta = cos a d_x - sin a d_z,
    Laplacian = d_xx + d_zz (coordinate-free on a scalar).

Per-point frame coefficients ride the row payload:
    p0 sin a, p1 cos a, p2 1/r, p3 cos a / r, p4 -sin a / r, p5 1/r^2.
Channels: 0 v_r, 1 v_theta, 2 unused, 3 pressure, 4 image intensity.
"""
from __future__ import annotations

import numpy as np

from ._solver import SLOT_VAL, SLOT_DT, SLOT_DX, SLOT_DZ, SLOT_DXX, SLOT_DZZ

CH_VR, CH_VT, CH_P, CH_I = 0, 1, 3, 4


def frame_payload(P):
    """(n, 8) payload of frame coefficients at points P (n, 4)."""
    a = np.arctan2(P[:, 1], P[:, 3]); rr = np.hypot(P[:, 1], P[:, 3])
    pay = np.zeros((len(P), 8), np.float32)
    pay[:, 0] = np.sin(a); pay[:, 1] = np.cos(a); pay[:, 2] = 1.0 / rr
    pay[:, 3] = np.cos(a) / rr; pay[:, 4] = -np.sin(a) / rr; pay[:, 5] = 1.0 / rr ** 2
    return pay


def to_cartesian(vr, vt, x, z):
    """(v_r, v_theta) at Cartesian positions -> (u, w)."""
    a = np.arctan2(x, z)
    return vr * np.sin(a) + vt * np.cos(a), vr * np.cos(a) - vt * np.sin(a)


def sector_colloc(n, lo, hi, az0, az1, rmin, rmax, seed=0):
    """Uniform in (x, z) INSIDE the imaged wedge, uniform in time. Rejection
    sampling on the bounding box keeps the density uniform in area (uniform in
    (az, r) would pile points at the apex)."""
    rng = np.random.default_rng(seed)
    out = []
    got = 0
    while got < n:
        m = int((n - got) * 2.5) + 1024
        x = rng.uniform(lo[1], hi[1], m)
        z = rng.uniform(max(lo[3], 1e-6), hi[3], m)
        r = np.hypot(x, z)
        a = np.arctan2(x, z)
        k = (r > rmin) & (r < rmax) & (a > az0) & (a < az1)
        if k.any():
            out.append(np.stack([x[k], z[k]], 1)); got += int(k.sum())
    P = np.concatenate(out)[:n]
    t = rng.uniform(lo[0], hi[0], n)
    return np.stack([t, P[:, 0], np.zeros(n), P[:, 1]], 1).astype(np.float32)


def sector_quadrature(lo, hi, grid, t_span, sector, k, seed=0):
    """Explicit quadrature nodes of the imaged wedge over [0, t_span): ``k``
    nodes in every cell of the (t, x, y, z) grid ``grid`` on [lo, hi] (y a
    singleton, the nodes at y = 0), a Latin hypercube in each cell (on t, x
    and z the cell is cut into k strata and each node takes a different
    one), and the nodes outside the wedge ``sector`` = (az0, az1, r_min,
    r_max) or past t_span dropped: a cell the wedge or the span cuts keeps
    the nodes inside it. Cell-major, t slowest, then x, z. (n, 4) float32."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    nt, nx, ny, nz = (int(g) for g in grid)
    if ny != 1:
        raise ValueError(f"sector_quadrature: y must be a singleton, grid {tuple(grid)}")
    k = int(k)
    if k < 1:
        raise ValueError(f"sector_quadrature: k must be at least 1, got {k}")
    az0, az1, r_min, r_max = (float(v) for v in sector)
    h = (hi - lo) / np.array([nt, nx, ny, nz], np.float64)
    rng = np.random.default_rng(seed)
    n_t = min(nt, int(np.ceil((t_span - lo[0]) / h[0])))          # time cells that start before t_span
    ix, iz = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    ix, iz = ix.ravel(), iz.ravel()
    out = []
    for it in range(n_t):                                         # one time slice of cells at a time
        m = len(ix)
        idx = np.stack([np.full(m, it), ix, iz], 1).astype(np.float64)
        q = np.empty((m, k, 3))
        for a in range(3):
            strata = np.argsort(rng.random((m, k)), axis=1)        # a permutation of the k strata
            q[:, :, a] = idx[:, None, a] + (strata + rng.random((m, k))) / k
        q = q.reshape(-1, 3)
        t = lo[0] + q[:, 0] * h[0]
        x = lo[1] + q[:, 1] * h[1]
        z = lo[3] + q[:, 2] * h[3]
        r, ang = np.hypot(x, z), np.arctan2(x, z)
        keep = (t < t_span) & (r > r_min) & (r < r_max) & (ang > az0) & (ang < az1)
        out.append(np.stack([t[keep], x[keep], np.zeros(int(keep.sum())), z[keep]], 1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 4), np.float32)


class Quadrature:
    """``at=`` of the physics and optical-flow families: ``k`` nodes in every
    cell of the row system's field over the imaged sector and the clip's
    span (sector_quadrature), a Latin hypercube drawn from ``seed``. Expanded
    into explicit points when the rows are built, so every solver reads the
    same nodes; each node is one row."""

    def __init__(self, k=2, seed=1):
        self.k, self.seed = int(k), int(seed)
        if self.k < 1:
            raise ValueError(f"Quadrature: k must be at least 1, got {self.k}")

    def points(self, field):
        return sector_quadrature(field.lo, field.hi, field.grid, field.t_span, field.sector,
                                 self.k, self.seed)

    def __repr__(self):
        return f"Quadrature(k={self.k}, seed={self.seed})"


def points_at(at, field):
    """A family's points: a Quadrature expanded on ``field``, or explicit
    (n, 4) points (t, x, y, z) as given."""
    if isinstance(at, Quadrature):
        return at.points(field)
    P = np.asarray(at, np.float32)
    if P.ndim != 2 or P.shape[1] != 4 or len(P) == 0:
        raise ValueError(f"at: a Quadrature or explicit (n, 4) points (t, x, y, z), got shape "
                         f"{P.shape}")
    return P


def polar_residuals(J, P, nu_eff):
    """numpy oracle of the physics rows, UNSCALED (1/s, m/s^2), from a jet
    J (n, 15, nch) at points P. `nu_eff` is the viscosity as the rows carry
    it: physics_ops puts nu Lh^2 on the second derivatives against Lh on the
    rest (flow5's convention), i.e. an effective nu Lh."""
    a = np.arctan2(P[:, 1], P[:, 3]); rr = np.hypot(P[:, 1], P[:, 3])
    sa, ca = np.sin(a), np.cos(a)
    v = J[:, SLOT_VAL, :]
    dr = lambda ch: sa * J[:, SLOT_DX, ch] + ca * J[:, SLOT_DZ, ch]       # noqa: E731
    dth = lambda ch: ca * J[:, SLOT_DX, ch] - sa * J[:, SLOT_DZ, ch]      # noqa: E731
    lap = lambda ch: J[:, SLOT_DXX, ch] + J[:, SLOT_DZZ, ch]              # noqa: E731
    cont = dr(0) + v[:, 0] / rr + dth(1)
    momr = (J[:, SLOT_DT, 0] + v[:, 0] * dr(0) + v[:, 1] * dth(0) - v[:, 1] ** 2 / rr + dr(3)
            - nu_eff * (lap(0) - v[:, 0] / rr ** 2 - 2 * dth(1) / rr))
    momt = (J[:, SLOT_DT, 1] + v[:, 0] * dr(1) + v[:, 1] * dth(1) + v[:, 0] * v[:, 1] / rr + dth(3)
            - nu_eff * (lap(1) - v[:, 1] / rr ** 2 + 2 * dth(0) / rr))
    of = J[:, SLOT_DT, 4] + v[:, 0] * dr(4) + v[:, 1] * dth(4)
    return cont, momr, momt, of
