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
