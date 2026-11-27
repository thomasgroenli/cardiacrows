"""The flow domain: a closed boundary curve over time, with outward normals,
the boundary's velocity, and which of its points are wall (the rest, a valve
say, is open). It gives:
- the inside test, for the collocation points (cardiacrows.system.from_boundary);
- boundary records, for the no-penetration rows.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = ['Domain']


def _inside_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of points (m, 2) against a closed polygon (N, 2)."""
    x, z = pts[:, 0:1], pts[:, 1:2]
    a, b = poly, np.roll(poly, -1, axis=0)
    ax, az, bx, bz = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    crosses = (az > z) != (bz > z)
    with np.errstate(divide='ignore', invalid='ignore'):
        xi = ax + (z - az) * (bx - ax) / (bz - az)
    return (crosses & (x < xi)).sum(axis=1) % 2 == 1


class Domain:
    """A boundary curve at keyframe times, moving linearly between them and
    held outside them.

    times      : (K,) keyframe times (s), on the clip's time axis (its first
                 frame at 0)
    positions  : (K, N, 2) the curve's points (x, z) in metres; the curve is
                 closed from its last point back to its first
    normals    : (K, N, 2) outward unit normals
    wall       : (K, N) True where the boundary is wall (False: open)
    t_range    : the time span the domain is used over (the clip's)

    The boundary's velocity is its points' motion between keyframes (a point
    keeps its place along the curve), 0 outside the keyframes.
    """

    def __init__(self, times, positions, normals, wall, t_range):
        self.times = np.asarray(times, np.float64)
        self.positions = np.asarray(positions, np.float64)
        n = np.asarray(normals, np.float64)
        self.normals = n / np.linalg.norm(n, axis=-1, keepdims=True)
        self.wall = np.asarray(wall, bool)
        self.t_range = (float(t_range[0]), float(t_range[1]))
        K, N = self.positions.shape[:2]
        if self.times.shape != (K,) or K < 2 or self.normals.shape != (K, N, 2) \
                or self.wall.shape != (K, N) or not np.all(np.diff(self.times) > 0):
            raise ValueError('Domain: times (K >= 2, increasing), positions and normals (K, N, 2), '
                             'wall (K, N)')

    @classmethod
    def from_annotation(cls, path, clip, name='LV cavity'):
        """A domain from an echolab annotation (h5): per keyframe the curve's
        points in metres in the probe frame, outward normals, and a weight
        that is 0 on the open boundary. Times move to the clip's axis."""
        import h5py
        with h5py.File(os.path.expanduser(path), 'r') as f:
            g = f[name]
            T, P = g['times_s'][:], g['positions_m'][:]
            N, W = g['normal_xz'][:], g['weight'][:].astype(bool)
        t0 = float(clip.times[0])
        return cls(T - t0, P, N, W, (0.0, clip.t_span))

    def at(self, t: float):
        """The curve at time t: points, normals, velocity and wall flag."""
        T = self.times
        tc = float(np.clip(t, T[0], T[-1]))
        k = int(np.clip(np.searchsorted(T, tc) - 1, 0, len(T) - 2))
        a = (tc - T[k]) / (T[k + 1] - T[k])
        P = (1 - a) * self.positions[k] + a * self.positions[k + 1]
        N = (1 - a) * self.normals[k] + a * self.normals[k + 1]
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
        if T[0] <= t <= T[-1]:
            V = (self.positions[k + 1] - self.positions[k]) / (T[k + 1] - T[k])
        else:
            V = np.zeros_like(P)
        M = self.wall[k] if a < 0.5 else self.wall[k + 1]
        return P, N, V, M

    def inside(self, t, x, z, bin_s: float = 0.004) -> np.ndarray:
        """Whether world points (t, x, z) lie inside the curve at their time
        (the curve taken at ``bin_s`` bins)."""
        t, x, z = (np.asarray(a, np.float64).reshape(-1) for a in (t, x, z))
        out = np.zeros(len(t), bool)
        b = np.round(t / bin_s).astype(np.int64)
        order = np.argsort(b, kind='stable')
        bs = b[order]
        edges = np.flatnonzero(np.diff(bs)) + 1
        for grp in np.split(order, edges):
            if len(grp):
                poly = self.at(b[grp[0]] * bin_s)[0]
                out[grp] = _inside_polygon(np.stack([x[grp], z[grp]], 1), poly)
        return out

    def boundary(self, dt: float):
        """Wall records every ``dt`` s over t_range: (t, x, z) positions, outward
        normals, the wall's velocity, and the boundary length each record
        stands for (half the distance to its neighbours along the closed curve)."""
        ts, xs, ns, vs, ds = [], [], [], [], []
        for t in np.arange(self.t_range[0], self.t_range[1] + 1e-9, dt):
            P, N, V, M = self.at(t)
            seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)    # point i to i + 1, last to first
            d = 0.5 * (seg + np.roll(seg, 1))
            ts.append(np.full(int(M.sum()), t))
            xs.append(P[M])
            ns.append(N[M])
            vs.append(V[M])
            ds.append(d[M])
        return (np.concatenate(ts), np.concatenate(xs), np.concatenate(ns), np.concatenate(vs),
                np.concatenate(ds))
