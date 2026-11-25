"""The wall as rows, in the acquisition frame.

A `Wall` is a set of surface points per time with in-plane unit normals and
the surface's normal speed (0 for a rigid phantom). Three row families read it:

  wall image      data rows on the image channel I: an indicator of the wall
                  sampled at points — the wall as a FIELD, corrected through
                  the flow by the optical-flow rows (physics_ops "of")
  no-penetration  n . u = v_n at the surface points (a Doppler row whose
                  covector is the wall normal expressed in the frame)
  no-slip         t . u = v_t at the surface points (the surface's own
                  tangential speed, 0 for a rigid wall); the target is really
                  v_t +- the sub-grid shear, so the validated form weights each
                  record by an own-fit shear scale (IRLS), never uniformly

Indicator forms (the in vitro finding, 2026-08-28): a flat-top band has
grad(I) = 0 through its interior and its only gradient sits OFF the wall, so
the optical-flow row imposes wall kinematics on interior blood. The SKELETON
form puts I = 1 on the surface points themselves and I = 0 only outside a
dilation reach (nothing in between), so the ridge peaks ON the wall; the TENT
form falls linearly from 1 at the surface to 0 at the reach. Both are computed
from the distance to the nearest surface point of the same phase.

Frame: at a point (X, Z) with a = atan2(X, Z), e_r = (sin a, cos a) and
e_theta = (cos a, -sin a); a Cartesian in-plane vector (n_x, n_z) has frame
components (n_x sin a + n_z cos a, n_x cos a - n_z sin a).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from ._solver import make_rows, data_operator
from .frame import CH_VR, CH_VT, CH_I


@dataclass
class Wall:
    x: np.ndarray            # (n, 4) world points (t, X, 0, Z); t in the field's time axis
    n: np.ndarray            # (n, 2) in-plane unit normals (x, z); zero where degenerate
    v_n: np.ndarray          # (n,) normal speed of the surface (m/s), 0 for a rigid wall
    period: float = 0.0      # > 0: t is modulo this period
    v_t: np.ndarray = None   # (n,) tangential speed along `tangents` (m/s); None: 0, a rigid wall

    def __post_init__(self):
        self.x = np.ascontiguousarray(self.x, np.float32)
        self.n = np.ascontiguousarray(self.n, np.float32)
        self.v_n = np.ascontiguousarray(self.v_n, np.float32)
        self.v_t = (np.zeros(len(self.x), np.float32) if self.v_t is None
                    else np.ascontiguousarray(self.v_t, np.float32))
        assert self.x.shape == (len(self.n), 4) and self.n.shape[1] == 2 and len(self.v_n) == len(self.x)
        assert len(self.v_t) == len(self.x)

    @property
    def times(self):
        return np.unique(self.x[:, 0])

    @property
    def valid(self):
        """Records with a usable normal."""
        return np.linalg.norm(self.n, axis=1) > 0.5

    # ---------------------------------------------------------------- loaders --
    @staticmethod
    def from_records(x, n, v_n=0.0, period=0.0, v_t=0.0):
        """Surface points x (n, 4), in-plane normals n (normalised here; zero
        marks a record without one), normal and tangential speeds (v_t along
        t = (-n_z, n_x))."""
        n = np.asarray(n, np.float64)
        nn = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(nn > 1e-9, n / np.maximum(nn, 1e-9), 0.0)
        v_n = np.broadcast_to(np.asarray(v_n, np.float32), (len(x),))
        v_t = np.broadcast_to(np.asarray(v_t, np.float32), (len(x),))
        return Wall(np.asarray(x, np.float32), n, v_n, period, v_t)

    @staticmethod
    def from_reg_data(path, clip, period=1.0):
        """The Paper-1 phantom registration file: `wall` records (phase in
        [0, 1), x, z) with in-plane normals over 50 phases, a rigid wall
        (v_n = 0). Phase 0 is the file's T.min(); the clip's time axis starts
        at its first frame, so the wall lands at (T.min() - t0 + phase *
        period) mod period."""
        z = np.load(os.path.expanduser(path))
        w = z["wall"]
        wx = np.asarray(w["wall_x"], np.float64); wn = np.asarray(w["wall_n"], np.float64)
        t = np.mod(float(z["T"].min()) - float(clip.times[0]) + wx[:, 0] * period, period)
        x = np.stack([t, wx[:, 1], np.zeros(len(wx)), wx[:, 2]], 1)
        return Wall.from_records(x, wn, 0.0, period)

    @staticmethod
    def from_mask(mask, T, X, Z, period=0.0, shell=1.25):
        """A segmentation on a (t, x, z) grid (True inside the lumen) -> the
        surface as the zero-crossing shell of its signed distance (|sdf| <=
        shell * h; the EDT puts the first cells on either side at |sdf| = h,
        so shell must exceed 1), normals grad(sdf), normal speed v_n (central
        difference, periodic over t when `period` > 0). This is the 2D+t form
        of the frozen wall field: the kinematic condition grad(I).u = -I_t at
        the surface IS a no-penetration row with n = grad(I), v_n = -I_t."""
        from scipy.ndimage import distance_transform_edt
        mask = np.asarray(mask, bool)
        sp = (float(X[1] - X[0]), float(Z[1] - Z[0])); h = float(np.mean(sp))
        I = np.empty(mask.shape, np.float32)
        for k in range(mask.shape[0]):
            I[k] = (distance_transform_edt(mask[k], sampling=sp)
                    - distance_transform_edt(~mask[k], sampling=sp))
        T = np.asarray(T, np.float64)
        if period > 0 and len(T) > 2:
            It = (np.roll(I, -1, 0) - np.roll(I, 1, 0)) / (2 * float(np.median(np.diff(T))))
        else:
            It = np.gradient(I, T, axis=0) if len(T) > 1 else np.zeros_like(I)
        xs, ns, vs = [], [], []
        for k in range(mask.shape[0]):
            g = np.stack(np.gradient(I[k], *sp), axis=-1)
            m = np.abs(I[k]) <= shell * h
            ii, jj = np.nonzero(m)
            gm = g[ii, jj]; gn = np.linalg.norm(gm, axis=1)
            # the SDF jumps by 2h across the interface, so the central difference at
            # the first cells reads up to 2; the guard only rejects the skeleton (|grad| ~ 0)
            ok = (gn > 0.5) & (gn < 2.5)
            ii, jj, gm, gn = ii[ok], jj[ok], gm[ok], gn[ok]
            t = np.mod(T[k], period) if period > 0 else T[k]
            xs.append(np.stack([np.full(len(ii), t), X[ii], np.zeros(len(ii)), Z[jj]], 1))
            ns.append(-gm / gn[:, None])                     # sdf > 0 inside: the outward normal is -grad
            vs.append(It[k][ii, jj])                         # v_n along -grad(sdf): +d(sdf)/dt
        return Wall(np.concatenate(xs), np.concatenate(ns), np.concatenate(vs), period)

    # ---------------------------------------------------------------- geometry --
    def frame_components(self, v, sel=slice(None)):
        """Cartesian in-plane vectors v at the wall points x[sel] -> (v_r, v_theta)."""
        x = self.x[sel]
        a = np.arctan2(x[:, 1].astype(np.float64), x[:, 3].astype(np.float64))
        v = np.asarray(v, np.float64)
        return (v[:, 0] * np.sin(a) + v[:, 1] * np.cos(a),
                v[:, 0] * np.cos(a) - v[:, 1] * np.sin(a))

    @property
    def tangents(self):
        """(n, 2) unit tangents t = (-n_z, n_x) (zero where the normal is)."""
        return np.stack([-self.n[:, 1], self.n[:, 0]], 1)

    def distance(self, pts):
        """Distance from points (m, 4) to the nearest surface point of the
        SAME phase (each point is assigned the nearest wall time; on a
        periodic axis the nearest modulo the period)."""
        from scipy.spatial import cKDTree
        pts = np.asarray(pts, np.float64)
        tw = self.times.astype(np.float64)
        d = np.full(len(pts), np.inf)
        dt = pts[:, 0, None] - tw[None, :]
        if self.period > 0:
            dt = dt - self.period * np.round(dt / self.period)
        k = np.argmin(np.abs(dt), axis=1)
        for j, t in enumerate(tw):
            sel = k == j
            if not sel.any():
                continue
            m = self.x[:, 0] == np.float32(t)
            tree = cKDTree(self.x[m][:, [1, 3]].astype(np.float64))
            d[sel] = tree.query(pts[sel][:, [1, 3]])[0]
        return d


# --------------------------------------------------------------------- rows --
def wall_image_rows(wall: Wall, samples, reach, form="skeleton", weight=1.0):
    """Data rows on the image channel: the wall indicator at the wall points
    (I = 1) and at `samples` (m, 4) drawn over the field box.

      skeleton  I = 1 at the wall points; I = 0 at samples farther than `reach`
                from the surface; samples inside the reach are DROPPED, so the
                ridge peaks on the wall and its gradient is where the wall is
      tent      I = max(0, 1 - d / reach) at every sample (+ 1 at the wall)
      band      I = 1 where d <= reach, else 0 (the flat top; kept for A/B —
                it puts grad(I) off the wall)

    `weight` is the per-row weight (absolute, like the B-mode rows)."""
    samples = np.asarray(samples, np.float32)
    d = wall.distance(samples)
    if form == "skeleton":
        keep = d > reach
        xs, Is = samples[keep], np.zeros(int(keep.sum()), np.float32)
    elif form == "tent":
        xs, Is = samples, np.maximum(0.0, 1.0 - d / reach).astype(np.float32)
    elif form == "band":
        xs, Is = samples, (d <= reach).astype(np.float32)
    else:
        raise ValueError(f"unknown indicator form {form!r}")
    x = np.concatenate([wall.x, xs]); I = np.concatenate([np.ones(len(wall.x), np.float32), Is])
    n = len(x)
    c = np.zeros((n, 5), np.float32); c[:, CH_I] = 1.0
    ops, did = data_operator(None)
    return make_rows(x, np.full(n, did, np.int32), np.full(n, weight, np.float32), I, c), ops


def no_penetration_rows(wall: Wall, w):
    """n . u = v_n at the valid wall records: covector (n_r, n_theta) on the
    velocity channels, target v_n, weight w (scalar or per valid record)."""
    ok = wall.valid
    nr, nt = wall.frame_components(wall.n[ok], ok)
    n = int(ok.sum())
    c = np.zeros((n, 5), np.float32); c[:, CH_VR] = nr; c[:, CH_VT] = nt
    ops, did = data_operator(None)
    w = np.broadcast_to(np.asarray(w, np.float32), (n,))
    return make_rows(wall.x[ok], np.full(n, did, np.int32), w, wall.v_n[ok], c), ops


def no_slip_rows(wall: Wall, w):
    """t . u = v_t (the wall's tangential speed) at the valid wall records,
    weight w (scalar or per valid record). Pass `noslip_irls_weights(...)` for
    the validated form."""
    ok = wall.valid
    tr, tt = wall.frame_components(wall.tangents[ok], ok)
    n = int(ok.sum())
    c = np.zeros((n, 5), np.float32); c[:, CH_VR] = tr; c[:, CH_VT] = tt
    ops, did = data_operator(None)
    w = np.broadcast_to(np.asarray(w, np.float32), (n,))
    return make_rows(wall.x[ok], np.full(n, did, np.int32), w, wall.v_t[ok], c), ops


def noslip_irls_weights(u_t, floor_pct=10.0):
    """Per-record no-slip weight from a previous fit's tangential speed at the
    wall points: sigma_t = |u_t| (+ a p10 floor) is the honest uncertainty of a
    zero target on a boundary layer the grid cannot resolve, and the weight is
    (median sigma / sigma)^2 — tight where the wall is quiet, loose at the
    systolic jet wall. Uniform no-slip trades systole for diastole (measured);
    this form was near-Pareto over no-penetration alone."""
    s = np.abs(np.asarray(u_t, np.float64)) + np.percentile(np.abs(u_t), floor_pct)
    return ((np.median(s) / s) ** 2).astype(np.float32)
