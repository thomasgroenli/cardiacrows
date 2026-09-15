"""Row families. Each returns (rows, ops) in vkjet's schema and nothing here
touches the solver: masses, weights and moduli are all row columns.
"""
from __future__ import annotations

import numpy as np

from ._solver import (OperatorTable, make_rows, data_operator,
                      SLOT_VAL, SLOT_DT, SLOT_DX, SLOT_DZ, SLOT_DXX, SLOT_DZZ)
from .frame import frame_payload, CH_VR, CH_I


def wrap(v, m):
    return v - m * np.round(v / m)


def doppler_rows(x, s, w, modulus=0.0):
    """Doppler measurements in the acquisition frame: covector (1, 0, ...) on
    v_r, target s (away +), weight w. modulus > 0 makes each row the
    congruence r = 0 (mod m) — the raw wrapped reading is the target and
    unwrapping happens in the solve."""
    n = len(x)
    c = np.zeros((n, 5), np.float32); c[:, CH_VR] = 1.0
    ops, did = data_operator(None)
    rows = make_rows(np.asarray(x, np.float32), np.full(n, did, np.int32),
                     np.asarray(w, np.float32), np.asarray(s, np.float32), c,
                     nyquist=float(modulus))
    return rows, ops


def itoh_rows(x, s, m, w, k=8, t_scale_mm=0.3, max_frac=0.25, mass=1.0, zone=0.0,
              w_min=0.0, verbose=True):
    """Unwrapping as rows: the Itoh condition on neighbour pairs,

        grad(v_r) . (x_j - x_i) = wrap(s_j - s_i)      (modulus 0)

    one row per kept pair at the pair midpoint, payload (dt, dx, dz). In the
    acquisition frame the pair row is exact in v_r (no mean-beam direction).
    Neighbours are the k nearest in (t, x, z) with time scaled to
    `t_scale_mm` millimetres per frame: same-frame pairs alone are a SURFACE
    vote (only the boundary band of an aliased core sees the wrap) and lose to
    the interior rows' loss barrier; cross-frame pairs (the same sample in the
    adjacent frame, ~25% of pairs at 0.3 mm/frame, k=8) vote at every sample
    at the onset of aliasing — a VOLUME vote. Pairs whose wrapped difference
    exceeds max_frac * m are dropped as Itoh violations. Pair weight
    min(w_i, w_j), total mass = `mass` x total Doppler weight.

    REDUNDANT pairs: a pair adds exactly one thing beyond its two endpoints'
    Doppler rows — the branch relation k_j - k_i. Where no branch change is
    possible it restates smoothness. `zone` (fraction of vNyq) keeps a pair
    only if max(|s_i|, |s_j|) > zone * vNyq: every crossing pair and every pair
    inside a potentially aliased region survive, the interior of unaliased
    flow does not. `w_min` (fraction of the median weight) drops pairs whose
    smaller endpoint weight is below it: the clutter residual sits in the
    near-vNyq zone but carries ~2% of the weight per row."""
    from scipy.spatial import cKDTree
    x = np.asarray(x, np.float64); s = np.asarray(s, np.float64); w = np.asarray(w, np.float64)
    n = len(x)
    xs = x[:, [0, 1, 3]].copy()
    frame_dt = max(float(np.median(np.diff(np.unique(xs[:, 0])))), 1e-9)
    xs[:, 0] *= t_scale_mm * 1e-3 / frame_dt
    _, nb = cKDTree(xs).query(xs, k=k + 1)
    i = np.repeat(np.arange(n), k); j = nb[:, 1:].reshape(-1)
    pair = np.unique(np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j))
    i, j = pair // n, pair % n
    dy = wrap(s[j] - s[i], m)
    keep = np.abs(dy) < max_frac * m
    n_viol = int((~keep).sum())
    if zone > 0:
        keep &= np.maximum(np.abs(s[i]), np.abs(s[j])) > zone * 0.5 * m
    if w_min > 0:
        keep &= np.minimum(w[i], w[j]) > w_min * float(np.median(w))
    if verbose:
        dist = np.hypot(x[j, 1] - x[i, 1], x[j, 3] - x[i, 3])
        print(f"Itoh pairs: {len(i):,} unique from k={k} ({100*(x[i,0]==x[j,0]).mean():.1f}% "
              f"same-frame, median spacing {1e3*np.median(dist):.2f} mm); {n_viol:,} Itoh "
              f"violations dropped; kept {int(keep.sum()):,} ({100*keep.mean():.1f}%)"
              + (f" with zone {zone:g} vNyq" if zone > 0 else "")
              + (f", w_min {w_min:g} x median" if w_min > 0 else ""), flush=True)
    i, j, dy = i[keep], j[keep], dy[keep]
    delta = x[j] - x[i]
    pay = np.zeros((len(i), 8), np.float32)
    pay[:, 0] = delta[:, 0]; pay[:, 1] = delta[:, 1]; pay[:, 2] = delta[:, 3]
    ops = OperatorTable()
    op = ops.add_op("itoh-vr", lin=[(SLOT_DT, CH_VR, 1.0, 0), (SLOT_DX, CH_VR, 1.0, 1),
                                    (SLOT_DZ, CH_VR, 1.0, 2)])
    wp = np.minimum(w[i], w[j])
    wp *= mass * float(w.sum()) / float(wp.sum())
    xm = (0.5 * (x[i] + x[j])).astype(np.float32)
    return make_rows(xm, np.full(len(i), op, np.int32), wp.astype(np.float32),
                     dy.astype(np.float32), pay), ops


def physics_ops(Lh, nu=1e-3):
    """Polar continuity, Navier-Stokes (r, theta) and optical flow on the jet,
    frame coefficients in payload slots p0..p5 (frame.py):

      cont : v_r,r + v_r/r + (1/r) v_th,th = 0
      r    : v_r,t + v_r v_r,r + (v_th/r) v_r,th - v_th^2/r + p,r
             - nu (Lap v_r - v_r/r^2 - (2/r^2) v_th,th) = 0
      th   : v_th,t + v_r v_th,r + (v_th/r) v_th,th + v_r v_th/r + (1/r) p,th
             - nu (Lap v_th - v_th/r^2 + (2/r^2) v_r,th) = 0
      of   : I,t + v_r I,r + v_th (1/r) I,th = 0

    Scaling as flow5: Lh on first-order terms, nu Lh^2 on the viscous ones,
    so the effective viscosity is nu Lh. Verified against frame.polar_residuals
    to 5e-8 (tests/test_polar_ops.py). Returns (ops, ids)."""
    ops = OperatorTable()
    L2 = nu * Lh * Lh
    ids = {}
    ids["cont"] = ops.add_op("continuity-polar", lin=[
        (SLOT_DX, 0, Lh, 0), (SLOT_DZ, 0, Lh, 1), (SLOT_VAL, 0, Lh, 2),
        (SLOT_DX, 1, Lh, 1), (SLOT_DZ, 1, -Lh, 0)])
    ids["momr"] = ops.add_op("ns-polar-r", lin=[
        (SLOT_DT, 0, Lh), (SLOT_DX, 3, Lh, 0), (SLOT_DZ, 3, Lh, 1),
        (SLOT_DXX, 0, -L2), (SLOT_DZZ, 0, -L2), (SLOT_VAL, 0, L2, 5),
        (SLOT_DX, 1, 2 * L2, 3), (SLOT_DZ, 1, 2 * L2, 4)],
        quad=[(SLOT_VAL, 0, SLOT_DX, 0, Lh, 0), (SLOT_VAL, 0, SLOT_DZ, 0, Lh, 1),
              (SLOT_VAL, 1, SLOT_DX, 0, Lh, 1), (SLOT_VAL, 1, SLOT_DZ, 0, -Lh, 0),
              (SLOT_VAL, 1, SLOT_VAL, 1, -Lh, 2)])
    ids["momt"] = ops.add_op("ns-polar-theta", lin=[
        (SLOT_DT, 1, Lh), (SLOT_DX, 3, Lh, 1), (SLOT_DZ, 3, -Lh, 0),
        (SLOT_DXX, 1, -L2), (SLOT_DZZ, 1, -L2), (SLOT_VAL, 1, L2, 5),
        (SLOT_DX, 0, -2 * L2, 3), (SLOT_DZ, 0, -2 * L2, 4)],
        quad=[(SLOT_VAL, 0, SLOT_DX, 1, Lh, 0), (SLOT_VAL, 0, SLOT_DZ, 1, Lh, 1),
              (SLOT_VAL, 1, SLOT_DX, 1, Lh, 1), (SLOT_VAL, 1, SLOT_DZ, 1, -Lh, 0),
              (SLOT_VAL, 0, SLOT_VAL, 1, Lh, 2)])
    ids["of"] = ops.add_op("optical-flow-polar", lin=[(SLOT_DT, 4, Lh)],
                           quad=[(SLOT_VAL, 0, SLOT_DX, 4, Lh, 0), (SLOT_VAL, 0, SLOT_DZ, 4, Lh, 1),
                                 (SLOT_VAL, 1, SLOT_DX, 4, Lh, 1), (SLOT_VAL, 1, SLOT_DZ, 4, -Lh, 0)])
    return ops, ids


def physics_rows(P, ids, masses, total_weight, fuzz=0.0):
    """Physics rows at collocation points P (n, 4): one row per point per
    family in `masses` ({"cont": .3, "momr": .3, ...}; 0 = off), each family
    carrying mass x total_weight spread over the points. Same payload for
    every family at a point (the frame). `fuzz` > 0 (cell units) makes each
    row a measure about its point — jittered in the kernel every step — which
    replaces redrawing the collocation set: a fixed set overfits, a jittered
    one integrates. (The payload is the frame at the drawn point, not the
    jittered one: sub-cell jitter of 1/r and the angles is negligible.)"""
    n = len(P)
    pay = frame_payload(P)
    parts = []
    for k, mass in masses.items():
        if mass <= 0:
            continue
        w = np.full(n, mass * total_weight / n, np.float32)
        parts.append(make_rows(P, np.full(n, ids[k], np.int32), w, np.zeros(n, np.float32), pay,
                               fuzz=float(fuzz)))
    return np.concatenate(parts) if parts else None


def bmode_rows(clip, t0, t_span, r_max, sub=5, weight=1.0, r_min=0.008):
    """The B-mode as data rows on the image channel: I(x, t) = intensity/255 at
    every `sub`-th pixel inside the sector, weight `weight`."""
    bm = clip.bmode
    B, bt = bm["img"], np.asarray(bm["times"]) - t0
    bx, bz = bm["x"], bm["z"]
    keep_t = (bt >= 0.0) & (bt <= t_span)
    sx, sz = bx[::sub], bz[::sub]
    Bs = B[keep_t][:, ::sub, ::sub].astype(np.float32) / 255.0
    bt = bt[keep_t]
    GX, GZ = np.meshgrid(sx, sz, indexing="ij")
    ga, gr = np.arctan2(GX, GZ), np.hypot(GX, GZ)
    keep = (gr > r_min) & (gr < r_max) & (ga > clip.az.min()) & (ga < clip.az.max())
    nfb = len(Bs)
    wx = np.tile(GX[keep], nfb); wz = np.tile(GZ[keep], nfb)
    wt = np.repeat(bt, int(keep.sum())); wi = Bs[:, keep].ravel()
    x = np.stack([wt, wx, np.zeros_like(wx), wz], 1).astype(np.float32)
    c = np.zeros((len(x), 5), np.float32); c[:, CH_I] = 1.0
    ops, did = data_operator(None)
    rows = make_rows(x, np.full(len(x), did, np.int32), np.full(len(x), weight, np.float32),
                     wi.astype(np.float32), c)
    return rows, ops
