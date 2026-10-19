"""Row families. Each returns (rows, ops) in vkjet's schema and nothing here
touches the solver: masses, weights and moduli are all row columns.
"""
from __future__ import annotations

import os

import numpy as np

from ._solver import (OperatorTable, make_rows, data_operator, as_reporter,
                      SLOT_VAL, SLOT_DT, SLOT_DX, SLOT_DZ, SLOT_DXX, SLOT_DZZ)
from .frame import frame_payload, CH_VR, CH_I


def wrap(v, m):
    return v - m * np.round(v / m)


_SEEDS = (0x9E3779B97F4A7C15, 0xD1B54A32D192ED03)


def _mix64(h, t):
    """splitmix64's finaliser on uint64 h in place (t: scratch of h's size)."""
    np.right_shift(h, np.uint64(30), out=t); h ^= t; h *= np.uint64(0xBF58476D1CE4E5B9)
    np.right_shift(h, np.uint64(27), out=t); h ^= t; h *= np.uint64(0x94D049BB133111EB)
    np.right_shift(h, np.uint64(31), out=t); h ^= t


def _fingerprints(r, opw, out):
    """Two 64-bit fingerprints of each row in r, into out (2, len(r)): the
    operator's canonical word, then the row's fields as eight words of two
    float32 each (x; w, s; c; the modulus and k)."""
    m = len(r)
    W = np.empty((8, m, 2), np.float32)
    W[0, :, 0] = r["x"][:, 0]; W[0, :, 1] = r["x"][:, 1]
    W[1, :, 0] = r["x"][:, 2]; W[1, :, 1] = r["x"][:, 3]
    W[2, :, 0] = r["w"]; W[2, :, 1] = r["s"]
    for q in range(4):
        W[3 + q, :, 0] = r["c"][:, 2 * q]; W[3 + q, :, 1] = r["c"][:, 2 * q + 1]
    W[7, :, 0] = r["nyquist"]; W[7, :, 1].view(np.int32)[:] = r["k"]
    words = W.view(np.uint64).reshape(8, m)
    t = np.empty(m, np.uint64)
    with np.errstate(over="ignore"):                       # uint64 arithmetic wraps
        for j, seed in enumerate(_SEEDS):
            h = out[j]
            np.bitwise_xor(opw[r["op"]], np.uint64(seed), out=h); _mix64(h, t)
            for k in range(8):
                h ^= words[k]; h += np.uint64(k + 1); _mix64(h, t)


def system_hash(rows, ops, chunk=1 << 16):
    """Content hash of the objective a row system states: the rows' every
    field, each operator by its canonical form (not its id) and the channel
    count, independent of the order of the rows and of the operator
    numbering, as vkjet's rows_hash.

    vkjet gets the order independence by sorting the rows, 14 s on the in vivo
    system's 7.9M rows; here each row gets two 64-bit fingerprints and the
    two sorted fingerprint lists are hashed: 0.8 s on one thread. The rows go
    in chunks so a chunk's 18 fingerprint passes stay in cache (1.9 s
    unchunked; threads over the chunks gain under 0.3 s). Identical rows give
    identical fingerprints, so ties cannot reorder anything. One ulp in any
    field of any row changes the hash; the values are not vkjet's (the scheme
    changed on 2026-10-19)."""
    import hashlib
    rows = np.asarray(rows)
    opw = np.array([int.from_bytes(hashlib.sha256(repr(ops.canonical_key(k)).encode()).digest()[:8],
                                   "little") for k in range(ops.n_ops)], np.uint64)
    n = len(rows)
    H = np.empty((2, n), np.uint64)
    for lo in range(0, n, chunk):
        _fingerprints(rows[lo:lo + chunk], opw, H[:, lo:lo + chunk])
    h = hashlib.sha256(np.sort(H[0]).tobytes())
    h.update(np.sort(H[1]).tobytes())
    h.update(f"|n={n}|nch={int(getattr(ops, 'n_channels', 5))}".encode())
    return h.hexdigest()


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
    # 16 workers: 0.18 s on 1.5M samples for 2.4 s of CPU; all 64 save 0.09 s for 1 s more
    _, nb = cKDTree(xs).query(xs, k=k + 1, workers=min(16, os.cpu_count() or 1))
    i = np.repeat(np.arange(n), k); j = nb[:, 1:].reshape(-1)
    # each unordered pair once, ascending: a sort and a run mask (np.unique's hash
    # path takes 20x longer on ~12M int64 keys; the result is the same)
    pair = np.sort(np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j))
    pair = pair[np.concatenate([[True], pair[1:] != pair[:-1]])]
    i, j = pair // n, pair % n
    dy = wrap(s[j] - s[i], m)
    keep = np.abs(dy) < max_frac * m
    n_viol = int((~keep).sum())
    if zone > 0:
        keep &= np.maximum(np.abs(s[i]), np.abs(s[j])) > zone * 0.5 * m
    if w_min > 0:
        keep &= np.minimum(w[i], w[j]) > w_min * float(np.median(w))
    rep = as_reporter(verbose)
    if rep.on:
        dist = np.hypot(x[j, 1] - x[i, 1], x[j, 3] - x[i, 3])
        rep.tag("itoh", f"{len(i):,} unique pairs from k={k} "
                        f"({100*(x[i,0]==x[j,0]).mean():.1f}% same-frame, median spacing "
                        f"{1e3*np.median(dist):.2f} mm); {n_viol:,} Itoh violations dropped; "
                        f"kept {int(keep.sum()):,} ({100*keep.mean():.1f}%)"
                        + (f" with zone {zone:g} vNyq" if zone > 0 else "")
                        + (f", w_min {w_min:g} x median" if w_min > 0 else ""))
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


def physics_rows(P, ids, masses, total_weight, k=0):
    """Physics rows at collocation points P (n, 4): one row per point per
    family in `masses` ({"cont": .3, "momr": .3, ...}; 0 = off), each family
    carrying mass x total_weight spread over the points. Same payload for
    every family at a point (the frame).

    `k` > 0 makes each row a K-point QUADRATURE of the cell its point falls
    in, instead of a point: a physics row asserts the equation over a region
    of the domain, and a single fixed point gets overfitted. The nodes are
    deterministic, so the objective does not move between steps and nothing
    has to be redrawn. (The payload is the frame at the row's own point, not
    at each node: sub-cell variation of 1/r and the angles is negligible.)"""
    n = len(P)
    pay = frame_payload(P)
    parts = []
    for fam, mass in masses.items():
        if mass <= 0:
            continue
        w = np.full(n, mass * total_weight / n, np.float32)
        parts.append(make_rows(P, np.full(n, ids[fam], np.int32), w,
                               np.zeros(n, np.float32), pay, k=int(k)))
    return np.concatenate(parts) if parts else None


def bmode_rows(clip, t0, t_span, r_max, sub=5, weight=1.0, r_min=0.008, period=0.0):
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


def tissue_rows(x, w_tissue):
    """STATIC-TISSUE rows: a coherent sample the power mixture calls not-blood
    is, in a phantom with a rigid static wall, tissue at rest — two data rows
    per sample, v_r = 0 and v_theta = 0, weight w_tissue (e.g. mass x
    (1 - p_blood)). The wall is then observed by the Doppler power itself, no
    segmentation: continuity turns it into no-penetration for the lumen and
    the lateral flow gets its closed cavity. In vivo the tissue MOVES, so
    this row is wrong there (the B-mode optical flow is the moving analogue)."""
    n = len(x)
    ops, did = data_operator(None)
    x = np.asarray(x, np.float32); w_tissue = np.asarray(w_tissue, np.float32)
    parts = []
    for ch in (CH_VR, 1):
        c = np.zeros((n, 5), np.float32); c[:, ch] = 1.0
        parts.append(make_rows(x, np.full(n, did, np.int32), w_tissue, np.zeros(n, np.float32), c))
    return np.concatenate(parts), ops


def itoh_rows_grid(x, s, m, w, idx, max_frac=0.25, mass=1.0, w_min=0.0, temporal=True,
                   period=0.0, verbose=True):
    """Itoh pair rows on the ACQUISITION GRID: each coherent sample pairs with
    its +1 neighbour along beam, along range and (temporal=True) along frame
    when that neighbour is coherent too — three pairs per sample, the pair
    graph connected in every direction by construction. kNN in metres is
    anisotropic on a sector (range spacing 0.25 mm, beam spacing 0.4 mm at
    8 cm, frames scaled to 0.3 mm) and can leave beams unconnected laterally,
    which shows up as beam-aligned branch seams. `idx` = (frame, beam, range)
    integer indices of the samples, aligned with x and s."""
    fi, ai, ri = (np.asarray(v, np.int64) for v in idx)
    n = len(x)
    nf, na, nr = fi.max() + 2, ai.max() + 2, ri.max() + 2
    key = (fi * na + ai) * nr + ri
    order = np.argsort(key); ks = key[order]
    pairs = []
    for df, da, dr in ((0, 1, 0), (0, 0, 1)) + (((1, 0, 0),) if temporal else ()):
        k2 = ((fi + df) * na + (ai + da)) * nr + (ri + dr)
        pos = np.searchsorted(ks, k2)
        ok = (pos < n)
        ok[ok] &= ks[pos[ok]] == k2[ok]
        pairs.append(np.stack([np.flatnonzero(ok), order[pos[ok]]], 1))
    ij = np.concatenate(pairs); i, j = ij[:, 0], ij[:, 1]
    x = np.asarray(x, np.float64); s = np.asarray(s, np.float64); w = np.asarray(w, np.float64)
    dy = wrap(s[j] - s[i], m)
    keep = np.abs(dy) < max_frac * m
    n_viol = int((~keep).sum())
    if w_min > 0:
        keep &= np.minimum(w[i], w[j]) > w_min * float(np.median(w))
    as_reporter(verbose).tag(
        "itoh", f"grid pairs: {len(i):,} = beam {len(pairs[0]):,} + range {len(pairs[1]):,}"
                + (f" + frame {len(pairs[2]):,}" if temporal else "")
                + f"; {n_viol:,} Itoh violations dropped; kept {int(keep.sum()):,} "
                  f"({100*keep.mean():.1f}%)"
                + (f", w_min {w_min:g} x median" if w_min > 0 else ""))
    i, j, dy = i[keep], j[keep], dy[keep]
    delta = x[j] - x[i]
    if period > 0:                        # folded time: the +1 frame may sit across the seam
        delta[:, 0] = wrap(delta[:, 0], period)
    pay = np.zeros((len(i), 8), np.float32)
    pay[:, 0] = delta[:, 0]; pay[:, 1] = delta[:, 1]; pay[:, 2] = delta[:, 3]
    ops = OperatorTable()
    op = ops.add_op("itoh-vr", lin=[(SLOT_DT, CH_VR, 1.0, 0), (SLOT_DX, CH_VR, 1.0, 1),
                                    (SLOT_DZ, CH_VR, 1.0, 2)])
    wp = np.minimum(w[i], w[j])
    wp *= mass * float(w.sum()) / float(wp.sum())
    xm = x[i] + 0.5 * delta
    if period > 0:
        xm[:, 0] = np.mod(xm[:, 0], period)
    return make_rows(xm.astype(np.float32), np.full(len(i), op, np.int32), wp.astype(np.float32),
                     dy.astype(np.float32), pay), ops
