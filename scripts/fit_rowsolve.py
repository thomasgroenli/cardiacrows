"""The in vivo recipe solved by rowsolve on gsvk: the in vivo parity case of
rowsolve's DESIGN.md, against vkjet on the same rows.

    PY=~/projects/doppler_lib/.venv/bin/python
    $PY scripts/fit_rowsolve.py ~/data/invivo/JA9EJG9O ~/data/invivo/_rowsolve [--gpu 0]
        [--solver rowsolve|vkjet] [--steps 35] [--cg 12] [-k 2] [--video]

The objective is notebooks/fit_invivo_cellquad.ipynb's: the same CardiacSystem,
the same families and settings. Its (rows, ops) are split by operator, and each family
becomes one rowsolve.Term:
- doppler: r = sqrt(w) (v_r - s), the wrapped-Gaussian loss of period
  sqrt(w) m at the system's tau (a weight scales the residual and its period);
- itoh: r = sqrt(w) (grad v_r . delta - wrap(s_j - s_i)) at the pair midpoint;
- b-mode: r = sqrt(w) (I - intensity);
- physics: polar continuity and Navier-Stokes (r, theta) as one term of three
  residuals, at k nodes in the cell of each of the recipe's collocation
  points (they share their points), each node at sqrt(w / k);
- optical flow: I_t + v . grad I at its own points' cells, the same way.

What differs from vkjet, by design (so the losses are not comparable; the
judgement is the wrapped-back panel and the video, as always in vivo):
- the field is (t, x, z) with channels (v_r, v_theta, p, I): the singleton y
  and the unused channel are dropped;
- every axis is a clamped cubic B-spline (knot-vector boundaries, rowsolve
  DESIGN.md), where vkjet has periodic bases and clamps x, z on the host.
  Time is not padded: the pad only kept vkjet's periodic basis from tying the
  last frame to the first. The box is the data's span widened by 1e-3 of a
  finest cell at each end, because a knot vector is periodic: a sample at
  exactly the right end reads the left end's piece;
- quadrature nodes are a Latin hypercube in the cell (rowsolve.cell_samples),
  with the frame (angle, 1/r) at each node; vkjet places pcg32 nodes and
  carries the frame of the row's point.

--solver vkjet fits the same system with vkjet, for the reference; both runs
are read by the same diagnostics. Writes OUT/<solver>/: summary.json,
branch.png, coef.npy and, with --video, vectors.mp4 and its stills.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

for _p in ("~/gsvk", "~/projects/rowsolve"):
    _p = os.path.expanduser(_p)
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                       # noqa: E402

import gsvk                                                              # noqa: E402
import rowsolve                                                          # noqa: E402
from cardiacrows import Clip, CardiacField, CardiacSystem, Solve         # noqa: E402
from cardiacrows.system import CardiacResult                             # noqa: E402
from cardiacrows.diagnostics import (branch_stats, branch_panel, residual_split,  # noqa: E402
                                     Evaluator)
from cardiacrows.video import vector_video                               # noqa: E402

KV = gsvk.KnotVector
FRAMES = (20, 21, 22, 23)              # the notebook's branch frames
TXZ = [0, 1, 3]                        # cardiacrows' (t, x, y, z) -> the field's (t, x, z)
VR, VT, P, I = 0, 1, 2, 3              # the field's channels
CR_CH = [0, 1, 3, 4]                   # ... and where each sits in cardiacrows' five


def recipe(clip, k=2):
    """The notebook's system (fit_invivo_cellquad.ipynb, cell 4)."""
    field = CardiacField.from_clip(clip, cell_xz=1.2e-3, cell_t=30e-3)
    system = CardiacSystem(field)
    system.add_doppler(clip, coh_min=0.5, weights="mixture", wrap=True, tau=0.10)
    system.add_itoh(clip, mass=20, graph="knn")
    system.add_continuity(mass=0.3, n_colloc=200_000, k=k)
    system.add_momentum(mass=0.3, nu=1e-3, n_colloc=200_000, k=k)
    system.add_optical_flow(clip, mass=1, image_weight=1.0, k=k)
    return system


def rowsolve_field(clip, levels=4, cell_t=30e-3, cell_xz=1.2e-3):
    """Clamped cubics on (t, x, z) over the samples' span, finest cells no
    coarser than asked on the dyadic ladder (vkjet's rounding rule)."""
    X, Z = clip.positions()
    lo = np.array([0.0, X.min(), 0.0])
    hi = np.array([clip.t_span, X.max(), float(clip.r.max())])
    f = 1 << (levels - 1)
    base = np.ceil((hi - lo) / np.array([cell_t, cell_xz, cell_xz]) / f).astype(int)
    pad = 1e-3 * (hi - lo) / (base * f)
    lo, hi = lo - pad, hi + pad
    kvs = [KV(np.linspace(a, b, n + 1)).left_pad(3).right_pad(3) for a, b, n in zip(lo, hi, base)]
    return rowsolve.Field(kvs, order=4, levels=levels, n_ch=4), lo, hi, tuple(int(n) * f for n in base)


def _frame(q):
    """(sin a, cos a, 1/r) at (t, x, z) positions: e_r = (sin a, cos a)."""
    a = np.arctan2(q[:, 1], q[:, 2])
    return np.stack([np.sin(a), np.cos(a), 1.0 / np.hypot(q[:, 1], q[:, 2])], 1)


def _nodes(field, lo, hi, grid, pts, k, seed):
    """k nodes in the finest cell of each point (k = 0: the points)."""
    if k == 0:
        return pts
    cell = np.floor((pts - lo) / (hi - lo) * np.array(grid)).astype(np.int64)
    cell = np.clip(cell, 0, np.array(grid) - 1)
    return rowsolve.cell_samples(field, k=k, seed=seed, cells=cell)


def _uniform(w, what):
    w = np.asarray(w, np.float64)
    assert np.all(w == w[0]), f"{what}: the recipe gives every row one weight"
    return float(w[0])


def terms(system, field, lo, hi, grid):
    """The system's rows as rowsolve Terms, one per family."""
    rows, ops = system.build(verbose=False)
    by = {name: rows[rows["op"] == i] for i, name in enumerate(ops.names)}
    assert set(by) == {"data", "itoh-vr", "continuity-polar", "ns-polar-r", "ns-polar-theta",
                       "optical-flow-polar"}, ops.names
    cf = system.field
    Lh, L2 = cf.Lh, system.family("momentum").nu * cf.Lh ** 2
    out = []

    # data rows: Doppler (covector on v_r, modulus m) and B-mode (on I)
    d = by["data"]
    c = d["c"][:, :5]
    dop = (c[:, 0] == 1) & (np.abs(c[:, 1:]).sum(1) == 0) & (d["nyquist"] > 0)
    bm = (c[:, 4] == 1) & (np.abs(c[:, :4]).sum(1) == 0) & (d["nyquist"] == 0)
    assert (dop | bm).all() and not (dop & bm).any(), "a data row the recipe does not author"
    assert (d["k"] == 0).all()
    r = d[dop]
    m = float(np.unique(r["nyquist"]).item())
    out.append(rowsolve.Term(
        lambda E, p, k: [p[1] * (E[0][VR] - p[0])], r["x"][:, TXZ],
        payload=np.stack([r["s"], np.sqrt(r["w"])], 1), consts={"m": m, "tau": system.tau},
        loss=lambda r_, p, k: rowsolve.losses.wrapped(r_, k.m * p[1], k.tau), name="doppler"))
    r = d[bm]
    out.append(rowsolve.Term(
        lambda E, p, k: [p[1] * (E[0][I] - p[0])], r["x"][:, TXZ],
        payload=np.stack([r["s"], np.sqrt(r["w"])], 1), name="b-mode"))

    # Itoh pairs: payload (dt, dx, dz), target the wrapped difference
    r = by["itoh-vr"]
    assert (r["k"] == 0).all() and (r["nyquist"] == 0).all()
    out.append(rowsolve.Term(
        lambda E, p, k: [p[4] * (p[0] * E[0][VR] + p[1] * E[1][VR] + p[2] * E[2][VR] - p[3])],
        r["x"][:, TXZ], jet=[(0,), (1,), (2,)],
        payload=np.stack([r["c"][:, 0], r["c"][:, 1], r["c"][:, 2], r["s"], np.sqrt(r["w"])], 1),
        name="itoh"))

    def polar(E, p):
        sa, ca, ir = p[0], p[1], p[2]
        dr = lambda ch: sa * E[2][ch] + ca * E[3][ch]           # noqa: E731
        dth = lambda ch: ca * E[2][ch] - sa * E[3][ch]          # noqa: E731
        return dr, dth

    # physics: continuity + momentum (r, theta) at shared points
    rc, rr, rt = by["continuity-polar"], by["ns-polar-r"], by["ns-polar-theta"]
    assert np.array_equal(rc["x"], rr["x"]) and np.array_equal(rc["x"], rt["x"]), \
        "continuity and momentum share their collocation points"
    kq = int(np.unique(rc["k"]).item())
    q = _nodes(field, lo, hi, grid, rc["x"][:, TXZ].astype(np.float64), kq, seed=1)
    kk = max(kq, 1)

    def physics(E, p, k):
        val, dt, lap = E[0], E[1], lambda ch: E[4][ch] + E[5][ch]  # noqa: E731
        dr, dth = polar(E, p)
        vr, vt, ir = val[VR], val[VT], p[2]
        cont = Lh * (dr(VR) + vr * ir + dth(VT))
        momr = (Lh * (dt[VR] + vr * dr(VR) + vt * dth(VR) - vt * vt * ir + dr(P))
                - L2 * (lap(VR) - vr * ir * ir - 2.0 * ir * dth(VT)))
        momt = (Lh * (dt[VT] + vr * dr(VT) + vt * dth(VT) + vr * vt * ir + dth(P))
                - L2 * (lap(VT) - vt * ir * ir + 2.0 * ir * dth(VR)))
        return [k.wc * cont, k.wr * momr, k.wt * momt]

    out.append(rowsolve.Term(
        physics, q, jet=[(), (0,), (1,), (2,), (1, 1), (2, 2)], payload=_frame(q),
        consts={"wc": math.sqrt(_uniform(rc["w"], "continuity") / kk),
                "wr": math.sqrt(_uniform(rr["w"], "momentum r") / kk),
                "wt": math.sqrt(_uniform(rt["w"], "momentum theta") / kk)},
        name="physics"))

    # optical flow of I at its own points
    ro = by["optical-flow-polar"]
    ko = int(np.unique(ro["k"]).item())
    qo = _nodes(field, lo, hi, grid, ro["x"][:, TXZ].astype(np.float64), ko, seed=2)

    def oflow(E, p, k):
        dr, dth = polar(E, p)
        return [k.w * Lh * (E[1][I] + E[0][VR] * dr(I) + E[0][VT] * dth(I))]

    out.append(rowsolve.Term(
        oflow, qo, jet=[(), (0,), (1,), (2,)], payload=_frame(qo),
        consts={"w": math.sqrt(_uniform(ro["w"], "optical flow") / max(ko, 1))},
        name="optical-flow"))
    return out


class RowsolveFit:
    """A rowsolve Result read as cardiacrows reads a vkjet FitResult:
    world points (n, 4) -> (n, 5) channels (v_r, v_theta, 0, p, I)."""

    def __init__(self, system, result, seconds):
        self.system, self.field, self._r = system, system.field, result
        self.coef = result.coef.numpy()
        self.losses = list(result.losses)
        self.loss = float(result.loss)
        self.diagnostics = dict(result.diagnostics, seconds_total=seconds)

    def __call__(self, x_world):
        x = np.asarray(x_world, np.float64)
        F = np.zeros((len(x), 5), np.float32)
        F[:, CR_CH] = self._r(x[:, TXZ])
        return F

    @property
    def steps_used(self):
        return self.diagnostics["steps"]

    @property
    def trace(self):
        return self.diagnostics["pred_rel"]

    def as_fit(self):
        return dict(t0=self.field.t0)

    def close(self):
        pass


def solve_rowsolve(system, clip, steps=35, cg=12, gpu=0, every=1):
    """The system's terms on a rowsolve field, solved: Gauss-Newton with
    BPX (vkjet's floor 1e-2). A step line every `every` steps (and the
    first, and any rejected); returns the fit read as cardiacrows reads one."""
    t0 = time.time()
    field, lo, hi, grid = rowsolve_field(clip)
    ts = terms(system, field, lo, hi, grid)
    n = sum(t.n for t in ts)
    print(f"[field]     {field}  box t[{lo[0]:.4g},{hi[0]:.4g}] x[{lo[1]:.4g},{hi[1]:.4g}] "
          f"z[{lo[2]:.4g},{hi[2]:.4g}]; cells "
          + ", ".join(f"{1e3 * (b - a_) / g:.3g}" for a_, b, g in zip(lo, hi, grid)) + " (ms, mm, mm)")
    for t in ts:
        print(f"[term]      {t.name:<13} {t.n:>10,} samples  jet {t.jet}")
    print(f"[terms]     {n:,} samples in {len(ts)} terms   ({time.time() - t0:.0f}s)", flush=True)
    dev = gsvk.device(gpu)
    t1 = time.time()
    last = [t1, -1]                             # time and step of the last line

    def progress(info):
        now = time.time()
        s = info["step"]
        if s == 0 or (s + 1) % every == 0 or not info["accepted"]:
            n_ = s - last[1]
            print(f"[step]      {s + 1:4d}  loss {info['loss']:.6g}  "
                  f"{'ok ' if info['accepted'] else 'rej'}  mu {info['mu']:.2e}  "
                  f"rho {info['rho']:.3f}  ("
                  + ("setup + first step " if s == 0 else "")
                  + (f"{now - last[0]:.2f}s" if n_ == 1 else f"{(now - last[0]) / n_:.2f}s/step")
                  + ")", flush=True)
            last[:] = [now, s]

    res = rowsolve.solve(field, ts, rowsolve.GaussNewton(steps=steps, cg_iters=cg,
                                                         precond=rowsolve.BPX(floor=1e-2)),
                         device=dev, callback=progress)
    sec = time.time() - t1
    d = res.diagnostics
    print(f"[fit]       loss {res.loss:.6g}  steps {d['steps']} ({d['accepted']} accepted, "
          f"reason {d['reason']})  solve {sec:.1f}s (loop {d['seconds']:.1f}s)", flush=True)
    return RowsolveFit(system, res, sec)


def solve_vkjet(system, steps=35, cg=12, gpu=0):
    """The same system solved by vkjet: the reference."""
    t1 = time.time()
    res = system.fit(Solve(bpx=True, steps=steps, cg_iters=cg, gpu=gpu))
    sec = time.time() - t1
    print(f"[fit]       loss {res.loss:.6g}  steps {res.steps_used}  fit {sec:.1f}s", flush=True)
    res.diagnostics["seconds_total"] = sec
    return res


def evaluator(res, gpu=0):
    """An evaluator of world points (n, 4) -> (n, 5) for cardiacrows'
    diagnostics: the rowsolve fit itself, or a vkjet one on its coefficients
    (close it after use)."""
    return res._r if isinstance(res._r, RowsolveFit) else Evaluator(res.as_fit(), gpu=gpu)


def diagnose(clip, system, res, ev, out, frames=FRAMES, video=False):
    """The recipe's readings of a fit (a CardiacResult) through `ev`: scores,
    residual split, branch statistics; branch.png (and vectors.mp4 with its
    stills) under `out`. Returns the summary dict."""
    os.makedirs(out, exist_ok=True)
    d = system.doppler
    period = system.field.period
    split = residual_split(clip, None, d.w, d.coh_min, ev=ev, period=period)
    stats = branch_stats(clip, None, list(frames), d.coh_min, ev=ev, period=period)
    branch_panel(clip, None, list(frames), out_png=os.path.join(out, "branch.png"),
                 coh_min=d.coh_min, ev=ev, period=period)
    if video:
        vector_video(clip, dict(t0=system.field.t0), out=os.path.join(out, "vectors.mp4"),
                     stills=(15, 21), ev=ev)
    return dict(hash=system.hash, seconds=res.diagnostics["seconds_total"], loss=float(res.loss),
                losses=[float(v) for v in res.losses], scores=res.scores(), residual_split=split,
                branch_stats={str(f): v for f, v in stats.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("out")
    ap.add_argument("--solver", choices=("rowsolve", "vkjet"), default="rowsolve")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--cg", type=int, default=12)
    ap.add_argument("-k", type=int, default=2, help="quadrature nodes per cell of the physics rows")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    out = os.path.join(os.path.expanduser(a.out), a.solver)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    clip = Clip.load(a.clip)
    system = recipe(clip, k=a.k)
    print(system.summary())
    print(f"[system]    hash {system.hash[:16]}   ({time.time() - t0:.0f}s)", flush=True)
    if a.solver == "rowsolve":
        res = CardiacResult(solve_rowsolve(system, clip, a.steps, a.cg, a.gpu))
    else:
        res = solve_vkjet(system, a.steps, a.cg, a.gpu)
    np.save(os.path.join(out, "coef.npy"), res.coef)
    ev = evaluator(res, a.gpu)
    summary = diagnose(clip, system, res, ev, out, video=a.video)
    if ev is not res._r:
        ev.close()
    summary.update(solver=a.solver, steps=a.steps, cg=a.cg, k=a.k, gpu=a.gpu)
    with open(os.path.join(out, "summary.json"), "w") as f_:
        json.dump(summary, f_, indent=1, default=float)
    print("[scores]   ", {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in summary["scores"].items()})
    print("[split]    ", {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in summary["residual_split"].items()})
    for f, v in summary["branch_stats"].items():
        print(f"[branch]    f{f} " + "  ".join(f"{k} {v_:.4g}" for k, v_ in v.items()))
    print(f"[done]      {out}   ({time.time() - t0:.0f}s)")
    res.close()


if __name__ == "__main__":
    main()
