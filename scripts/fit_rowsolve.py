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
  residuals at the rows' points (they share their points: the recipe's
  quadrature nodes, k in every cell over the sector), each at sqrt(w);
- optical flow: I_t + v . grad I at its own quadrature's nodes, the same way.
The nodes are explicit rows (cardiacrows' Quadrature), so vkjet and rowsolve
read the same points.

What differs from vkjet, by design (so the losses are not comparable; the
judgement is the wrapped-back panel and the video, as always in vivo):
- the field is (t, x, z) with channels (v_r, v_theta, p, I): the singleton y
  and the unused channel are dropped;
- every axis is a clamped cubic B-spline (knot-vector boundaries, rowsolve
  DESIGN.md), where vkjet has periodic bases and clamps x, z on the host.
  Time is not padded: the pad only kept vkjet's periodic basis from tying the
  last frame to the first. The box is the data's span widened by 1e-3 of a
  finest cell at each end, because a knot vector is periodic: a sample at
  exactly the right end reads the left end's piece.

--solver vkjet fits the same system with vkjet, for the reference; both runs
are read by the same diagnostics. Writes OUT/<solver>/: summary.json,
branch.png, coef.npy and, with --video, vectors.mp4 and its stills.
"""
from __future__ import annotations

import argparse
import copy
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
from cardiacrows import Clip, CardiacField, CardiacSystem, Quadrature, Solve  # noqa: E402
from cardiacrows.system import CardiacResult                             # noqa: E402
from cardiacrows.diagnostics import (branch_stats, branch_panel, residual_split,  # noqa: E402
                                     Evaluator)
from cardiacrows.video import vector_video                               # noqa: E402

KV = gsvk.KnotVector
FRAMES = (20, 21, 22, 23)              # the notebook's branch frames
TXZ = [0, 1, 3]                        # cardiacrows' (t, x, y, z) -> the field's (t, x, z)
VR, VT, P, I = 0, 1, 2, 3              # the field's channels
CR_CH = [0, 1, 3, 4]                   # ... and where each sits in cardiacrows' five


#: The recipe (fit_invivo_cellquad.ipynb, cell 4) as every argument of its
#: builders, their defaults written out: `field` is CardiacField.from_clip's,
#: each family its add_* method's. recipe() takes exactly these keys, so a
#: setting is never left to a default unseen.
#: - The rowsolve field takes `field`'s cells and levels (cell_t, cell_xz,
#:   n_stages); it has no period and no time pad (t_pad_frames, base_grid:
#:   vkjet's field only).
#: - `at`: a Quadrature (k nodes in every cell of `field` over the sector) or
#:   explicit (n, 4) points. Continuity and momentum share their points
#:   (terms()): the same `at`.
RECIPE = {
    "field": dict(cell_xz=1.2e-3, cell_t=30e-3, base_grid=(9, 10, 1, 11), n_stages=4,
                  period=0.0, t_pad_frames=4.0),
    "doppler": dict(coh_min=0.5, weights="mixture", wrap=True, tau=0.10, n_pack=12),
    "itoh": dict(mass=20.0, graph="knn", k=8, t_mm=0.3, max_frac=0.25, w_min=0.1, zone=0.0),
    "continuity": dict(mass=0.3, at=Quadrature(k=2, seed=1)),
    "momentum": dict(mass=0.3, nu=1e-3, at=Quadrature(k=2, seed=1)),
    "optical_flow": dict(mass=1.0, image_weight=1.0, sub=5, at=Quadrature(k=2, seed=2)),
}


#: Families recipe() leaves out when their settings are None (continuity and
#: momentum only together: they share their points).
OPTIONAL = ("itoh", "continuity", "momentum", "optical_flow")


def recipe(clip, settings=RECIPE):
    """The row system of `settings`: RECIPE's keys, each with every argument
    RECIPE gives it (missing or unknown ones are an error), or None for a
    family in OPTIONAL to leave it out."""
    if set(settings) != set(RECIPE):
        raise ValueError(f"recipe: settings must be RECIPE's keys; unknown "
                         f"{sorted(set(settings) - set(RECIPE))}, missing {sorted(set(RECIPE) - set(settings))}")
    for name, want in RECIPE.items():
        got = settings[name]
        if got is None and name in OPTIONAL:
            continue
        if got is None or set(got) != set(want):
            raise ValueError(f"recipe: {name} needs exactly {sorted(want)}, got "
                             f"{sorted(got) if got is not None else None}")
    if (settings["continuity"] is None) != (settings["momentum"] is None):
        raise ValueError("recipe: continuity and momentum go together (they share their points)")
    s = copy.deepcopy(settings)
    system = CardiacSystem(CardiacField.from_clip(clip, **s["field"]))
    system.add_doppler(clip, **s["doppler"])
    if s["itoh"] is not None:
        system.add_itoh(clip, **s["itoh"])
    if s["continuity"] is not None:
        system.add_continuity(**s["continuity"])
        system.add_momentum(**s["momentum"])
    if s["optical_flow"] is not None:
        system.add_optical_flow(clip, **s["optical_flow"])
    system.recipe = s
    return system


def rowsolve_field(clip, levels, cell_t, cell_xz):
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


def _uniform(w, what):
    w = np.asarray(w, np.float64)
    assert np.all(w == w[0]), f"{what}: the recipe gives every row one weight"
    return float(w[0])


def terms(system, physics_factors=None):
    """The system's rows as rowsolve Terms, one per family present, each at
    its rows' points. The Doppler rows are required; B-mode, wall, Itoh,
    physics (continuity and momentum together) and optical flow are built
    where the system has their rows. `physics_factors` = (continuity,
    momentum): per-node factors on the physics rows' weights, in their order
    (the family's points), each of mean 1 to keep the family's mass; None:
    the rows' own (uniform) weights."""
    rows, ops = system.build(verbose=False)
    by = {name: rows[rows["op"] == i] for i, name in enumerate(ops.names)}
    known = {"data", "itoh-vr", "continuity-polar", "ns-polar-r", "ns-polar-theta", "optical-flow-polar"}
    assert set(by) <= known, f"rows of operators the recipe does not author: {set(by) - known}"
    empty = rows[:0]
    by = {name: by.get(name, empty) for name in known}
    Lh = system.field.Lh
    out = []

    # data rows: Doppler (covector on v_r, modulus m), B-mode (on I), and
    # linear velocity rows (a covector on (v_r, v_theta), no modulus: the wall's
    # no-penetration and no-slip rows)
    d = by["data"]
    c = d["c"][:, :5]
    dop = (c[:, 0] == 1) & (np.abs(c[:, 1:]).sum(1) == 0) & (d["nyquist"] > 0)
    bm = (c[:, 4] == 1) & (np.abs(c[:, :4]).sum(1) == 0) & (d["nyquist"] == 0)
    vel = ~bm & (np.abs(c[:, 2:]).sum(1) == 0) & (d["nyquist"] == 0)
    assert (dop | bm | vel).all() and (dop.astype(int) + bm + vel <= 1).all(), \
        "a data row the recipe does not author"
    assert (d["k"] == 0).all()
    r = d[dop]
    m = float(np.unique(r["nyquist"]).item())
    out.append(rowsolve.Term(
        lambda E, p, k: [p[1] * (E[0][VR] - p[0])], r["x"][:, TXZ],
        payload=np.stack([r["s"], np.sqrt(r["w"])], 1), consts={"m": m, "tau": system.tau},
        loss=lambda r_, p, k: rowsolve.losses.wrapped(r_, k.m * p[1], k.tau), name="doppler"))
    r = d[bm]
    if len(r):
        out.append(rowsolve.Term(
            lambda E, p, k: [p[1] * (E[0][I] - p[0])], r["x"][:, TXZ],
            payload=np.stack([r["s"], np.sqrt(r["w"])], 1), name="b-mode"))
    r = d[vel]
    if len(r):
        out.append(rowsolve.Term(
            lambda E, p, k: [p[3] * (p[0] * E[0][VR] + p[1] * E[0][VT] - p[2])], r["x"][:, TXZ],
            payload=np.stack([r["c"][:, 0], r["c"][:, 1], r["s"], np.sqrt(r["w"])], 1), name="wall"))

    # Itoh pairs: payload (dt, dx, dz), target the wrapped difference
    r = by["itoh-vr"]
    assert (r["k"] == 0).all() and (r["nyquist"] == 0).all()
    if len(r):
        out.append(rowsolve.Term(
            lambda E, p, k: [p[4] * (p[0] * E[0][VR] + p[1] * E[1][VR] + p[2] * E[2][VR] - p[3])],
            r["x"][:, TXZ], jet=[(0,), (1,), (2,)],
            payload=np.stack([r["c"][:, 0], r["c"][:, 1], r["c"][:, 2], r["s"], np.sqrt(r["w"])], 1),
            name="itoh"))

    def polar(E, p):
        sa, ca = p[0], p[1]
        dr = lambda ch: sa * E[2][ch] + ca * E[3][ch]           # noqa: E731
        dth = lambda ch: ca * E[2][ch] - sa * E[3][ch]          # noqa: E731
        return dr, dth

    # physics: continuity + momentum (r, theta) at shared points
    rc, rr, rt = by["continuity-polar"], by["ns-polar-r"], by["ns-polar-theta"]
    assert np.array_equal(rc["x"], rr["x"]) and np.array_equal(rc["x"], rt["x"]), \
        "continuity and momentum share their collocation points"
    if len(rc):
        out.append(_physics_term(system, rc, rr, rt, polar, physics_factors))

    # optical flow of I at its own points
    ro = by["optical-flow-polar"]
    if len(ro):
        assert (ro["k"] == 0).all(), "optical-flow rows are explicit points (cardiacrows' Quadrature)"
        qo = ro["x"][:, TXZ].astype(np.float64)

        def oflow(E, p, k):
            dr, dth = polar(E, p)
            return [k.w * Lh * (E[1][I] + E[0][VR] * dr(I) + E[0][VT] * dth(I))]

        out.append(rowsolve.Term(
            oflow, qo, jet=[(), (0,), (1,), (2,)], payload=_frame(qo),
            consts={"w": math.sqrt(_uniform(ro["w"], "optical flow"))},
            name="optical-flow"))
    return out


def _physics_term(system, rc, rr, rt, polar, factors=None):
    """Continuity and momentum (r, theta) as one term of three residuals at
    their shared points; `factors` (continuity, momentum) per node scale the
    rows' weights (they ride the payload)."""
    Lh = system.field.Lh
    L2 = system.family("momentum").nu * Lh ** 2
    assert (rc["k"] == 0).all() and (rr["k"] == 0).all() and (rt["k"] == 0).all(), \
        "physics rows are explicit points (cardiacrows' Quadrature)"
    q = rc["x"][:, TXZ].astype(np.float64)

    def physics(E, p, k):
        val, dt, lap = E[0], E[1], lambda ch: E[4][ch] + E[5][ch]  # noqa: E731
        dr, dth = polar(E, p)
        vr, vt, ir = val[VR], val[VT], p[2]
        cont = Lh * (dr(VR) + vr * ir + dth(VT))
        momr = (Lh * (dt[VR] + vr * dr(VR) + vt * dth(VR) - vt * vt * ir + dr(P))
                - L2 * (lap(VR) - vr * ir * ir - 2.0 * ir * dth(VT)))
        momt = (Lh * (dt[VT] + vr * dr(VT) + vt * dth(VT) + vr * vt * ir + dth(P))
                - L2 * (lap(VT) - vt * ir * ir + 2.0 * ir * dth(VR)))
        if factors is None:
            return [k.wc * cont, k.wr * momr, k.wt * momt]
        return [p[3] * cont, p[4] * momr, p[5] * momt]

    wc, wr, wt = (_uniform(rc["w"], "continuity"), _uniform(rr["w"], "momentum r"),
                  _uniform(rt["w"], "momentum theta"))
    if factors is None:
        return rowsolve.Term(
            physics, q, jet=[(), (0,), (1,), (2,), (1, 1), (2, 2)], payload=_frame(q),
            consts={"wc": math.sqrt(wc), "wr": math.sqrt(wr), "wt": math.sqrt(wt)}, name="physics")
    fc, fm = (np.asarray(f, np.float64) for f in factors)
    assert fc.shape == fm.shape == (len(q),), "one factor per physics node"
    pay = np.column_stack([_frame(q), np.sqrt(wc * fc), np.sqrt(wr * fm), np.sqrt(wt * fm)])
    return rowsolve.Term(physics, q, jet=[(), (0,), (1,), (2,), (1, 1), (2, 2)], payload=pay,
                         name="physics")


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


def solve_rowsolve(system, clip, steps=35, cg=12, gpu=0, every=1, precond=None):
    """The system's terms on a rowsolve field, solved: Gauss-Newton with
    `precond` (default BPX at vkjet's floor 1e-2; `rowsolve.Jacobi()` for
    rowsolve's floored Jacobi). A step line every `every` steps (and the
    first, and any rejected); returns the fit read as cardiacrows reads one."""
    if precond is None:
        precond = rowsolve.BPX(floor=1e-2)
    t0 = time.time()
    f = system.recipe["field"]
    if f["period"]:
        raise ValueError("solve_rowsolve: the rowsolve field has no period")
    field, lo, hi, grid = rowsolve_field(clip, f["n_stages"], f["cell_t"], f["cell_xz"])
    ts = terms(system)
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
                                                         precond=precond),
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
    ap.add_argument("-k", type=int, default=2, help="quadrature nodes in every sector cell (physics, optical flow)")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    out = os.path.join(os.path.expanduser(a.out), a.solver)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    clip = Clip.load(a.clip)
    settings = copy.deepcopy(RECIPE)
    for name in ("continuity", "momentum", "optical_flow"):
        settings[name]["at"] = Quadrature(k=a.k, seed=settings[name]["at"].seed)
    system = recipe(clip, settings)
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
    summary.update(solver=a.solver, steps=a.steps, cg=a.cg, k=a.k, gpu=a.gpu, recipe=system.recipe)
    with open(os.path.join(out, "summary.json"), "w") as f_:
        json.dump(summary, f_, indent=1,
                  default=lambda o: repr(o) if isinstance(o, Quadrature) else float(o))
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
