"""The recipe: which rows, at what mass, and the solve settings. Defaults are
the accepted in vivo recipe (three clips of one exam, 2026-09-15, judged on the
videos): wrapped Doppler rows with power weights, cross-frame Itoh pairs at a
constant mass, fixed physics rows quadratured over their cells (polar continuity and momentum at
0.3), cold BPX solve, fixed step budget. With the defaults the whole
experiment is ONE static row system: fit() writes it to rows.npz with its
content hash, and fit_file() reproduces the solve from that file alone.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np

from ._solver import (Context, Axes, ApplyForward, gather_fields_jet, fit_rows,
                      merge_row_sets, save_rows, load_rows, SLOT_VAL,
                      as_reporter)
from .frame import sector_colloc, polar_residuals
from .rows import (doppler_rows, itoh_rows, itoh_rows_grid, physics_ops, physics_rows, bmode_rows,
                   tissue_rows, wrap, system_hash)


@dataclass
class Recipe:
    # data rows
    coh_min: float = 0.5          # coherence mask
    weights: int = 2              # 0 unit, 1 phase-estimate inverse variance, 2 x p_blood mixture
    n_pack: int = 12              # packet size for the phase-estimate variance
    wrap: bool = True             # raw wrapped readings + modulus (unwrapping in the solve)
    tau: float = 0.10             # wrapped-Gaussian temperature, sigma = tau * m (constant)
    # Itoh pair rows
    itoh_graph: str = "knn"       # "knn": k nearest in (t, x, z); "grid": beam/range/frame neighbours
    itoh_k: int = 8
    itoh_t_mm: float = 0.3        # mm per frame in the neighbour metric (cross-frame pairs)
    itoh_max: float = 0.25        # pair filter, fraction of m
    itoh_w: float = 20.0          # Itoh mass (x total Doppler weight), CONSTANT: the file is the experiment
    itoh_w0: float = 20.0         # != itoh_w re-authors a geometric mass schedule w0 -> w over the steps
                                  # (a homotopy hidden in the row stream — kept only for comparison)
    itoh_zone: float = 0.0        # keep pairs only where max(|s_i|,|s_j|) > zone * vNyq (0 = all). RETRACTED as a
                                  # default: a reading of .2 vNyq can be any |v| in (vNyq, 3 vNyq)
    itoh_wmin: float = 0.1        # drop pairs with min(w_i, w_j) < wmin * median weight (0 = none)
    # physics rows (mass x total Doppler weight, over n_colloc points per draw)
    cont: float = 0.3
    mom: float = 0.3
    of: float = 0.0
    nu: float = 1e-3              # effective viscosity nu * Lh (flow5 convention)
    n_colloc: int = 200_000
    colloc_k: int = 2             # quadrature nodes per physics row, inside its own cell
                                  # (0 = a point row; a fixed point overfits)
    redraw: bool = False          # re-author the collocation set at every resample
    resample_every: int = 0       # steps between re-authoring (0 = one static row system);
                                  # needed only by redraw=True or a mass schedule
    tissue: float = 0.0           # > 0: STATIC-tissue rows (v = 0) at not-blood samples, weight tissue x (1 - p_blood)
    # image rows (only with of > 0)
    bmode_sub: int = 5
    bmode_weight: float = 1.0
    # solve
    base_grid: tuple = (9, 10, 1, 11)   # coarsest level (t, x, y, z); finest = base x 2^(n_stages-1)
    n_stages: int = 4
    cell_xz: float = 0.0          # > 0: FINEST spatial cell size in metres (overrides base_grid x/z)
    cell_t: float = 0.0           # > 0: finest time cell in seconds (overrides base_grid t)
    steps: int = 50               # step budget
    stop_rel: float = 0.0         # > 0: stop when mean(pred/L) over stop_window steps <= this (vkjet)
    stop_window: int = 5
    snapshots: tuple = ()         # steps at which to write coef_step<k>.npz (for convergence studies)
    cg_iters: int = 12
    t_pad_frames: float = 4.0
    period: float = 0.0           # > 0: fold time modulo this period (periodic phantom / phase-registered)
    seed: int = 0

    def to_json(self):
        return json.dumps(asdict(self), indent=1, default=list)


def fit(clip, recipe: Recipe = None, out=None, gpu=0, ctx=None, verbose=True, save="summary"):
    """Author the row system for `clip` under `recipe`, solve it with vkjet,
    score it, and (if `out`) write the SUMMARY: recipe.json, scores.json,
    trace.json — a few kB. save="full" also writes coef.npz (the fitted field,
    tens of MB) and system.npz (the row file, ~100 MB); both are reproducible
    from the clip and the recipe, so they are not kept by default and are
    never tracked. Returns a dict with the coefficients, box, grid and scores
    (pass it to the video/diagnostic functions instead of a directory)."""
    R = recipe or Recipe()
    # one reporter for the whole fit: the authoring lines below and vkjet's own
    # solver lines then land on the same column, as one block
    rep = as_reporter(verbose)
    t0 = time.time()
    m = clip.modulus; vN = clip.vNyq
    x, s, fi, mask = clip.samples(R.coh_min, period=R.period)
    _, ai_, ri_ = np.nonzero(mask)
    n = len(x)
    if R.weights:
        w, winfo = clip.phase_weights(mask, n_pack=R.n_pack, mixture=(R.weights >= 2),
                                      verbose=rep)
    else:
        w, winfo = np.ones(n, np.float32), {}
    n_w = float(w.sum())
    lo, hi = clip.box(R.t_pad_frames, period=R.period)
    Lh = float(max(hi[1] - lo[1], hi[3] - lo[3]))
    t_span = float(R.period) if R.period > 0 else clip.t_span
    if rep.on:
        near = np.mean(np.abs(s) > 0.8 * vN)
        rep.tag("clip", f"{clip.tag}: {n:,} Doppler rows (coh>{R.coh_min}); vNyq {vN:.3f}, "
                        f"targets rms {np.sqrt(np.mean(s.astype(float)**2)):.3f}, "
                        f"{100*near:.1f}% within 20% of vNyq; wrap={R.wrap} "
                        f"cont={R.cont:g} mom={R.mom:g} of={R.of:g}")

    # ---- data rows --------------------------------------------------------
    vrows, vops = doppler_rows(x, s, w, modulus=(m if R.wrap else 0.0))
    data_sets = [(vrows, vops)]
    if R.of > 0:
        brows, bops = bmode_rows(clip, float(clip.times[0]), t_span, float(hi[3]),
                                 sub=R.bmode_sub, weight=R.bmode_weight, period=R.period)
        data_sets.append((brows, bops))
        rep.tag("bmode", f"{len(brows):,} rows, weight {R.bmode_weight:g}")
    if R.tissue > 0:
        assert R.weights >= 2, "tissue rows need the blood/residual mixture (weights=2)"
        pb = winfo["p_blood"]; sel = pb < 0.5
        trows, tops = tissue_rows(x[sel], R.tissue * (1.0 - pb[sel]))
        data_sets.append((trows, tops))
        rep.tag("tissue", f"{int(sel.sum()):,} samples x 2 channels, mass {R.tissue:g} "
                          f"x (1 - p_blood) (total weight {float(trows['w'].sum()):,.0f})")
    irows = iops = None
    if R.wrap and R.itoh_graph == "grid":
        irows, iops = itoh_rows_grid(x, s, m, w, (fi, ai_, ri_), max_frac=R.itoh_max,
                                     mass=R.itoh_w, w_min=R.itoh_wmin, period=R.period,
                                     verbose=rep)
    elif R.wrap:
        irows, iops = itoh_rows(x, s, m, w, k=R.itoh_k, t_scale_mm=R.itoh_t_mm,
                                max_frac=R.itoh_max, mass=R.itoh_w, zone=R.itoh_zone,
                                w_min=R.itoh_wmin, verbose=rep)

    # ---- physics rows -----------------------------------------------------
    pops, pid = physics_ops(Lh, R.nu)
    masses = {"cont": R.cont, "momr": R.mom, "momt": R.mom, "of": R.of}
    tlo = np.array([0.0, lo[1], lo[2], lo[3]]); thi = np.array([t_span, hi[1], hi[2], hi[3]])
    _draw = [0]; _itoh = [R.itoh_w0 / R.itoh_w]
    any_phys = any(v > 0 for v in masses.values())
    _prows = [None]

    def phys(seed):
        P = sector_colloc(R.n_colloc, tlo, thi, clip.az.min(), clip.az.max(), 0.01,
                          float(hi[3]), seed=seed)
        return physics_rows(P, pid, masses, n_w, k=R.colloc_k)

    def rows_for(grid):
        _draw[0] += 1
        sets = list(data_sets)
        if irows is not None:
            ir = irows.copy(); ir["w"] *= np.float32(_itoh[0]); sets.append((ir, iops))
        if any_phys:
            if R.redraw or _prows[0] is None:
                _prows[0] = phys(_draw[0] if R.redraw else R.seed + 1)
            sets.append((_prows[0], pops))
        rows, ops = merge_row_sets(*sets)
        if _draw[0] <= 2 or _draw[0] % 5 == 0:
            rep.tag("rows", f"draw {_draw[0]}: {len(rows):,} rows"
                            + (f", itoh mass {R.itoh_w*_itoh[0]:.3g}x" if irows is not None else "")
                            + f"   ({time.time()-t0:.0f}s)")
        return rows, ops

    snaps = set(int(v) for v in R.snapshots)
    dynamic = R.redraw or (R.wrap and R.itoh_w0 != R.itoh_w)

    def cb(grid, step, opt):
        if dynamic and R.wrap:
            f = min(1.0, step / float(R.steps))
            _itoh[0] = (R.itoh_w0 / R.itoh_w) ** (1.0 - f)
        if step in snaps and out and save == "full":
            np.savez(os.path.join(out, f"coef_step{step}.npz"), coef=opt.get_coef(),
                     lo=lo, hi=hi, grid=np.asarray(grids[-1]), t0=float(clip.times[0]), frame=1,
                     loss=float(opt.last_loss if opt.last_loss is not None else np.nan))

    base = list(R.base_grid)
    if R.cell_xz > 0 or R.cell_t > 0:
        # world-unit resolution: the finest grid must have at least extent/cell cells per axis,
        # rounded UP to the dyadic ladder (base x 2^(n_stages-1)), so the cell is never coarser than asked
        f = 1 << (R.n_stages - 1)
        for ax, cell in ((0, R.cell_t), (1, R.cell_xz), (3, R.cell_xz)):
            if cell > 0:
                base[ax] = int(np.ceil((hi[ax] - lo[ax]) / cell / f))
    base = tuple(int(b) for b in base)
    grids = [tuple(g * (1 << k) if g > 1 else 1 for g in base) for k in range(R.n_stages)]
    cells = [(hi[k] - lo[k]) / grids[-1][k] for k in range(4)]
    rep.tag("grid", f"finest {grids[-1]}: cells {1e3*cells[0]:.1f} ms, "
                    f"{1e3*cells[1]:.2f} mm (x), {1e3*cells[3]:.2f} mm (z); "
                    f"{int(np.prod(grids[-1]))*5:,} coefficients")
    rep.tag("physics", f"{[(k, v) for k, v in masses.items() if v > 0]} x total weight "
                       f"{n_w:,.0f} over {R.n_colloc:,} points"
                       + (f", {R.colloc_k} quadrature nodes/cell" if R.colloc_k > 0
                          else ", point rows")
                       + (", redrawn" if R.redraw else ", fixed")
                       + f"; BPX cold, {R.steps} steps, cg {R.cg_iters}, tau {R.tau:g}"
                       + (f", Itoh mass {R.itoh_w0:g} -> {R.itoh_w:g}" if R.wrap else ""))
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "recipe.json"), "w") as f_:
            f_.write(R.to_json())
    own_ctx = ctx is None
    ctx = ctx or Context(device_index=int(gpu))
    dynamic = R.redraw or (R.wrap and R.itoh_w0 != R.itoh_w)
    if dynamic:
        rows_arg, ops_arg = rows_for, None
    else:
        rows_arg, ops_arg = rows_for(grids[-1])          # ONE static system = the experiment
        rep.tag("system", f"{len(rows_arg):,} rows, {ops_arg.n_ops} operators, "
                          f"hash {system_hash(rows_arg, ops_arg)[:16]}")
        if out and save == "full":
            save_rows(os.path.join(out, "system.npz"), rows_arg, ops_arg)
    res = fit_rows(rows_arg, ops_arg, lo=lo, hi=hi, base_grid=base, n_stages=R.n_stages,
                   steps=R.steps, cg_iters=R.cg_iters, dispatch=True, bpx=True,
                   resample_every=(R.resample_every if dynamic else 0),
                   tau=(R.tau if R.wrap else 0.0),
                   callback=(cb if (dynamic and R.wrap) or snaps else None), seed=R.seed,
                   stop_rel=R.stop_rel, stop_window=R.stop_window, ctx=ctx, verbose=rep)
    loss = float(res.stage_losses[-1])
    rep.tag("done", f"loss {loss:.6g} in {time.time()-t0:.0f}s")
    grid = grids[-1]
    result = dict(coef=res.coef, extents=np.asarray(res.extents), lo=lo, hi=hi,
                  grid=np.asarray(grid), t_span=t_span, t0=float(clip.times[0]),
                  taxis="full", T=t_span, frame=1, loss=loss)
    if out and save == "full":
        np.savez(os.path.join(out, "coef.npz"), **result)

    # ---- scores -----------------------------------------------------------
    axes = Axes(lo, hi, grid, periodic=(True, False, False, False))
    bases = axes.bases(); ext = tuple(b.primal_extent for b in bases)
    coef = res.coef.reshape(ext + (5,))
    af = ApplyForward(ctx, bases, 5)
    F = af.forward(axes.encode(x), coef)
    vr, vt = F[:, 0].astype(np.float64), F[:, 1].astype(np.float64)
    sd = s.astype(np.float64)
    e = wrap(vr - sd, m); k = np.round((vr - sd) / m)
    hiw = w > 0.5
    scores = dict(loss=loss, steps_used=int(res.diagnostics.get("steps_used", R.steps)),
                  floor=res.diagnostics.get("floor"),
                  resid_wrapped=float(np.sqrt(np.mean(e ** 2))),
                  resid_wrapped_blood=float(np.sqrt(np.mean(e[hiw] ** 2))),
                  resid_wrapped_weighted=float(np.sqrt(np.sum(w * e ** 2) / np.sum(w))),
                  branch_neg=float(np.mean(k == -1)), branch_pos=float(np.mean(k == 1)),
                  past_vnyq=float(np.mean(np.abs(vr) > vN)), max_vr=float(np.abs(vr).max()),
                  vt_rms=float(np.sqrt(np.mean(vt ** 2))), vt_max=float(np.abs(vt).max()),
                  seconds=time.time() - t0)
    P = sector_colloc(4000, tlo, thi, clip.az.min(), clip.az.max(), 0.01, float(hi[3]), seed=999)
    iw = [grid[k_] / (hi[k_] - lo[k_]) for k_ in range(4)]
    J = gather_fields_jet(bases, iw, axes.encode(P), coef.astype(np.float64))
    cont, momr, momt, of = polar_residuals(J, P, R.nu * Lh)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))   # noqa: E731
    scores.update(heldout_cont=rms(cont), heldout_momr=rms(momr), heldout_momt=rms(momt),
                  heldout_of=rms(of), p_max=float(np.abs(J[:, SLOT_VAL, 3]).max()))
    if rep.on:
        rep.tag("v_r", f"wrapped residual rms {scores['resid_wrapped']:.4f} (blood rows w>.5: "
                       f"{scores['resid_wrapped_blood']:.4f}, weighted "
                       f"{scores['resid_wrapped_weighted']:.4f}; targets "
                       f"{np.sqrt(np.mean(sd**2)):.4f}); branches k=-1 "
                       f"{100*scores['branch_neg']:.2f}% / +1 {100*scores['branch_pos']:.2f}%; "
                       f"rows past vNyq {100*scores['past_vnyq']:.2f}%; "
                       f"max |v_r| {scores['max_vr']:.3f}")
        rep.tag("v_theta", f"at the rows: rms {scores['vt_rms']:.4f}, max {scores['vt_max']:.4f}")
        rep.tag("heldout", f"rms: continuity {scores['heldout_cont']:.2f} 1/s, momentum r "
                           f"{scores['heldout_momr']:.2f} theta {scores['heldout_momt']:.2f} "
                           f"m/s^2, optical flow {scores['heldout_of']:.3f} 1/s; "
                           f"|p| max {scores['p_max']:.3f}")
    if out:
        with open(os.path.join(out, "scores.json"), "w") as f_:
            json.dump(scores, f_, indent=1)
        with open(os.path.join(out, "trace.json"), "w") as f_:
            json.dump(dict(pred_rel=[None if not np.isfinite(v) else float(v)
                                     for v in res.diagnostics.get("pred_rel", [])],
                           stage_losses=[float(v) for v in res.stage_losses]), f_)
    if own_ctx:
        ctx.destroy()
    result["scores"] = scores
    return result


def fit_file(system_path, lo, hi, recipe: Recipe = None, gpu=0, ctx=None, verbose=True):
    """Solve a saved row system (system.npz from fit) with the recipe's solve
    settings only — the rows ARE the experiment; nothing is re-authored."""
    R = recipe or Recipe()
    rows, ops = load_rows(system_path)
    base = list(R.base_grid)
    if R.cell_xz > 0 or R.cell_t > 0:
        f = 1 << (R.n_stages - 1)
        for ax, cell in ((0, R.cell_t), (1, R.cell_xz), (3, R.cell_xz)):
            if cell > 0:
                base[ax] = int(np.ceil((hi[ax] - lo[ax]) / cell / f))
    own_ctx = ctx is None
    ctx = ctx or Context(device_index=int(gpu))
    res = fit_rows(rows, ops, lo=lo, hi=hi, base_grid=tuple(int(b) for b in base), n_stages=R.n_stages,
                   steps=R.steps, cg_iters=R.cg_iters, dispatch=True, bpx=True,
                   tau=(R.tau if R.wrap else 0.0), seed=R.seed, ctx=ctx, verbose=verbose)
    if own_ctx:
        ctx.destroy()
    return res
