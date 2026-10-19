"""Videos for judgement: the raw colour flow over B-mode (no model), and the
model's vectors over both. Red = toward the transducer (-z)."""
from __future__ import annotations

import os

import numpy as np

from .diagnostics import Evaluator, _as_fit
from .frame import to_cartesian


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    return plt, FFMpegWriter


def cfi_video(clip, out, coh_min=0.5, fps=8, stills=()):
    """Raw wrapped colour flow on the coherent samples over the time-matched B-mode."""
    plt, FFMpegWriter = _mpl()
    vN = clip.vNyq; vt = clip.v_toward; coh = clip.coherence
    X, Z = clip.positions(); B = clip.bmode
    fig, ax = plt.subplots(figsize=(8.5, 8), dpi=110); ax.set_facecolor("black")
    im = ax.imshow(B["img"][0].T, cmap="gray", vmin=0, vmax=255, origin="upper",
                   extent=[B["x"][0]*100, B["x"][-1]*100, B["z"][-1]*100, B["z"][0]*100],
                   aspect="equal", interpolation="bilinear")
    pc = ax.pcolormesh(X*100, Z*100, np.ma.masked_where(coh[0] < coh_min, vt[0]), cmap="bwr",
                       vmin=-vN, vmax=vN, shading="nearest", alpha=0.85)
    fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.02).set_label("raw colour flow, toward transducer (-z) [m/s]")
    ax.set_xlabel("x [cm]"); ax.set_ylabel("z [cm]")
    ax.set_xlim(B["x"][0]*100, B["x"][-1]*100); ax.set_ylim(B["z"][-1]*100, B["z"][0]*100)
    ttl = ax.set_title("")
    w = FFMpegWriter(fps=fps, bitrate=4000)
    with w.saving(fig, out, dpi=110):
        for f in range(len(clip.times)):
            g = int(np.argmin(np.abs(B["times"] - clip.times[f])))
            im.set_data(B["img"][g].T)
            pc.set_array(np.ma.masked_where(coh[f] < coh_min, vt[f]).ravel())
            ttl.set_text(f"{clip.tag}  raw colour flow (wrapped, no model)  f{f} "
                         f"t={clip.times[f]-clip.times[0]:.3f}s  B-mode f{g}  coh>{coh_min}")
            w.grab_frame()
            if f in stills:
                fig.savefig(out.replace(".mp4", f"_f{f:02d}.png"))
    plt.close(fig)
    return out


def vector_video(clip, fit_dir, out=None, scale=1.2, full=True, spacing=0.004, alpha=0.45,
                 coh_min=0.5, fps=8, stills=(), gpu=0, ev=None):
    """Model (u, w) arrows over the semi-transparent raw colour flow over the
    B-mode. full=True draws the whole sector (the model is a field); otherwise
    only where the raw data is coherent. scale = m/s per axis unit (cm).
    `fit_dir` is the dict returned by recipe.fit (preferred) or a directory
    holding coef.npz (save="full"); with a dict, pass `out`. `ev`, as in
    diagnostics: an evaluator of world points (n, 4) -> (n, 5) channels to
    use instead of one built from the fit (which then only supplies t0)."""
    plt, FFMpegWriter = _mpl()
    fit = _as_fit(fit_dir)
    own = ev is None
    ev = ev or Evaluator(fit, gpu=gpu)
    name = os.path.basename(fit_dir) if isinstance(fit_dir, (str, os.PathLike)) else clip.tag
    if out is None:
        assert isinstance(fit_dir, (str, os.PathLike)), "pass out= when the fit is given as a dict"
    vN = clip.vNyq; vt = clip.v_toward; coh = clip.coherence; mask = coh > coh_min
    Xd, Zd = clip.positions(); B = clip.bmode; az, r = clip.az, clip.r
    t_off = fit["t0"] if fit["t0"] is not None else float(clip.times[0])
    gx = np.arange(Xd.min(), Xd.max(), spacing); gz = np.arange(spacing, Zd.max(), spacing)
    GX, GZ = np.meshgrid(gx, gz, indexing="ij")
    ga, gr = np.arctan2(GX, GZ), np.hypot(GX, GZ)
    inside = (ga > az.min()) & (ga < az.max()) & (gr > r.min() + 0.005) & (gr < r.max())
    ai = np.clip(np.round((ga - az[0]) / (az[1] - az[0])).astype(int), 0, len(az) - 1)
    ri = np.clip(np.round((gr - r[0]) / (r[1] - r[0])).astype(int), 0, len(r) - 1)
    nf = len(clip.times)
    U = np.empty((nf,) + GX.shape); W = np.empty_like(U)
    for f in range(nf):
        pts = np.stack([np.full(GX.size, clip.times[f] - t_off), GX.ravel(), np.zeros(GX.size),
                        GZ.ravel()], 1)
        F = ev(pts)
        U[f], W[f] = to_cartesian(F[:, 0].reshape(GX.shape), F[:, 1].reshape(GX.shape), GX, GZ)
    if own:
        ev.close()
    dvec = np.stack([np.sin(ga), np.cos(ga)], -1)
    fig, ax = plt.subplots(figsize=(9, 8.4), dpi=110); ax.set_facecolor("black")
    im = ax.imshow(B["img"][0].T, cmap="gray", vmin=0, vmax=255, origin="upper",
                   extent=[B["x"][0]*100, B["x"][-1]*100, B["z"][-1]*100, B["z"][0]*100],
                   aspect="equal", interpolation="bilinear")
    pc = ax.pcolormesh(Xd*100, Zd*100, np.ma.masked_all(Xd.shape), cmap="bwr", vmin=-vN, vmax=vN,
                       shading="nearest", alpha=alpha)
    q = ax.quiver(GX[inside]*100, GZ[inside]*100, np.zeros(inside.sum()), np.zeros(inside.sum()),
                  color="white", scale=scale, scale_units="xy", angles="xy", width=0.0025,
                  headwidth=3.5, headlength=4)
    ax.quiverkey(q, 0.88, 0.06, 0.5, "0.5 m/s", labelpos="E", color="white", labelcolor="white",
                 coordinates="axes")
    fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.02).set_label("raw colour flow: toward transducer (-z) [m/s]")
    ax.set_xlim(B["x"][0]*100, B["x"][-1]*100); ax.set_ylim(B["z"][-1]*100, B["z"][0]*100)
    ax.set_xlabel("x [cm]"); ax.set_ylabel("z [cm]")
    ttl = ax.set_title("")
    out = out or os.path.join(fit_dir, "vectors_full.mp4" if full else "vectors.mp4")
    w = FFMpegWriter(fps=fps, bitrate=6000)
    with w.saving(fig, out, dpi=110):
        for f in range(nf):
            g = int(np.argmin(np.abs(B["times"] - clip.times[f])))
            im.set_data(B["img"][g].T)
            pc.set_array(np.ma.masked_where(~mask[f], vt[f]).ravel())
            show = inside if full else (inside & mask[f][ai, ri])
            q.set_UVC(np.where(show, U[f], np.nan)[inside], np.where(show, W[f], np.nan)[inside])
            sp = np.hypot(U[f], W[f])[show]; dv = dvec[show]
            along = np.abs(U[f][show]*dv[:, 0] + W[f][show]*dv[:, 1]) / np.maximum(sp, 1e-9)
            ttl.set_text(f"{clip.tag}  {name}  f{f}  t={clip.times[f]-clip.times[0]:.3f}s  "
                         f"B-mode f{g}\nmodel (u, w); |along beam|/|v| = {np.nanmean(along):.3f}; "
                         f"max |v| {np.nanmax(sp):.2f} m/s")
            w.grab_frame()
            if f in stills:
                fig.savefig(out.replace(".mp4", f"_f{f:02d}.png"))
    plt.close(fig)
    return out
