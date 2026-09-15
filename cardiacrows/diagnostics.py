"""Diagnostics that read a fit back at the clip's own samples. The wrapped-back
panel is the honest check of a branch decision: if the model wrapped back to
(-vNyq, vNyq) reproduces the raw colour pattern including the sharp wrap
boundary, the branch is right; if the model crosses zero where the raw wraps,
it is not — whatever a vector still looks like.
"""
from __future__ import annotations

import os

import numpy as np

from ._solver import Context, Axes, ApplyForward
from .rows import wrap


def load_fit(fit_dir):
    c = np.load(os.path.join(fit_dir, "coef.npz"))
    return dict(coef=c["coef"], lo=c["lo"], hi=c["hi"], grid=tuple(int(g) for g in c["grid"]),
                t0=float(c["t0"]) if "t0" in c else None,
                frame=int(c["frame"]) if "frame" in c.files else 1)


class Evaluator:
    """Forward evaluation of a fit at world points, (n, 5) channels."""

    def __init__(self, fit, ctx=None, gpu=0):
        self.fit = fit
        self.own = ctx is None
        self.ctx = ctx or Context(device_index=int(gpu))
        self.axes = Axes(fit["lo"], fit["hi"], fit["grid"], periodic=(True, False, False, False))
        self.bases = self.axes.bases()
        ext = tuple(b.primal_extent for b in self.bases)
        self.coef = fit["coef"].reshape(ext + (5,))
        self.af = ApplyForward(self.ctx, self.bases, 5)

    def __call__(self, x):
        return self.af.forward(self.axes.encode(np.asarray(x, np.float32)), self.coef)

    def close(self):
        if self.own:
            self.ctx.destroy()


def model_at_samples(clip, fit_dir, coh_min=0.5, ev=None):
    """(x, s, fi, mask, vr, vt) — the fit's v_r / v_theta at the coherent samples."""
    x, s, fi, mask = clip.samples(coh_min)
    own = ev is None
    ev = ev or Evaluator(load_fit(fit_dir))
    F = ev(x)
    if own:
        ev.close()
    return x, s, fi, mask, F[:, 0].astype(np.float64), F[:, 1].astype(np.float64)


def branch_stats(clip, fit_dir, frames, coh_min=0.5, ev=None):
    """Per frame: raw near-vNyq fraction, model branch fractions, wrapped residual."""
    x, s, fi, mask, vr, vt = model_at_samples(clip, fit_dir, coh_min, ev)
    m = clip.modulus
    e = vr - s; k = np.round(e / m); ew = wrap(e, m)
    out = {}
    for f in frames:
        sel = fi == f
        out[f] = dict(n=int(sel.sum()), raw_near=float(np.mean(np.abs(s[sel]) > 0.8 * clip.vNyq)),
                      k_neg=float(np.mean(k[sel] == -1)), k_pos=float(np.mean(k[sel] == 1)),
                      resid=float(np.sqrt(np.mean(ew[sel] ** 2))), max_vr=float(np.abs(vr[sel]).max()))
    return out


def branch_panel(clip, fit_dir, frames, out_png=None, coh_min=0.5, ev=None):
    """Raw (wrapped) / model v_r / model wrapped back, one column per frame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, s, fi, mask, vr, vt = model_at_samples(clip, fit_dir, coh_min, ev)
    m = clip.modulus; vN = clip.vNyq
    X, Z = clip.positions()
    fig, ax = plt.subplots(3, len(frames), figsize=(4.2 * len(frames), 11), dpi=100, squeeze=False)
    for j, f in enumerate(frames):
        sel = fi == f
        raw = np.full(X.shape, np.nan); mod = np.full(X.shape, np.nan)
        raw[mask[f]] = s[sel]; mod[mask[f]] = vr[sel]
        back = wrap(mod, m)
        k = np.round((mod - raw) / m)
        for i, (A, ttl, vm) in enumerate(((raw, "raw v_r (wrapped)", vN), (mod, "model v_r", 2 * vN),
                                         (back, "model wrapped back", vN))):
            a = ax[i, j]; a.set_facecolor("k")
            a.pcolormesh(X * 100, Z * 100, np.ma.masked_invalid(A), cmap="bwr", vmin=-vm, vmax=vm,
                         shading="nearest")
            a.set_aspect("equal"); a.invert_yaxis()
            extra = (f"  k!=0 {100*np.nanmean(k[mask[f]] != 0):.1f}%  max|v_r| {np.nanmax(np.abs(mod)):.2f}"
                     if i == 1 else "")
            a.set_title(f"f{f} {ttl}{extra}", fontsize=9)
    fig.tight_layout()
    out_png = out_png or os.path.join(fit_dir, f"branches_f{'_'.join(map(str, frames))}.png")
    fig.savefig(out_png); plt.close(fig)
    return out_png


def residual_split(clip, fit_dir, weights, coh_min=0.5, ev=None):
    """Wrapped residual on high-weight (blood) vs low-weight rows, and the
    model speed on the low-weight rows in the quietest frames (spurious flow)."""
    x, s, fi, mask, vr, vt = model_at_samples(clip, fit_dir, coh_min, ev)
    m = clip.modulus
    e = wrap(vr - s, m); hi = weights > 0.5; low = ~hi
    nf = len(clip.times)
    frac_low = np.bincount(fi, weights=low, minlength=nf) / np.maximum(np.bincount(fi, minlength=nf), 1)
    quiet = np.argsort(frac_low)[::-1][:6]; q = np.isin(fi, quiet)
    sp = np.hypot(vr, vt)
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))   # noqa: E731
    return dict(resid_all=rms(e), resid_blood=rms(e[hi]), resid_low=rms(e[low]),
                resid_weighted=float(np.sqrt(np.sum(weights * e ** 2) / np.sum(weights))),
                speed_low_quiet=rms(sp[low & q]), speed_low_quiet_p90=float(np.percentile(sp[low & q], 90)),
                speed_blood=rms(sp[hi]), quiet_frames=sorted(int(f) for f in quiet))
