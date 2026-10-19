"""The object API for cardiac colour flow: a CardiacField (the unknown, in the
acquisition frame), row families as objects, a CardiacSystem with add_*
methods, and a CardiacResult that evaluates, diagnoses and renders.

    field  = CardiacField.from_clip(clip, cell_xz=1e-3, cell_t=30e-3)
    system = CardiacSystem(field)
    system.add_doppler(clip, coh_min=0.5, weights="mixture", wrap=True, tau=0.10)
    system.add_itoh(clip, mass=20, graph="grid")
    system.add_continuity(mass=0.3, n_colloc=200_000, k=2)
    system.add_momentum(mass=0.3, nu=1e-3, n_colloc=200_000, k=2)
    print(system.summary())
    res = system.fit(Solve(steps=50, gpu=1))
    res.branch_panel([20, 21], out_png="branches.png"); res.video("vectors.mp4")

Masses are in the accepted convention: x the total Doppler weight, spread over
the family's collocation points. The system is static; its hash is the
experiment. The solve is a Solve (vkjet.system): steps, CG, BPX, stopping.
"""
from __future__ import annotations

import os

import numpy as np

from ._solver import Context, ApplyForward
from vkjet.system import Field, RowSystem, Solve, FitResult      # noqa: E402
from .clip import Clip
from .frame import sector_colloc, to_cartesian, polar_residuals
from .rows import (doppler_rows, itoh_rows, itoh_rows_grid, physics_ops, physics_rows,
                   bmode_rows, tissue_rows, wrap, system_hash)
from .wall import Wall, wall_image_rows, no_penetration_rows, no_slip_rows, noslip_irls_weights

__all__ = ["CardiacField", "CardiacSystem", "CardiacResult", "Solve", "Wall"]


class CardiacField(Field):
    """The unknown in the acquisition frame: channels v_r, v_theta, (unused), p, I
    on the clip's sector box. `period` > 0 folds time modulo the period."""

    def __init__(self, lo, hi, cell_xz=0.0, cell_t=0.0, base_grid=(9, 10, 1, 11), n_stages=4,
                 period=0.0, t0=0.0, sector=None):
        super().__init__(lo, hi, n_channels=5, base_grid=base_grid, n_stages=n_stages,
                         cell=(cell_t or None, cell_xz or None, None, cell_xz or None))
        self.period = float(period); self.t0 = float(t0)
        self.sector = sector                     # (az0, az1, r_min, r_max) for collocation
        self.t_span = float(period) if period > 0 else float(hi[0])

    @staticmethod
    def from_clip(clip: Clip, cell_xz=0.0, cell_t=0.0, base_grid=(9, 10, 1, 11), n_stages=4,
                  period=0.0, t_pad_frames=4.0):
        lo, hi = clip.box(t_pad_frames, period=period)
        f = CardiacField(lo, hi, cell_xz, cell_t, base_grid, n_stages, period=period,
                         t0=float(clip.times[0]), sector=(float(clip.az.min()), float(clip.az.max()),
                                                          0.01, float(hi[3])))
        f.t_span = float(period) if period > 0 else clip.t_span
        return f

    @property
    def Lh(self):
        return float(max(self.hi[1] - self.lo[1], self.hi[3] - self.lo[3]))


# ----------------------------------------------------------------- families --
class DopplerFamily:
    """Raw wrapped Doppler readings as rows on v_r: the REFERENCE family."""
    reference = True

    def __init__(self, clip, coh_min=0.5, weights="mixture", wrap=True, tau=0.10, n_pack=12, name="doppler"):
        self.clip = clip; self.coh_min = coh_min; self.weights = weights
        self.wrap = wrap; self.tau = float(tau) if wrap else 0.0; self.n_pack = n_pack; self.name = name
        self.x = self.s = self.fi = self.mask = self.w = self.p_blood = None

    def build(self, system):
        f = system.field
        self.x, self.s, self.fi, self.mask = self.clip.samples(self.coh_min, period=f.period)
        if self.weights in ("mixture", "variance"):
            self.w, info = self.clip.phase_weights(self.mask, n_pack=self.n_pack,
                                                   mixture=(self.weights == "mixture"), verbose=False)
            self.p_blood = info.get("p_blood")
        else:
            self.w = np.ones(len(self.x), np.float32)
        return doppler_rows(self.x, self.s, self.w, modulus=(self.clip.modulus if self.wrap else 0.0))

    def describe(self):
        return f"coh>{self.coh_min}, weights={self.weights}, wrap={self.wrap}, tau={self.tau:g}"


class ItohFamily:
    """Unwrapping as rows: Itoh pair rows on the Doppler family's samples."""

    def __init__(self, clip, mass=20.0, graph="grid", k=8, t_mm=0.3, max_frac=0.25, w_min=0.1,
                 zone=0.0, name="itoh"):
        self.clip = clip; self.mass = mass; self.graph = graph; self.k = k; self.t_mm = t_mm
        self.max_frac = max_frac; self.w_min = w_min; self.zone = zone; self.name = name

    def build(self, system):
        d = next(f for f in system.families if isinstance(f, DopplerFamily) and f.clip is self.clip)
        assert d.x is not None, "the Doppler family builds first"
        if self.graph == "grid":
            _, ai, ri = np.nonzero(d.mask)
            return itoh_rows_grid(d.x, d.s, self.clip.modulus, d.w, (d.fi, ai, ri), max_frac=self.max_frac,
                                  mass=self.mass, w_min=self.w_min, period=system.field.period, verbose=False)
        return itoh_rows(d.x, d.s, self.clip.modulus, d.w, k=self.k, t_scale_mm=self.t_mm,
                         max_frac=self.max_frac, mass=self.mass, zone=self.zone, w_min=self.w_min, verbose=False)

    def describe(self):
        return f"graph={self.graph}, mass={self.mass:g}, max_frac={self.max_frac:g}, w_min={self.w_min:g}"


class _PhysicsFamily:
    """One polar physics operator family at its own collocation draw."""
    key = None

    def __init__(self, mass, n_colloc=200_000, k=2, nu=1e-3, seed=1, name=None):
        self.mass = mass; self.n_colloc = n_colloc; self.k = int(k); self.nu = nu; self.seed = seed
        self.name = name or self.key

    def build(self, system):
        f = system.field
        ops, ids = physics_ops(f.Lh, self.nu)
        az0, az1, r_min, r_max = f.sector
        P = sector_colloc(self.n_colloc, np.array([0.0, f.lo[1], f.lo[2], f.lo[3]]),
                          np.array([f.t_span, f.hi[1], f.hi[2], f.hi[3]]), az0, az1, r_min, r_max, seed=self.seed)
        masses = {k: 0.0 for k in ids}
        for k in self.keys:
            masses[k] = self.mass
        return physics_rows(P, ids, masses, system.reference_weight, k=self.k), ops

    def describe(self):
        return (f"mass={self.mass:g} x Doppler weight over {self.n_colloc:,} points, "
                f"{self.k} quadrature node(s)/cell")


class ContinuityFamily(_PhysicsFamily):
    key = "continuity"; keys = ("cont",)


class MomentumFamily(_PhysicsFamily):
    key = "momentum"; keys = ("momr", "momt")

    def describe(self):
        return super().describe() + f", nu={self.nu:g} (effective nu Lh)"


class OpticalFlowFamily:
    """The B-mode as image rows on channel I plus optical-flow rows coupling I to the flow."""

    def __init__(self, clip, mass=0.05, image_weight=1.0, sub=5, n_colloc=200_000, k=2, seed=2,
                 name="optical-flow"):
        self.clip = clip; self.mass = mass; self.image_weight = image_weight; self.sub = sub
        self.n_colloc = n_colloc; self.k = int(k); self.seed = seed; self.name = name

    def build(self, system):
        f = system.field
        from vkjet.data import merge_row_sets
        brows, bops = bmode_rows(self.clip, f.t0, f.t_span, float(f.hi[3]), sub=self.sub,
                                 weight=self.image_weight, period=f.period)
        ops, ids = physics_ops(f.Lh, 1e-3)
        az0, az1, r_min, r_max = f.sector
        P = sector_colloc(self.n_colloc, np.array([0.0, f.lo[1], f.lo[2], f.lo[3]]),
                          np.array([f.t_span, f.hi[1], f.hi[2], f.hi[3]]), az0, az1, r_min, r_max, seed=self.seed)
        orows = physics_rows(P, ids, {"of": self.mass}, system.reference_weight, k=self.k)
        return merge_row_sets((brows, bops), (orows, ops))

    def describe(self):
        return f"image weight {self.image_weight:g} (sub {self.sub}), OF mass={self.mass:g}"


class TissueFamily:
    """Static-tissue rows (phantoms with a rigid wall): v = 0 at not-blood samples."""

    def __init__(self, clip, mass=10.0, name="tissue"):
        self.clip = clip; self.mass = mass; self.name = name

    def build(self, system):
        d = next(f for f in system.families if isinstance(f, DopplerFamily) and f.clip is self.clip)
        assert d.p_blood is not None, "tissue rows need the Doppler family's blood mixture"
        sel = d.p_blood < 0.5
        return tissue_rows(d.x[sel], self.mass * (1.0 - d.p_blood[sel]))

    def describe(self):
        return f"mass={self.mass:g} x (1 - p_blood)"


class WallImageFamily:
    """The wall as a FIELD: indicator rows on channel I (1 on the wall points,
    0 beyond `reach` for the skeleton form), sampled over the sector. Couples
    to the flow only through optical-flow rows (add_optical_flow with the
    B-mode off, or add_wall_flow)."""

    def __init__(self, wall: Wall, form="skeleton", reach=2e-3, weight=1.0, n_samples=200_000, seed=3,
                 name="wall-image"):
        self.wall = wall; self.form = form; self.reach = reach; self.weight = weight
        self.n_samples = n_samples; self.seed = seed; self.name = name

    def build(self, system):
        f = system.field
        az0, az1, r_min, r_max = f.sector
        P = sector_colloc(self.n_samples, np.array([0.0, f.lo[1], f.lo[2], f.lo[3]]),
                          np.array([f.t_span, f.hi[1], f.hi[2], f.hi[3]]), az0, az1, r_min, r_max, seed=self.seed)
        return wall_image_rows(self.wall, P, self.reach, form=self.form, weight=self.weight)

    def describe(self):
        return f"{self.form}, reach {self.reach * 1e3:g} mm, weight {self.weight:g}, {len(self.wall.x):,} wall points"


class WallFlowFamily(_PhysicsFamily):
    """Optical-flow rows alone (I_t + u . grad I = 0): the coupling of a wall
    image to the flow, without B-mode rows."""
    key = "wall-flow"; keys = ("of",)


class NoPenetrationFamily:
    """n . u = v_n at the wall points, mass x the reference weight."""

    def __init__(self, wall: Wall, mass=1.0, name="no-penetration"):
        self.wall = wall; self.mass = mass; self.name = name

    def build(self, system):
        n = int(self.wall.valid.sum())
        return no_penetration_rows(self.wall, self.mass * system.reference_weight / n)

    def describe(self):
        return f"mass={self.mass:g} x Doppler weight over {int(self.wall.valid.sum()):,} wall points"


class NoSlipFamily:
    """t . u = 0 at the wall points, mass x the reference weight, optionally
    IRLS-weighted per record by an own-fit tangential speed (`u_t`)."""

    def __init__(self, wall: Wall, mass=1.0, u_t=None, name="no-slip"):
        self.wall = wall; self.mass = mass; self.u_t = u_t; self.name = name

    def build(self, system):
        n = int(self.wall.valid.sum())
        w = np.full(n, self.mass * system.reference_weight / n, np.float32)
        if self.u_t is not None:
            k = noslip_irls_weights(np.asarray(self.u_t)[self.wall.valid])
            w = w * k / k.mean()
        return no_slip_rows(self.wall, w)

    def describe(self):
        return (f"mass={self.mass:g} x Doppler weight over {int(self.wall.valid.sum()):,} wall points"
                + (", IRLS from an own fit" if self.u_t is not None else ", uniform"))


# ------------------------------------------------------------------ system --
class CardiacSystem(RowSystem):
    def add_doppler(self, clip, **kw):
        return self.add(DopplerFamily(clip, **kw))

    def add_itoh(self, clip, **kw):
        return self.add(ItohFamily(clip, **kw))

    def add_continuity(self, mass=0.3, **kw):
        return self.add(ContinuityFamily(mass, **kw))

    def add_momentum(self, mass=0.3, **kw):
        return self.add(MomentumFamily(mass, **kw))

    def add_optical_flow(self, clip, mass=0.05, **kw):
        return self.add(OpticalFlowFamily(clip, mass, **kw))

    def add_tissue(self, clip, mass=10.0, **kw):
        return self.add(TissueFamily(clip, mass, **kw))

    def add_wall_image(self, wall, form="skeleton", **kw):
        return self.add(WallImageFamily(wall, form, **kw))

    def add_wall_flow(self, mass=0.15, **kw):
        return self.add(WallFlowFamily(mass, **kw))

    def add_no_penetration(self, wall, mass=1.0, **kw):
        return self.add(NoPenetrationFamily(wall, mass, **kw))

    def add_no_slip(self, wall, mass=1.0, u_t=None, **kw):
        return self.add(NoSlipFamily(wall, mass, u_t, **kw))

    def wall_tangential(self, result, wall):
        """A fit's tangential speed t . u at the wall points (for no-slip IRLS)."""
        F = result(wall.x)
        tr, tt = wall.frame_components(wall.tangents)
        return F[:, 0] * tr + F[:, 1] * tt

    @property
    def doppler(self):
        return next(f for f in self.families if isinstance(f, DopplerFamily))

    @property
    def hash(self):
        """The objective's content hash (rows.system_hash), computed once: a
        built system is static."""
        if getattr(self, "_hash", None) is None:
            self._hash = system_hash(self.rows, self.ops)
        return self._hash

    def fit(self, solve=None, init=None, ctx=None):
        r = super().fit(solve, init, ctx)
        return CardiacResult(r)


class CardiacResult:
    """A FitResult with the cardiac evaluation, diagnostics and videos."""

    def __init__(self, r: FitResult):
        self._r = r; self.system = r.system; self.field = r.field
        self.coef = r.coef; self.losses = r.losses; self.loss = r.loss; self.diagnostics = r.diagnostics
        self._scores = None

    def __call__(self, x_world):
        return self._r(x_world)

    def cartesian(self, t, x, z):
        """(u, w) at world points (t relative to the clip start, folded if periodic)."""
        t = np.asarray(t, np.float64); x = np.asarray(x, np.float64); z = np.asarray(z, np.float64)
        if self.field.period > 0:
            t = np.mod(t, self.field.period)
        F = self._r(np.stack([t, x, np.zeros_like(x), z], 1))
        return to_cartesian(F[:, 0], F[:, 1], x, z)

    def on_grid(self, frames=None):
        """(v_r, v_theta) on the clip's (beams, ranges) grid for the given frames
        (default all): two arrays (n_frames, beams, ranges)."""
        clip = self.system.doppler.clip
        X, Z = clip.positions()
        frames = range(len(clip.times)) if frames is None else list(frames)
        vr = np.empty((len(frames),) + X.shape); vt = np.empty_like(vr)
        for i, f in enumerate(frames):
            t = clip.times[f] - self.field.t0
            if self.field.period > 0:
                t = np.mod(t, self.field.period)
            F = self._r(np.stack([np.full(X.size, t), X.ravel(), np.zeros(X.size), Z.ravel()], 1))
            vr[i] = F[:, 0].reshape(X.shape); vt[i] = F[:, 1].reshape(X.shape)
        return vr, vt

    def as_fit(self):
        return self._r.as_fit()

    @property
    def steps_used(self):
        return self._r.steps_used

    @property
    def trace(self):
        return self._r.trace

    def scores(self):
        """The recipe's score block at the Doppler samples (cached)."""
        if self._scores is not None:
            return self._scores
        d = self.system.doppler; clip = d.clip; m = clip.modulus; vN = clip.vNyq
        F = self._r(d.x); vr, vt = F[:, 0].astype(np.float64), F[:, 1].astype(np.float64)
        sd = d.s.astype(np.float64); e = wrap(vr - sd, m); k = np.round((vr - sd) / m); hi = d.w > 0.5
        self._scores = dict(loss=self.loss, steps_used=self.steps_used,
                            resid_wrapped=float(np.sqrt(np.mean(e ** 2))),
                            resid_wrapped_blood=float(np.sqrt(np.mean(e[hi] ** 2))),
                            resid_wrapped_weighted=float(np.sqrt(np.sum(d.w * e ** 2) / np.sum(d.w))),
                            branch_neg=float(np.mean(k == -1)), branch_pos=float(np.mean(k == 1)),
                            past_vnyq=float(np.mean(np.abs(vr) > vN)), max_vr=float(np.abs(vr).max()),
                            vt_rms=float(np.sqrt(np.mean(vt ** 2))), vt_max=float(np.abs(vt).max()))
        return self._scores

    def branch_stats(self, frames):
        from .diagnostics import branch_stats
        d = self.system.doppler
        return branch_stats(d.clip, self.as_fit(), frames, d.coh_min, period=self.field.period)

    def branch_panel(self, frames, out_png):
        from .diagnostics import branch_panel
        d = self.system.doppler
        return branch_panel(d.clip, self.as_fit(), frames, out_png=out_png, coh_min=d.coh_min,
                            period=self.field.period)

    def residual_split(self):
        from .diagnostics import residual_split
        d = self.system.doppler
        return residual_split(d.clip, self.as_fit(), d.w, d.coh_min, period=self.field.period)

    def video(self, out, scale=1.2, full=True, stills=(), fps=8):
        from .video import vector_video
        d = self.system.doppler
        return vector_video(d.clip, self.as_fit(), out=out, scale=scale, full=full, stills=stills, fps=fps)

    def save_summary(self, out):
        self._r.save_summary(out)
        import json
        with open(os.path.join(out, "scores.json"), "w") as f_:
            json.dump(self.scores(), f_, indent=1)
        with open(os.path.join(out, "system.txt"), "w") as f_:
            f_.write(self.system.summary() + "\n")
        return out

    def close(self):
        self._r.close()
