"""Physics-weighting experiments on an in vivo clip with an LV segmentation
(notebooks/physics_weighting.ipynb).

The system is Doppler, Itoh, continuity, momentum and the wall (no-penetration
and no-slip at the segmented endocardium, at its own speed), with no optical
flow; optionally censored Doppler rows. It is solved by rowsolve on gsvk
(fit_rowsolve.py). `Config` holds the knobs: the physics' masses, where it
acts (the cavity or the whole sector), how it is weighted per node (uniform,
by the local flow speed, or by the local data), the wall and censored rows,
and the solver budget. `Experiment.fit` solves one configuration; `region`,
`readouts`, `table`, `panel` and `losses` read the fits.

Readings (2026-11-12, docs in the notebook):
- the peak region: per chosen frame, the high-weight Doppler samples where a
  reference fit's |v_r| is in its top 2%. Selected on a fit, not on the
  readings, so the readings' noise does not choose them; the ratio is each
  fit's mean |v_r| there over the readings' mean |dealiased s| there;
- the cavity's largest |v_r| per frame and whether data support it (high-weight
  samples within 2 mm): a maximum without data is the field running away.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from dataclasses import dataclass

import h5py
import numpy as np
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_rowsolve as frs                                       # noqa: E402
import gsvk                                                      # noqa: E402
import rowsolve                                                  # noqa: E402
from gsvk import ops                                             # noqa: E402
from cardiacrows import CardiacField, Clip, Quadrature           # noqa: E402
from cardiacrows.frame import sector_quadrature                  # noqa: E402
from cardiacrows.wall import Wall                                # noqa: E402


# ----------------------------------------------------------------- the wall --
class Segmentation:
    """An LV cavity annotation (an echolab h5 file: per annotated time the
    curve's points (x, z) in metres in the probe frame, outward normals, and
    a weight that is 0 on the open valve). Between the annotated times the
    points move linearly (they keep their place along the curve); outside them
    the curve is held. The wall's velocity is the points' motion between
    annotated times (the file's own velocities are not used: mostly NaN)."""

    def __init__(self, path, clip, domain="LV cavity"):
        g = h5py.File(os.path.expanduser(path), "r")[domain]
        self.T = g["times_s"][:]
        self.P = g["positions_m"][:]
        self.N = g["normal_xz"][:]
        self.W = g["weight"][:].astype(bool)
        self.t0 = float(clip.times[0])
        self.clip = clip

    def at(self, t_abs):
        """Points, unit normals, velocity and the wall mask (False on the open
        valve) at absolute time t."""
        T = self.T
        t = float(np.clip(t_abs, T[0], T[-1]))
        k = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2))
        a = (t - T[k]) / (T[k + 1] - T[k])
        P = (1 - a) * self.P[k] + a * self.P[k + 1]
        N = (1 - a) * self.N[k] + a * self.N[k + 1]
        N = N / np.linalg.norm(N, axis=1, keepdims=True)
        V = (self.P[k + 1] - self.P[k]) / (T[k + 1] - T[k]) if T[0] <= t_abs <= T[-1] else np.zeros_like(P)
        M = self.W[k] if a < 0.5 else self.W[k + 1]
        return P, N, V, M

    def wall(self, step=0.008):
        """A cardiacrows Wall over the clip every `step` s: normal and
        tangential speeds of the moving endocardium, the open valve left out."""
        xs, ns, vn, vt = [], [], [], []
        for ta in np.arange(self.clip.times[0], self.clip.times[-1] + 1e-9, step):
            P, N, V, M = self.at(ta)
            T_ = np.stack([-N[:, 1], N[:, 0]], 1)
            xs.append(np.column_stack([np.full(len(P), ta - self.t0), P[:, 0], np.zeros(len(P)), P[:, 1]]))
            ns.append(np.where(M[:, None], N, 0.0))
            vn.append(np.sum(V * N, 1))
            vt.append(np.sum(V * T_, 1))
        return Wall.from_records(np.concatenate(xs), np.concatenate(ns), np.concatenate(vn),
                                 v_t=np.concatenate(vt))

    def inside(self, pts):
        """Field points (n, 3) = (t, x, z): inside the cavity at their time
        (the curve at 4 ms bins, closed across the valve)."""
        pts = np.asarray(pts, np.float64)
        out = np.zeros(len(pts), bool)
        b = np.round(pts[:, 0] / 0.004).astype(int)
        for bb in np.unique(b):
            i = np.where(b == bb)[0]
            out[i] = Path(self.at(bb * 0.004 + self.t0)[0]).contains_points(pts[i, 1:3])
        return out


# ------------------------------------------------------------------- knobs --
@dataclass
class Config:
    """One experiment. Masses are x the Doppler family's total weight."""
    name: str = "uniform"
    continuity: float = 0.3          # physics masses
    momentum: float = 0.3
    nu: float = 1e-3                 # viscosity (effective nu Lh)
    domain: str = "cavity"           # 'cavity' (physics inside the segmented LV) or 'everywhere'
    beyond_sector: bool = True       # cavity: also where the LV leaves the imaging sector (no data there)
    weighting: str = "uniform"       # per physics node: 'uniform', 'speed' or 'data'
    U0: float = 0.1                  # speed: weight x 1 / (U^2 + U0^2), U the local speed (m/s)
    momentum_power: int = 2          # speed: momentum x 1 / (U^2 + U0^2)^power (its convective part ~ U^2)
    D0: float | None = None          # data: weight x 1 / (1 + (D / D0)^q), D the Doppler weight in the node's cell
    data_power: float = 1.0          # data: q; D0 None = the median D over cells with data
    itoh: float = 20.0               # Itoh mass
    no_penetration: float = 1.0      # wall masses (0: off)
    no_slip: float = 1.0
    censored: float = 1.0            # weight of a censored Doppler row (0: off)
    v_cut: float = 0.27              # censored: |wrap(v_r)| < v_cut x vNyq (the clutter filter's gap)
    censor_snr_db: float = 3.0       # censored: masked samples in the cavity below this SNR
    steps: int = 400                 # Gauss-Newton steps and CG iterations a step: 35 x 12 stops far short
    cg: int = 60


@dataclass
class Result:
    cfg: Config
    coef: np.ndarray
    losses: list
    loss: float
    seconds: float
    terms: list


# -------------------------------------------------------------- experiment --
class Experiment:
    """A clip, its segmentation and a GPU; everything a fit and its readings
    need, computed once."""

    def __init__(self, clip_dir, segmentation, gpu=0):
        self.clip = clip = Clip.load(os.path.expanduser(clip_dir))
        self.seg = Segmentation(segmentation, clip)
        self.dev = gsvk.device(gpu)
        self.gpu = gpu
        self.wall = self.seg.wall()
        fs = frs.RECIPE["field"]
        cf = CardiacField.from_clip(clip, **fs)
        self.nodes = Quadrature(k=2, seed=1).points(cf)               # the imaging sector's
        self.cav_nodes = self.seg.inside(self.nodes[:, [0, 1, 3]])
        # the whole cavity, also beyond the sector: the same quadrature over the box, cut to the polygon
        box = sector_quadrature(cf.lo, cf.hi, cf.grid, cf.t_span,
                                (-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, 2e-3, float(np.hypot(cf.lo[1], cf.hi[3]))),
                                2, 1)
        self.cav_box = box[self.seg.inside(box[:, [0, 1, 3]])]
        self.field, self.lo, self.hi, self.grid = frs.rowsolve_field(clip, fs["n_stages"], fs["cell_t"],
                                                                     fs["cell_xz"])
        x, s, fi, mask = clip.samples(0.5)
        _, self.ai, self.ri = np.nonzero(mask)                      # each sample's beam and range
        w, _ = clip.phase_weights(mask, n_pack=12, mixture=True, verbose=False)
        self.P3, self.s, self.fi, self.w = x[:, frs.TXZ].astype(np.float64), s, fi, w
        self.hiw = w > 0.5
        self.m = clip.modulus
        self.tt = np.asarray(clip.times) - clip.times[0]
        coh, r0 = clip.coherence, clip.rho0
        self.N0 = float(np.median(r0[coh < 0.35]))
        # the clip's beam grid (the residual panels) and a 0.5 mm Cartesian grid over the box (the field
        # panels and the cavity's maxima, beyond the sector too)
        A, R = np.meshgrid(clip.az, clip.r, indexing="ij")
        self.BX, self.BZ = R * np.sin(A), R * np.cos(A)
        X, Z = clip.positions()
        self.CX, self.CZ = np.meshgrid(np.arange(X.min(), X.max(), 5e-4), np.arange(0.0, clip.r.max(), 5e-4),
                                       indexing="ij")
        rr, aa = np.hypot(self.CX, self.CZ), np.arctan2(self.CX, self.CZ)
        self.cwedge = (rr > float(clip.r[0])) & (rr < clip.r.max()) & (aa > clip.az.min()) & (aa < clip.az.max())
        self._cav_grid = {}
        print(f"{clip.tag}: {len(self.tt)} frames over {self.tt[-1]:.3f} s; vNyq {clip.vNyq:.3f} m/s; "
              f"{len(self.s):,} coherent samples; wall {int(self.wall.valid.sum()):,} records; "
              f"physics nodes {len(self.nodes):,} in the sector, {self.cav_nodes.sum():,} of them in the "
              f"cavity; {len(self.cav_box):,} in the whole cavity")

    # ---- the system
    def settings(self, cfg):
        s = copy.deepcopy(frs.RECIPE)
        s["optical_flow"] = None
        s["itoh"]["mass"] = cfg.itoh
        pts = self.physics_points(cfg)
        share = len(pts) / len(self.nodes)                          # the same weight a node as everywhere
        at = pts if cfg.domain == "cavity" else Quadrature(k=2, seed=1)
        s["continuity"].update(mass=cfg.continuity * share, at=at)
        s["momentum"].update(mass=cfg.momentum * share, nu=cfg.nu, at=at)
        return s

    def physics_points(self, cfg):
        if cfg.domain == "everywhere":
            return self.nodes
        if cfg.domain != "cavity":
            raise ValueError(f"domain: 'cavity' or 'everywhere', got {cfg.domain!r}")
        return self.cav_box if cfg.beyond_sector else self.nodes[self.cav_nodes]

    def factors(self, cfg, previous=None):
        """Per-node physics weight factors (continuity, momentum), mean 1, or
        None for uniform. 'speed' reads U from `previous` (a Result), else from
        a uniform 35 x 60 pass of the same configuration."""
        if cfg.weighting == "uniform":
            return None
        pts = self.physics_points(cfg)[:, frs.TXZ].astype(np.float64)
        if cfg.weighting == "speed":
            if previous is None:
                print("  speed weights: a uniform 35 x 60 pass for U", flush=True)
                previous = self.fit(Config(**{**cfg.__dict__, "weighting": "uniform", "steps": 35, "cg": 60}))
            F = self.evaluate(previous.coef, pts)
            g = 1.0 / (F[:, 0] ** 2 + F[:, 1] ** 2 + cfg.U0 ** 2)
            gm = g ** cfg.momentum_power
            return g / g.mean(), gm / gm.mean()
        if cfg.weighting == "data":
            h = (self.hi - self.lo) / np.array(self.grid)

            def cell(p):
                c = np.clip(((p - self.lo) / h).astype(int), 0, np.array(self.grid) - 1)
                return (c[:, 0] * self.grid[1] + c[:, 1]) * self.grid[2] + c[:, 2]
            D = np.bincount(cell(self.P3), weights=self.w, minlength=int(np.prod(self.grid)))
            Dn = D[cell(pts)]
            D0 = cfg.D0 if cfg.D0 is not None else float(np.median(D[D > 0]))
            g = 1.0 / (1.0 + (Dn / D0) ** cfg.data_power)
            return g / g.mean(), g / g.mean()
        raise ValueError(f"weighting: 'uniform', 'speed' or 'data', got {cfg.weighting!r}")

    def censored_term(self, cfg):
        """Masked samples in the cavity below the SNR: flow the clutter filter
        removed, |wrap(v_r)| < v_cut."""
        clip = self.clip
        coh, r0 = clip.coherence, clip.rho0
        fa, aa, ra = np.nonzero((coh <= 0.5) & (r0 / self.N0 < 10 ** (cfg.censor_snr_db / 10)))
        P = np.column_stack([clip.times[fa] - clip.times[0], clip.r[ra] * np.sin(clip.az[aa]),
                             clip.r[ra] * np.cos(clip.az[aa])])
        P = P[self.seg.inside(P)]
        sw = math.sqrt(cfg.censored)

        def censored(r, m, c):
            rr = ops.wrap(r, m)
            d = ops.max(ops.abs(rr) - c, 0.0 * rr)
            return 0.5 * d * d
        return rowsolve.Term(lambda E, p, k: [k.s * E[0][0]], P,
                             consts={"s": sw, "m": sw * self.m, "c": sw * cfg.v_cut * clip.vNyq},
                             loss=lambda r_, p, k: censored(r_, k.m, k.c), name="censored")

    def fit(self, cfg, previous=None, init=None):
        """Solve one configuration; `previous` feeds the speed weights, `init`
        starts from a Result's coefficients."""
        t0 = time.time()
        system = frs.recipe(self.clip, self.settings(cfg))
        if cfg.no_penetration > 0:
            system.add_no_penetration(self.wall, mass=cfg.no_penetration)
        if cfg.no_slip > 0:
            system.add_no_slip(self.wall, mass=cfg.no_slip)
        fac = self.factors(cfg, previous)
        ts = frs.terms(system, physics_factors=fac)
        if cfg.censored > 0:
            ts.append(self.censored_term(cfg))
        res = rowsolve.solve(self.field, ts, rowsolve.GaussNewton(steps=cfg.steps, cg_iters=cfg.cg,
                                                                  precond=rowsolve.BPX(floor=1e-2)),
                             device=self.dev, init=None if init is None else init.coef)
        out = Result(cfg, res.coef.numpy(), [float(v) for v in res.losses], float(res.loss),
                     time.time() - t0, [t.name for t in ts])
        print(f"  {cfg.name}: loss {out.loss:.6g} after {cfg.steps} x {cfg.cg}, {out.seconds:.0f} s", flush=True)
        return out

    # ---- reading the fits
    def evaluate(self, coef, pts):
        """The field (v_r, v_theta, p, I) at field points (n, 3) = (t, x, z)."""
        X = self.dev.tensor(np.ascontiguousarray(pts, np.float32))
        return ((X @ self.field.space) @ self.dev.tensor(np.ascontiguousarray(coef, np.float32))).numpy()

    def dealiased(self, ref):
        """The readings on a reference fit's branch."""
        vr = self.evaluate(ref.coef, self.P3)[:, 0]
        return self.s + np.round((vr - self.s) / self.m) * self.m

    def region(self, ref, frames, top=0.02):
        """The peak region in `frames`: the high-weight samples where `ref`'s
        |v_r| is in its top `top`; the readings dealiased on `ref`'s branch."""
        vr = np.abs(self.evaluate(ref.coef, self.P3)[:, 0])
        sd = self.dealiased(ref)
        sel = []
        for f in frames:
            idx = np.where(self.hiw & (self.fi == f))[0]
            sel.append(idx[vr[idx] >= np.percentile(vr[idx], 100 * (1 - top))])
        return dict(frames=list(frames), samples=sel, sd=sd,
                    readings=np.array([np.abs(sd[i]).mean() for i in sel]))

    def readouts(self, res, region):
        vr = np.abs(self.evaluate(res.coef, self.P3)[:, 0])
        fm = np.array([vr[i].mean() for i in region["samples"]])
        cav_max, unsupported, worst, beyond = [], 0, 0.0, 0.0
        for f in range(len(self.tt)):
            Gp, out = self._cavity_grid(f)
            v = np.abs(self.evaluate(res.coef, Gp)[:, 0])
            j = int(np.argmax(v))
            near = (self.hiw & (self.fi == f)
                    & (np.hypot(self.P3[:, 1] - Gp[j, 1], self.P3[:, 2] - Gp[j, 2]) < 2e-3)).sum()
            cav_max.append(float(v[j]))
            if near == 0:
                unsupported += 1
                worst = max(worst, float(v[j]))
            if out.any():
                beyond = max(beyond, float(v[out].max()))
        return dict(peak_ratio=float(np.mean(fm / region["readings"])), peak=fm,
                    cavity_max=np.array(cav_max), unsupported_frames=unsupported, worst_unsupported=worst,
                    beyond_sector_max=beyond)

    def _cavity_grid(self, f):
        """The Cartesian grid's points inside the cavity at frame f, and which
        of them lie outside the imaging sector (cached)."""
        if f not in self._cav_grid:
            Gp = np.column_stack([np.full(self.CX.size, self.tt[f]), self.CX.ravel(), self.CZ.ravel()])
            ins = self.seg.inside(Gp)
            self._cav_grid[f] = (Gp[ins], ~self.cwedge.ravel()[ins])
        return self._cav_grid[f]

    def table(self, results, region):
        """One line a fit: the peak ratio and per-frame peak, the cavity's
        maximum in the region's frames, and the frames whose cavity maximum has
        no data within 2 mm (the field running away) with the largest of them."""
        fr = region["frames"]
        print(f"{'':<28}{'peak ratio':>11}  " + "".join(f"{'f' + str(f):>7}" for f in fr)
              + f"  {'cavity max in those frames':<34}{'unsupported max':<28}{'beyond the sector':>18}")
        print(f"{'readings (dealiased)':<28}{'':>11}  " + "".join(f"{v:>7.3f}" for v in region["readings"]))
        for r in results:
            o = self.readouts(r, region)
            print(f"{r.cfg.name:<28}{o['peak_ratio']:>11.3f}  " + "".join(f"{v:>7.3f}" for v in o["peak"])
                  + "  " + " ".join(f"{o['cavity_max'][f]:.2f}" for f in fr).ljust(34)
                  + f"{o['unsupported_frames']:>6}/{len(self.tt)} frames, {o['worst_unsupported']:.2f} m/s"
                  + f"{o['beyond_sector_max']:>16.2f} m/s")

    def panel(self, results, frame, ref=None, vmax=None, cavity_only=True):
        """Per fit (columns): v_r, v_theta, and v_r less the readings dealiased
        on `ref`'s branch (default: each fit's own) at the frame; the
        segmented wall drawn, its open valve dashed, the imaging sector dotted.
        `cavity_only` blanks the field outside the cavity (with physics in the
        cavity alone, nothing holds it there); else the sector and the cavity
        are shown."""
        import matplotlib.pyplot as plt
        t = self.tt[frame]
        G = np.column_stack([np.full(self.CX.size, t), self.CX.ravel(), self.CZ.ravel()])
        sel = self.hiw & (self.fi == frame)
        ai, ri = self.ai[sel], self.ri[sel]
        P, N, V, M = self.seg.at(t + self.seg.t0)
        inside = self.seg.inside(G)
        show = inside if cavity_only else (inside | self.cwedge.ravel())
        az0, az1, r1 = self.clip.az.min(), self.clip.az.max(), self.clip.r.max()
        rim = np.linspace(az0, az1, 60)
        edge = (np.r_[0, r1 * np.sin(rim), 0], np.r_[0, r1 * np.cos(rim), 0])     # the sector's outline
        sd_ref = self.dealiased(ref) if ref is not None else None
        if vmax is None:
            vmax = 1.1 * float(np.percentile(np.abs((sd_ref if sd_ref is not None
                                                     else self.dealiased(results[0]))[sel]), 99.5))
        fig, ax = plt.subplots(3, len(results), figsize=(3.6 * len(results), 10.5), squeeze=False)
        for c, r in enumerate(results):
            F = self.evaluate(r.coef, G)
            F[~show, :2] = np.nan
            sd = sd_ref if sd_ref is not None else self.dealiased(r)
            vr_s = self.evaluate(r.coef, self.P3[sel])[:, 0]
            res = np.full(self.BX.shape, np.nan)
            res[ai, ri] = vr_s - sd[sel]
            imgs = [(self.CX, self.CZ, F[:, 0].reshape(self.CX.shape), vmax, "v_r [m/s]"),
                    (self.CX, self.CZ, F[:, 1].reshape(self.CX.shape), 0.5 * vmax, "v_theta [m/s]"),
                    (self.BX, self.BZ, res, 0.3, "v_r - Doppler (dealiased) [m/s]")]
            for k, (gx, gz, img, v, lab) in enumerate(imgs):
                a = ax[k, c]
                pc = a.pcolormesh(gx * 100, gz * 100, np.ma.masked_invalid(img), cmap="RdBu_r",
                                  vmin=-v, vmax=v, shading="nearest")
                a.plot(edge[0] * 100, edge[1] * 100, ":", color="0.5", lw=0.8)
                a.plot(np.r_[P[:, 0], P[:1, 0]] * 100, np.r_[P[:, 1], P[:1, 1]] * 100, "k-", lw=0.8)
                if (~M).any():
                    a.plot(P[~M, 0] * 100, P[~M, 1] * 100, "k--", lw=1.2)
                a.set_aspect("equal"); a.invert_yaxis(); a.set_xticks([]); a.set_yticks([])
                if k == 0:
                    a.set_title(r.cfg.name, fontsize=10)
                if k == 2:
                    rms = float(np.sqrt(np.nanmean(img ** 2)))
                    a.set_xlabel(f"rms {rms:.3f} m/s", fontsize=9)
                if c == len(results) - 1:
                    fig.colorbar(pc, ax=a, fraction=0.046, label=lab)
        fig.suptitle(f"{self.clip.tag}, frame {frame} (t = {t * 1e3:.0f} ms)")
        fig.tight_layout()
        return fig

    def losses(self, results):
        import matplotlib.pyplot as plt
        fig, a = plt.subplots(figsize=(7, 3.5))
        for r in results:
            a.semilogy(r.losses, label=r.cfg.name)
        a.set_xlabel("Gauss-Newton step"); a.set_ylabel("loss"); a.legend(fontsize=8)
        fig.tight_layout()
        return fig
