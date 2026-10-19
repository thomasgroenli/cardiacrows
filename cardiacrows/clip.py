"""A clip: the scanner's lag-one autocorrelation estimates on the sector, plus
B-mode and ECG, as exported by tools/export_ge.py (data.npz, bmode.npz,
ecg.npz). Sign convention, verified against physiology: +angle(rho1) is flow
TOWARD the transducer, i.e. -z; the model's radial channel v_r is AWAY (+r),
so the Doppler target is s = -v_toward.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ._solver import as_reporter


def _two_gaussian_em(p, iters=60):
    """EM for a two-Gaussian mixture on a 1D sample: means from the 15th and
    70th percentiles, sigmas 3 and 6, shares 0.3 and 0.7, sigma floored at
    0.5 (a degenerate component must not collapse). Returns (mu, sigma,
    share, post), post[j] the last E-step's posterior of component j, each
    computed from the log-odds directly (1 - r would cancel to 0 below 1e-16).

    With two components the posterior is a logistic of the log-likelihood
    ratio, a quadratic in the sample, and the M-step needs three sums: one
    exp and a few passes over contiguous float64 vectors per iteration,
    instead of (n, 2) temporaries reduced along the strided axis (6x on 1.5M
    samples, posteriors equal to 2e-12). The sums are einsum, not `@`: a BLAS
    dot wakes OpenBLAS's threads for every call and leaves them spinning
    through the elementwise passes between (124 s of CPU for a 2 s fit on 64
    threads)."""
    p = np.asarray(p, np.float64)            # the sample may be float32; every sum is float64
    n = len(p)
    mu = np.array([np.percentile(p, 15), np.percentile(p, 70)])
    sg = np.array([3.0, 6.0]); pi = np.array([0.3, 0.7])
    S, S2 = p.sum(), np.einsum("i,i->", p, p)
    lo = np.empty(n); z = np.empty(n); r = np.empty(n); rp = np.empty(n)

    def logistic(sign, out):                 # 1 / (1 + exp(-sign * lo))
        np.multiply(lo, -sign, out=z)
        with np.errstate(over="ignore"):     # exp(+large) = inf: posterior 0, as it should be
            np.exp(z, out=z)
        np.add(z, 1.0, out=z)
        return np.reciprocal(z, out=out)

    for _ in range(iters):
        # lo = log(pi_1 N_1 / pi_0 N_0) = a + b p + c p^2
        c = -0.5 * (1 / sg[1] ** 2 - 1 / sg[0] ** 2)
        b = mu[1] / sg[1] ** 2 - mu[0] / sg[0] ** 2
        a = (np.log(pi[1] / sg[1]) - np.log(pi[0] / sg[0])
             - 0.5 * (mu[1] ** 2 / sg[1] ** 2 - mu[0] ** 2 / sg[0] ** 2))
        np.multiply(p, c, out=lo); lo += b; lo *= p; lo += a
        logistic(1.0, r)
        np.multiply(r, p, out=rp)
        n1, m1, q1 = r.sum(), rp.sum(), np.einsum("i,i->", rp, p)
        n0, m0, q0 = n - n1, S - m1, S2 - q1
        pi = np.array([n0, n1]) / n
        mu = np.array([m0 / n0, m1 / n1])
        sg = np.maximum(np.sqrt(np.maximum(np.array([q0 / n0, q1 / n1]) - mu ** 2, 0.0)), 0.5)
    return mu, sg, pi, (logistic(-1.0, np.empty(n)), r)


@dataclass
class Clip:
    tag: str
    rho1: np.ndarray          # (frames, beams, ranges) complex
    rho0: np.ndarray          # (frames, beams, ranges) power
    times: np.ndarray         # (frames,) s
    az: np.ndarray            # (beams,) rad, x = r sin az
    r: np.ndarray             # (ranges,) m, z = r cos az
    vNyq: float
    bmode: dict | None = field(default=None, repr=False)   # {"img", "times", "x", "z"}
    ecg: dict | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ io --
    @staticmethod
    def load(path, tag=None):
        """`path` is the export directory (data.npz [+ bmode.npz, ecg.npz])."""
        path = os.path.expanduser(path)
        d = np.load(os.path.join(path, "data.npz"))
        clip = Clip(tag or os.path.basename(path.rstrip("/")),
                    rho1=d["rho1"][:, 0, :, 0, :], rho0=d["rho0"][:, 0, :, 0, :],
                    times=np.asarray(d["times"], np.float64),
                    az=np.asarray(d["az"], np.float64), r=np.asarray(d["r"], np.float64),
                    vNyq=float(d["vNyq"]))
        bp = os.path.join(path, "bmode.npz")
        if os.path.exists(bp):
            b = np.load(bp)
            clip.bmode = dict(img=b["bmode"][:, 0, :, 0, :], times=np.asarray(b["times"]),
                              x=b["X"][:, 0, 0], z=b["Z"][0, 0, :])
        ep = os.path.join(path, "ecg.npz")
        if os.path.exists(ep):
            e = np.load(ep)
            clip.ecg = dict(ecg=e["ecg"], t=e["ecg_t"])
        return clip

    @staticmethod
    def from_dopplerlib(IQ, CF, BM=None, tag="clip"):
        """Build a Clip in memory from pysound/DopplerLib objects: `IQ` the
        IQ Data (geometry, times, vNyq), `CF` a DopplerLib after
        calc_color_flow with scan_convert 'none' (rho1/rho0 in beamspace),
        `BM` an optional scan-converted B-mode Data. Same content as
        tools/export_ge.py writes."""
        geo = IQ.get_geo()
        clip = Clip(tag, rho1=np.asarray(CF.rho1.data)[:, 0, :, 0, :],
                    rho0=np.asarray(CF.rho0.data).real[:, 0, :, 0, :],
                    times=np.asarray(IQ.times, np.float64),
                    az=np.asarray(geo["az"], np.float64), r=np.asarray(geo["r"], np.float64),
                    vNyq=float(IQ.params["vNyq"]))
        if BM is not None:
            gb = BM.get_geo()
            clip.bmode = dict(img=np.asarray(BM.data)[:, 0, :, 0, :], times=np.asarray(BM.times),
                              x=np.asarray(gb["X"])[:, 0, 0], z=np.asarray(gb["Z"])[0, 0, :])
        return clip

    # ------------------------------------------------------------ derived --
    @property
    def modulus(self):
        """The Doppler congruence modulus: readings live in (-vNyq, vNyq)."""
        return 2.0 * self.vNyq

    @property
    def v_toward(self):
        return np.angle(self.rho1) / np.pi * self.vNyq

    @property
    def coherence(self):
        return np.clip(np.abs(self.rho1) / np.maximum(self.rho0, 1e-30), 0.0, 1.0)

    @property
    def dt(self):
        return float(np.median(np.diff(self.times)))

    @property
    def t_span(self):
        return float(self.times[-1] - self.times[0])

    def positions(self):
        """(beams, ranges) Cartesian sample positions, apex at the origin."""
        A, R = np.meshgrid(self.az, self.r, indexing="ij")
        return R * np.sin(A), R * np.cos(A)

    def samples(self, coh_min=0.5, period=0.0):
        """Coherent samples as rows-to-be: x (n,4) = (t - t0, X, 0, Z), the
        Doppler target s = v_r (away +), the frame index, and the mask.
        period > 0 folds time modulo the period (a periodic phantom, or a
        clip registered to the cardiac phase): every cycle's samples land in
        one period and the periodic time axis wraps without padding."""
        mask = self.coherence > coh_min
        fi, ai, ri = np.nonzero(mask)
        X = self.r[ri] * np.sin(self.az[ai]); Z = self.r[ri] * np.cos(self.az[ai])
        t = self.times[fi] - self.times[0]
        if period > 0:
            t = np.mod(t, period)
        x = np.stack([t, X, np.zeros(len(fi)), Z], 1)
        s = -self.v_toward[mask]
        return x.astype(np.float32), s.astype(np.float32), fi, mask

    def box(self, t_pad_frames=4.0, period=0.0):
        """Fit box (lo, hi): the sector's bounding box in x/z, a thin singleton
        y, and the clip's time span padded so the periodic time axis wraps
        outside the data — or exactly one period when `period` > 0."""
        X, Z = self.positions()
        t_hi = float(period) if period > 0 else self.t_span + t_pad_frames * self.dt
        lo = np.array([0.0, X.min(), -5e-3, 0.0])
        hi = np.array([t_hi, X.max(), 5e-3, self.r.max()])
        return lo, hi

    # ---------------------------------------------------------- weights --
    def phase_weights(self, mask, n_pack=12, mixture=True, verbose=True):
        """Row weight = inverse variance of the lag-one phase estimate,

            var = (1 - rho^2) / (2 N rho^2),  rho = rho_s * SNR / (1 + SNR),

        SNR = rho0 / N0 with N0 the median power of the low-coherence samples
        (the noise floor), rho_s the median coherence of the high-SNR samples
        (blood's own spectral width), N the packet size — all from the clip.
        mixture=True multiplies by the posterior that the sample is blood at
        all, from a two-Gaussian EM fit on SNR in dB: the clutter filter's
        stopband residual (power ~ -3 dB, coherent, readings piled at +-vNyq)
        is a different signal with a biased reading, so its information is
        p x precision, not precision. Normalised to median 1."""
        rep = as_reporter(verbose)
        r0, coh = self.rho0, self.coherence
        N0 = float(np.median(r0[coh < 0.35]))
        snr = r0[mask] / N0
        rho_s = float(np.median(coh[mask & (r0 > 10 * N0)]))
        rho = rho_s * snr / (1.0 + snr)
        var = (1.0 - rho ** 2) / (2.0 * n_pack * rho ** 2)
        w = 1.0 / var
        info = dict(N0_dB=10 * np.log10(N0), rho_s=rho_s)
        if mixture:
            pdb = 10.0 * np.log10(np.maximum(snr, 1e-6))
            mu, sg, pi, post = _two_gaussian_em(pdb)
            hi_c = int(np.argmax(mu)); lo_c = 1 - hi_c    # blood = the high-SNR component
            p_blood = post[hi_c]
            w = w * p_blood
            info.update(mix_mu=mu, mix_sigma=sg, mix_share=pi, p_blood=p_blood)
            rep.tag("weights", f"mixture on SNR dB — residual "
                               f"N({mu[lo_c]:.1f}, {sg[lo_c]:.1f}) share {pi[lo_c]:.2f}; "
                               f"blood N({mu[hi_c]:.1f}, {sg[hi_c]:.1f}) share {pi[hi_c]:.2f}")
        w = (w / np.median(w)).astype(np.float32)
        if rep.on:
            s = -self.v_toward[mask]; near = np.abs(s) > 0.8 * self.vNyq
            rep.tag("weights", f"noise floor {info['N0_dB']:.1f} dB, blood coherence "
                               f"{rho_s:.2f}, N {n_pack}; p10/50/90 "
                               f"{np.percentile(w, 10):.3f}/{np.median(w):.3f}/"
                               f"{np.percentile(w, 90):.3f}; near-vNyq rows "
                               f"{np.median(w[near]):.3f} vs others {np.median(w[~near]):.3f}; "
                               f"total {w.sum():,.0f} of {len(w):,}")
        return w, info
