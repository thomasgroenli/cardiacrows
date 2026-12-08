"""A clip: the scanner's lag-one autocorrelation estimates on the sector, plus
B-mode and ECG, as exported by tools/export_ge.py (data.npz, bmode.npz,
ecg.npz). Sign convention, verified against physiology: +angle(rho1) is flow
TOWARD the transducer, i.e. -z; the Doppler reading s is the velocity along
the beam AWAY from the probe (+r), so s = -v_toward.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np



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

    def samples(self, coh_min=0.5):
        """The coherent samples (coherence > coh_min) in the scan's own grid:
        ``g`` (n, 3) = (t - t0, r, θ), the reading s (m/s, away from the
        probe), and the boolean mask over (frames, beams, ranges)."""
        mask = self.coherence > coh_min
        fi, ai, ri = np.nonzero(mask)
        g = np.stack([self.times[fi] - self.times[0], self.r[ri], self.az[ai]], 1)
        return g, (-self.v_toward[mask]).astype(np.float64), mask

    def censored(self, coh_min=0.5, snr_db=3.0):
        """The censored samples: no reading (coherence <= coh_min, the
        complement of samples(coh_min)) and power below snr_db over the
        noise floor, the samples a clutter filter leaves empty. ``g`` (n, 3)
        = (t - t0, r, θ) and the boolean mask over (frames, beams, ranges)."""
        mask = (self.coherence <= coh_min) & (self.rho0 < self.noise_floor * 10 ** (snr_db / 10))
        fi, ai, ri = np.nonzero(mask)
        return np.stack([self.times[fi] - self.times[0], self.r[ri], self.az[ai]], 1), mask

    @property
    def noise_floor(self):
        """N0: the median power of the low-coherence samples (coherence < 0.35)."""
        return float(np.median(self.rho0[self.coherence < 0.35]))

    @property
    def cell(self):
        """The scan cell (Δt, Δr, Δθ): frame interval, range and beam spacing."""
        return (self.dt, float(np.median(np.diff(self.r))), float(np.median(np.diff(self.az))))

    # ---------------------------------------------------------- weights --
    def quality(self, mask, n_pack=12):
        """Each masked sample's quality q in [0, 1] (docs: rowsolve
        ROWSYSTEM.md §4.3): the precision of the lag-one phase estimate
        relative to its limit at infinite SNR, times the posterior that the
        sample is blood,

            q = (var_inf / var) * p_blood,
            var = (1 - rho^2) / (2 N rho^2),  rho = rho_s * SNR / (1 + SNR),
            var_inf = (1 - rho_s^2) / (2 N rho_s^2).

        SNR = rho0 / N0 with N0 the noise floor (noise_floor), rho_s the
        median coherence of the high-SNR samples (blood's own spectral
        width), N the packet size; p_blood from a
        two-Gaussian EM fit on SNR in dB, blood the high-SNR component (the
        clutter filter's stopband residual is coherent, low-power and reads
        near ±vNyq: a different signal with a biased reading). q = 1 is as
        precise as this clip's blood can be, and certainly blood. Returns
        (q, info)."""
        r0, coh, N0 = self.rho0, self.coherence, self.noise_floor
        snr = r0[mask] / N0
        rho_s = float(np.median(coh[mask & (r0 > 10 * N0)]))
        rho = rho_s * snr / (1.0 + snr)
        var = (1.0 - rho ** 2) / (2.0 * n_pack * rho ** 2)
        var_inf = (1.0 - rho_s ** 2) / (2.0 * n_pack * rho_s ** 2)
        pdb = 10.0 * np.log10(np.maximum(snr, 1e-6))
        mu, sg, pi, post = _two_gaussian_em(pdb)
        hi_c = int(np.argmax(mu))                       # blood: the high-SNR component
        p_blood = post[hi_c]
        q = np.clip(var_inf / var, 0.0, 1.0) * p_blood
        info = dict(N0_dB=10 * np.log10(N0), rho_s=rho_s, mix_mu=mu, mix_sigma=sg, mix_share=pi)
        return q, info
