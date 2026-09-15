"""Row families on synthetic data (no GPU):
  1. Itoh rows are EXACT on a linear v_r field read through a wrap: for every
     kept pair, grad . delta equals the wrapped difference of the readings.
  2. Doppler rows carry the fixed covector on v_r and the modulus.
  3. Power weights separate a low-power +-vNyq residual from blood."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cardiacrows import Clip                                       # noqa: E402
from cardiacrows.rows import doppler_rows, itoh_rows, wrap         # noqa: E402
from cardiacrows.frame import CH_VR                                # noqa: E402


def synthetic_clip(n_frames=6, n_beams=40, n_ranges=60, seed=0, residual=True):
    rng = np.random.default_rng(seed)
    az = np.linspace(-0.4, 0.4, n_beams); r = np.linspace(0.02, 0.09, n_ranges)
    times = 0.03 * np.arange(n_frames); vN = 0.5
    A, R = np.meshgrid(az, r, indexing="ij"); X, Z = R * np.sin(A), R * np.cos(A)
    # a linear-in-space, steady v_r field that exceeds vNyq in the centre
    vr = 1.4 * (Z - 0.02) - 6.0 * X                                # up to ~1 m/s
    v_toward = -vr
    # coherence is |rho1| / rho0, so rho1 carries rho0 * coh * phase
    rho0 = np.full((n_frames,) + X.shape, 100.0) * np.exp(0.3 * rng.standard_normal((n_frames,) + X.shape))
    coh = np.full(X.shape, 0.75)                                    # blood
    phase = np.pi * v_toward / vN
    # a low-power coherent residual region reading +-vNyq
    res = (X > 0.03) if residual else np.zeros(X.shape, bool)
    rho0[:, res] = 0.8 * np.exp(0.2 * rng.standard_normal((n_frames, int(res.sum())))); coh[res] = 0.55
    phase[res] = np.pi * rng.choice([-0.97, 0.97], res.sum())
    noise = ~res & (np.abs(X) < 0.005) & (Z < 0.03)                 # a low-coherence, low-power patch
    coh[noise] *= 0.3; rho0[:, noise] = 1.0                          # = the noise floor
    rho1 = rho0 * coh[None] * np.exp(1j * phase)[None]
    return Clip("synthetic", rho1, rho0, times, az, r, vN), vr


def test_itoh_exact():
    clip, vr_true = synthetic_clip(residual=False)      # pairs into the residual are not blood
    x, s, fi, mask = clip.samples(0.5)
    m = clip.modulus
    rows, ops = itoh_rows(x, s, m, np.ones(len(x)), k=6, t_scale_mm=0.3, max_frac=0.25, verbose=False)
    g = np.array([0.0, -6.0, 0.0, 1.4])                             # d v_r / d(t, x, y, z)
    pred = rows["c"][:, 0] * g[0] + rows["c"][:, 1] * g[1] + rows["c"][:, 2] * g[3]
    err = np.abs(pred - rows["s"]).max()
    print(f"  Itoh rows: {len(rows):,} pairs, max |grad.delta - wrap(ds)| = {err:.2e} m/s")
    assert err < 1e-5


def test_doppler_rows():
    clip, _ = synthetic_clip()
    x, s, fi, mask = clip.samples(0.5)
    rows, ops = doppler_rows(x, s, np.ones(len(x)), modulus=clip.modulus)
    assert np.all(rows["c"][:, CH_VR] == 1.0) and np.all(rows["c"][:, 1:] == 0.0)
    assert np.all(rows["nyquist"] == np.float32(clip.modulus))
    assert np.all(np.abs(rows["s"]) <= clip.vNyq + 1e-6)
    print(f"  Doppler rows: {len(rows):,}, covector (1,0,..), m = {clip.modulus}")


def test_power_weights():
    clip, _ = synthetic_clip()
    x, s, fi, mask = clip.samples(0.5)
    w, info = clip.phase_weights(mask, n_pack=12, mixture=True, verbose=False)
    near = np.abs(s) > 0.8 * clip.vNyq
    ratio = np.median(w[~near]) / np.median(w[near])
    print(f"  weights: blood / residual median ratio {ratio:.1f}")
    assert ratio > 10


if __name__ == "__main__":
    test_itoh_exact(); test_doppler_rows(); test_power_weights()
    print("ROWS OK")
