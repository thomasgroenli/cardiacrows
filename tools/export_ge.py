"""Export a GE recording into what cardiacrows needs.

Runs in the doppler_lib environment (it needs pysound/doppler_lib), NOT the
vkflow one — hence a separate script from the row authoring.

    FILE=/path/to/dicom TAG=name  <doppler_lib venv>/bin/python \
        examples/invivo_export.py

Writes $OUT (default ./data/<TAG>)/{data,ecg,bmode}.npz. No VFI: the tracking and
dealiasing outputs are external algorithms making decisions the objective
should make.
"""
import concurrent.futures as _cf
import os

import numpy as np


class _Serial:
    """clutter_lib hard-codes a ProcessPoolExecutor whose worker count it
    computes itself; this environment cannot spawn its forkserver. Same results,
    no library edit."""

    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, fn, *its): return list(map(fn, *its))
    def submit(self, fn, *a, **k):
        f = _cf.Future(); f.set_result(fn(*a, **k)); return f
    def shutdown(self, *a, **k): pass


_cf.ProcessPoolExecutor = _Serial

from copy import deepcopy                                    # noqa: E402
from pysound.data_loader import Data, DataType               # noqa: E402
from doppler_lib.processing import DopplerLib                # noqa: E402

FILE = os.environ["FILE"]
TAG = os.environ["TAG"]

OUT = os.environ.get("OUT", os.path.join(os.getcwd(), "data", TAG))
                     # doppler_lib venv, usually with a different cwd
os.makedirs(OUT, exist_ok=True)

IQ = Data(FILE, DataType.IQ)
geo = IQ.get_geo()
t = np.asarray(IQ.times)
print(f"{TAG}: IQ {IQ.data.shape} | {len(t)} frames @ "
      f"{1/np.diff(t).mean():.1f} Hz, span {t[-1]-t[0]:.3f}s")

# the sector's apex convention, verified rather than assumed
x1 = geo['R'] * np.sin(geo['AZ']); z1 = geo['R'] * np.cos(geo['AZ'])
res = max(np.abs(x1 - geo['X']).max(), np.abs(z1 - geo['Z']).max())
assert res < 1e-9, f"apex is NOT at the origin (residual {res:.2e})"
print(f"  sector {np.degrees(geo['az'][0]):+.1f}..{np.degrees(geo['az'][-1]):+.1f} deg, "
      f"r 0..{geo['r'][-1]*100:.1f} cm, vNyq {IQ.params['vNyq']} m/s")

CF = DopplerLib()
CF.setup['scan_convert'] = 'none'
CF.setup['post_process_setup'] = {'smoothing_type': 'box', 'sigma': [0, 3, 3, 3],
                                  'truespace': False, 'clip_num': 1.0}
CF.calc_color_flow(IQ)
rho1, rho0 = deepcopy(CF.rho1), deepcopy(CF.rho0)
np.savez_compressed(
    os.path.join(OUT, "data.npz"),
    rho1=np.asarray(rho1.data), rho0=np.asarray(rho0.data).real,
    times=t, az=np.asarray(geo['az']), r=np.asarray(geo['r']),
    X=np.asarray(geo['X']), Z=np.asarray(geo['Z']),
    vNyq=float(IQ.params['vNyq']), PRF=float(IQ.params['PRF']),
    c0=float(IQ.params['c0']))
print(f"  rho1/rho0 {np.asarray(rho1.data).shape}")

# ECG: not in any standard waveform group, it lives in the GE private MovieGroup
E = IQ.D.simplex_movie_dict['Trace'].trace_dict['Ecg']
ecg, et = np.asarray(E.data), np.asarray(E.times)
np.savez(os.path.join(OUT, "ecg.npz"), ecg=ecg, ecg_t=et, frame_t=t)
print(f"  ECG {ecg.shape} @ {1/np.diff(et).mean():.0f} Hz")

BM = Data(FILE, DataType.BMODE)
BM.scan_convert_GE(setup_in={})
gb = BM.get_geo()
np.savez_compressed(os.path.join(OUT, "bmode.npz"),
                    bmode=np.asarray(BM.data), times=np.asarray(BM.times),
                    X=np.asarray(gb["X"]), Z=np.asarray(gb["Z"]))
print(f"  B-mode {np.asarray(BM.data).shape}")
print(f"wrote {OUT}/")
