"""ECHO LAB as source and destination: the clip and the flow domain read from
a live workspace dataset, the fitted velocity written back to it as a source.
Nothing is stored in between.

    from echolab_app import connect
    dataset = connect('http://127.0.0.1:8765').workspace().datasets.get(dataset_id)
    cfi = read_cfi(dataset)                         # the CFI source, in memory
    clip = cfi.clip()
    domain, _ = read_domain(dataset, 'LV cavity', cfi)
    ...                                             # Recipe.build, rowsolve.solve
    source = velocity_source(solution, cfi, domain, label=..., processing=..., same_dataset=...)

Conventions (ECHO LAB docs/ultrasound.md, the polar geometry contract):
- A polar sample (r, θ) lies at the pose's origin + (r sin θ, r cos θ) in
  the probe's x/z, the pose's direction the identity. cardiacrows' grid has
  the sector's apex at its origin, so the domain moves by −origin and the
  published field keeps the CFI's own pose.
- arg(R1)·vNyq/π is the Doppler velocity toward the probe, cardiacrows'
  Clip.v_toward.
- The published velocity has components (x, z) in the probe basis, on the
  CFI's grid and clock, NaN with validity 0 outside the domain.
- ECHO LAB adds a Python source only to a dataset the browser reads itself;
  for a service-owned dataset the velocity is published as its own
  recording on the same clock, to overlay on the clip.

Reading needs echolab_app (and its echolab_data) importable; the CFI comes
through one canonical snapshot, which the client deletes on exit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clip import Clip
from .domain import Domain
from .grid import Polar

__all__ = ['Cfi', 'is_cfi', 'read_cfi', 'read_domain', 'velocity_source']

#: The client's largest snapshot.
MAX_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class Cfi:
    """A CFI source in memory: R0 and R1 as (time, radial, azimuth), its
    clock (s), sample centres (m, rad), vNyq (m/s), and its identity in the
    dataset (key, revision) and geometry description."""
    key: str
    revision: str
    r0: np.ndarray
    r1: np.ndarray
    times: np.ndarray
    radial: np.ndarray
    azimuth: np.ndarray
    vNyq: float
    geometry: dict
    tag: str = 'clip'

    @property
    def origin(self) -> np.ndarray:
        """The sector's apex in the probe's (x, z), m."""
        o = self.geometry['pose']['origin']
        return np.array([o[0], o[2]], np.float64)

    def clip(self) -> Clip:
        """cardiacrows' Clip: (frames, beams, ranges), times on the CFI's clock."""
        return Clip(self.tag, rho1=np.ascontiguousarray(self.r1.transpose(0, 2, 1)),
                    rho0=np.ascontiguousarray(self.r0.transpose(0, 2, 1)), times=self.times,
                    az=self.azimuth, r=self.radial, vNyq=self.vNyq)


def is_cfi(description: dict) -> bool:
    """A CFI source: role ultrasound.cfi, lag-one correlation as complex R1."""
    return (description.get('role') == 'ultrasound.cfi'
            and description.get('quantity') == 'lag_one_correlation'
            and description.get('representation') == 'complex_r1')


def _check_geometry(geometry: dict) -> None:
    pose = geometry.get('pose', {})
    if (geometry.get('type') != 'polar' or geometry.get('axes') != ['radial', 'azimuth']
            or geometry.get('unit') != 'm' or geometry.get('angle_unit') != 'rad'
            or not np.array_equal(pose.get('direction'), np.eye(3)) or pose.get('origin', [0, 1, 0])[1] != 0):
        raise ValueError('read_cfi: a planar polar (radial, azimuth) grid in m and rad, its pose '
                         'unrotated, is required')


def read_cfi(dataset, key: str | None = None, tag: str | None = None) -> Cfi:
    """The dataset's CFI source (role ultrasound.cfi, lag-one correlation as
    complex R1; ``key`` when there are several), its R0, R1, clock, grid and
    calibration, read through one canonical snapshot."""
    live = {s['key']: s for s in dataset.sources.list()}
    with dataset.read_copy('cardiacrows input', max_bytes=MAX_BYTES) as copy:
        found = [s.description['label'] for s in copy.sources if is_cfi(s.description)]
        if key is None:
            if len(found) != 1:
                raise ValueError(f'read_cfi: {len(found)} CFI sources ({found}); name one with key=')
            key = found[0]
        elif key not in found:
            raise ValueError(f'read_cfi: {key!r} is not a CFI source; CFI sources: {found}')
        src = copy.sources[key]
        d = src.description
        geometry = d['geometry']
        _check_geometry(geometry)
        arrays = d['arrays']
        for name in ('r0', 'r1'):
            if arrays.get(name, {}).get('axes') != ['time', 'radial', 'azimuth']:
                raise ValueError(f'read_cfi: {name} as (time, radial, azimuth), got {arrays.get(name)}')
        coords = geometry['coordinates']
        return Cfi(key=key, revision=live[key]['revision'],
                   r0=src.read(array='r0').astype(np.float64), r1=src.read(array='r1'),
                   times=np.asarray(src.arrays[arrays['r1']['time']][()], np.float64),
                   radial=np.asarray(src.arrays[coords['radial']][()], np.float64),
                   azimuth=np.asarray(src.arrays[coords['azimuth']][()], np.float64),
                   vNyq=float(d['calibration']['v_nyquist']), geometry=geometry,
                   tag=tag or key)


def read_domain(dataset, name: str, cfi: Cfi, *, dt: float = 0.004,
                points: int = 300) -> tuple[Domain, dict]:
    """The domain ``name`` over the CFI's clock: its contour sampled by ECHO
    LAB every ``dt`` s (``points`` points, outward normals), so the linear
    motion between samples follows the annotation's own interpolation; in
    the apex frame, times from the CFI's first frame. Returns the Domain and
    its identity (id, annotation revision, sampling)."""
    found = [d for d in dataset.domains.list() if d.get('name') == name]
    if len(found) != 1:
        names = [d.get('name') for d in dataset.domains.list()]
        raise ValueError(f'read_domain: {len(found)} domains named {name!r}; domains: {names}')
    t0, t1 = float(cfi.times[0]), float(cfi.times[-1])
    T = np.linspace(t0, t1, int(np.ceil((t1 - t0) / dt)) + 1)
    curve = dataset.domains.get(found[0]['id']).sample_curve(T, points=points)
    P = np.asarray(curve.positions_m, np.float64)
    N = np.asarray(curve.normal_xz, np.float64)
    if not (np.asarray(curve.valid).all() and np.isfinite(P).all() and np.isfinite(N).all()):
        raise ValueError(f'read_domain: {name!r} is not defined over the whole clip')
    domain = Domain(T - t0, P - cfi.origin, N, np.asarray(curve.weight) > 0, (0.0, t1 - t0))
    return domain, dict(name=name, id=curve.domain_id, annotation_revision=curve.annotation_revision,
                        points=points, dt=dt)


def velocity_source(solution, cfi: Cfi, domain: Domain, *, label: str, processing: dict,
                    same_dataset: bool, short_name: str = 'Row fit',
                    long_name: str = 'Row-system velocity fit'):
    """The fitted velocity on the CFI's grid and clock as an echolab_data
    SourceInput: components (x, z) in the probe basis (m/s), a vector flow
    reconstruction, NaN with validity 0 outside the domain. ``processing``
    is recorded as its provenance; ``same_dataset``: it joins the CFI's
    dataset and is declared derived from the CFI source (a separate
    recording names its input in ``processing`` instead)."""
    from echolab_data import SourceInput
    from echolab_data.echo_core import validate_source
    tt = cfi.times - cfi.times[0]
    v = solution.grid(tt, cfi.radial, cfi.azimuth)[..., :2]
    T, R, A = np.meshgrid(tt, cfi.radial, cfi.azimuth, indexing='ij')
    w = Polar.to_world(T.ravel(), R.ravel(), A.ravel())
    valid = domain.inside(w[:, 0], w[:, 1], w[:, 2]).reshape(T.shape)
    data = np.where(valid[..., None], v, np.nan).astype(np.float32)
    paths = cfi.geometry['coordinates']
    description = dict(
        label=label, short_name=short_name, long_name=long_name, type='vector_field',
        quantity='velocity', medium='blood', role='ultrasound.vector_flow',
        value_origin='reconstructed', interpretation={'status': 'declared'},
        components=['x', 'z'], basis='probe', geometry=cfi.geometry,
        **({'derived_from': [cfi.key]} if same_dataset else {}),
        parameters={'processing': processing},
        arrays={'data': {'path': 'data', 'axes': ['time', 'radial', 'azimuth', 'component'],
                         'unit': 'm/s', 'time': 'time'},
                'validity': {'path': 'validity', 'axes': ['time', 'radial', 'azimuth'],
                             'unit': '1', 'time': 'time'}},
        masks={'validity': {'path': 'validity', 'interpretation': 'binary'}})
    arrays = {'data': data, 'validity': valid.astype(np.uint8), 'time': cfi.times.copy(),
              paths['radial']: cfi.radial.copy(), paths['azimuth']: cfi.azimuth.copy()}
    validate_source(description, arrays)
    return SourceInput(description, arrays)
