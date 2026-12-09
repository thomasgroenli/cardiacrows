"""ECHO LAB as source and destination: the clip and the flow domain read from
a saved workspace (an .echolab file and the files it references) or from a
live workspace dataset; the fitted velocity and pressure as ECHO LAB sources.

    dataset = Workspace('Study.echolab').dataset()  # the dataset with a CFI source
    cfi = dataset.read_cfi()                        # the CFI source, in memory
    clip = cfi.clip()
    domain, _ = dataset.read_domain('LV cavity', cfi)
    ...                                             # Recipe.build, rowsolve.solve
    velocity = velocity_source(solution, cfi, domain, label=..., processing=..., same_dataset=False)
    pressure = pressure_source(solution, cfi, domain, label=..., processing=..., same_dataset=False)
    echolab_data.write('fit.echo.h5', [velocity, pressure], dataset_name=...)

From a live workspace instead (echolab_app's service connection):
read_cfi(dataset) and read_domain(dataset, 'LV cavity', cfi), dataset a
workspace dataset handle.

The saved workspace (ECHO LAB docs/projects.md, app/projectFile.mjs) is
JSON, profile echolab.project/5. Each dataset references its file, an ECHO
Scientific Dataset (.echo.h5) by relative path, size and fingerprint, and any
attachment results; it holds its domains (annotations) itself. The files
are verified against their fingerprints before they are read. The domains
are taken as the app holds them once the workspace is open, so they are
sampled by the same function the live connection uses: a domain read from
the file is the one the app had when the workspace was saved.

Conventions (ECHO LAB docs/ultrasound.md, the polar geometry contract):
- A polar sample (r, θ) lies at the pose's origin + (r sin θ, r cos θ) in
  the probe's x/z, the pose's direction the identity. cardiacrows' grid has
  the sector's apex at its origin, so the domain moves by −origin and the
  published field keeps the CFI's own pose.
- arg(R1)·vNyq/π is the Doppler velocity toward the probe, cardiacrows'
  Clip.v_toward.
- The published velocity has components (x, z) in the probe basis, on the
  CFI's grid and clock, NaN with validity 0 outside the domain.
- The published pressure is in mmHg relative to its area-weighted mean over
  the domain's imaged part in each frame (the fit fixes pressure only up to
  a constant per frame), on the same grid, clock and validity.
- A source written on its own (a file, or a recording apart from the clip)
  names its input in its provenance; only one joining the CFI's dataset is
  declared derived from the CFI source (``same_dataset``).

Reading needs echolab_data and, for the domains, echolab_app with the full
echo-lab package (ECHO LAB's backend) importable. Live, the CFI comes
through one canonical snapshot, which the client deletes on exit.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clip import Clip
from .domain import Domain
from .grid import Polar

__all__ = ['Cfi', 'PA_PER_MMHG', 'RHO_BLOOD', 'Workspace', 'WorkspaceDataset', 'fingerprint', 'is_cfi',
           'pressure_as_vz', 'pressure_source', 'read_cfi', 'read_domain', 'velocity_source']

#: The client's largest snapshot.
MAX_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class Cfi:
    """A CFI source in memory: R0 and R1 as (time, radial, azimuth), its
    clock (s), sample centres (m, rad), vNyq (m/s), and its identity in the
    dataset (key, revision: the live source's revision, or the fingerprint
    of the saved file holding it) and geometry description."""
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
        raise ValueError('CFI source: a planar polar (radial, azimuth) grid in m and rad, its pose '
                         'unrotated, is required')


def _cfi(key: str, revision: str, description: dict, read, tag: str | None) -> Cfi:
    """A CFI source from its description; ``read(path)`` reads the array at
    ``path`` in the source's group."""
    geometry = description['geometry']
    _check_geometry(geometry)
    arrays = description['arrays']
    for name in ('r0', 'r1'):
        if arrays.get(name, {}).get('axes') != ['time', 'radial', 'azimuth']:
            raise ValueError(f'CFI source: {name} as (time, radial, azimuth), got {arrays.get(name)}')
    coords = geometry['coordinates']
    return Cfi(key=key, revision=revision,
               r0=np.asarray(read(arrays['r0']['path'])).astype(np.float64),
               r1=np.asarray(read(arrays['r1']['path'])),
               times=np.asarray(read(arrays['r1']['time']), np.float64),
               radial=np.asarray(read(coords['radial']), np.float64),
               azimuth=np.asarray(read(coords['azimuth']), np.float64),
               vNyq=float(description['calibration']['v_nyquist']), geometry=geometry,
               tag=tag or key)


def _choose_cfi(found: list[str], key: str | None) -> str:
    if key is None:
        if len(found) != 1:
            raise ValueError(f'read_cfi: {len(found)} CFI sources ({found}); name one with key=')
        return found[0]
    if key not in found:
        raise ValueError(f'read_cfi: {key!r} is not a CFI source; CFI sources: {found}')
    return key


def _curve_times(cfi: Cfi, dt: float) -> np.ndarray:
    """The contour's sample times: every ``dt`` s or less over the CFI's clock."""
    t0, t1 = float(cfi.times[0]), float(cfi.times[-1])
    return np.linspace(t0, t1, int(np.ceil((t1 - t0) / dt)) + 1)


def _domain(curve, T: np.ndarray, cfi: Cfi, name: str) -> Domain:
    """A Domain from ECHO LAB's sampled contour (a SampledDomainCurve at the
    times T): in the apex frame, times from the CFI's first frame."""
    P = np.asarray(curve.positions_m, np.float64)
    N = np.asarray(curve.normal_xz, np.float64)
    if not (np.asarray(curve.valid).all() and np.isfinite(P).all() and np.isfinite(N).all()):
        raise ValueError(f'read_domain: {name!r} is not defined over the whole clip')
    t0, t1 = float(cfi.times[0]), float(cfi.times[-1])
    return Domain(T - t0, P - cfi.origin, N, np.asarray(curve.weight) > 0, (0.0, t1 - t0))


def read_cfi(dataset, key: str | None = None, tag: str | None = None) -> Cfi:
    """A live dataset's CFI source (role ultrasound.cfi, lag-one correlation
    as complex R1; ``key`` when there are several), its R0, R1, clock, grid
    and calibration, read through one canonical snapshot."""
    live = {s['key']: s for s in dataset.sources.list()}
    with dataset.read_copy('cardiacrows input', max_bytes=MAX_BYTES) as copy:
        found = [s.description['label'] for s in copy.sources if is_cfi(s.description)]
        key = _choose_cfi(found, key)
        src = copy.sources[key]
        return _cfi(key, live[key]['revision'], src.description, lambda path: src.arrays[path][()], tag)


def read_domain(dataset, name: str, cfi: Cfi, *, dt: float = 0.004,
                points: int = 300) -> tuple[Domain, dict]:
    """A live dataset's domain ``name`` over the CFI's clock: its contour
    sampled by ECHO LAB every ``dt`` s (``points`` points, outward normals),
    so the linear motion between samples follows the annotation's own
    interpolation; in the apex frame, times from the CFI's first frame.
    Returns the Domain and its identity (id, annotation revision, sampling)."""
    found = [d for d in dataset.domains.list() if d.get('name') == name]
    if len(found) != 1:
        names = [d.get('name') for d in dataset.domains.list()]
        raise ValueError(f'read_domain: {len(found)} domains named {name!r}; domains: {names}')
    T = _curve_times(cfi, dt)
    curve = dataset.domains.get(found[0]['id']).sample_curve(T, points=points)
    domain = _domain(curve, T, cfi, name)
    return domain, dict(name=name, id=curve.domain_id, annotation_revision=curve.annotation_revision,
                        points=points, dt=dt)


#: The saved workspace's profile (ECHO LAB app/projectFile.mjs).
PROJECT_PROFILE = 'echolab.project/5'
#: A domain's time interpolation other than linear; linear is the default.
SHAPE_PRESERVING = 'shape-preserving-cubic-hermite/1'
_CHUNK = 4 * 1024 * 1024


def fingerprint(path) -> str:
    """ECHO LAB's identity of a referenced file, sha256-tree-4m-v1: SHA-256
    over the JSON [size, chunk digests], each the hex SHA-256 of a 4 MiB
    slice of the file (the last one partial)."""
    chunks = []
    with open(path, 'rb') as f:
        while block := f.read(_CHUNK):
            chunks.append(hashlib.sha256(block).hexdigest())
    tree = json.dumps([Path(path).stat().st_size, chunks], separators=(',', ':'))
    return 'sha256-tree-4m-v1:' + hashlib.sha256(tree.encode()).hexdigest()


def _relative(path: str) -> str:
    """A workspace's relative path, as the app accepts it: no empty, '.' or
    '..' parts, no backslash or colon."""
    if path and any(not p or p in ('.', '..') or re.search(r'[\\:\x00-\x1f]', p) for p in path.split('/')):
        raise ValueError(f'Workspace: invalid relative path {path!r}')
    return path


class Workspace:
    """A saved ECHO LAB workspace (Data → Workspace → Save): the .echolab
    document and the files it references, read without the app.

    A referenced file is looked for at its relative path from the workspace's
    folder, then by its name there and in each of ``locate`` (the app's
    Locate folder), and used only if its size and fingerprint match."""

    def __init__(self, path, locate=()):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.document = json.loads(data)
        if self.document.get('profile') != PROJECT_PROFILE:
            raise ValueError(f'Workspace: {self.path} is not an ECHO LAB workspace ({PROJECT_PROFILE}); '
                             f'profile {self.document.get("profile")!r}')
        #: The document's SHA-256: which save of the workspace was read.
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.locate = [Path(p) for p in locate]
        self._files = {}

    def __repr__(self):
        return f'Workspace({str(self.path)!r}, datasets={[d["name"] for d in self.document["datasets"]]})'

    @property
    def datasets(self) -> list[WorkspaceDataset]:
        return [WorkspaceDataset(self, entry) for entry in self.document['datasets']]

    def dataset(self, which: str | None = None) -> WorkspaceDataset:
        """The dataset with id or name ``which``; by default the one dataset
        with a CFI source."""
        if which is None:
            found = [d for d in self.datasets if d.cfi_keys()]
            if len(found) != 1:
                raise ValueError(f'Workspace: {len(found)} datasets with a CFI source '
                                 f'({[(d.id, d.name) for d in found]}); choose one')
            return found[0]
        found = [d for d in self.datasets if which in (d.id, d.name)]
        if len(found) != 1:
            raise ValueError(f'Workspace: {len(found)} datasets with id or name {which!r}; datasets: '
                             f'{[(d.id, d.name) for d in self.datasets]}')
        return found[0]

    def file(self, reference: dict) -> Path:
        """The file a dataset or result reference names, verified."""
        if reference['fingerprint'] in self._files:
            return self._files[reference['fingerprint']]
        name, relative = reference['filename'], _relative(reference.get('relativePath') or '')
        if '/' in name or '\\' in name:
            raise ValueError(f'Workspace: invalid file name {name!r}')
        candidates = ([self.path.parent / relative] if relative else []) + [
            folder / name for folder in [self.path.parent, *self.locate]]
        changed = []
        for path in dict.fromkeys(candidates):
            if not path.is_file():
                continue
            if path.stat().st_size == reference['size'] and fingerprint(path) == reference['fingerprint']:
                self._files[reference['fingerprint']] = path
                return path
            changed.append(str(path))
        raise FileNotFoundError(
            f"Workspace: {name} ({reference['fingerprint']}) is not found"
            + (f'; changed or different files: {changed}' if changed else '')
            + f"; looked in {[str(c.parent) for c in dict.fromkeys(candidates)]} (add a folder with locate=)")


class WorkspaceDataset:
    """A dataset in a saved workspace: its sources (its file's, and its
    attachment results' under their workspace keys) and its domains."""

    def __init__(self, workspace: Workspace, entry: dict):
        self.workspace, self.entry = workspace, entry
        self.id, self.name = entry['id'], entry['name']

    def __repr__(self):
        return f'WorkspaceDataset({self.id!r}, {self.name!r})'

    def descriptions(self) -> dict[str, tuple[dict, dict, str]]:
        """Each source's key → (its description, the reference of the file
        holding it, its key in that file): the dataset file's sources, then
        each attachment result's under its workspace key, which may replace
        one. Saved processing results (the app's own smoothing, masks) are
        not read: the sources are canonical, as a live read_copy gives them."""
        import echolab_data
        attachments = [r for r in self.entry.get('results') or [] if r.get('type') == 'attachment']
        found = {}
        for reference, keys in [(self.entry, None), *((r, r['keys']) for r in attachments)]:
            with echolab_data.open(self.workspace.file(reference)) as f:
                for inner, key in (keys or {k: k for k in f.sources}).items():
                    found[key] = (f.sources[inner].description, reference, inner)
        return found

    def cfi_keys(self) -> list[str]:
        return [key for key, (d, _, _) in self.descriptions().items() if is_cfi(d)]

    def read_cfi(self, key: str | None = None, tag: str | None = None) -> Cfi:
        """The dataset's CFI source (role ultrasound.cfi, lag-one correlation
        as complex R1; ``key`` when there are several): its R0, R1, clock,
        grid and calibration; its revision is its file's fingerprint."""
        import h5py
        sources = self.descriptions()
        key = _choose_cfi([k for k, (d, _, _) in sources.items() if is_cfi(d)], key)
        description, reference, inner = sources[key]
        with h5py.File(self.workspace.file(reference), 'r') as f:
            group = f['sources/' + inner]
            return _cfi(key, reference['fingerprint'], description, lambda p: group[p][()], tag)

    def domain_definitions(self) -> list[dict]:
        """The dataset's domains as the app holds them once the workspace is
        open (app/domainStore.mjs, restoreDatasetDocument): each stored under
        its persistent id, with its cardiac group and node ids, combinations
        referring to those ids, and linear time interpolation left implicit."""
        document = self.entry['domains']
        annotations = document['annotations']
        if (document.get('profile') != 'echo_lab.domains/1' or annotations.get('coordinates') != 'probe-xz-m'
                or annotations.get('timeUnit') != 's'):
            raise ValueError(f'{self}: domains in probe x/z metres and seconds are required')
        stored, ids = annotations['domains'], document['identities']
        if len(ids) != len(stored):
            raise ValueError(f'{self}: {len(ids)} domain identities for {len(stored)} domains')
        nodes, groups = document.get('persistentNodes'), document.get('persistentGroups')

        def persistent(reference):
            index, myocardium = re.fullmatch(r'domain-(\d+)(:myocardium)?', reference).groups()
            return ids[int(index)] + (myocardium or '')

        definitions = []
        for i, stored_domain in enumerate(stored):
            d = deepcopy(stored_domain)
            d['id'] = ids[i]
            if d.get('timeInterpolation') != SHAPE_PRESERVING:
                d.pop('timeInterpolation', None)
            if d.get('combination'):
                d['combination'] = {**d['combination'], 'a': persistent(d['combination']['a']),
                                    'b': persistent(d['combination']['b'])}
            if d.get('cardiac') and groups is not None:
                d['cardiac'] = {**d['cardiac'], 'group': groups[i]}
                d['nodeIds'] = list(nodes[i])
            definitions.append(d)
        return definitions

    def read_domain(self, name: str, cfi: Cfi, *, dt: float = 0.004,
                    points: int = 300) -> tuple[Domain, dict]:
        """The domain ``name`` over the CFI's clock, as the live read_domain
        gives it: its contour sampled by ECHO LAB's own function every ``dt``
        s (``points`` points, outward normals), in the apex frame, times from
        the CFI's first frame. Returns the Domain and its identity (id, the
        SHA-256 of the dataset's domain document, sampling)."""
        from echolab_app import sample_domain_curve
        definitions = self.domain_definitions()
        found = [d for d in definitions if d.get('name') == name]
        if len(found) != 1:
            raise ValueError(f'read_domain: {len(found)} domains named {name!r}; '
                             f'domains: {[d.get("name") for d in definitions]}')
        T = _curve_times(cfi, dt)
        curve = sample_domain_curve(found[0], T, points=points, definitions=definitions)
        domain = _domain(curve, T, cfi, name)
        text = json.dumps(self.entry['domains'], sort_keys=True, separators=(',', ':'), allow_nan=False)
        return domain, dict(name=name, id=found[0]['id'],
                            document_sha256=hashlib.sha256(text.encode()).hexdigest(),
                            points=points, dt=dt)


#: Blood's density (kg/m³): the fit's kinematic pressure p/ρ to Pa.
RHO_BLOOD = 1060.0
#: Pa per mmHg.
PA_PER_MMHG = 133.322387415


def _on_cfi(solution, cfi: Cfi, domain: Domain):
    """The solution's channels on the CFI's grid and clock, (time, radial,
    azimuth, channel); the samples inside the domain; the radius of each."""
    tt = cfi.times - cfi.times[0]
    values = solution.grid(tt, cfi.radial, cfi.azimuth)
    T, R, A = np.meshgrid(tt, cfi.radial, cfi.azimuth, indexing='ij')
    w = Polar.to_world(T.ravel(), R.ravel(), A.ravel())
    return values, domain.inside(w[:, 0], w[:, 1], w[:, 2]).reshape(T.shape), R


def _scalar_arrays(cfi: Cfi, data, valid):
    paths = cfi.geometry['coordinates']
    return {'data': data, 'validity': valid.astype(np.uint8), 'time': cfi.times.copy(),
            paths['radial']: cfi.radial.copy(), paths['azimuth']: cfi.azimuth.copy()}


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
    values, valid, _ = _on_cfi(solution, cfi, domain)
    data = np.where(valid[..., None], values[..., :2], np.nan).astype(np.float32)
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
    arrays = _scalar_arrays(cfi, data, valid)
    validate_source(description, arrays)
    return SourceInput(description, arrays)


def pressure_as_vz(pressure, cfi: Cfi, *, label: str, short_name: str = 'p as vz',
                   long_name: str = 'Row-system relative pressure as vz (1 m/s = 1 mmHg)'):
    """A display copy of a pressure_source for ECHO LAB's vector image, whose
    signed blue–red map and adjustable symmetric range the app gives only to
    vector fields: the vector (0, p) in the probe basis, so its axial
    component vz is the relative pressure and its lateral component is 0.
    The number in m/s is the pressure in mmHg (the app prints 100 cm/s for
    1 mmHg). Its quantity is pressure; its unit says m/s only because the
    app scales vector images from velocity units, as
    ``parameters['encoding']`` records. Its magnitude is |p|; arrows,
    particles and derivatives of this field mean nothing."""
    from echolab_data import SourceInput
    from echolab_data.echo_core import validate_source
    p = pressure.arrays['data']
    data = np.stack([np.where(np.isfinite(p), 0.0, np.nan), p], -1).astype(np.float32)
    d = pressure.description
    description = dict(
        label=label, short_name=short_name, long_name=long_name, type='vector_field',
        quantity='pressure', medium='blood', role='ultrasound.vector_flow',
        value_origin='derived', interpretation={'status': 'declared'},
        components=['x', 'z'], basis='probe', geometry=cfi.geometry,
        **({'derived_from': d['derived_from']} if 'derived_from' in d else {}),
        parameters={**d['parameters'],
                    'encoding': {'z_component': 'relative pressure, mmHg, written as m/s (1 m/s per mmHg)',
                                 'x_component': 0.0, 'display': 'the vector image, axial vz'}},
        arrays={'data': {'path': 'data', 'axes': ['time', 'radial', 'azimuth', 'component'],
                         'unit': 'm/s', 'time': 'time'},
                'validity': d['arrays']['validity']},
        masks=d['masks'])
    arrays = {**pressure.arrays, 'data': data}
    validate_source(description, arrays)
    return SourceInput(description, arrays)


def pressure_source(solution, cfi: Cfi, domain: Domain, *, label: str, processing: dict,
                    same_dataset: bool, short_name: str = 'Row fit p',
                    long_name: str = 'Row-system relative pressure'):
    """The fitted pressure on the CFI's grid and clock as an echolab_data
    SourceInput, in mmHg, NaN with validity 0 outside the domain.

    The fit's third channel is the kinematic pressure p/ρ (m²/s²), times
    RHO_BLOOD for Pa. Only its gradients enter the momentum rows, so it is
    fixed up to a constant in each frame: the published value is relative
    to its mean over the domain's imaged part in that frame, each sample
    weighted by its area (r, the polar cell's Jacobian). ``processing`` and
    ``same_dataset`` as velocity_source.

    The role is ECHO LAB's generic scalar image, imaging.scalar, the only
    non-ultrasound scalar role the app images: it draws it in gray, the
    clip's lowest pressure black and its highest white. The quantity
    (pressure) and unit (mmHg) carry the meaning."""
    from echolab_data import SourceInput
    from echolab_data.echo_core import validate_source
    values, valid, R = _on_cfi(solution, cfi, domain)
    p = values[..., 2].astype(np.float64) * RHO_BLOOD / PA_PER_MMHG
    w = np.where(valid, R, 0.0)
    total = w.sum(axis=(1, 2))
    mean = np.divide((p * w).sum(axis=(1, 2)), total, out=np.zeros_like(total), where=total > 0)
    data = np.where(valid, p - mean[:, None, None], np.nan).astype(np.float32)
    description = dict(
        label=label, short_name=short_name, long_name=long_name, type='scalar_field',
        quantity='pressure', medium='blood', role='imaging.scalar',
        value_origin='reconstructed', interpretation={'status': 'declared'}, geometry=cfi.geometry,
        **({'derived_from': [cfi.key]} if same_dataset else {}),
        parameters={'processing': processing,
                    'pressure': {'density_kg_per_m3': RHO_BLOOD,
                                 'reference': "per frame, the area-weighted mean over the domain's "
                                              'imaged part (validity 1)'}},
        arrays={'data': {'path': 'data', 'axes': ['time', 'radial', 'azimuth'],
                         'unit': 'mmHg', 'time': 'time'},
                'validity': {'path': 'validity', 'axes': ['time', 'radial', 'azimuth'],
                             'unit': '1', 'time': 'time'}},
        masks={'validity': {'path': 'validity', 'interpretation': 'binary'}})
    arrays = _scalar_arrays(cfi, data, valid)
    validate_source(description, arrays)
    return SourceInput(description, arrays)
