"""The row-system builder (rowsolve docs/ROWSYSTEM.md §4): data and domain
in, a rowsolve.RowSystem out.

    space  = polar_space(t_range, r_range, theta_range, cells)
    colloc = from_boundary(domain, n)
    system = System(space)
    system.add_doppler(scale, clip, within=ranges)
    system.add_censored(scale, clip, domain, cut)
    system.add_physics(colloc, continuity=..., momentum=...)
    system.add_no_penetration(scale, domain)
    system.add_roughness(scale, wavelength, gauss_points(domain, ranges, cells))
    rows = system.row_system()            # or system.numpy(): its arrays

Every family is an integral over its own domain, measured in the grid's
coordinates, and its rows are quadrature points. Each row's weight is

    w = scale × q × Δμ

with scale the family's weight (the caller's), q ∈ [0, 1] the value's
quality (Doppler's from the clip; 1 elsewhere), and Δμ the unitless share
of the family's domain the row stands for, made unitless with the reference
scales L and T = L/U. Sampling a family more densely makes its integral more
accurate without changing its weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import gsvk
import rowsolve

from . import programs as prog
from .grid import Polar

__all__ = ['Collocation', 'System', 'from_boundary', 'gauss_points']


@dataclass(frozen=True)
class Collocation:
    """Points spread evenly in the grid's coordinates inside a domain.

    points : (n, 3) grid coordinates (t, ξ₁, ξ₂)
    volume : the domain's measure in the grid's coordinates (an estimate:
             the box's measure times the share of draws inside)
    """
    points: np.ndarray
    volume: float

    @property
    def n(self) -> int:
        return len(self.points)


def from_boundary(domain, n: int, grid=Polar, seed: int = 0, batch: int = 1 << 18) -> Collocation:
    """``n`` points spread evenly in the grid's coordinates inside the
    domain over its time span: drawn uniformly in the domain's bounding box
    in (t, ξ₁, ξ₂) and kept when inside, so each cell gets the same number
    on average. Random: a cell can receive none (about e^(−n/cells) of them)."""
    n = int(n)
    if n < 1:
        raise ValueError(f'from_boundary: n must be at least 1, got {n}')
    rng = np.random.default_rng(seed)
    t0, t1 = domain.t_range
    g = grid.to_grid(0.0, domain.positions[..., 0], domain.positions[..., 1]).reshape(-1, 3)
    lo = np.array([t0, g[:, 1].min(), g[:, 2].min()])
    hi = np.array([t1, g[:, 1].max(), g[:, 2].max()])
    kept, drawn, total = [], 0, 0
    while total < n:
        cand = lo + (hi - lo) * rng.random((batch, 3))
        w = grid.to_world(cand[:, 0], cand[:, 1], cand[:, 2])
        ok = domain.inside(w[:, 0], w[:, 1], w[:, 2])
        kept.append(cand[ok])
        drawn += batch
        total += int(ok.sum())
    pts = np.concatenate(kept)
    inside_share = len(pts) / drawn
    return Collocation(pts[:n], float(np.prod(hi - lo) * inside_share))


def gauss_points(domain, ranges, cells, grid=Polar) -> Collocation:
    """Two Gauss–Legendre points per axis in every cell of the uniform
    grid ``cells`` over ``ranges`` in (t, ξ₁, ξ₂), kept where they fall
    inside the domain: eight per cell, each standing for an eighth of the
    cell's measure. Every cell inside the domain is covered."""
    axes = []
    for (lo, hi), n in zip(ranges, cells):
        h = (float(hi) - float(lo)) / int(n)
        mid = float(lo) + h * (np.arange(int(n)) + 0.5)
        off = h / (2.0 * np.sqrt(3.0))
        axes.append(np.sort(np.r_[mid - off, mid + off]))
    pts = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    w = grid.to_world(pts[:, 0], pts[:, 1], pts[:, 2])
    pts = pts[domain.inside(w[:, 0], w[:, 1], w[:, 2])]
    cell = float(np.prod([(float(hi) - float(lo)) / int(n) for (lo, hi), n in zip(ranges, cells)]))
    return Collocation(pts, len(pts) * cell / 8.0)


class System:
    """The builder of one row system on ``space`` over ``grid``'s
    coordinates, with Cartesian channels (v_x, v_z, p). Add families, then
    take ``row_system()``."""

    n_ch = 3

    def __init__(self, space: gsvk.Space, grid=Polar):
        if space.ndim != 3:
            raise ValueError(f'System: a (t, ξ₁, ξ₂) space, got {space.ndim} axes')
        self.space, self.grid = space, grid
        self.terms: list[rowsolve.Term] = []
        #: The reference time scale T = L / U.
        self.T = prog.L / prog.U

    def _add(self, term: rowsolve.Term) -> rowsolve.Term:
        if any(t.name == term.name for t in self.terms):
            raise ValueError(f'System: a {term.name!r} term is already in the system')
        self.terms.append(term)
        return term

    # ---- the families ---------------------------------------------------------------------
    def add_doppler(self, scale: float, clip, coh_min: float = 0.5, tau: float = 0.10,
                    n_pack: int = 12, within=None) -> rowsolve.Term:
        """Wrapped Doppler rows at the clip's coherent samples (coherence >
        coh_min): (b·v − s)/U with the wrapped Gaussian of period 2 vNyq/U at
        temperature tau. q is the sample's quality (Clip.quality, over all
        the coherent samples); Δμ the scan cell's measure, Δt Δr Δθ, over
        L·T. ``within``, the space's ranges ((t0, t1), (ξ₁ lo, hi), (ξ₂ lo,
        hi)), keeps only the samples inside them: a sample outside the space
        says nothing about it."""
        g, s, mask = clip.samples(coh_min)
        q, _ = clip.quality(mask, n_pack=n_pack)
        if within is not None:
            keep = np.ones(len(g), bool)
            for ax, (lo, hi) in enumerate(within):
                keep &= (g[:, ax] >= lo) & (g[:, ax] <= hi)
            g, s, q = g[keep], s[keep], q[keep]
        dt, dr, dth = clip.cell
        dmu = dt * dr * dth / (prog.L * self.T)
        b = self.grid.beam(g[:, 2])
        consts = {'U': prog.U, 'm': clip.modulus / prog.U, 'tau': float(tau)}
        return self._add(rowsolve.Term('doppler', g, prog.DOPPLER, payload=np.column_stack([s, b]),
                                       loss=prog.WRAPPED, consts=consts,
                                       weight=(float(scale) * dmu * q)[:, None]))

    def add_censored(self, scale: float, clip, domain, cut: float, coh_min: float = 0.5,
                     snr_db: float = 3.0) -> rowsolve.Term:
        """Censored rows at the clip's censored samples inside the domain
        (Clip.censored: no reading, power below snr_db over the noise floor):
        the flow the clutter filter removed. The residual is (b·v)/U with
        the stopband loss: zero while the aliased velocity along the beam is
        within ``cut`` × vNyq of a multiple of 2 vNyq (``cut`` a fraction
        of vNyq, in [0, 1)). q = 1, there is no reading to be precise about;
        Δμ the scan cell's measure, as Doppler's. coh_min should be
        add_doppler's, so that no sample is both a reading and censored."""
        cut = float(cut)
        if not 0.0 <= cut < 1.0:
            raise ValueError(f'add_censored: cut is a fraction of vNyq in [0, 1), got {cut}')
        g, _ = clip.censored(coh_min, snr_db)
        w = self.grid.to_world(g[:, 0], g[:, 1], g[:, 2])
        g = g[domain.inside(w[:, 0], w[:, 1], w[:, 2])]
        dt, dr, dth = clip.cell
        dmu = dt * dr * dth / (prog.L * self.T)
        consts = {'U': prog.U, 'm': clip.modulus / prog.U, 'cut': cut}
        return self._add(rowsolve.Term('censored', g, prog.CENSORED, payload=self.grid.beam(g[:, 2]),
                                       loss=prog.STOPBAND, consts=consts,
                                       weight=float(scale) * dmu))

    def _physics_payload(self, colloc: Collocation) -> np.ndarray:
        return self.grid.factors(colloc.points[:, 1], colloc.points[:, 2])

    def _dmu(self, colloc: Collocation) -> float:
        """A collocation point's share of the domain: its grid measure over n,
        over L²·T (the measure of (t, r, θ) is s·m·rad)."""
        return colloc.volume / colloc.n / (prog.L * self.T)

    def add_physics(self, colloc: Collocation, continuity: float,
                    momentum: float) -> rowsolve.Term:
        """Continuity and both momentum components (Euler's, inviscid) as one
        term at the collocation points (the bases evaluated once per point):
        weights (continuity, momentum, momentum) × Δμ."""
        dmu = self._dmu(colloc)
        w = np.array([[continuity, momentum, momentum]], np.float64) * dmu
        return self._add(rowsolve.Term('physics', colloc.points, prog.PHYSICS,
                                       slots=prog.PHYSICS_SLOTS,
                                       payload=self._physics_payload(colloc),
                                       consts={'U': prog.U, 'L': prog.L},
                                       weight=w))

    def _one(self, name, program, scale, colloc, consts):
        return self._add(rowsolve.Term(name, colloc.points, program, slots=prog.PHYSICS_SLOTS,
                                       payload=self._physics_payload(colloc), consts=consts,
                                       weight=float(scale) * self._dmu(colloc)))

    def add_continuity(self, scale: float, colloc: Collocation) -> rowsolve.Term:
        """Continuity alone, its own term."""
        return self._one('continuity', prog.CONTINUITY, scale, colloc, {'U': prog.U, 'L': prog.L})

    def add_ns_x(self, scale: float, colloc: Collocation) -> rowsolve.Term:
        """The x momentum equation alone, its own term."""
        return self._one('ns_x', prog.MOMENTUM_X, scale, colloc, {'U': prog.U, 'L': prog.L})

    def add_ns_z(self, scale: float, colloc: Collocation) -> rowsolve.Term:
        """The z momentum equation alone, its own term."""
        return self._one('ns_z', prog.MOMENTUM_Z, scale, colloc, {'U': prog.U, 'L': prog.L})

    def add_no_penetration(self, scale: float, domain, dt: float | None = None) -> rowsolve.Term:
        """n·v = n·v_wall at the domain's wall records every dt (default a
        quarter of the time cell, or 8 ms): Δμ is the boundary length each
        record stands for in the grid's measure (its physical length over
        the Jacobian) times dt, over T."""
        if dt is None:
            dt = 0.008
        t, x, n, v, ds = domain.boundary(dt)
        g = self.grid.to_grid(t, x[:, 0], x[:, 1])
        dmu = ds / self.grid.jacobian(g[:, 1], g[:, 2]) * dt / self.T
        vn = np.sum(n * v, axis=1)
        return self._add(rowsolve.Term('no_penetration', g, prog.NO_PENETRATION,
                                       payload=np.column_stack([n, vn]), consts={'U': prog.U},
                                       weight=(float(scale) * dmu)[:, None]))

    def add_roughness(self, scale: float, wavelength: float, points: Collocation) -> rowsolve.Term:
        """Roughness rows (programs.ROUGHNESS) at ``points`` (gauss_points:
        inside the domain): the velocity's third derivatives along the
        grid's arc lengths, (ℓ³/U) ∂³v with ℓ = wavelength / 2π; weight
        scale × Δμ, with Δμ as the physics'. At the Doppler family's scale,
        the beam component passes a wave of wavenumber k with gain about
        1 / (1 + (kℓ)⁶ / w), w the data's weight per area (q times the share
        of samples with a reading): half at ``wavelength`` where w = 1,
        longer where the data are weaker (by w^(-1/6)). Smooth fields cost
        nothing, so there is no pull toward zero flow; the pressure is not
        penalised."""
        wavelength = float(wavelength)
        if not wavelength > 0:
            raise ValueError(f'add_roughness: wavelength must be positive, got {wavelength}')
        ell = wavelength / (2.0 * np.pi)
        payload = self.grid.inverse_scales(points.points[:, 1], points.points[:, 2])
        return self._add(rowsolve.Term('roughness', points.points, prog.ROUGHNESS,
                                       slots=prog.ROUGHNESS_SLOTS, payload=payload,
                                       consts={'f': ell ** 3 / prog.U},
                                       weight=float(scale) * self._dmu(points)))

    # ---- the system -----------------------------------------------------------------------
    def row_system(self) -> rowsolve.RowSystem:
        if not self.terms:
            raise ValueError('System: no families added')
        return rowsolve.RowSystem(self.space, self.n_ch, self.terms)

    def numpy(self) -> dict:
        """The row system's arrays (rowsolve.RowSystem.arrays)."""
        return self.row_system().arrays()
