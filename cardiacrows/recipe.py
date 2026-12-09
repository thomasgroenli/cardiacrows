"""The recipe: one clip and flow domain to a row system, every setting a
field with a default. Shared by the command lines (scripts/fit.py from
files, scripts/fit_echolab.py from a saved ECHO LAB workspace).

    recipe = Recipe()                          # or Recipe(roughness=..., cell_r=...)
    system, info = recipe.build(clip, domain)
    solution = rowsolve.solve(system.row_system(), device)

The space is the domain's bounding box in (r, θ) over the clip's time span,
widened by ``margin`` (in θ by margin / r_mid, r_mid the median radius of
the domain's curve). Its cells are cell_t (None: one per frame interval),
cell_r, and cell_s, an arc length at r_mid. Doppler rows outside the space
are dropped. The collocation count gives per_cell points per cell of the
domain on average. The roughness rows sit at two Gauss points per axis in
every cell inside the domain, at the Doppler family's scale, so
``roughness`` is the wavelength the beam component keeps at half its
amplitude where the data are at full quality (System.add_roughness); 0
turns them off.

The defaults (2026-12-09) were chosen on held-out readings of an apical LV
clip: per frame, 15% of 2 mm tiles and, every fourth frame, a 4 mm dropout
over three frames were left out of the fit and predicted. Scores are at
readings with q ≥ 0.4, and calibration is binned on the fit's prediction,
so regression to the mean cannot fake it.

- no_penetration at a hundredth of its previous scale (0.028392): with 2D
  continuity it held a 2D mass balance that a slice of 3D flow does not
  obey. Held-out dropouts went from 0.092 to 0.076 m/s rms, the calibration
  slope from 1.05 to 1.00, and the blow-ups at the clip's ends went away.
  Off entirely was no better.
- One time cell per frame interval: the flow changed 0.15 m/s rms between
  frames 36 ms apart. 53 ms cells lost accuracy; 15 ms cells gained none.
- 2 mm cells over the domain's box, not the sector: from 1.2 to 3 mm the
  held-out error changed by less than 0.003 m/s. The cells set the cost;
  the roughness sets the scale.
- Roughness at 8 mm: the texture (the field less its 8 mm tile means) fell
  20%, the calibration slope stayed 1.01, and the 8 mm tile means kept
  their magnitude (rms ratios 1.03 along the beam and 0.98 across it). At
  12 mm the lateral component shrank (0.91). Coarser cells reaching the
  same texture (5 mm) lost more lateral magnitude (0.94).
- Momentum at a hundredth of continuity's scale, unchanged: ×10 and ×100
  both left the calibration at 1.02 on this clip.
- per_cell 15: the previous recipe's collocation density (2 points per
  15 ms × 1.2 mm × 0.02 rad cell).

Not yet checked: a clip with fast jets, and the lateral component against
a known flow.

The momentum is inviscid since 2026-12-08 (cardiacrows.programs): on
J9HBLGOS, blood's viscosity changed the peak 0.9941 to 0.9940 and the
relative pressure by 4% of its rms.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

from .grid import Polar, polar_space
from .system import System, from_boundary, gauss_points

__all__ = ['Recipe']


@dataclass(frozen=True)
class Recipe:
    """The family scales, the censored rows' cut (a fraction of vNyq), the
    roughness wavelength (m), and the discretisation."""
    doppler: float = 1.0
    censored: float = 0.596784
    cut: float = 0.27
    continuity: float = 0.0287592
    momentum: float = 0.000287592
    no_penetration: float = 0.00028392
    roughness: float = 8e-3
    tau: float = 0.10
    coh_min: float = 0.5
    snr_db: float = 3.0
    cell_t: float | None = None
    cell_r: float = 2e-3
    cell_s: float = 2e-3
    margin: float = 4e-3
    per_cell: float = 15.0
    wall_dt: float = 0.008
    seed: int = 0

    def build(self, clip, domain) -> tuple[System, dict]:
        """The clip's and domain's row system, and what was chosen: the
        cells, the space's ranges and the collocation count."""
        g = Polar.to_grid(0.0, domain.positions[..., 0], domain.positions[..., 1]).reshape(-1, 3)
        r_mid = float(np.median(g[:, 1]))
        m = float(self.margin)
        t_range = (0.0, clip.t_span)
        r_range = (float(max(g[:, 1].min() - m, clip.r[0])), float(g[:, 1].max() + m))
        th_range = (float(g[:, 2].min() - m / r_mid), float(g[:, 2].max() + m / r_mid))
        ranges = (t_range, r_range, th_range)
        n_t = (len(clip.times) - 1 if self.cell_t is None
               else math.ceil((t_range[1] - t_range[0]) / self.cell_t))
        cells = (max(1, n_t), max(1, math.ceil((r_range[1] - r_range[0]) / self.cell_r)),
                 max(1, math.ceil((th_range[1] - th_range[0]) * r_mid / self.cell_s)))
        space = polar_space(t_range, r_range, th_range, cells)
        cell_measure = float(np.prod([(hi - lo) / n for (lo, hi), n in zip(ranges, cells)]))
        probe = from_boundary(domain, 100_000, seed=self.seed + 1)
        n = max(1, int(round(self.per_cell * probe.volume / cell_measure)))
        colloc = from_boundary(domain, n, seed=self.seed)

        system = System(space)
        system.add_doppler(self.doppler, clip, coh_min=self.coh_min, tau=self.tau, within=ranges)
        system.add_censored(self.censored, clip, domain, self.cut, coh_min=self.coh_min,
                            snr_db=self.snr_db)
        system.add_physics(colloc, continuity=self.continuity, momentum=self.momentum)
        system.add_no_penetration(self.no_penetration, domain, dt=self.wall_dt)
        if self.roughness > 0:
            system.add_roughness(self.doppler, self.roughness, gauss_points(domain, ranges, cells))
        return system, dict(cells=cells, n_colloc=n, ranges=ranges)

    def settings(self) -> dict:
        return asdict(self)

    # ---- the command line ------------------------------------------------------------------
    @staticmethod
    def add_arguments(parser) -> None:
        """One option per setting, defaulting to the recipe's default."""
        helps = dict(cut="censored: the clutter filter's stopband, a fraction of vNyq in [0, 1)",
                     snr_db='censored: below this SNR over the noise floor',
                     roughness='m, the half-gain wavelength at full-quality data; 0: off',
                     cell_t='s; default: one cell per frame interval', cell_r='m',
                     cell_s="m, an arc length at the domain's median radius",
                     margin="m around the domain's bounding box", wall_dt='s')
        for f in fields(Recipe):
            name = '--' + f.name.replace('_', '-')
            kind = int if f.name == 'seed' else float
            help_ = ', '.join(x for x in (helps.get(f.name), None if f.default is None
                                          else f'default {f.default}') if x)
            parser.add_argument(name, type=kind, default=f.default, help=help_)

    @classmethod
    def from_args(cls, args) -> 'Recipe':
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})
