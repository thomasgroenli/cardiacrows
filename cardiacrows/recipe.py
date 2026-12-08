"""The recipe: one clip and flow domain to a row system, every setting a
field with a default. Shared by the command lines (scripts/fit.py from
files, scripts/fit_echolab.py from a live ECHO LAB workspace).

    recipe = Recipe()                          # or Recipe(momentum=..., cell_t=...)
    system, info = recipe.build(clip, domain)
    solution = rowsolve.solve(system.row_system(), device)

The space covers the clip's sector and the domain's extent in (t, r, θ) with
cells of (cell_t, cell_r, cell_theta); the collocation count gives per_cell
points per grid cell of the domain on average.

The defaults (2026-11-27). The physics is mostly continuity: momentum at a
hundredth of continuity's scale and 15 ms time cells. At continuity's scale,
2D momentum pulled the fitted speed 11–18% below the readings on two clips.
With these defaults (then with blood's viscosity) the fastest 2% of readings
are reproduced at 0.956 and 0.932 (J9ACMCA0, HFRUS107_img24), against 0.890
and 0.821 at the previous momentum scale (0.0287592), viscosity
(9.093e-5 m²/s) and time cells (30 ms), with no growth of the field away
from the readings.

The momentum is inviscid since 2026-12-08 (cardiacrows.programs): on
J9HBLGOS at these defaults, blood's viscosity changed the peak 0.9941 to
0.9940 and the relative pressure by 4% of its rms.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

from .grid import Polar, polar_space
from .system import System, from_boundary

__all__ = ['Recipe']

@dataclass(frozen=True)
class Recipe:
    """The family scales, the censored rows' cut (a fraction of vNyq), and
    the discretisation."""
    doppler: float = 1.0
    censored: float = 0.596784
    cut: float = 0.27
    continuity: float = 0.0287592
    momentum: float = 0.000287592
    no_penetration: float = 0.028392
    tau: float = 0.10
    coh_min: float = 0.5
    snr_db: float = 3.0
    cell_t: float = 15e-3
    cell_r: float = 1.2e-3
    cell_theta: float = 0.02
    per_cell: float = 2.0
    wall_dt: float = 0.008
    seed: int = 0

    def build(self, clip, domain) -> tuple[System, dict]:
        """The clip's and domain's row system, and what was chosen: the cells
        and the collocation count."""
        g = Polar.to_grid(0.0, domain.positions[..., 0], domain.positions[..., 1]).reshape(-1, 3)
        t_range = (0.0, clip.t_span)
        r_range = (float(clip.r[0]), float(max(clip.r[-1], g[:, 1].max())))
        th_range = (float(min(clip.az[0], g[:, 2].min())), float(max(clip.az[-1], g[:, 2].max())))
        ranges = (t_range, r_range, th_range)
        cells = tuple(max(1, math.ceil((hi - lo) / c)) for (lo, hi), c in
                      zip(ranges, (self.cell_t, self.cell_r, self.cell_theta)))
        space = polar_space(t_range, r_range, th_range, cells)
        cell_measure = float(np.prod([(hi - lo) / n for (lo, hi), n in zip(ranges, cells)]))
        probe = from_boundary(domain, 100_000, seed=self.seed + 1)
        n = max(1, int(round(self.per_cell * probe.volume / cell_measure)))
        colloc = from_boundary(domain, n, seed=self.seed)

        system = System(space)
        system.add_doppler(self.doppler, clip, coh_min=self.coh_min, tau=self.tau)
        system.add_censored(self.censored, clip, domain, self.cut, coh_min=self.coh_min,
                            snr_db=self.snr_db)
        system.add_physics(colloc, continuity=self.continuity, momentum=self.momentum)
        system.add_no_penetration(self.no_penetration, domain, dt=self.wall_dt)
        return system, dict(cells=cells, n_colloc=n)

    def settings(self) -> dict:
        return asdict(self)

    # ---- the command line ------------------------------------------------------------------
    @staticmethod
    def add_arguments(parser) -> None:
        """One option per setting, defaulting to the recipe's default."""
        helps = dict(cut="censored: the clutter filter's stopband, a fraction of vNyq in [0, 1)",
                     snr_db='censored: below this SNR over the noise floor',
                     cell_t='s', cell_r='m', cell_theta='rad', wall_dt='s')
        for f in fields(Recipe):
            name = '--' + f.name.replace('_', '-')
            kind = int if f.name == 'seed' else float
            help_ = ', '.join(x for x in (helps.get(f.name), f'default {f.default}') if x)
            parser.add_argument(name, type=kind, default=f.default, help=help_)

    @classmethod
    def from_args(cls, args) -> 'Recipe':
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})
