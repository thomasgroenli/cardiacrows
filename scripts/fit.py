"""Build a clip's row system, save it, solve it, save the solution.

    python scripts/fit.py CLIP_DIR ANNOTATION OUT_DIR --gpu 1 \\
        --doppler 1.0 --continuity 0.3 --momentum 0.3 --no-penetration 1.0 --nu 9.1e-5

Every setting is explicit: the family scales, the viscosity, the cells and
the collocation count (--per-cell points per grid cell of the domain, on
average). OUT_DIR gets system.npz (the experiment), solution.npz (the
coefficients and the stage diagnostics) and settings.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                     # noqa: E402
import rowsolve                                                 # noqa: E402
from cardiacrows import (Clip, Domain, Polar, System, from_boundary,  # noqa: E402
                         polar_space)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('clip')
    a.add_argument('annotation')
    a.add_argument('out')
    a.add_argument('--domain', default='LV cavity')
    a.add_argument('--gpu', type=int, default=0)
    a.add_argument('--doppler', type=float, required=True)
    a.add_argument('--continuity', type=float, required=True)
    a.add_argument('--momentum', type=float, required=True)
    a.add_argument('--no-penetration', type=float, required=True)
    a.add_argument('--nu', type=float, required=True, help='kinematic viscosity, m²/s')
    a.add_argument('--tau', type=float, default=0.10)
    a.add_argument('--coh-min', type=float, default=0.5)
    a.add_argument('--cell-t', type=float, default=30e-3, help='s')
    a.add_argument('--cell-r', type=float, default=1.2e-3, help='m')
    a.add_argument('--cell-theta', type=float, default=0.02, help='rad')
    a.add_argument('--per-cell', type=float, default=2.0)
    a.add_argument('--wall-dt', type=float, default=0.008, help='s')
    a.add_argument('--seed', type=int, default=0)
    args = a.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    clip = Clip.load(args.clip)
    domain = Domain.from_annotation(args.annotation, clip, args.domain)
    g = Polar.to_grid(0.0, domain.positions[..., 0], domain.positions[..., 1]).reshape(-1, 3)
    t_range = (0.0, clip.t_span)
    r_range = (float(clip.r[0]), float(max(clip.r[-1], g[:, 1].max())))
    th_range = (float(min(clip.az[0], g[:, 2].min())), float(max(clip.az[-1], g[:, 2].max())))
    cells = tuple(max(1, math.ceil((hi - lo) / c)) for (lo, hi), c in
                  zip((t_range, r_range, th_range), (args.cell_t, args.cell_r, args.cell_theta)))
    space = polar_space(t_range, r_range, th_range, cells)
    cell_measure = np.prod([(hi - lo) / n for (lo, hi), n in zip((t_range, r_range, th_range), cells)])
    probe = from_boundary(domain, 100_000, seed=args.seed + 1)
    n = max(1, int(round(args.per_cell * probe.volume / cell_measure)))
    colloc = from_boundary(domain, n, seed=args.seed)

    system = System(space)
    system.add_doppler(args.doppler, clip, coh_min=args.coh_min, tau=args.tau)
    system.add_physics(colloc, continuity=args.continuity, momentum=args.momentum, nu=args.nu)
    system.add_no_penetration(args.no_penetration, domain, dt=args.wall_dt)
    rows = system.row_system()
    rows.save(os.path.join(args.out, 'system.npz'))
    print(f'{clip.tag}: space {space.shape}, terms '
          + ', '.join(f'{t.name} {t.n:,}' for t in rows.terms)
          + f'; hash {rows.hash()[:16]} ({time.time() - t0:.0f} s)', flush=True)

    sol = rowsolve.solve(rows, gsvk.device(args.gpu))
    d = sol.diagnostics
    for s in d['stages']:
        print(f"  stage {s['shape']}: {s['steps']} steps ({s['accepted']} accepted), loss "
              f"{s['losses'][0]:.6g} -> {s['losses'][-1]:.6g}, {s['seconds']:.0f} s", flush=True)
    np.savez(os.path.join(args.out, 'solution.npz'), coef=sol.coefficients(),
             losses=np.concatenate([s['losses'] for s in d['stages']]),
             stage_steps=np.array([len(s['losses']) for s in d['stages']]))
    with open(os.path.join(args.out, 'settings.json'), 'w') as f:
        json.dump(dict(vars(args), cells=cells, n_colloc=n, hash=rows.hash(),
                       seconds=time.time() - t0), f, indent=1)
    print(f'objective {sol.loss:.6g}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
