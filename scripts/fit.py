"""Build a clip's row system from files, save it, solve it, save the solution.

    python scripts/fit.py CLIP_DIR ANNOTATION OUT_DIR --gpu 1 [--momentum 0.003 ...]

Every setting is an option with cardiacrows.Recipe's default: the family
scales, the censored rows' cut (a fraction of vNyq: the clutter filter's
stopband), the viscosity, the cells and the collocation count (--per-cell
points per grid cell of the domain, on average); settings.json records them
all. OUT_DIR gets system.npz (the experiment),
solution.npz (the coefficients and the stage diagnostics) and settings.json.
scripts/fit_echolab.py does the same from a live ECHO LAB workspace, without
files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                     # noqa: E402
import rowsolve                                                 # noqa: E402
from cardiacrows import Clip, Domain, Recipe                    # noqa: E402


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('clip')
    a.add_argument('annotation')
    a.add_argument('out')
    a.add_argument('--domain', default='LV cavity')
    a.add_argument('--gpu', type=int, default=0)
    Recipe.add_arguments(a)
    args = a.parse_args(argv)
    recipe = Recipe.from_args(args)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    clip = Clip.load(args.clip)
    domain = Domain.from_annotation(args.annotation, clip, args.domain)
    system, info = recipe.build(clip, domain)
    rows = system.row_system()
    rows.save(os.path.join(args.out, 'system.npz'))
    print(f'{clip.tag}: space {system.space.shape}, terms '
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
        json.dump(dict(vars(args), **info, hash=rows.hash(), seconds=time.time() - t0), f, indent=1)
    print(f'objective {sol.loss:.6g}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
