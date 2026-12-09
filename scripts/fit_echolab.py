"""Fit a clip in a saved ECHO LAB workspace and write the velocity and pressure as ECHO LAB files.

    python scripts/fit_echolab.py Study.echolab OUT --gpu 1 --domain 'LV cavity'
    python scripts/fit_echolab.py Study.echolab OUT --gpu 1 --domain 'LV cavity' --momentum 0.003   # a setting changed

Reads the workspace ECHO LAB saved (Data → Workspace → Save: the .echolab
file and its companion folder, cardiacrows.echolab.Workspace): the dataset's
CFI source from the dataset's file, and the named domain from the workspace,
sampled by ECHO LAB's own function. No ECHO LAB app or service is involved.
Builds the row system (cardiacrows.Recipe: its defaults, or the options
given; every setting goes into the provenance), solves it, and writes two
ECHO Scientific Datasets on the CFI's grid and clock:
- OUT.echo.h5: the velocity (--label) and the pressure in mmHg, relative to
  its mean over the domain in each frame (--pressure-label);
- OUT_pressure_vz.echo.h5: the pressure's display copy for the vector
  image, vz in m/s = mmHg (--pressure-vz-label).
Open both in ECHO LAB and overlay them on the clip in a view, on the same
clock. Existing files are never replaced. --dry-run stops before writing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                     # noqa: E402
import rowsolve                                                 # noqa: E402
import cardiacrows                                              # noqa: E402
from cardiacrows import Recipe                                  # noqa: E402
from cardiacrows.echolab import (Workspace, pressure_as_vz, pressure_source,  # noqa: E402
                                  velocity_source)

SUFFIX = '.echo.h5'


def outputs(out: str) -> tuple[Path, Path]:
    """The fit's file and its display copy's, from OUT (with or without .echo.h5)."""
    stem = out[:-len(SUFFIX)] if out.endswith(SUFFIX) else out
    return Path(stem + SUFFIX), Path(stem + '_pressure_vz' + SUFFIX)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('workspace', help='the .echolab file ECHO LAB saved')
    a.add_argument('out', nargs='?', help='the output path: OUT.echo.h5 and OUT_pressure_vz.echo.h5 '
                                          '(not needed with --dry-run)')
    a.add_argument('--locate', action='append', default=[], metavar='DIR',
                   help="another folder holding the workspace's files (by name; verified by fingerprint)")
    a.add_argument('--dataset', default=None, help='dataset id or name (when several have a CFI source)')
    a.add_argument('--cfi', default=None, help='CFI source key (when the dataset has several)')
    a.add_argument('--domain', default='LV cavity', help='the flow domain, by name')
    a.add_argument('--domain-dt', type=float, default=0.004, help='s between contour samples')
    a.add_argument('--domain-points', type=int, default=300)
    a.add_argument('--label', default='rowsystem_velocity', help='the velocity source key')
    a.add_argument('--pressure-label', default='rowsystem_pressure', help='the pressure source key')
    a.add_argument('--pressure-vz-label', default='rowsystem_pressure_vz',
                   help="the pressure's display copy for the vector image (vz in m/s = mmHg)")
    a.add_argument('--gpu', type=int, default=0)
    a.add_argument('--dry-run', action='store_true', help='solve, but do not write')
    Recipe.add_arguments(a)
    args = a.parse_args(argv)
    recipe = Recipe.from_args(args)
    if args.out is None and not args.dry_run:
        a.error('OUT is required unless --dry-run')
    fit, shown = outputs(args.out) if args.out else (None, None)
    for path in (fit, shown):
        if path is not None and path.exists():
            a.error(f'{path} exists; choose another OUT')
    t0 = time.time()

    workspace = Workspace(args.workspace, locate=args.locate)
    dataset = workspace.dataset(args.dataset)
    cfi = dataset.read_cfi(args.cfi)
    clip = cfi.clip()
    domain, domain_info = dataset.read_domain(args.domain, cfi, dt=args.domain_dt,
                                              points=args.domain_points)
    open_share = float(np.mean(~domain.wall))
    print(f'read {dataset.name} ({dataset.id}) {cfi.key}: {cfi.r1.shape} (time, radial, azimuth), '
          f'vNyq {cfi.vNyq} m/s; domain {args.domain!r}, {100 * open_share:.1f}% of its boundary open '
          f'({time.time() - t0:.0f} s)', flush=True)

    system, info = recipe.build(clip, domain)
    rows = system.row_system()
    print(f'space {system.space.shape}, terms ' + ', '.join(f'{t.name} {t.n:,}' for t in rows.terms)
          + f'; hash {rows.hash()[:16]} ({time.time() - t0:.0f} s)', flush=True)
    sol = rowsolve.solve(rows, gsvk.device(args.gpu))
    stages = sol.diagnostics['stages']
    for s in stages:
        print(f"  stage {s['shape']}: {s['steps']} steps ({s['accepted']} accepted), loss "
              f"{s['losses'][0]:.6g} -> {s['losses'][-1]:.6g}, {s['seconds']:.0f} s", flush=True)

    processing = dict(
        algorithm='cardiacrows.rowsystem/1', processing_location='researcher-python',
        versions=dict(cardiacrows=cardiacrows.__version__,
                      rowsolve=getattr(rowsolve, '__version__', 'unknown'),
                      gsvk=getattr(gsvk, '__version__', 'unknown')),
        input_workspace=dict(file=workspace.path.name, sha256=workspace.sha256),
        input_dataset=dataset.id, input_recording=dataset.name, input_source=cfi.key,
        input_revision=cfi.revision, domain=domain_info,
        recipe=recipe.settings(), cells=list(info['cells']), n_colloc=info['n_colloc'],
        space_shape=list(system.space.shape), row_system_sha256=rows.hash(),
        terms={t.name: t.n for t in rows.terms}, objective=float(sol.loss),
        stage_objectives=[float(s['losses'][-1]) for s in stages],
        reference_scales=dict(U_m_per_s=cardiacrows.U, L_m=cardiacrows.L),
        component_order=['x', 'z'], sign_convention='probe x rightward, z away from the probe',
        sampling="the CFI source's grid and clock; NaN and validity 0 outside the domain")
    velocity = velocity_source(sol, cfi, domain, label=args.label, processing=processing,
                               same_dataset=False)
    pressure = pressure_source(sol, cfi, domain, label=args.pressure_label, processing=processing,
                               same_dataset=False)
    pressure_vz = pressure_as_vz(pressure, cfi, label=args.pressure_vz_label)
    valid = velocity.arrays['validity']
    speed = np.hypot(velocity.arrays['data'][..., 0], velocity.arrays['data'][..., 1])
    p = pressure.arrays['data']
    print(f'velocity on {valid.shape}: {100 * valid.mean():.1f}% inside the domain, '
          f'max |v| {np.nanmax(speed):.2f} m/s; pressure relative to the domain mean '
          f'{np.nanmin(p):+.2f} to {np.nanmax(p):+.2f} mmHg ({time.time() - t0:.0f} s)', flush=True)
    if fit is None or shown is None or args.dry_run:
        print('dry run: not written')
        return

    import echolab_data
    title = f'{dataset.name} row-system fit · {args.domain} · {rows.hash()[:8]}'
    fit.parent.mkdir(parents=True, exist_ok=True)
    echolab_data.write(fit, [velocity, pressure], dataset_name=title)
    print(f"wrote {[args.label, args.pressure_label]} to {fit} ('{title}') ({time.time() - t0:.0f} s)",
          flush=True)
    display_title = f'{title} · pressure as vz (1 m/s = 1 mmHg)'
    echolab_data.write(shown, [pressure_vz], dataset_name=display_title)
    print(f"wrote the display copy {args.pressure_vz_label!r} to {shown} ('{display_title}') "
          f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
