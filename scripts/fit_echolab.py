"""Fit a clip in a live ECHO LAB workspace and write the velocity and pressure back to it.

    python scripts/fit_echolab.py --gpu 1 --domain 'LV cavity'
    python scripts/fit_echolab.py --gpu 1 --domain 'LV cavity' --momentum 0.003   # a setting changed

Connects to the service (--endpoint), reads the dataset's CFI source and
the named domain into memory (cardiacrows.echolab), builds the row system
(cardiacrows.Recipe: its defaults, or the options given; every setting goes
into the provenance), solves it, and publishes sources on the CFI's
grid and clock: the velocity (--label) and the pressure in mmHg, relative to
its mean over the domain in each frame (--pressure-label), plus the pressure's
display copy for the vector image, vz in m/s = mmHg (--pressure-vz-label):
- into the same dataset when the browser holds it (an existing source of
  either label is replaced);
- as new recordings in the workspace when the dataset is service-owned
  (ECHO LAB adds Python sources only to browser-held datasets): velocity and
  pressure together, the display copy on its own; overlay them on the clip
  in a view, on the same clock.
Nothing is written to disk. --dry-run stops before publishing.

The workspace must allow Python commands (the service connection's "Allow
Python workspace commands and explicit data exchange").
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gsvk                                                     # noqa: E402
import rowsolve                                                 # noqa: E402
import cardiacrows                                              # noqa: E402
from cardiacrows import Recipe                                  # noqa: E402
from cardiacrows.echolab import (is_cfi, pressure_as_vz, pressure_source, read_cfi,  # noqa: E402
                                  read_domain, velocity_source)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--endpoint', default='http://127.0.0.1:8765')
    a.add_argument('--workspace', default=None, help='workspace id (when several are open)')
    a.add_argument('--dataset', default=None, help='dataset id (when several have a CFI source)')
    a.add_argument('--cfi', default=None, help='CFI source key (when the dataset has several)')
    a.add_argument('--domain', default='LV cavity', help='the flow domain, by name')
    a.add_argument('--domain-dt', type=float, default=0.004, help='s between contour samples')
    a.add_argument('--domain-points', type=int, default=300)
    a.add_argument('--label', default='rowsystem_velocity', help='the published velocity source key')
    a.add_argument('--pressure-label', default='rowsystem_pressure', help='the published pressure source key')
    a.add_argument('--pressure-vz-label', default='rowsystem_pressure_vz',
                   help="the pressure's display copy for the vector image (vz in m/s = mmHg)")
    a.add_argument('--gpu', type=int, default=0)
    a.add_argument('--dry-run', action='store_true', help='solve, but do not publish')
    Recipe.add_arguments(a)
    args = a.parse_args(argv)
    recipe = Recipe.from_args(args)
    t0 = time.time()

    from echolab_app import connect
    lab = connect(args.endpoint)
    workspace = lab.workspace(args.workspace)
    if args.dataset is None:
        ids = [d['id'] for d in workspace.datasets.list()
               if any(is_cfi(s['description']) for s in workspace.datasets.get(d['id']).sources.list())]
        if len(ids) != 1:
            raise SystemExit(f'{len(ids)} datasets with a CFI source; choose one with --dataset: {ids}')
        args.dataset = ids[0]
    entry = next(d for d in workspace.datasets.list() if d['id'] == args.dataset)
    dataset = workspace.datasets.get(args.dataset)
    same_dataset = dataset.location != 'service'
    reference = (entry.get('service_reference') or {}).get('id')
    names = {x['id']: x['name'] for x in lab._json_request('GET', '/api/v1/ultrasound/acquisitions')}
    name = names.get(reference, args.dataset)
    cfi = read_cfi(dataset, args.cfi)
    clip = cfi.clip()
    domain, domain_info = read_domain(dataset, args.domain, cfi, dt=args.domain_dt,
                                      points=args.domain_points)
    open_share = float(np.mean(~domain.wall))
    print(f'read {cfi.key}: {cfi.r1.shape} (time, radial, azimuth), vNyq {cfi.vNyq} m/s; '
          f'domain {args.domain!r} revision {domain_info["annotation_revision"]}, '
          f'{100 * open_share:.1f}% of its boundary open ({time.time() - t0:.0f} s)', flush=True)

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
        input_dataset=args.dataset, input_recording=name, input_source=cfi.key,
        input_revision=cfi.revision, domain=domain_info,
        recipe=recipe.settings(), cells=list(info['cells']), n_colloc=info['n_colloc'],
        space_shape=list(system.space.shape), row_system_sha256=rows.hash(),
        terms={t.name: t.n for t in rows.terms}, objective=float(sol.loss),
        stage_objectives=[float(s['losses'][-1]) for s in stages],
        reference_scales=dict(U_m_per_s=cardiacrows.U, L_m=cardiacrows.L),
        component_order=['x', 'z'], sign_convention='probe x rightward, z away from the probe',
        sampling="the CFI source's grid and clock; NaN and validity 0 outside the domain")
    velocity = velocity_source(sol, cfi, domain, label=args.label, processing=processing,
                               same_dataset=same_dataset)
    pressure = pressure_source(sol, cfi, domain, label=args.pressure_label, processing=processing,
                               same_dataset=same_dataset)
    pressure_vz = pressure_as_vz(pressure, cfi, label=args.pressure_vz_label)
    valid = velocity.arrays['validity']
    speed = np.hypot(velocity.arrays['data'][..., 0], velocity.arrays['data'][..., 1])
    p = pressure.arrays['data']
    print(f'velocity on {valid.shape}: {100 * valid.mean():.1f}% inside the domain, '
          f'max |v| {np.nanmax(speed):.2f} m/s; pressure relative to the domain mean '
          f'{np.nanmin(p):+.2f} to {np.nanmax(p):+.2f} mmHg ({time.time() - t0:.0f} s)', flush=True)
    if args.dry_run:
        print('dry run: not published')
        return
    sources = [velocity, pressure]
    labels = [args.label, args.pressure_label]
    if not same_dataset:
        title = f'{name} row-system fit · annotation r{domain_info["annotation_revision"]} · {rows.hash()[:8]}'
        published = workspace.sources.publish_many(sources, name=title)
        print(f'published sources {labels} as a new recording {published.id} '
              f"('{title}'; the input is service-owned) ({time.time() - t0:.0f} s)", flush=True)
        display_title = f'{title} · pressure as vz (1 m/s = 1 mmHg)'
        shown = workspace.sources.publish(pressure_vz, name=display_title)
        print(f'published the display copy {args.pressure_vz_label!r} as a new recording {shown.dataset.id} '
              f"('{display_title}') ({time.time() - t0:.0f} s)", flush=True)
        return
    keys = {s['key'] for s in dataset.sources.list()}
    for label, source in zip(labels + [args.pressure_vz_label], sources + [pressure_vz]):
        if label in keys:
            dataset.sources.replace(label, source)
        else:
            dataset.sources.add(source)
        print(f"{'replaced' if label in keys else 'added'} source {label!r} in dataset {args.dataset} "
              f'({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
