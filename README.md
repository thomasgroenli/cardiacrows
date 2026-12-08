# cardiacrows

Cardiac colour flow as a **row system**. cardiacrows reads a clip, the
scanner's lag-one autocorrelation estimates over the sector, and a flow
domain, a moving boundary curve with its normals. From them it builds a
`rowsolve.RowSystem`: a complete statement of one experiment, which
rowsolve solves and gsvk evaluates. docs/ROWSYSTEM.md in rowsolve is the
design (§4 is this package's part).

```python
import gsvk, rowsolve
from cardiacrows import Clip, Domain, System, from_boundary, polar_space

clip = Clip.load('~/data/invivo/J9HBLGOS')                  # data.npz (+ bmode.npz) from tools/export_ge.py
domain = Domain.from_annotation('~/J9HBLGOS_ann.h5', clip)  # the LV cavity's curve over time
space = polar_space((0, clip.t_span), r_range, theta_range, cells)   # the scan's own grid (t, r, θ)

system = System(space)
system.add_doppler(1.0, clip)                                # wrapped Doppler, quality-weighted
system.add_censored(0.6, clip, domain, cut=0.27)             # no reading: in the stopband, ±0.27 vNyq
system.add_physics(from_boundary(domain, n), continuity=0.03, momentum=0.0003)
system.add_no_penetration(0.03, domain)
rows = system.row_system()
rows.save('system.npz')                                      # the experiment; rows.hash() is its identity

solution = rowsolve.solve(rows, gsvk.device(1))
v = solution(grid_points)                                    # (v_x, v_z, p) at (t, r, θ)
```

`Recipe().build(clip, domain)` does the same from the recipe's settings,
each a field with a default that can be overridden (`Recipe(momentum=…)`):
the space over the sector and the domain, the collocation, the families.
The defaults keep the physics mostly continuity: momentum at a hundredth of
continuity's scale and 15 ms time cells. At continuity's scale, 2D momentum
pulled the fitted speed 11–18% below the readings (recipe.py has the
measurements).

## From ECHO LAB, without files

`scripts/fit_echolab.py` reads the clip and the flow domain from a live ECHO
LAB workspace, solves, and writes the velocity back. Nothing is stored in
between.

```
PYTHONPATH=<EchoLab>/backend:<EchoLabData>/src:~/gsvk:~/projects/rowsolve \
  python scripts/fit_echolab.py --gpu 1 --domain 'LV cavity'    # Recipe's defaults; any setting as an option
```

- **The connection.** The workspace's service connection must allow Python
  commands ("Allow Python workspace commands and explicit data exchange").
- **The clip** is the dataset's CFI source, chosen by its declared role,
  quantity and representation. R0 and R1 are read through one canonical
  snapshot.
- **The domain** is the named annotation, sampled by ECHO LAB every 4 ms
  over the clip, so its motion follows the annotation's own interpolation.
- **The apex frame.** Both are moved into the apex frame: the polar pose's
  origin, at z = −0.6 mm in the probe frame on the GE clips.
- **The result** is two sources on the CFI's grid and clock, NaN with
  validity 0 outside the domain, with the run's settings and row-system hash
  as provenance:
  - `rowsystem_velocity`, a vector source: (x, z) in the probe basis, m/s;
  - `rowsystem_pressure`, a scalar source in mmHg (the fit's p/ρ times
    blood's 1060 kg/m³). The fit fixes pressure only up to a constant per
    frame, so each frame is relative to its area-weighted mean over the
    domain's imaged part. ECHO LAB draws it in gray.
  - `rowsystem_pressure_vz`, the pressure's display copy: the vector (0, p)
    with p in mmHg written as m/s, so the vector image's "Axial vz" shows
    the pressure with the signed blue–red map and an adjustable symmetric
    range (100 cm/s on the colour bar = 1 mmHg). Only that image means
    anything; arrows and particles of it don't.
  - A dataset the browser holds gets them as new sources.
  - A service-owned dataset gets velocity and pressure as their own
    recording, and the display copy as another, which you overlay on the
    clip in a view (ECHO LAB adds Python sources only to datasets the
    browser holds).
- **`--dry-run`** solves without publishing.

`scripts/fit.py CLIP ANNOTATION OUT --gpu N …` takes the same settings from
the command line for a clip on disk (`Clip.load`, `Domain.from_annotation`).
It writes `system.npz`, `solution.npz` and `settings.json`.

## The rows

- **The grid** is the scan's own: polar (t, r, θ) for a sector scan, with
  x = r sin θ and z = r cos θ (`Polar`, `polar_space`).
- **The channels** are Cartesian: v_x, v_z (m/s) and the kinematic pressure
  p (m²/s²).
- **The physics** reads the grid through the map's inverse Jacobian,
  carried in each point's payload, so one program serves every grid.
- **The momentum is inviscid** (Euler's). The walls carry only
  no-penetration, the inviscid boundary condition, and blood's viscosity is
  unresolved at the cells' scale: on J9HBLGOS it changed neither the fit
  nor the pressure.

| Family | Residual (unitless) | Row weight w = scale × q × Δμ |
|---|---|---|
| `add_doppler` | (b·v − s)/U, wrapped loss of period 2 vNyq/U | q = (var_∞/var) × p_blood (`Clip.quality`); Δμ = the scan cell's Δt Δr Δθ |
| `add_physics` | (L/U) ∇·v and (L/U²)(∂t v + (v·∇)v + ∇p), one term | each equation's scale × the domain's measure per point |
| `add_continuity`, `add_ns_x`, `add_ns_z` | one equation, its own term | the same |
| `add_no_penetration` | (n·v − n·v_wall)/U at the wall records | Δμ = the record's length over r, × Δt |
| `add_censored` | (b·v)/U at the samples with no reading in the domain, stopband loss | q = 1; Δμ = the scan cell's, as Doppler's |

- **Units.** U = 1 m/s and L = 0.1 m are fixed constants of the recipe
  (`cardiacrows.programs`), and T = L/U.
- **Measure.** Every Δμ is measured in the grid's coordinates and made
  unitless with L and T.
- **Weights don't depend on sampling density.** Each family is an integral
  over its own domain and its rows are quadrature points, so a family's
  weight doesn't change with how densely it is sampled.
- **Collocation.** `from_boundary(domain, n)` spreads n points evenly in
  grid coordinates inside the domain.
- **Censored rows.** Samples with no reading (coherence at or below the
  Doppler's threshold) and power below `snr_db` over the noise floor, inside
  the domain: flow the clutter filter removed. The loss
  ½·max(|wrap(r, m)| − cut·m/2, 0)² is zero while the aliased velocity
  along the beam is within `cut` × vNyq of a multiple of 2 vNyq. `cut` is a
  fraction of vNyq (the filter's stopband) and has no default. The dead zone
  repeats with the aliasing, so a velocity above vNyq is pulled up to the
  next dead zone, not toward zero.

## Modules

| Module | What |
|---|---|
| `clip.py` | `Clip`: loading, the coherent and censored samples in (t, r, θ), the noise floor, the quality q |
| `domain.py` | `Domain`: the boundary curve over time, its inside test and wall records |
| `grid.py` | `Polar`: the grid's map, Jacobian factors and beam direction; `polar_space` |
| `programs.py` | the residual and loss programs (gsvk.Programs), U and L |
| `system.py` | `System` (the families), `from_boundary`, `Collocation` |
| `recipe.py` | `Recipe`: settings with defaults to a row system; the command lines' options |
| `echolab.py` | a live ECHO LAB workspace as the clip, the domain and the result's destination |

## Tests

```
GSVK_TEST_DEVICE=1 PYTHONPATH=~/gsvk:~/projects/rowsolve python -m unittest discover -s tests -t .
```

- `test_programs`: the physics through the polar factors against world
  coordinates, the data rows, and the stopband's dead zones and pull.
- `test_system`: the clip and its censored samples, the domain, the
  collocation's evenness and measure, the weights' independence of sampling
  density, the censored rows, the row system, and a short solve.
- `test_recipe`: the command line's options default to the recipe's
  defaults, and an option overrides only its own setting.
- `test_echolab`: the adapter without a service: the CFI to a clip, the
  domain's frame and clock, the published velocity, pressure and its vz copy (needs
  echolab_data on the path, else skipped).
