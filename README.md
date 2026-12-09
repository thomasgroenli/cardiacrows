# cardiacrows

Cardiac colour flow as a **row system**. cardiacrows reads a clip, the
scanner's lag-one autocorrelation estimates over the sector, and a flow
domain, a moving boundary curve with its normals. From them it builds a
`rowsolve.RowSystem`: a complete statement of one experiment, which
rowsolve solves and gsvk evaluates. docs/ROWSYSTEM.md in rowsolve is the
design (§4 is this package's part).

```python
import gsvk, rowsolve
from cardiacrows import Clip, Domain, System, from_boundary, gauss_points, polar_space

clip = Clip.load('~/data/invivo/J9HBLGOS')                  # data.npz (+ bmode.npz) from tools/export_ge.py
domain = Domain.from_annotation('~/J9HBLGOS_ann.h5', clip)  # the LV cavity's curve over time
ranges = ((0, clip.t_span), r_range, theta_range)            # the scan's own grid (t, r, θ)
space = polar_space(*ranges, cells)

system = System(space)
system.add_doppler(1.0, clip, within=ranges)                 # wrapped Doppler, quality-weighted
system.add_censored(0.6, clip, domain, cut=0.27)             # no reading: in the stopband, ±0.27 vNyq
system.add_physics(from_boundary(domain, n), continuity=0.03, momentum=0.0003)
system.add_no_penetration(0.0003, domain)
system.add_roughness(1.0, 8e-3, gauss_points(domain, ranges, cells))   # damps scales below ~8 mm
rows = system.row_system()
rows.save('system.npz')                                      # the experiment; rows.hash() is its identity

solution = rowsolve.solve(rows, gsvk.device(1))
v = solution(grid_points)                                    # (v_x, v_z, p) at (t, r, θ)
```

`Recipe().build(clip, domain)` does the same from the recipe's settings,
each a field with a default that can be overridden (`Recipe(roughness=…)`):
the space over the domain's box, the collocation, the families. The
defaults (2026-12-09) were chosen on held-out readings:
- **Time cells:** one per frame interval.
- **Space:** 2 mm cells over the domain's box plus 4 mm.
- **No-penetration:** at a hundredth of its former scale.
- **Roughness:** 8 mm.
- **Momentum:** at a hundredth of continuity's scale.

recipe.py has the measurements.

## From a saved ECHO LAB workspace

`scripts/fit_echolab.py` reads the clip and the flow domain from a workspace
ECHO LAB saved, solves, and writes the velocity and pressure as ECHO LAB
files. Neither the app nor its service is needed.

```
PYTHONPATH=<EchoLab>/backend:<EchoLabData>/src:~/gsvk:~/projects/rowsolve \
  python scripts/fit_echolab.py ~/echolab-results/Study.echolab ~/echolab-results/Study-fit \
  --gpu 1 --domain 'LV cavity'                                  # Recipe's defaults; any setting as an option
```

- **The workspace** is what Data → Workspace → Save writes: `Study.echolab`,
  JSON (profile `echolab.project/5`), and its companion folder
  (`Study_artifacts/`) with each dataset's file, an ECHO Scientific Dataset
  (`.echo.h5`). The workspace references a file by relative path, size and
  fingerprint (`sha256-tree-4m-v1`), and holds the domains itself.
  `cardiacrows.echolab.Workspace` reads it.
- **The files** are found at their relative paths, or by name next to the
  workspace or in a `--locate` folder. They are used only if their size and
  fingerprint match, so a changed file is refused.
- **The dataset** is the one with a CFI source, or `--dataset` (id or name).
- **The clip** is the dataset's CFI source, chosen by its declared role,
  quantity and representation. Its R0 and R1 come from the dataset's file or
  an attachment result, as the app's canonical copy has them. Saved
  processing recipes (the app's smoothing and masks) are not applied.
- **The domain** is the named annotation as the app holds it once the
  workspace is open. ECHO LAB's own function (`echolab_app.sample_domain_curve`)
  samples it every 4 ms over the clip, so its motion follows the
  annotation's own interpolation. It is the domain the app had when the
  workspace was saved: on J9ACMCA0 it gives the live fit's domain exactly.
- **The apex frame.** Both are moved into the apex frame: the polar pose's
  origin, at z = −0.6 mm in the probe frame on the GE clips.
- **The result** is two sources on the CFI's grid and clock, NaN with
  validity 0 outside the domain, with the run's settings, the workspace's
  SHA-256, the input file's fingerprint and the domain document's SHA-256 as
  provenance:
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
  - `OUT.echo.h5` holds velocity and pressure, and
    `OUT_pressure_vz.echo.h5` holds the display copy. Open both in ECHO LAB
    and overlay them on the clip in a view, on the same clock. Existing
    files are never replaced.
- **`--dry-run`** solves without writing.

From a live workspace instead: `read_cfi(dataset)` and
`read_domain(dataset, name, cfi)` take an `echolab_app` workspace dataset.
The connection must allow Python commands ("Allow Python workspace commands
and explicit data exchange").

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
| `add_roughness` | (ℓ³/U) ∂³v_x, ∂³v_z along the arc lengths (∂s₁³, √3 ∂s₁²∂s₂, √3 ∂s₁∂s₂², ∂s₂³), ℓ = wavelength/2π, at `gauss_points` inside the domain | q = 1; Δμ = an eighth of the cell |

- **Units.** U = 1 m/s and L = 0.1 m are fixed constants of the recipe
  (`cardiacrows.programs`), and T = L/U.
- **Measure.** Every Δμ is measured in the grid's coordinates and made
  unitless with L and T.
- **Weights don't depend on sampling density.** Each family is an integral
  over its own domain and its rows are quadrature points, so a family's
  weight doesn't change with how densely it is sampled.
- **Collocation.** `from_boundary(domain, n)` spreads n points evenly in
  grid coordinates inside the domain.
- **Doppler rows within the space.** `add_doppler(…, within=ranges)` keeps
  the samples inside the space's ranges. A sample outside says nothing
  about the space.
- **Roughness.** A plane wave costs (ℓk)⁶ in any direction, and a field
  that is constant, linear or quadratic in space costs nothing, so there is
  no pull toward zero flow. At the Doppler family's scale, the beam
  component keeps a wave of wavenumber k with gain about
  1/(1 + (kℓ)⁶/w), where w is the data's weight per area (q times the
  share of samples with a reading). The gain is half at the given
  wavelength where w = 1, and the wavelength stretches by w^(−1/6) where
  the data are weaker. The pressure is not penalised.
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
| `echolab.py` | a saved (or live) ECHO LAB workspace as the clip and the domain; the result as ECHO LAB sources |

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
  echolab_data on the path, else skipped); a saved workspace: the fingerprint,
  its CFI, its domain as the app holds it, files moved or changed, attachment
  results (needs echolab_data and ECHO LAB's backend, else skipped).
