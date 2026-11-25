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
system.add_physics(from_boundary(domain, n), continuity=0.03, momentum=0.03, nu=9.1e-5)
system.add_no_penetration(0.03, domain)
rows = system.row_system()
rows.save('system.npz')                                      # the experiment; rows.hash() is its identity

solution = rowsolve.solve(rows, gsvk.device(1))
v = solution(grid_points)                                    # (v_x, v_z, p) at (t, r, θ)
```

`scripts/fit.py CLIP ANNOTATION OUT --gpu N --doppler … --continuity … --momentum
… --no-penetration … --nu …` does the same from the command line. It writes
`system.npz`, `solution.npz` and `settings.json`.

## The rows

- **The grid** is the scan's own: polar (t, r, θ) for a sector scan, with
  x = r sin θ and z = r cos θ (`Polar`, `polar_space`).
- **The channels** are Cartesian: v_x, v_z (m/s) and the kinematic pressure
  p (m²/s²).
- **The physics** reads the grid through the map's Jacobian, carried in each
  point's payload, so one program serves every grid.

| Family | Residual (unitless) | Row weight w = scale × q × Δμ |
|---|---|---|
| `add_doppler` | (b·v − s)/U, wrapped loss of period 2 vNyq/U | q = (var_∞/var) × p_blood (`Clip.quality`); Δμ = the scan cell's Δt Δr Δθ |
| `add_physics` | (L/U) ∇·v and (L/U²)(∂t v + (v·∇)v + ∇p − ν∇²v), one term | each equation's scale × the domain's measure per point |
| `add_continuity`, `add_ns_x`, `add_ns_z` | one equation, its own term | the same |
| `add_no_penetration` | (n·v − n·v_wall)/U at the wall records | Δμ = the record's length over r, × Δt |

- **Units.** U = 1 m/s and L = 0.1 m are fixed constants of the recipe
  (`cardiacrows.programs`), and T = L/U.
- **Measure.** Every Δμ is measured in the grid's coordinates and made
  unitless with L and T.
- **Weights don't depend on sampling density.** Each family is an integral
  over its own domain and its rows are quadrature points, so a family's
  weight doesn't change with how densely it is sampled.
- **Collocation.** `from_boundary(domain, n)` spreads n points evenly in
  grid coordinates inside the domain.

## Modules

| Module | What |
|---|---|
| `clip.py` | `Clip`: loading, the coherent samples in (t, r, θ), the quality q |
| `domain.py` | `Domain`: the boundary curve over time, its inside test and wall records |
| `grid.py` | `Polar`: the grid's map, Jacobian factors and beam direction; `polar_space` |
| `programs.py` | the residual and loss programs (gsvk.Programs), U and L |
| `system.py` | `System` (the families), `from_boundary`, `Collocation` |

## Tests

```
GSVK_TEST_DEVICE=1 PYTHONPATH=~/gsvk:~/projects/rowsolve python -m unittest discover -s tests -t .
```

- `test_programs`: the physics through the polar factors against world
  coordinates, and the data rows.
- `test_system`: the clip, the domain, the collocation's evenness and
  measure, the weights' independence of sampling density, the row system,
  and a short solve.
