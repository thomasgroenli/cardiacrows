# cardiacrows

Cardiac colour-flow reconstruction as **rows** for the [vkjet](https://github.com/thomasgroenli/vkjet)
solver. A clip (the scanner's lag-one autocorrelation estimates on the sector, its B-mode, its
ECG) becomes one least-squares row system; vkjet solves exactly that system; nothing here is a
solver knob and nothing privileged runs before the solve.

```python
from cardiacrows import Clip, CardiacField, CardiacSystem, Solve
clip   = Clip.load("~/data/invivo/JA9EJG9O")          # data.npz (+ bmode.npz) from tools/export_ge.py
field  = CardiacField.from_clip(clip, cell_xz=1.2e-3, cell_t=30e-3)   # the unknown, resolution in world units
system = CardiacSystem(field)                          # the objective: row families, masses x Doppler weight
system.add_doppler(clip, coh_min=0.5, weights="mixture", wrap=True, tau=0.10)
system.add_itoh(clip, mass=20, graph="grid")
system.add_continuity(mass=0.3, n_colloc=200_000, fuzz=0.5)
system.add_momentum(mass=0.3, nu=1e-3, n_colloc=200_000, fuzz=0.5)
print(system.summary()); system.hash                    # the experiment's identity
res = system.fit(Solve(bpx=True, steps=50, cg_iters=12, gpu=0))   # convergence devices only
res.scores(); res.branch_panel([20, 21], out_png="b.png"); res.video("vectors.mp4")
```

`Recipe` + `fit()` remain as the dataclass form of the same system (identical rows and hash for the same settings).

```bash
PYTHONPATH=~/projects/volkano python scripts/fit.py data/JA9EJG9O runs/JA9EJG9O --gpu 1
python scripts/diag.py  data/JA9EJG9O runs/JA9EJG9O --frames 20,21,22,23   # wrapped-back panel
python scripts/video.py data/JA9EJG9O runs/JA9EJG9O --stills 15,21         # vectors over B-mode
```

## The design (Thomas Grønli)

- **Physics are rows.** Collocation points are explicit rows; a PDE is a measurement; a
  regularisation weight is a row weight. The solver has no implicit regulariser.
- **Unwrapping are rows.** A Doppler row keeps its raw wrapped reading and carries the modulus
  `m = 2 vNyq`: it asserts the congruence `r ≡ 0 (mod m)`. Unwrapping happens in the solve,
  driven by Itoh pair rows `∇v_r·(x_j − x_i) = wrap(s_j − s_i)` on neighbour pairs. Same-frame
  pairs alone are a *surface* vote and lose to an aliased core's loss barrier; cross-frame pairs
  (the same sample in the adjacent frame) vote at every sample at the onset of aliasing.
- **The acquisition frame.** Velocity channels are `(v_r, v_θ)`, so a Doppler row is the fixed
  covector `(1, 0)`: the lateral channel is exactly unobserved by the data and only physics moves
  it. In Cartesian channels a diagonal preconditioner amplifies the weakly observed lateral
  channel by up to 100× (beam-divergence noise); in this frame there is nothing to amplify.
  Physics is written in polar components with the jet in Cartesian derivatives.
- **Power weights.** The clutter filter's stopband residual is coherent, low-power, and reads
  ±vNyq. The row weight is the inverse variance of the lag-one phase estimate times the
  posterior that the sample is blood at all (a two-Gaussian mixture on SNR, fitted on the clip).
  A low-power measurement does not carry the significance of a high-power one.
- **The wall is a field.** The B-mode enters as data rows on an image channel and couples to the
  velocity through optical flow (off by default in the in vivo recipe). A known wall (`Wall`:
  surface points, in-plane normals, normal speed — from a phantom's registration file or a
  segmentation mask) enters the same way as a skeleton indicator on `I` plus wall-flow rows,
  and/or as no-penetration rows `n·u = v_n` and IRLS-weighted no-slip rows in the frame.

`DESIGN.md` is the record behind this: the way in on new data, the frame, each row family
with what was tried and rejected, how to read a fit, the accepted recipe, and the open items.

## Modules

| module | what |
|---|---|
| `clip.py` | `Clip`: load an export, coherent samples, the fit box, power weights |
| `frame.py` | the acquisition frame: payload coefficients, `(v_r, v_θ) → (u, w)`, sector collocation, the polar residual oracle |
| `rows.py` | row families: `doppler_rows`, `itoh_rows`, `physics_ops`/`physics_rows`, `bmode_rows` |
| `wall.py` | `Wall` (records, phantom file, segmentation mask) and its rows: `wall_image_rows` (skeleton / tent / band), `no_penetration_rows`, `no_slip_rows`, `noslip_irls_weights` |
| `system.py` | the object API: `CardiacField`, row families, `CardiacSystem.add_*`, `CardiacResult` (evaluate, diagnose, render) |
| `recipe.py` | `Recipe` (accepted defaults) and `fit` (author → solve → score → write), the dataclass form |
| `diagnostics.py` | the wrapped-back branch panel, residual split by weight, spurious-flow measure |
| `video.py` | raw colour-flow overlay; model vectors over B-mode |
| `tools/export_ge.py` | GE recording → `data.npz`, `bmode.npz`, `ecg.npz` (runs in the doppler_lib environment) |

## Reading a fit

Judge on the video, and check a branch on the wrapped-back panel: if the model wrapped back to
`(−vNyq, vNyq)` reproduces the raw colour pattern including its sharp boundary, the branch is
right; if the model crosses zero where the raw wraps, it is not. Read the residual on the
high-weight rows, never the all-row residual, which rises by design when the residual rows are
no longer fitted. Never rank two failed fits against each other by proxies.

## Dependencies

vkjet (and its Vulkan binding volkano) from source on `PYTHONPATH` (`$VKJET` overrides the
default `~/projects/vkjet`); numpy, scipy; matplotlib + ffmpeg for the videos. Tests:

```bash
PYTHONPATH=~/projects/volkano python tests/test_polar_ops.py   # operator table == polar oracle
PYTHONPATH=~/projects/volkano python tests/test_rows.py        # Itoh exactness, Doppler rows, weights
PYTHONPATH=~/projects/volkano python tests/test_wall.py        # wall covectors in the frame, indicator forms, mask -> wall
```

The experiments that produced this recipe live in the `vkflow` test repo (docs/invivo).
