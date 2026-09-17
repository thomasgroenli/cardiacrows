# cardiacrows — design record

Written for engineers maintaining this package or authoring new row families for
cardiac colour flow. The README says how to run a fit; this file says why the rows look the
way they do, what was tried and rejected, and how to judge a result. The solver is
`vkjet` and its own record (`vkjet/DESIGN.md`) covers the contract this package authors
against; nothing here is a solver knob.

**Provenance.** The design is Thomas Grønli's: physics are rows, unwrapping are rows, the
wall is a field correctable through flow, velocity channels in the acquisition frame,
power weights as "physics should act as deprojector, inpainter and noise suppressor", and
the reading rules (judge on the video and the wrapped-back panel, never on proxies). The
implementations, the mixture separation, the cross-frame pairs and the grid graph were
Claude's proposals accepted under his direction. Every acceptance below is his verdict on
a video.

---

## 1. What the package is

A clip — the scanner's lag-one autocorrelation on the sector (`rho1`, `rho0`), its
B-mode, its ECG — becomes **one static row system**: a file with a content hash. `vkjet`
solves exactly that system. There is no privileged step before the solve: no unwrapping,
no segmentation, no smoothing, no clutter removal. Everything the reconstruction knows is
a row family with a mass, and the hash of the built system is the experiment's identity
(the accepted JA9EJG9O recipe is `0573d532420d4824`, identical whether built through
`Recipe` or the object API).

The unknown is a `CardiacField`: channels `(v_r, v_θ, −, p, I)` on the fit box
`(t, x, y=singleton, z)`, resolution given in world units (`cell_xz`, `cell_t`) and rounded
up to the dyadic ladder the solver's preconditioner uses. Time is padded by a few frames
so the periodic basis does not tie the last frame to the first.

## 2. The way in: basics first (2026-09-14)

On the first in vivo recordings an "improved" reconstruction was declared from GT-free
proxies (wrapped residual, peak ratio, curl coherence) and from reading video frames as
coherent jets. The user looked at the video: a complete failure, and the reference it was
ranked against had failed too. Neither had been checked against the raw data at the basic
level. The sequence that then produced the first accepted result, and is the validated way
onto any new data:

1. A B-mode + raw colour-flow overlay video; the user checks spatial and temporal
   alignment.
2. The sign convention from physiology (`+angle(rho1)` is toward the transducer).
3. A **bare data fit** (Doppler rows only) that must reproduce the colour flow.
4. Then one ingredient at a time: the frame change, wrap + Itoh, continuity, momentum,
   optical flow — each judged on the video.

Report what the raw data shows, not what the fit shows. Never rank two failed fits.

## 3. The acquisition frame (2026-09-15)

Velocity channels are `(v_r, v_θ)` with `e_r = (sin a, cos a)` along the beam and
`e_θ = (cos a, −sin a)`. A Doppler row is then the **fixed covector `(1, 0)`**: the lateral
channel has an exactly zero data gradient (checked bit-exactly: a data-only fit leaves every
`v_θ` coefficient at 0) and only physics rows move it.

Why this rather than a solver fix: in Cartesian channels the lateral channel is observed
weakly through the beam angle's variation across a cell, and a per-channel diagonal
preconditioner amplifies that weak observation up to 100× (see the vkjet record). The
per-node preconditioner that would have fixed it inside the solver was rejected because the
optimiser must stay blind to row semantics. Discarding the beam-divergence "information" by
construction costs nothing real and removes the artefact entirely.

Physics is written in polar components with the jet in Cartesian derivatives. The frame
coefficients ride the payload, six per collocation point:

```
p0..p5 = sin a, cos a, 1/r, cos a / r, −sin a / r, 1/r²
d/dr = sin a ∂x + cos a ∂z        (1/r) d/dθ = cos a ∂x − sin a ∂z
```

Continuity: `sin a ∂x v_r + cos a ∂z v_r + v_r/r + cos a ∂x v_θ − sin a ∂z v_θ = 0`.
Momentum is the 2D Navier-Stokes in polar components (`momr`, `momt`), scaled as flow5's
rows are: coefficients carry `Lh`, viscous terms `ν·Lh²` on second derivatives, so the
effective viscosity is `ν·Lh`. The table is verified against a numpy oracle to 5e-8
(`tests/test_polar_ops.py`); the oracle first disagreed by 0.9 rms until the viscosity
convention was matched, which is the usual failure mode of a hand-written reference.

What the frame costs: 2D continuity is paid for by the data (`v_r` residual 0.13 → 0.24
across the physics stack on JA9EJG9M). The imaged plane is far from divergence-free; the
missing term is out-of-plane flow. The next question there is which physics rows, not
which solver.

## 4. Row families

Every family builds rows on the field's box. Masses are multiples of the **reference
weight**, the total weight of the Doppler family, so the recipe is invariant to the number
of coherent samples in a clip.

### Doppler (`DopplerFamily`, reference)
One row per coherent sample (`|rho1|/rho0 > coh_min`, default 0.5): the raw wrapped
reading `s = −angle(rho1)/π · vNyq` (away from the transducer positive), covector `(1, 0)`,
modulus `m = 2 vNyq`, wrapped-Gaussian temperature `τ = 0.10` constant. With `wrap=False`
the row is a plain equality (the bare fit).

**Power weights** (`weights="mixture"`). The coherence mask lets two populations through:
blood (SNR well above the median, readings spread over the range, a hole below the clutter
filter cutoff) and the clutter filter's coloured stopband residual (~−2 dB, coherence just
over the threshold, readings piled at ±vNyq). 16 % of rows on JA9EJG9M, 33 % on
JA9EJG9K. Unit weights let that residual carry the same significance as a strong blood
reading and it produced spurious flow in quiet frames. The weight is

```
w = 1 / Var(phase estimate) × p_blood
Var = (1 − ρ²) / (2 N ρ²),   ρ = ρ_s · SNR / (1 + SNR)
```

with `N` the packet size, `ρ_s` and the noise floor estimated from the clip, and `p_blood`
the posterior of a two-Gaussian EM mixture on SNR in dB (blood = the higher-mean
component, σ floored at 0.5 dB). The residual is "not a noisy blood reading but a
different signal", so information = precision × probability. Effect: spurious quiet-frame
speed halved on all three clips, cores kept, high-weight rows unchanged. Inverse variance
alone was not enough. Itoh pairs inherit `min(w_i, w_j)`.

### Itoh pairs (`ItohFamily`)
The Itoh condition as rows on `v_r`: for a neighbouring pair `(i, j)`,
`∇v_r · (x_j − x_i) = wrap(s_j − s_i)`, one row at the midpoint, `m = 0`, weight
`mass × min(w_i, w_j)`. Exact in this frame (no mean-beam approximation).

- **Same-frame pairs are a surface vote.** Only the band around the wrap boundary votes for
  the branch; every interior row of an aliased core has a `vNyq` barrier. On JA9EJG9O the
  E-wave core crossed zero at the raw wrap boundary with same-frame pairs alone, and a
  still frame was misread as unwrapped (twice: on M and on O). **Cross-frame pairs** — the
  same sample in the adjacent frame, `t_mm = 0.3` mm per frame in the neighbour metric —
  vote at every sample at the onset of aliasing: a volume vote. They unwrapped O's core
  and the user's verdict was "unwrapping looks perfect now".
- **Graph.** `knn` (k = 8 in `(t, x, z)`) is anisotropic on a sector; `grid`
  (beam/range/frame neighbours) is the accepted default in the object API.
- **Constant mass.** The phantom used a geometric schedule 20 → 1 delivered by
  re-authoring the rows during the solve. In vivo the schedule was replaced by a constant
  mass of 20 because a row stream that changes under the solver is not an experiment
  file; the user: "the dynamic rows are a smell in general". It works because cross-frame
  pairs do what the schedule did.
- **Filters.** `w_min` drops pairs whose weaker endpoint is below 0.1 × the median weight
  (they carry the residual population's branch votes). A "zone" filter keeping only pairs
  with a large reading was tried, accepted, and **retracted**: a reading of 0.2 vNyq can be
  any velocity in `(vNyq, 3 vNyq)`, so small readings carry branch information too. Default
  zone 0.
- A marginal core (small, on a noisy clip) can flip back when the weights change; that is
  a branch decision at the threshold, read on the wrapped-back panel.

### Continuity and momentum (`ContinuityFamily`, `MomentumFamily`)
200 000 collocation points drawn once on the sector (`sector_colloc`, uniform in the
sector's area and in time), **fixed** across the solve, with `fuzz = 0.5` cells so each row
declares a measure. Redrawing the set every few steps was the earlier habit and was
dropped: with fuzz it added nothing and forced a rebind. Mass 0.3 each × reference weight
("increase physics weight" from 0.1, accepted). ν = 1e-3 (effective ν·Lh).

The physics rows are what turn the beam projection into a field: they deproject (move
`v_θ`), inpaint (carry the field through masked samples) and suppress noise (a weak
reading against physics loses). The power weights are what let them do the third job.

### Optical flow (`OpticalFlowFamily`, off in vivo)
The B-mode enters as data rows on the image channel `I` and couples to velocity through
`∂t I + u·∇I = 0` in polar form. On the CFD phantom this row is *false* (the indicator
there was a velocity threshold, not a material surface); in vitro, with a real wall
polyline, it was the best lever measured. In vivo at mass 0.005 it was invisible and it is
off by default. The wall-as-field design (wall = an implicit field corrected through flow,
segmentation as confidence-weighted data on that field) is the intended home for it.

### Static tissue (`TissueFamily`, in vitro)
`v = 0` at not-blood samples, weight `mass × (1 − p_blood)`. Built for the in vitro
phantom where tissue is rigid; in vivo tissue moves and the counterpart is the wall row
family still to be ported (indicator, skeleton, no-slip).

## 5. Reading a fit

- **Judge on the video.** A still is read charitably; a video is not.
- **The wrapped-back panel is the honest branch check**: raw / model / model wrapped back
  to `(−vNyq, vNyq)`. If the wrapped-back model reproduces the raw colour pattern including
  its sharp boundary, the branch is right; if the model crosses zero where the raw wraps,
  it is wrong. Branch *fractions* are meaningless (5.4 % "MSF-matching" branches were wall
  clutter).
- **Read the residual split by weight.** The all-row residual rises by design when the
  residual population is no longer fitted; the high-weight residual is the number.
- Never rank two failed fits against each other by proxies; a proxy can rank two fits only
  if one is known to be sound.
- The loss is the solver's metric; the video is the authoring's.

## 6. The accepted recipe (2026-09-15, three clips of one exam)

```
Doppler   coh > 0.5, wrap, τ 0.10, power weights (mixture)
Itoh      cross-frame grid pairs, t_mm 0.3, mass 20, w_min 0.1
Physics   continuity 0.3, momentum 0.3 (ν 1e-3), 200k fixed points, fuzz 0.5
Solve     BPX cold, 50 steps, cg 12, base grid (9, 10, 1, 11) × 4 stages
```

Accepted on JA9EJG9M, JA9EJG9O and JA9EJG9K: cores unwrapped on the wrapped-back panels,
spurious quiet-frame flow halved by the weights, vectors 84–92 % along-beam with a small
smooth lateral part. 55–68 s per clip on an RTX 3090; the optimisation stage is ~28 s,
the rest is row authoring and export. Clip quality (clutter through the coherence mask on
K) is the dominant remaining variable, not the stack.

In vitro (Paper 1 phantom, PIV reference), through this package with raw Doppler only:
vx 0.705/0.805, vz 0.767/0.760, RMSE 0.140/0.269 (cycle / systole) against DA-2021's RMSE
0.088/0.169. The gap is lateral amplitude and low-flow diastole noise; static-tissue rows
and grid pairs were the fixes found before the work was paused. The best in vitro result
so far (vx 0.815/0.853, vz 0.926/0.900, RMSE 0.075/0.137, wall sealed) came from the
vkflow five-field fit with a skeleton wall indicator and optical flow, which is why the
wall rows are the next port.

## 7. Lessons (dated)

| when | lesson |
|---|---|
| 2026-09-08 | the first in vivo artefact was temporal under-resolution, not physics: set the time knots from the folded sample spacing |
| 2026-09-08 | a GT-free noise floor exists: cross-beat frame pairs at the same phase (σ ≈ 0.12 m/s); sample the whole cycle before claiming a fit is at it |
| 2026-09-14 | proxies ranked two failed fits; basics first |
| 2026-09-15 | the lateral channel is unobserved; put the geometry in the rows, not the preconditioner |
| 2026-09-15 | same-frame Itoh pairs are a surface vote; cross-frame pairs are the volume vote |
| 2026-09-15 | a still frame was misread as unwrapped twice; use the wrapped-back panel |
| 2026-09-15 | unit weights let the clutter residual carry blood's significance; weight = precision × p_blood |
| 2026-09-15 | dynamic rows (mass schedules, redraws) are not an experiment; the file is |
| 2026-09-15 | the zone filter's reasoning was wrong (a small reading can be any branch); retracted |
| 2026-09-15 | knn neighbours are anisotropic on a sector; use the grid |
| 2026-09-15 | `make_rows` had dropped `fuzz` in vkjet: every "fuzzed" run before the fix was fixed collocation; claims retracted |
| 2026-09-17 | results go nowhere near the repo: summaries only, exports under `~/data` |

## 8. Open items

- **Clutter through the coherence mask** on noisy clips (K): branches spent on sector-wide
  clutter at ±vNyq. A data-quality item; the weights halve it, they do not remove it.
- **Out-of-plane flow**: 2D continuity costs the data. Candidate: a weaker continuity
  (mass, or a source term as a channel), or 3D acquisition.
- **Wall rows** (indicator, skeleton, no-slip) and the **Cartesian 3D+t operator set**
  (Navier-Stokes, continuity, optical flow) from vkflow: needed for volumetric data and the
  CFD phantom, the only 3D benchmark with truth (loader, evaluation, phase indices 6/50 and
  29/50 to port).
- **In vitro** (paused): lateral amplitude and early-diastole noise; the evaluator lives
  in vkflow's examples.
- **Stopping**: the fixed 50 steps is an implicit regulariser (spurious flow grows with
  convergence); the stopping rule exists with its statistical floor and is not used.
- **Per-step jitter under LM**: the gain ratio reads noise; block-fixed draws or a sample
  average, the user's call.
- **Multi-point rows**: the Itoh pair as an exact two-point row instead of a midpoint
  gradient; pressure differences and integral measurements follow.

## 9. Hygiene

Rows and results are not stored: `fit()` writes recipe, scores and trace summaries only
(`save="full"` is opt-in and gitignored); videos and diagnostics take the in-memory fit;
clip exports live under `~/data/<study>/<tag>`. The experiments that produced this recipe
live in the `vkflow` test repository's history.
