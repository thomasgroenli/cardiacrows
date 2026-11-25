# cardiacrows on rowsolve — design

**Status: design (2026-10-19), nothing built.** This is for whoever builds the move and
for the owner's rulings in §11. rowsolve reached parity with vkjet on both its conditions:
the CFD phantom, and in vivo on 2026-10-19 (JA9EJG9O, `notebooks/fit_invivo_rowsolve.ipynb`).
By rowsolve's DESIGN.md, cardiacrows now moves to rowsolve's API, and vkjet leaves
cardiacrows.

The bridge that reached parity, `scripts/fit_rowsolve.py`, builds vkjet rows and converts
them to rowsolve terms by operator. This design removes the rows: each family states its
terms directly. What the bridge established carries over unchanged:
- the term programs;
- the field on rowsolve's terms;
- the quadrature at the rows' cells;
- the readings through an evaluator.

The objective after the move is the bridge's objective. That makes the bridge the
regression reference (§9).

## 1. What moves and what stays

**Stays.** The domain, in numpy and free of the solver:
- `Clip`: loading, coherent samples, power weights;
- `frame.py`: geometry, `sector_colloc`, `to_cartesian`, and `polar_residuals`, the
  physics oracle;
- the Itoh pair graphs (the pair selection in `itoh_rows` and `itoh_rows_grid`);
- B-mode sampling;
- `Wall`: loaders, distance, frame components, IRLS weights;
- the readings: branch statistics, wrapped-back panel, residual split, videos;
- `tools/export_ge.py`.

**Goes.** The row schema and everything else of vkjet:

| today (vkjet) | after |
|---|---|
| `make_rows`, `data_operator`, `OperatorTable`, `SLOT_*` | a family's `rowsolve.Term`s: a program over a jet, payload columns, constants |
| `merge_row_sets`, `rows_hash`, `save_rows` / `load_rows` | `CardiacSystem` holds its terms; the hash in §4; no row file (D7) |
| `vkjet.system.Field`, `RowSystem`, `Solve`, `FitResult` | `CardiacField` → `rowsolve.Field`; cardiacrows' own `CardiacSystem`; `rowsolve.GaussNewton` + `BPX`; `rowsolve.Result` |
| `Context`, `Axes`, `ApplyForward`, `gather_fields_jet` | `result(x)` and `result.dx(d)(x)` (gsvk `x @ (A @ c)`) |
| `fit_rows` | `rowsolve.solve` |
| `Reporter`, `as_reporter` | rowsolve's reporter (its DESIGN §6; D5) |

`cardiacrows/_solver.py`, the one place vkjet is named, is deleted. The dependency list
becomes gsvk and rowsolve (from source, like volkano from GitHub), numpy, and scipy.

## 2. The field

`CardiacField.from_clip(clip, cell_xz, cell_t, levels=4, period=0)` builds a
`rowsolve.Field`. The bridge's rules hold:

- **Axes** `(t, x, z)` for a sector clip (D1).
- **Channels** `(v_r, v_θ, p, I)`, always four. Measured on the accepted recipe, which
  has no image rows: the unobserved `I` channel is inert, with its coefficients exactly 0
  and the same loss to every digit. Four channels also solve faster than three, 93–99 ms
  a step against 153–156 ms. Declaring channels per family would cost time and buy
  nothing.
- **Boundaries.** Clamped cubics on x and z. On t, a clamped cubic for a clip, or a
  periodic knot vector (no padding) on `[0, period)` when `period > 0`. No time pad:
  `t_pad_frames` only kept vkjet's periodic basis from tying the last frame to the first.
- **Box.** The samples' span widened by 1e-3 of a finest cell at each end of a clamped
  axis. A knot vector is periodic, so a sample exactly at `hi` reads the left end's piece
  (measured), and the Doppler samples sit exactly at `X.max()`.
- **Resolution.** World-unit cells rounded up to the dyadic ladder, as today.
  `base_grid` stays as the alternative.
- **`Lh`**, the physics length scale, comes from the clip's sector
  (`max(x extent, r_max)`), not from the widened box. The objective's scale then does
  not depend on the margin.

## 3. Families build terms

A family has `name`, `build(system) -> [rowsolve.Term]` and `describe()`. A reference
family (Doppler) also has `weight`, the total row weight it built; the system reads it
before the other families build, as `reference_weight` does today. Masses keep their
convention: a multiple of the reference weight, spread over the family's samples.

| family | term(s) | residual | payload |
|---|---|---|---|
| Doppler | one | `√w (v_r − s)`; with `wrap`, `rowsolve.losses.wrapped` at period `√w·m`, temperature `τ` | `s, √w`; constants `m, τ` |
| Itoh (grid / kNN) | one | `√w (Δ·∇v_r − wrap(s_j − s_i))` at the midpoint | `Δt, Δx, Δz, Δs, √w` |
| continuity + momentum | one, three residuals (D3) | polar forms of `physics_ops`, `√(w/k)` per equation | `sin a, cos a, 1/r` at each node |
| optical flow (+ B-mode) | two | `√(w/k) Lh (I_t + v·∇I)`; `√w (I − i)` | frame at nodes; `i, √w` |
| tissue | one, two residuals | `√w v_r`, `√w v_θ` | `√w` |
| wall image | one | `√w (I − indicator)` | `indicator, √w` |
| wall flow | one | optical flow at its own points, without B-mode rows | frame |
| no-penetration, no-slip | one each | `√w (c_r v_r + c_θ v_θ − v_n)` | `c_r, c_θ, v_n, √w` |

**Quadrature.** A family with `k > 0` puts `k` nodes in the finest cell of each of its
collocation points (`rowsolve.cell_samples(cells=...)`, seeded by the family's seed), and
the beam geometry is evaluated at each node. `k = 0` puts the term at the points. The
200k-point draw and its cells are kept: putting nodes in every cell of the sector would
be a different objective, a recipe change to be judged on the video, not part of this move.

## 4. The system and its identity

`CardiacSystem(field)` has the same author surface as today: the `add_*` methods, `build`
(once, static), `summary`, `fit`. It no longer subclasses vkjet's `RowSystem`.

**The hash is the experiment** (DESIGN §1), so the hash must cover what the solve sees:
- the field's knot vectors, orders and channel count;
- for each term, in family order: name, jet, positions, payload, constants, and the
  program and loss themselves.

Arrays and constants hash directly. A program does not: its constants are baked in when
it is traced (`Lh`, `ν Lh²`, the channel indices), so neither its source nor the family's
parameters identify it. Hashing the parameters would miss a code change that keeps them.
Its canonical form is the traced graph, which gsvk builds and does not expose (D4).

The arrays need the same permutation invariance as today's hash. vkjet's `rows_hash`
got it by sorting the rows: 14 s on the in vivo system's 7.9M rows, paid twice per
notebook build. Since 2026-10-19 cardiacrows hashes with `rows.system_hash` instead, and
computes it once per system: two 64-bit fingerprints per row, sorted and hashed, in
0.8 s on one thread, with the same invariance (one ulp anywhere changes it, a
permutation does not). `Term.digest` uses the same construction on a term's positions,
payload and constants.

## 5. The solve

`Solve` (vkjet) becomes `rowsolve.GaussNewton(steps, cg_iters, stop_rel, stop_window,
precond=BPX(floor))` with a gsvk device. Its options map as follows:

| `Solve` field | after |
|---|---|
| `bpx`, `bpx_floor`, `steps`, `cg_iters`, `stop_rel`, `stop_window` | same meaning |
| `gpu` | `gsvk.device(i)`: the same Vulkan enumeration |
| `seed` | gone: nothing stochastic remains |
| `verbose` | the reporter (D5) |
| `multipliers*` (ALM) | not carried. A rowsolve gap (per-sample leverage in gsvk), and on vkjet it already fails for quadrature rows |
| `minibatch`, `batch_tol` | not carried; unused by any recipe. A rowsolve gap |

A warm start (`fit(init=...)`) maps to `solve(init=...)`. `stop_rel` works today; vkjet's
measured gradient floor, and its warning when `stop_rel` sits at or below it, is a rowsolve
item. No recipe sets `stop_rel`. Recipe `snapshots` need the coefficients at a step: a
small rowsolve change, the live coefficient tensor in the callback's info.

## 6. Results and readings

`CardiacResult` wraps a `rowsolve.Result`:
- `__call__(x)`, `cartesian`, `on_grid`, `scores`;
- held-out physics scores from `result.dx`, replacing `gather_fields_jet` and still
  checked against `polar_residuals`;
- branch statistics, the wrapped-back panel, the residual split and the videos, with the
  result as the evaluator (they already take `ev=`).

The diagnostics take a result, or a saved fit that loads into one, instead of a dict or
a directory. `Evaluator` (vkjet) goes.

**Saved fits.** `coef.npz` carries the coefficients plus the field: the knot-vector arrays
with their padding, the orders and the channels, which are enough to rebuild the space.
`load_fit` returns a result.

## 7. Recipe and `fit()`

`Recipe` + `fit()` is "the dataclass form of the same system". Today it re-implements the
families instead of building them (D8). Its fields map onto the families and the solve.
These go:
- `t_pad_frames`, and the y entry of `base_grid`;
- the dynamic-row options `itoh_w0`, `redraw` and `resample_every` (D6).

The defaults disagree today. `Recipe(itoh_graph="knn")` builds kNN pairs, while DESIGN §6's
accepted recipe and `ItohFamily` say grid pairs. One recipe has to win (D8).

## 8. Gaps this needs from below

| layer | what | for |
|---|---|---|
| gsvk | a program's canonical digest: the traced graph serialised (ops, leaves, float32 literal bits, outputs) and hashed, for a given jet, payload width and constants | the system hash (§4, D4) |
| rowsolve | `Term.digest()`: arrays, jet, constants, and the program's and the loss's digests | the system hash |
| rowsolve | the reporter (its DESIGN §6): tagged lines and one progress line | `verbose`, the `[tag]` lines cardiacrows prints |
| rowsolve | the coefficients in the callback's info | `snapshots` |
| rowsolve | the measured stopping floor (optional) | `stop_rel` with its warning |

Not needed: ALM, minibatching, multi-point rows (the Itoh pair stays a midpoint gradient;
DESIGN §8's open item is unchanged).

## 9. Tests and the regression gate

- `test_polar_ops`: the physics programs against `polar_residuals` on a rowsolve field,
  replacing the check of vkjet's operator table.
- `test_rows`, `test_wall`: each family's term residuals at a known field (Itoh exact on a
  linear field, the Doppler covector, the wall covectors in the frame). Today these
  assertions read row columns.
- **The gate**, before vkjet is removed: on JA9EJG9O the new API reproduces the bridge's
  fit, with the same terms and nodes, so the losses agree to the float32 atomic order
  (1.2e-5 between two bridge runs) and the branch panels match.
- `tests/test_rowsolve_terms.py` (terms against vkjet's oracle) and the bridge script are
  retired with vkjet. The parity they record stays in git history and in the in vivo
  notebook.

## 10. Build order

1. gsvk: the program digest (its own design note there). rowsolve: `Term.digest`, the
   reporter, the coefficients in the callback.
2. cardiacrows: `CardiacField` on rowsolve; the families as terms (ported from the bridge);
   `CardiacSystem` with its hash.
3. Results, readings, videos and saved fits on `rowsolve.Result`.
4. `Recipe` and `fit()` on the system.
5. Tests ported; the gate (§9) on JA9EJG9O.
6. vkjet removed: `_solver.py`, the bridge script and its test, the pyproject, README
   and DESIGN references (DESIGN §1's time-pad sentence; "vkjet solves exactly that
   system").
7. Notebooks (D9).

## 11. Decisions

For the owner to rule. A recommendation comes first.

- **D1. Positions.** World positions become `(t, x, z)` everywhere: clip samples, walls,
  collocation, diagnostics. The singleton y was vkjet's 4D-only kernels; a volumetric
  clip would bring a real y. *Alternative:* keep `(t, x, 0, z)` on the data side and drop
  y at the term boundary, as the bridge does. That touches less, but carries a dead
  column in every array and API.
- **D2.** Settled by measurement: four channels (§2).
- **D3. Co-located physics.** Continuity and momentum become one `PhysicsFamily(cont=,
  mom=, nu=, n_colloc=, k=)` with per-equation masses: one term, three residuals, one
  set of nodes. `add_continuity` and `add_momentum` remain as authoring sugar that set its
  masses. *Alternative:* keep two families and fuse terms with identical positions
  automatically. That is a hidden rule.
- **D4. Identity.** The system hash from the gsvk program digest plus `Term.digest`
  (§4, §8). *Alternative:* hash the family parameters and the package version, which
  misses code changes.
- **D5. Reporting.** Build rowsolve's reporter (its DESIGN §6) and use it here.
  *Alternative:* a reporter inside cardiacrows.
- **D6. Dynamic rows** (`itoh_w0` schedule, `redraw`, `resample_every`) are dropped. They
  were kept "only for comparison", and DESIGN §7 calls dynamic rows not an experiment.
- **D7. No row file.** `system.npz` and `fit_file` go. A system is code plus data, and
  the hash with the recipe reproduces it. `coef.npz` stays, opt-in (§6).
- **D8. One code path.** `Recipe` builds a `CardiacSystem`, with the same hash for the
  same settings by construction. Its Itoh default becomes grid, the accepted recipe's
  (DESIGN §6), which changes `Recipe()`'s system. *Alternative:* keep `fit()` separate.
- **D9. Notebooks.**
  - `fit_row_system` and `fit_default_setup` are ported and re-executed.
  - `fit_invivo_cellquad` (the quadrature schema on vkjet) and `fit_invivo_rowsolve`
    (parity) stay as dated records, with a header line saying what they ran on, and are
    not re-executed.
