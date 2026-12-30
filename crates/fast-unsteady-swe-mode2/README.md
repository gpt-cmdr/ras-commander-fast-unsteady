# Mode 2: conservative shallow-water engines (experimental, never regulatory)

This crate holds Mode 2 of the fast-unsteady solver: two shallow-water engines that are **not**
HEC-RAS and are never graded against it.

| Physics | What it is |
| --- | --- |
| `swe-hll-tsg` | Explicit and shock-accurate: thrust-form pressure on the face tables, HLL donor split, tilted surface in cells that have a bed slope. |
| `swe-sx` | Semi-explicit on the HEC-RAS face rule: explicit almost everywhere, with the few cells that cannot be explicit solved implicitly as micro-islands. |

Mode 1 (`hecras-702`) is the regulatory engine and lives in other crates. Nothing here can change
a Mode 1 result: this crate does not depend on the Mode 1 solver crates, and the CUDA code is its
own translation unit in its own shared library.

## Mode 2b: `ras2025-explicit`

The module `ras2025` solves prepared HEC-RAS 2025 files with the explicit scheme of that program.
It shares only the opt-in and the provenance with the engines above, has its own key
(`physics.ras2025_explicit`, which `physics.mode2` does not cover) and is graded against HEC-RAS
2025. Its CUDA engine is a third library of its own (`ras2025_lts.cu`, `fu_gpu_r25_*`), loaded by
`ras2025::gpu` and held to the CPU bits. See [`docs/ras2025-explicit.md`](../../docs/ras2025-explicit.md).

## Quarantine

* **Opt-in.** An engine cannot be built without an `UnqualifiedMode2Token`. A command line gets
  one from `--allow-unqualified-feature physics.swe_sx` (or `physics.swe_hll_tsg`, or
  `physics.mode2` for both). Without it the run is refused with exit code 3.
* **Percolation guard.** `swe-sx` is for meshes where the implicit cells are isolated islands. If
  more than 10 % of the wet cells would have to be implicit (a river mesh at a long step), the
  step is refused with exit code 3 and the state is left untouched. Use `hecras-702` there.
* **Provenance.** Every result carries `PhysicsMode`, `RegulatoryParityQualified = 0`,
  `Native702ParityTier = NON_PARITY_CONSERVATIVE_SWE` and `FormalProofPacks` as attributes of
  `Results/Unsteady/FastUnsteady/Mode2`, and the same fields in its receipt.

## One step

Both physics carry cell volumes and face-normal velocities, and share one step:

1. Cell velocity vectors are rebuilt from the face velocities (Perot).
2. Each face gets the momentum its upwind cell carries in: real two-dimensional, conservative
   upwind advection of the face-normal momentum.
3. Each face is advanced: advection, pressure, and Manning drag in closed form. Its flux is the
   area times the new velocity (`swe-sx`) or the HLL donor split (`swe-hll-tsg`).
4. `swe-sx` only: a face that would break the proved stability bound is charged to its cells, and
   the cells that cannot pay become implicit. Their stages are solved per island (below).
5. A proved limiter scales the outflow of any cell that would be overdrawn, the volumes are
   updated from the limited fluxes, and stages follow from the cell tables.

The volume update is in flux form, so volume is conserved to rounding, and the limiter cannot
leave a cell below zero whatever the step.

### Micro-islands

An island's unknowns are the new stages of its cells:

```text
V_i(x_i) + sum_j W_ij (x_i - x_j) = rhs_i
```

`V_i` is the cell's volume table. Each island is solved by Newton's iteration with full steps and
no line search: the tables are convex and the faces form an M-matrix, so the stages fall
monotonically onto the solution after the first step. Every linear system is solved exactly by
Kron reduction (cells with one or two neighbours are eliminated without fill; a tree island leaves
no dense core) and a dense Cholesky factor of what remains (refused over 256 unknowns).

## Proved arithmetic

The limiter (`fdonor`), the stability checks (`fsecant`, `fjury`), the HLL split (`fhll`), the face
table (`fktab`) and the edge charge (`fcharge`) are Rattle-proved kernels. `src/proved.rs` is a
transcription with the same operation order; the CUDA engine includes the original headers,
unchanged, from `fast-unsteady-gpu-dw-cuda/cuda/mode2_proved/` (checksums in `SHA256SUMS` there).
The proofs are about the Rattle crates. The copies are tested, not proved.

| Kernel | Used by |
| --- | --- |
| `fdonor` | every engine here except `ras2025-explicit`, with global and local steps |
| `fktab` | the same (the search for the table row is not proved) |
| `fcharge` | `swe-sx` with global steps |
| `fsecant`, `fhll` | `swe-hll-tsg` |
| `fjury` | no engine; only its unit test |

`solve --physics swe-sx` runs local steps, so it uses `fdonor` and `fktab`. The `FormalProofPacks` attribute of a result
names the packs of the engine that made it. Results made before PR #243 name all six for every engine.

Unit tests guard the copies: `the_proved_headers_match_their_checksums` (the headers) and
`the_transcriptions_give_the_bits_of_the_headers` (`src/proved.rs`).

Only `+ - * /` and `sqrt` are used, comparisons are written out instead of `min`/`max`, sums run
in a fixed order, and the cube root of the drag is a fixed iteration from a bit-pattern seed. The
result is the same bits on every thread count and on the GPU.

## CUDA engine

`swe_mode2_engine.cu` builds into `libfast_unsteady_gpu_mode2.so` (`fast_unsteady_gpu_mode2.dll`)
with the C ABI `fu_gpu_m2_*`, by the Mode 2 block at the end of `build_plugin.sh` /
`build_plugin.ps1`. It is compiled with `-fmad=false`; in addition every device operation is an
explicitly rounded intrinsic, so a build with `-fmad=true` gives the same bits (the build script
can make one to prove it: `FU_M2_FMAD_PROBE=1`).

All kernels gather: a face reads its two cells, a cell reads its faces. There are no scatter
atomics. Island solves run on the host for both engines, on the same numbers.

Point `FAST_UNSTEADY_GPU_MODE2_LIB` at the library. Device `-1` is the library's host reference
(the same kernels as plain C++), which needs no GPU.

## Local time stepping

`lts` marches the explicit form of `swe-sx` with a step per cell. A cell's limit is the harmonic sum
of its volume, wave and mixing limits (`1/dt = 1/dt_vol + 1/dt_wave + 1/dt_diff`; the drag is taken
in closed form and sets no limit). Limits are rounded down to a power of two of the smallest one: level `l` steps
`2^l` base steps at once, up to `l_max`.

One period is `2^l_max` base steps. Time is counted in whole microseconds, so every storm ends its
window exactly.

1. **Levels.** Cells ahead of a front take the level of the front, `rings` neighbours deep. Then the
   halo rule: a face steps with its faster cell, and a cell never steps further than its faces.
2. **Lists.** Cells and faces are sorted by level, in mesh order within a level. The levels that step
   together are a prefix of the list, so a base step is one launch per kernel, whatever the levels.
3. **Fluxes.** A face's volume is limited once, over its own step, by the proved donor limiter, and
   leaves one cell as it enters the other. Water for a slower cell waits in a per-face account until
   that cell steps. Volume is conserved to rounding.
4. **Guard.** After the period every cell is looked at once. A negative volume, a stage a metre
   above everything around it, or a step three times over the new limit of a cell with water in it
   sends the storm back to the start of the period with tighter limits. The repeats are in the
   record, and so are the overruns of cells that hold no more than a film, which are not repeated.

With one level the engine gives the bits of the explicit engine. Storms of a batch have their own
levels and clocks and give the bits they give alone.

`drd` (off by default) hands the volume change of a few cells with little storage out over their
neighbours, `d_eta = P S^-1 P^T dV`, and lifts their limits.

Rings are not in the published rule. Without them a front runs into cells that were given long steps
while they were calm, and Stoker's bore is 1 % to 5 % slow on every mesh.

The engines are `lts_cpu` (the reference) and `lts_gpu` over `swe_mode2_lts.cu`, which builds into
`libfast_unsteady_gpu_mode2_lts.so` (`FAST_UNSTEADY_GPU_MODE2_LTS_LIB`). They give the same bits.

## Eddy viscosity

With local steps only, and off unless a coefficient is positive. On every face

```text
nu = (D_L cos^2 + D_T sin^2) u* h + (C_s dx)^2 |S|
```

with the angle between the velocity and the face normal, `u* = |V| sqrt(g) n / R^(1/6)`, and `|S|` from the
velocities of the neighbouring cells. The face moves `nu A (V_b - V_a) / d` of momentum per time
from one cell to the other. `nu` is held under `sqrt(g h) d / 4`, cells with no more than a film take
no part, and neither do faces on the edge of the area. A cell adds `2 sum(nu A / d) / V` to its rate.
Across a change of level each side takes the exchange at the start of its own step, as it does with
the advected momentum. The coefficients are the plan's `2D Longitudinal`, `Transverse` and
`Smagorinsky Mixing Coefficient` (`native_drive::plan_eddy`). A plan with the non-conservative form
and a coefficient is refused: give the coefficients yourself to run it.

## Boundary lines, storage areas, structures and breaches

`drive::Drive` describes them, `Drive::install` builds them into the mesh, and `native_drive::read`
fills one from a HEC-RAS plan (HDF file, and the `.b##` file for gates, breaches and storage-area
inflow). With local steps only.

* A **storage area** is one more cell with its own volume table, so the limiter, the levels, the
  rollback and the mass account hold for it as for any cell.
* A **boundary line** face joins a ghost cell to the area. A flow hydrograph is spread over the line by
  conveyance at one stage and goes linearly over a step, so its whole volume enters. Normal depth
  is `Q = K(eta) sqrt(S)` face by face. A stage hydrograph drives the momentum equation.
* A **structure** face joins the storage area to the area. Its flow is the sum of the weir, the sluice
  gates and the breach over the stretch of that face, by the laws Mode 1 grades against HEC-RAS 7.0.2
  (`structures`), written again on `+ - * / sqrt`. The tail water of a sloping crest or a breach side is
  read at the ends of the whole piece.
* A **connection inside the area** with overflow by the 2D equations is a line of ordinary faces with the
  crest line as their table. A breach cuts new tables into them between two periods. The knots of a
  cut face run up from its lowest point by `max(range / 50, 0.5 ft)`; above the last one it widens only by
  the parts wet at that knot, so where a knot lands on the crest itself, the crest beside the opening conveys
  nothing. The momentum balance of such a face is the one of every other face.
* A **breach** grows on the host, one period at a time, and a period that is undone has not grown it.
  While one grows no period is longer than the plan's step. None starts in the first step of the plan. Its
  head water is the pool, or the higher of the two cells beside it inside the area. There a pipe never grows
  past the crest, and it falls in when its last top and the growth of the step reach the crest.

The laws differ from Mode 1 in these places. The submergence factor of an ogee crest goes to zero with
the head difference, so that level water stays at rest to the bit. Flow back over a structure follows the
same law with the sides swapped. The beds of the cells beside a cut connection stay as they are. Water never runs
back out of a dry cell; HEC-RAS lets it, where the ground behind a crest is higher than the pool.

Refused, by name: culverts, radial gates and gates on an ogee crest, connections between two storage
areas or from the 2D area down to one, ogee crests with another approach height than 0.6 of the design
head, sloping crests at a storage area, connections inside the area that use the weir equation, flow
hydrographs that turn negative, rating curves, and a start after a breach has begun. A mesh with a breach runs
one storm at a time.

## Rain

The rain comes from the saved rows of the native result. A run says which kind it used
(`hecras::Forcing`, `rain_forcing` in the receipt):

| Kind | When |
| --- | --- |
| `none` | The plan has no rain, or it is switched off, and HEC-RAS booked none. |
| `net-excess` | `Cell Cumulative Excess Depth` is in the file. |
| `lossless-precipitation` | Only `Cell Cumulative Precipitation Depth` is, and the plan has no infiltration layer, infiltration output or evapotranspiration. |

Everything else is refused before a step is taken: rain without either depth, rain with losses and no
excess, depths that are all zero while HEC-RAS booked a rain excess, and depths that are negative or not
finite. A run without its rain closes its volume perfectly, so nothing later would show it.
`m2_lts --event` rains the plan's own grid instead and does not model losses.

## Checks

```text
cargo test -p ras-commander-fast-unsteady-swe-mode2
```

covers the Stoker dam break (bore speed and volume closure), steep sheet flow against the Ritter
bound, ponds at rest (bitwise), a two-dimensional dam break (symmetry), thread-count
independence, Kron reduction against a dense solve, island convergence (nearly dry cells, steep
tables, overdrawn islands), the percolation refusal, the opt-in, the provenance round trip, and
hostile steps that must not produce a negative volume. One test is ignored unless the CUDA library
is present:

```text
FAST_UNSTEADY_GPU_MODE2_LIB=<library> cargo test -p ras-commander-fast-unsteady-swe-mode2 -- --ignored
```

`tests/lts.rs` and `tests/drive.rs` do the same for the local steps and for driven areas
(`FAST_UNSTEADY_GPU_MODE2_LTS_LIB`): level water at rest to the bit through a dam with gates and an open
breach, the mass of a breaching dam, the integral of a flow line, normal depth, and the decay of a shear
layer by the viscosity.

Examples:

* `m2_gate <out.json>`: the analytic gate on the CPU engine.
* `m2_real --hdf <native result> --rows a,b --out <json>`: a march over a real mesh between two
  saved rows of a native result, boundary stages and rain excess taken from that result.
* `m2_gpu --out <dir> --analytic --real ...`: CPU against CUDA, bit for bit, and throughput.
  With `--lockstep` the two engines are driven as one and compared after each half of every step
  (flags, every face, every cell, the state): a difference is reported with its step, array,
  elements and values. A device error names the kernel it came from; set
  `CUDA_LAUNCH_BLOCKING=1` to have a fault inside a kernel reported at that kernel.

* `m2_lts --hdf <native result> --rows a,b --out <json>`: local or global steps over a real mesh, on
  the CPU or the GPU, one storm or a batch, compared with the rows another run saved. With `--driven
  --sidecar <plan.b##>` the plan's own lines, storage areas, structures and breaches drive the area.
  `--breach-at <node>,<hours>` begins a breach at a given time, to grade its hydraulics apart from its
  trigger: a trigger stage the head water only just reaches turns on differences of 0.01 ft.
* `m2_lts_stoker <json> [N ...]`: bore speed, mass and work over split cells.
* `m2_lts_diag --hdf <native result> --rows a,b --out <json>`: how many step-limiting cells stand on
  the 1 % storage floor of their volume table, and how many wet faces have a bed step deeper than
  the water below it.

`test_swe_mode2` (C++, next to the engine) checks the library on its own.

## Limits

* Not HEC-RAS: no parity claim, and no grading against native results. The stage differences that
  `m2_real` reports are a measure of the scheme.
* One 2D flow area: no 1D reaches and no pumps. Without a drive, boundaries are imposed stages on the
  cells along external boundary lines; rain enters as a volume source.
* Boundary lines, structures and eddy viscosity run with local steps only (`lts_cpu`, `lts_gpu`). The
  engine without them refuses such a mesh.
* The jet through a breach inside the area is the one of a momentum balance, not of HEC-RAS's SWE-ELM. On
  BaldEagle p01 the levee breach peaks at 19,358 cfs in SWE-ELM, at 11,408 cfs in HEC-RAS's own SWE-EM and at
  13,147 cfs here. The breach starts at 40.19 h, 43.75 h and 42.76 h, when the river reaches its trigger.
* With `l_max` 3 and `f_cfl` 0.7 the river of BaldEagle p01 gets a ripple from cell to cell after 66 h of
  72, up to 2.3 ft high. Between hour 66 and hour 67 the RMS gap to `l_max` 5 over 431 deep channel cells
  grows from 0.010858 to 0.430331 ft, 39.6 times, while no guard objects and the volume closes. It does not
  with `l_max` 4 or 5, or with `f_cfl` 0.5. The cause is not known. An area with structures or breaches is
  therefore refused with `l_max` 1 to 3 at an `f_cfl` of 0.7 or more, unless `accept_unstable_levels`
  (`m2_lts --accept-unstable-levels`) asks for it. One and two levels were not tried on that event.
* A storage area of 1e10 ft3 rounds its volume to 2e-6 ft3 at every change. That is most of the mass error of
  a long run with one: about 1e-13 of the volume, larger or smaller by chance with `l_max`.
* `swe-hll-tsg` is explicit: on a mesh with very short faces its step is bounded by them.
* `swe-hll-tsg` takes its accuracy on slopes from the tilted surface, which needs a bed plane per
  cell. A HEC-RAS sub-grid mesh gives none, so there it is the flat-stage form, which over-runs
  steep terrain: it stays conservative and non-negative, but it is not an accuracy case. Use
  `swe-sx` on such meshes.
* Micro-islands lift the stability bound of a short cell, not the limiter's bound: in one step a
  cell passes on at most what it holds plus what cells that can afford their own outflows send it.
  A chain of cells that each turn over more than their volume per step is therefore throttled, and
  a front crossing it arrives late.
* `swe-sx` refuses river-like meshes (see the percolation guard).
* Local steps are for the explicit form of `swe-sx` only: no micro-islands and no `swe-hll-tsg`.
* The defaults are `l_max` 5 and `f_cfl` 0.7, the values the command line runs. At 0.85 the explicit
  scheme itself rings behind a sharp bore, on global steps too: on the finer dam-break meshes the front
  can no longer be graded.
* On the `fast-unsteady` command line only `solve --physics swe-sx` runs, from the saved rows of a plan
  with a result.
