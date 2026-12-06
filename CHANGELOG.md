# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
`-exp` marks an experimental release.

## Unreleased

### Release-parity tree compare
- `harness/tree_compare.py` (now in the repository, with tests in `harness/test_tree_compare.py`)
  compares the compute-message text dataset as decoded text, with storage padding stripped and the
  `Engine wall time (s):` line masked. A wall time that gains a digit widens the fixed-length string;
  that alone no longer reports `DIFFERS`. Every other dataset, attribute and message line is still
  compared bitwise.

### HEC-RAS rule sets

- Plans are assessed under the rule set of the HEC-RAS release that compiled them, taken from the
  plan HDF `File Version`: `hecras_7_0` (7.0.x) or `hecras_6_6` (6.6). Other releases still fail
  bundle validation. See [docs/rulesets.md](docs/rulesets.md).
- HEC-RAS 6.6 bundles now open. The 6.6 rule set covers 2D-only plans and is qualified per 2D
  equation set: diffusion-wave plans are admitted; plans with a shallow-water area are refused
  with `ruleset.hecras_6_6` unless `--allow-unqualified-ruleset` is given. 1D and coupled
  1D + 2D plans always refuse it.
- The rule set is recorded in the capability report (`ruleset`) and the solve report (`ruleset`,
  `ruleset_label`) only; result files keep the native layout (no rule-set attribute).
- A refused rule set no longer stops the 2D precheck, so `capabilities` lists every other refusal
  of a 6.6 plan.
- 6.6 SA/2D connections: 6.6 does not write `Geometry/Structures/Default Weir Connectivity`, so
  under `hecras_6_6` the headwater and tailwater face points come from the `.x##` sidecar
  (`Section - Storage Area Connection Data`), as HEC-RAS 6.6 reads them. Further 6.6 rules:
  a gate schedule header ordinate count of 0 in the `.b##`, a dry `Weir Coef` of 0.0 instead of
  NaN, a `Tailwater Cells` dataset truncated to the headwater cell count, and the inactive pilot
  channel card on the placeholder reach.
- 6.6 SWE-ELM rules: raw stored face normals, Manning friction evaluated before the boundary
  override, the 6.6 pressure right-hand-side and velocity-fit accumulation orders, and PARDISO
  `iparm(34)` left at 0. Full 6.6 SWE-ELM parity also needs the oneMKL 2021.3 runtime HEC-RAS 6.6
  ships, so releases add a HEC-RAS 6.6 build (`-hecras66` archives) linked to it. 6.6 SWE-ELM is
  qualified there and refused elsewhere without `--allow-unqualified-ruleset`; the HEC-RAS 6.6
  build refuses 7.0 SWE-ELM likewise. `scripts/fetch-onemkl.py --version 2021.3.0` stages that
  runtime, and the solve report records the loaded runtime (`mkl_runtime`). 7.0 results are unchanged.
- 6.6 2D `Computations/Volume`: 6.6 converts the float32 cubic-foot total to acre-feet with the
  factor 2.2957e-5 instead of dividing by 43,560. The engine now does the same under the 6.6 rule
  set; before, every 6.6 volume row was about 6.9e-6 (relative) below native. 7.0 results are unchanged.
- Fixed: the 2D area warm-up step count follows native's double-precision elapsed-time loop
  (179 steps of 20 s in one hour, not 180). The binary32 quotient introduced with Courant stepping
  had moved BaldEagle p19 off whole-file parity; it is L1 again (136/136).

### 2D rainfall admission (capability report)

- Gridded period-cumulative precipitation in inches on a 2D plan is recognised
  (`event.gridded_precipitation`). The 2D route refuses it with the typed key `event.2d_rainfall`
  until it is qualified, instead of the generic `route.model_rejected`.
- An infiltration layer associated with the geometry but unused by every 2D area is no longer
  refused (`geometry.infiltration_layer_unused`). Active per-area infiltration is still refused.
- The `Geometry/AutoUpdateParameters` flag group is recognised on geometry without cross sections
  (`geometry.auto_update_parameters`).

### 2D rainfall and Courant stepping (qualification runs, HEC-RAS 7.0.2)

Both remain refused by default. `--allow-unqualified-feature event.2d_rainfall` and
`--allow-unqualified-feature plan.2d_adaptive_time_step` admit them for qualification runs.

- Gridded rainfall writes `Cell Cumulative Precipitation Depth` and the native Precip Excess
  volume accounting. Time after the last rain frame is dry, as in native.
- Native Courant stepping: the starting step from the mapping interval and maximum doublings,
  halving and doubling on the step's largest face Courant number, native's hour-sum clock, the DSS
  Adaptive Hydrograph Output block, DSS Hydrograph Output rows (an instant within 0.002 h of a
  step end takes that row, otherwise interpolated between the two), and the Courant records. Fixed-step plans run the unchanged loop.
- Native defects are reproduced by default and listed in `docs/native-defects.md`, each with one
  correction flag recorded in the report (`corrections`) and in `Results/Unsteady`. ND-1:
  `--correct-face-courant-record` makes the 2D summary Maximum Face Courant keep each face's
  largest Courant number.
- Evidence (public Chippewa_2D example, docs/2d-rain-adaptive.md): L2 with every water-surface and
  flow series bitwise, for fixed-step rain and for rain with Courant stepping.

### 2D SCS curve-number infiltration (HEC-RAS 7.0.2)

- An SCS curve-number infiltration layer is admitted on a 2D-only diffusion-wave plan with one 2D
  area, a fixed step and gridded rainfall. The layer must hold exactly the native per-cell
  datasets and the single `SCS Initial Loss Reset Time` property. Because gridded rainfall is
  still refused by default, these plans run only with
  `--allow-unqualified-feature event.2d_rainfall`.
- Native loss rules: curve number clamped to [30, 100], initial abstraction, SCS excess, minimum
  rate floor and rain-rate cap applied by multiplying with the reciprocal of the step, dry-time
  reset, and a surface excess rate floored at +0. The excess rate is the cell source; volume
  accounting books it as Precip Excess.
- New outputs: `Cell Cumulative Infiltration Depth` (restarts at a reset) and
  `Cell Cumulative Excess Depth` (never restarts), with the native attributes.
- Typed refusals for everything else: `geometry.2d_infiltration_deficit_constant`,
  `geometry.2d_infiltration_green_ampt`, `geometry.2d_percent_impervious` (before,
  `geometry.2d_infiltration`), and `geometry.2d_infiltration` for an unrecognized layer, extra
  members or properties, and a curve-number layer with 1D reaches, another equation set, more than
  one 2D area, Courant stepping or no gridded rainfall.
- Evidence (public Chippewa_2D example with a curve-number layer built from its land cover,
  docs/2d-infiltration.md): L2 on three variants (24 h reset, 0.5 h reset, clamp and floor). Water
  surface, flow, infiltration, precipitation and Precip Excess are bitwise. Cumulative excess
  differs by at most two roundings of the rain rate times the step (1.95e-17 in), and only where
  native excess is zero.

### faer linear-solver path (opt-in `--solver faer`)

- Pure-Rust multilevel nested-dissection ordering for large meshes (`nd_order.rs`; used from 20k
  rows), a faster one-right-hand-side supernodal solve, analysed-pattern reuse in the wrapper, an
  O(1) active-cell bitmap and a larger pattern-cache capacity. Single-threaded faer is faster than
  single-threaded oneMKL PARDISO on synthetic 2D meshes from 4k to 1M cells (refactor + solve
  1.13x at 1M to 2.41x at 4k) and on BaldEagle p19 (about 20 s against 80 s).
- `faer-parallel` (opt-in build feature, `--faer-threads N`): multi-threaded supernodal Cholesky
  and nested dissection, 2.35-2.48x faster than oneMKL from 100k to 1M cells at 4 threads. It
  brings `rayon` and `spindle` (MIT), which are not in the shipped `release` build; add them to
  THIRD_PARTY_NOTICES.md before shipping this feature.
- oneMKL results are unchanged (bitwise on the regression set). Default faer results are
  bitwise those of the previous faer path on the regression set; nested dissection and
  supernodal choices on larger meshes change faer results within L2.

### Same-mesh 2D connections: typed refusal

SA/2D connections whose two sides are the same 2D flow area are now refused in the 2D route
precheck, before any model is built, with the stable key `geometry.same_mesh_connection` and one
detail per connection. Before, they reached the model reader and were refused as
`route.model_rejected`. The detail lists every property outside the qualified form:

- routing type 1 (`Weir/Gate/Culverts`) with no rating-curve family;
- overflow through the 2D equations (`Use 2D for Overflow`), broad-crested or ogee crest;
- at most one conventional sluice gate group;
- no culverts, breach, override HW/TW connectivity or velocity transfer into 2D;
- a 2D-only diffusion-wave plan.

A connection in that form is still refused, as pending admission. Two-mesh connections
and the storage-area connection are unchanged. No result changes.

### Same-mesh 2D connections: layout reader

`same_mesh_layout::SameMeshLayout::read_all` reads each same-mesh connection's layout from the
`Conn` record of the execution sidecar (`.x##`): the ordered face points and their weir stations,
the mesh face between each pair, the headwater and tailwater cell of each face, the crest profile
and the cells of each gate opening. It cross-checks the record against
`Default Weir Connectivity` and the mesh: the headwater cell is the face's cell right of the
centerline direction and the tailwater cell the one to its left. On the retained BaldEagle p03
(Sayers Dam, one gate group) and p04 (three levees) the face points, saved stations,
`Starting Weir Sta`, `Node Pointer`, headwater and tailwater cells and gate centerline cells equal
native's connection outputs bitwise (`tests/same_mesh_layout_oracle.rs`, opt-in through
`FAST_UNSTEADY_BE_MESH_LINK_CASES`). Nothing calls the reader yet; no result changes.

### Intel libm: 2D report field, warning and opt-in requirement

The 2D engines already called the Intel `pow` and `powf` named by `FAST_UNSTEADY_INTEL_LIBM`, but
fell back to Rust silently. A benchmark run without the variable left the native solution at
step 546 through 1-ULP boundary-face power differences, and nothing in the report showed it.
Results are unchanged; nothing is added to the results HDF.

- **Report.** `libm.two_d_pow` records what the 2D engines loaded on the diffusion-wave, SWE-ELM
  and coupled 1D + 2D routes: `{"IntelDll": "<path>"}` or `"Rust"`. The 2D engines now use Intel
  only when the DLL exports both `pow` and `powf`.
- **Warning.** On Windows, a 2D route running on Rust `pow`/`powf` prints one line on standard
  error before it solves.
- **Requirement.** `--require-intel-libm` (on `solve` and `time`) or
  `FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1` refuses with exit 3 and nothing written, key
  `libm.intel_required`, when a power function the route uses would be Rust. Off by default; the
  DLL is still loaded only when `FAST_UNSTEADY_INTEL_LIBM` names it.
- **Harness.** The 2D fixture oracles and the sweep, timing and FV-pair scripts run with the
  requirement. See [docs/libm.md](docs/libm.md).

### 2D diffusion wave: native active grid for every area

The step-start active grid now follows native's rules in every diffusion-wave area. Before, it was
evaluated only for areas coupled to a storage area, another mesh or a 1D lateral structure, so a
standalone area always solved the full mesh. Every qualified plan keeps its results bit for bit.
Large, mostly dry meshes now factor a small grid on most iterations instead of the full mesh.

- **Seeds.** At the start of each step the grid is seeded with the wet cells (level 0) and the cell
  of every external boundary-condition-line face (level 1), plus the cells of the storage
  connection's faces or of the two-mesh link faces where those exist, and expanded 5 hops. A dry
  area without boundary-condition lines keeps the full mesh.
- **Size limit.** Unchanged: the candidate's physical and ghost cells must not exceed
  trunc(0.3 x all mesh cells, ghosts included). A refused candidate solves the full mesh.
- **Initial condition.** The t=0 computation row of a plan without warm-up steps now reports
  100 Percent Active Cells, status 0 and no residual or correction cell (-1), as native does.
  Before, it reported 0 and cell 0.
- **Steps without a solve.** A step accepted without a linear solve (an exactly zero balance)
  reports the step-start grid's Percent Active Cells while any cell is wet, and 100 only for a dry
  area, as native does. Before, every such step reported 100.

### 2D flow-hydrograph boundaries: tiny, zero and negative flow

Native rules R1-R4 for splitting a 2D flow-hydrograph line over its faces. They change results only
on steps where a line's flow is zero, negative, or too small to reach a Manning stage with
conveyance; every qualified plan keeps its results bit for bit.

- **No conveyance (R1).** When the face weights sum to zero or less, the flow is split equally,
  `float32(1/N)`, over all N faces of the line, whatever its sign. Before, such a flow was dropped.
  Per-face velocity and stage are not set on that step.
- **Withdrawal (R2, R3).** A negative flow has no Manning stage search and leaves the saved stage
  unchanged. Each face is weighted by its fraction times its conveyance at the start-of-step water
  surface of its own cell. Before, the split used a Manning stage computed from |Q|. Each face's
  withdrawal is capped, in double, at its cell's start-of-step volume per second plus the inflow
  through the cell's other faces in the previous step. A face whose cell is dry takes nothing. The
  solver books the limited value; the line reports it when the requested line total is negative;
  volume accounting books the limited total.
- **Zero flow (R4).** Every face carries zero and reports -0; the saved and per-face stages are
  kept.
- **Output (R4).** The line flow is summed from +0. The line stage is the flow-weighted mean of the
  per-face stages above the lowest one when the line flow exceeds 1e-4 cfs, and otherwise the
  lowest per-face stage. A withdrawing face reports its invert as its stage.
- The SWE-ELM path shares the split (R1, R3, R4) but has no withdrawal limit yet.

### Scope guard

- Plans with land-cover calibration regions (`LCMann Region` in the geometry) are refused with
  `geometry.calibration_region_output` on the 2D-only diffusion-wave and SWE-ELM paths, which do
  not write the `Calibration Regions` group of unsteady time series HEC-RAS writes for them
  (volume, water-surface statistics, perimeter and internal flows, roughness factor). Before, such
  plans were accepted and their results lacked those datasets; the regional Manning's n reaches the
  solver through the preprocessed values, so hydraulics were unaffected. The coupled 1D + 2D
  diffusion-wave path, which writes the group for a dry mesh, still accepts them.
  `fast_unsteady_2d::route::solve` applies the same rule to callers that skip the capability
  report. No previously qualified plan is refused.

### Performance

- The diffusion-wave step keeps each cell's storage volume and wetted area between iterations and
  steps, and evaluates the cell's volume table again only when its stage changes. Most cells keep
  their stage from one iteration to the next. Results are unchanged bit for bit;
  `FAST_UNSTEADY_2D_OFF=storage_cache` evaluates every cell on every iteration, as before.
- A local (partial-grid) diffusion-wave correction no longer copies the full mesh's matrix pattern.
- The `phase-profile` build counts table evaluations per step instead of probing every call through
  a hash map, so its timings no longer include that probe's cost.

## 0.1.1-exp (2026-12-04)

Performance release. Not for regulatory use (see the README). Every change below keeps the results
of 0.1.0-exp bit for bit with the default options; the qualification matrix is re-run on the release
build before tagging.

### Linear solvers

- faer comes from `faer-fast` 0.24.401 on crates.io, a fork of faer 0.24.4. Its pre-permuted
  numeric plan gathers each refactorization's values into the structure built at analysis instead
  of permuting the matrix again; the factors are bitwise those of faer 0.24.4.
  `FAST_UNSTEADY_FAER_DIRECT=0` restores the 0.24.4 call path.
- The symmetric-solver pattern cache and the equal-value factor skip are on by default for both
  solvers: a repeated sparsity pattern reuses its analysis, and an unchanged matrix is not factored
  again. The cache is bounded per thread by bytes (default 256 MiB, `--spd-cache-mb N`, `0` turns
  it off) and by entries. `engine_report.spd_reuse` reports its counters.
- A non-positive Cholesky pivot is reported as the same zero-based row on faer's simplicial and
  supernodal factorizations and on both analysis paths.
- `engine_report.solver_choice` says whether the solver was the default or requested, on every
  route. `engine_report.faer` records the faer options and how many analyses were simplicial or
  supernodal.

### 2D engines

- Exact memos and indexes in the diffusion-wave and SWE-ELM inner loops: a per-face section memo,
  precomputed trace edge vectors, flat SWE-ELM terminal fields, and reuse of the diffusion-wave
  active domain while the wet set and boundary cells are unchanged. `FAST_UNSTEADY_2D_OFF` turns
  them off for checking.
- `--threads N` gives the SWE-ELM face loops N workers (default 1). The result is bitwise the
  one-thread result. On the qualified SWE-ELM plans (354 and 3,439 cells) every thread count above 1
  was slower, so keep the default
  ([benchmark](docs/benchmarks/2026-12-04-thread-scaling.md)).

### Command line

- `--rust-mode strict` is accepted and is the only mode in this release.
- `--backend` and `--fv-backend` remain deprecated aliases of `--solver`.

### Packaging

- The crates depend only on crates.io packages, so they can be published there.

## 0.1.0-exp (internal prerelease, not published)

First experimental release. Not for regulatory use (see the README).

### Engines

- 1D finite difference, 1D finite volume, 2D diffusion wave, 2D SWE-ELM, and 1D finite difference
  coupled to 2D diffusion wave through lateral weirs, for the qualified plan classes listed in
  [equivalence/evidence.json](equivalence/evidence.json).
- 2D diffusion wave with two 2D flow areas joined by the qualified SA/2D Dam connection (BaldEagle
  p18 form). Other multi-area plans are refused with `geometry.2d_multiple_areas` or
  `route.model_rejected`.
- Unsupported features are refused before any output is written, including dam and levee breach,
  gridded meteorology, SWE-LIA, and the other keys in [docs/known-gaps.md](docs/known-gaps.md).

### Linear solvers

- Every release binary contains both oneMKL PARDISO and faer, selected at run time with
  `--solver mkl|faer`. `--backend` and `--fv-backend` remain as aliases.
- **oneMKL is the default** for 1D finite volume, 2D, and 1D finite-difference plans that select the
  PARDISO solver. It is the parity backend.
- faer is opt-in. It is faster at the linear solve but **not bitwise** against HEC-RAS on SWE-ELM
  and some 1D finite-volume plans, and it is within 0.01 ft (L2) on the 2D diffusion-wave test plans.
- The per-plan backend selection that would use faer for diffusion-wave plans where it reaches L2 or
  better is not in this release; oneMKL stays the default everywhere.
- `solve` reports the solver in `engine_report.solver`.

### Threads

- SWE-ELM runs one worker thread. The multi-threaded SWE-ELM face loops (`--threads`) are not in this
  release: on the Windows timing host they were slower than one thread.
- oneMKL runs with its **sequential threading layer** (`mkl_sequential`), selected at start-up. At
  one thread it gives the same results as the OpenMP layer the qualification used and is no slower,
  and it needs no OpenMP runtime, so none is shipped.

### Packaging

- Crates renamed to `ras-commander-fast-unsteady-*`. The library names (`fast_unsteady_*`) and the
  `fast-unsteady` executable name are unchanged.
- Release archives for Windows and Linux x86-64 include the oneMKL 2026.1.0 runtime (sequential
  layer, from the pinned PyPI wheels, verified by SHA-256) and the Intel Simplified Software License
  text. **The archives are much larger than a pure-Rust build**, several hundred MB unpacked.
- The experimental 1D bundle-preparation crate is not part of this release.
- Linux builds are experimental: the Linux parity qualification covers the 1D finite-difference
  engine with the pure-Rust math only.
- crates.io publishing is prepared but disabled.
- MIT license (Copyright (c) 2026 William M. Katzenmeyer); third-party notices in
  `THIRD_PARTY_NOTICES.md`.
