# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
`-exp` marks an experimental release.

## Unreleased

Entries for the next release are one file per pull request in [changelog.d](changelog.d/README.md).

## [0.7.2] - 2027-01-01

This is the first release with Windows executables signed by **CLB Engineering Corporation** (#81).
You can now compare all five solvers before a run, follow each phase of a solve and stream selected
2D time series to disk. The release also expands support for 2D bridges and reports conflicting
connections before solving.

### Report all 2D bridge deck conflicts before solving

Both rule sets now refuse a bridge deck cell shared with an internal flow
hydrograph, a weir-equation connection, or a gated or culverted connection,
including remote opening cells. `capabilities --all-solvers` and `solve`
list the area, zero-based cells, bridges and sources together. Approach-only
inflows, shared decks with distinct faces and pure 2D overflow remain allowed.

### Internal inflows beside 2D bridges

- Fixed-step diffusion wave now applies internal flow hydrographs alongside mode-32 bridges
  under the 6.6 and 7.0 rules. Both require the bridge opt-in for this combination. The
  public comparison matched cell inflows but exceeded water level and flow tolerances.
- An internal inflow line may leave a cell and cross it again. Diffusion wave and SWE-ELM
  add each crossing's share of the flow to the cell and keep a column per crossing in the
  Base Output and DSS hydrograph blocks. Both rule sets report individual shares as
  HEC-RAS 7.0.2 does. Native 6.6 repeats the cell total in each column.
- If the 2D model cannot be built, the CLI reports the stopping feature and keeps independent
  refusals. A single boundary-condition refusal lists all invalid internal lines, including
  withdrawals and incomplete cell coverage.

### 2D initial conditions and zero inflow

- On a fresh diffusion-wave start with an inflow hydrograph, an initial pool or stage boundary
  no longer produces normal-depth outflow before the first step. The initial pool sets the
  minimum ghost-cell water surface. For standalone pools without a ramp, the starting
  differences include the first warm-up step.
- Diffusion-wave output records positive zero for a still inflow line's velocity and its face
  flows on skipped dry steps. Dry faces on a flowing line keep their signed zeros. The solver's
  discharge is unchanged.
- Before the first sweep, fresh SWE-ELM runs report 100% active cells and mark both iteration
  maxima as unset (`-1`), as diffusion wave already does.

### Same-cell culverts and connection diagnostics

- The experimental same-mesh route accepts barrel ends on either side of the connection
  under the 6.6 and 7.0 rules. A barrel with both ends in one cell carries no water.
  The solve names it in stderr and the JSON warnings. Crossing barrels and weir flow continue.
- `capabilities` and `solve` report failing same-mesh connections and culvert groups together.
  Cells beyond both sides and inverts below the bed still stop the run before output.
  See [culvert groups](docs/same-mesh-connections.md#culvert-groups).

### Hybrid GPU CPU-delegation telemetry and pre-run route thread limits

- Added backwards-compatible `execution_backend` (`"cpu"`, `"cpu_delegated"`, `"hybrid"`, `"gpu"`,
  or `null` for `--placeholder`), `device_note`, and `gpu_delegation` (`reason`, `gpu_solves`,
  `cpu_delegated_solves`, `min_n`, `max_delegated_n`) top-level fields to `fast-unsteady-solve/v1`
  JSON receipts (and mirrored `execution_backend`, `delegated_to_cpu_reason`, `max_delegated_n`,
  and `device_note` inside `engine_report.gpu_amg`), while keeping `"device": null` when no GPU
  solve ran. Callers can now distinguish hybrid `gpu-amg` runs whose active systems all fell below
  `min_n` (4,096 by default) from CPU-only solvers and GPU-executed runs.
- Tracked `max_delegated_n` in `fast-unsteady-gpu-dw-cuda` `GpuAmgStats` for delegated CPU AMG
  solves.
- Added additive `route`, `threading` (`"single"`, `"multi"`, `"device"`, or `null` when refused),
  and `max_threads` (`1`, `4` for standalone 2D diffusion wave below 10,000 physical cells, or
  `null`) fields to every solver row in `fast-unsteady capabilities --all-solvers`
  (`fast-unsteady-solver-matrix/v1`) and to supported single-solver `capabilities` reports, so UIs
  know beforehand when a plan's route (1D FD, 1D FV, or coupled 1D+2D diffusion wave) ignores
  `--threads N > 1`.
- Aligned `solve` receipt `threads` reporting for 1D FD, 1D FV, and coupled/small-mesh `faer` runs
  with the actual thread count executed and advertised by `capabilities`.
- Advertised `route_threading`, `hybrid_gpu_min_n_default`, and the new `benchmark_primitives`
  capability flags (`solve_execution_backend`, `solve_device_note`, `solve_gpu_delegation`,
  `solver_matrix_threading`) in `fast-unsteady describe`.

### Fixed-step area rainfall

- Preserve five-minute rainfall rates and timing when a long dry tail makes
  evenly spaced elapsed-day timestamps look irregular after rounding.

### Stream FIM time series during the solve

Both `fim-slim-full-geom` and `fim-slim` now write selected 2D series directly to disk in
16-row bands on every mesh. The recorder skips dropped arrays and keeps face velocity as
a fallback when face flow is absent. The receipt adds `fim_slim.streaming`. Compression
level 0 keeps the tiles without filters.

`fim-slim-full-geom` preserves the complete plan geometry and event conditions and now
supports `--in-place` on a working copy. No intermediate full result is needed.

### 1D warm-up and bridge rating warnings

- Improve HEC-RAS 6.6 calculated starts by matching the rounding of integer powers in the
  lateral warm-up weight and approximating the native width calculation for circular lateral
  culverts.
- Use the same initial lateral exchange for calculated and oracle profiles during HEC-RAS 6.6
  warm-up. Changes in the entered flow along a reach no longer act as spill in oracle runs.
- Report bridge and culvert rating extrapolations by structure, with separate counts for trial
  lookups and accepted states. In-range runs omit the warning.

### Phased, never-silent progress reporting (`--progress`)

- Added a backwards-compatible `"phase"` field (`"read"`, `"setup"`, `"solve"`, `"write"`) to every
  `fast-unsteady-progress/v1` JSON line emitted by `fast-unsteady solve --progress` across all
  routes (1D FD, 1D FV, 2D DW, 2D SWE-ELM / SWE-LIA, and coupled 1D/2D) and all five solvers
  (`mkl`, `faer`, `amg`, `gpu-amg`, `gpu-amg-vram`), emitting immediately at every phase
  transition and guaranteeing a 1 Hz stderr heartbeat in every phase (including large bundle/mesh
  reads, solver and CUDA/VRAM initialization, warm-up, long individual time steps, and HDF5 writes)
  with zero thread spawn or overhead when `--progress` is off and bit-for-bit identical output HDF5
  files.
- Marked warm-up under `"phase": "setup"` with additive `"warmup": true` while holding plan
  stepping fields (`steps`, `sim_hours`, `step_seconds`) at `0` so progress bars never jump
  backward when `"solve"` starts.
- Added lock-free chunk/dataset write tracking in `fast-unsteady-h5` to emit exact additive
  `"write_fraction"` (`0.0..=1.0`) during `"phase": "write"` once work units are known (omitted
  outside `"write"` or when unavailable), finishing the stream with `"done": true` once output
  writing completes and tearing down cleanly without `"done": true` on refused or failed runs.
- Advertised `"progress_phases": ["read", "setup", "solve", "write"]` and
  `"progress_heartbeat": true` in `fast-unsteady describe` (both top-level and under
  `benchmark_primitives`) for GUI feature detection without version checks.

### The Windows program is signed

- `fast-unsteady.exe` in both Windows archives is signed by CLB Engineering Corporation. Windows can still warn about a new
  version until enough people have used it. The oneMKL DLLs keep Intel's signature.

### 2D bridges under the HEC-RAS 6.6 rules

- Fixed-step diffusion wave now runs mode-32 bridges under `--ruleset 6.6` with
  `--allow-unqualified-feature geometry.2d_bridges`. It uses the 6.6 drag controller, footprint
  and output timing. A shared cell keeps its weight in each approach section and triggers a
  warning. Under 7.0 every overlap still stops the run with the bridge name and all shared IDs.
  The route remains experimental. Against native 6.6, the 72-hour single-face and shared-cell
  trials passed L2. The aligned trial exceeded 0.01 ft at 13 of 24,718 cells.
- An authored centerline can span more than its snapped faces, including a single face.
  The reader uses the stored 6.6 tables or derives the layout from a 6.4.1 file for the
  requested rules. The original 6.4.1 bridge method differs from both supported rule sets.
- The 6.6 rules preserve missing or crossed low chords and accept a verified end turn
  outside the drag footprint. Discharge and face reporting keep the full chain. The 7.0
  rules refuse these cases. Chord errors list all affected cells.
- A 6.6 execution sidecar can list bridges and same-mesh connections in either order,
  including connections with culverts. Unknown connection types stop the run by name.
  The 6.6 output includes each barrel in its segment and writes three culvert columns.
  Rust callers constructing `MeshLinkGeometry` now supply `culvert_velocities`.
  A shorter bridge chain must match the authored line and mesh, preserving wide decks.
- A single diagnostic lists all bridges that fail validation and the reason for each.
  See the [public native comparisons](docs/2d-bridges.md#native-bridge-comparisons).

### Clearer solver and execution sidecar diagnostics

When a plan needs several opt-ins, `capabilities` and `capabilities --all-solvers`
show the model reader's rejection if the grants still leave the model unreadable.
The matrix lists only the grants needed to run a supported plan. Full GPU now
shows the diffusion-wave opt-in separately from host availability and explains
why 1D and coupled plans require another solver.

A short ID mismatch names the execution sidecar to replace by re-preparing
the plan in HEC-RAS. It also explains when a sibling plan's file can be reused.

### 2D bridges in HEC-RAS 6.6 and 6.4.1 files

- Under `--ruleset 7.0`, a plan with bridges inside a 2D area can now run from a file prepared
  by HEC-RAS 6.6 or 6.4.1. When `2DBR *` tables are missing, the reader derives them from the
  mesh and the `.x##` execution file. In a [public comparison](docs/2d-bridges.md#files-of-hec-ras-66-and-641),
  the derived tables matched HEC-RAS 7.0.2 and removing all six tables left a 72-hour solve
  bitwise unchanged.
- The reader explains why it refuses unsupported geometry. The 7.0 rules reject a cell on
  both sides of a bridge. The 6.6 rules handle this case as described above. A 6.4.1 file
  with a land-cover calibration region still fails the land-cover table check.

### Solver coverage and two experimental CPU options

[Solver coverage](docs/solver-coverage.md) lists the five Desktop solvers by plan type,
rule set and accuracy evidence. Standalone 1D finite volume can use faer with a downstream
stage hydrograph under `--allow-unqualified-feature solver.faer_fv_stage`. Standalone 2D
SWE-ELM can use CPU multigrid under `--allow-unqualified-feature solver.amg_swe_elm`.
Both remain unqualified. Earlier SWE-ELM comparisons with multigrid missed L2.

`capabilities` now reports the resident GPU refusal for 6.6 SWE-ELM even when the rule set
waiver is given. The 7.0 SWE-ELM same-mesh breach documentation identifies the CUDA plugin
extension needed to run with changing crests.

### Percent impervious alone on dry HEC-RAS 6.6 plans

Under the HEC-RAS 6.6 rules, a 2D diffusion-wave plan with a percent-impervious layer,
no infiltration layer and no precipitation now runs by default with fixed or Courant steps.
The layer has no effect without rain. In a
[public comparison](docs/2d-infiltration.md#percent-impervious-without-a-loss-layer),
HEC-RAS 6.6 wrote bitwise identical results with and without the layer, and the engine reached
L2 in both cases. SWE-ELM under the 6.6 rules still refuses this form.

### Uniform benchmark primitives across all solver routes

- Added uniform additive benchmark fields to every `fast-unsteady solve` JSON report across all
  routes (1D FD, 1D FV, 2D DW, 2D SWE-ELM / SWE-LIA, coupled 1D/2D, placeholder, and Mode 2)
  without changing existing `0.7.0`/`0.7.1` report fields: `timings` (`read_s`, `setup_s`,
  `solve_s`, `write_s`, independently measured end-to-end `total_s`; unmeasured phases are `null`,
  never `0.0`), `memory` (`peak_rss_bytes` via cross-platform OS/procfs APIs, `peak_device_bytes`
  for CUDA runs or `null` on CPU), `threads`, `device`, and `truncated_hours`.
- Extended stderr-only progress reporting (`--progress` emitting `fast-unsteady-progress/v1` JSON
  lines and `FAST_UNSTEADY_PROGRESS=1` emitting `[progress]` heartbeats) to all routes, and
  advertised `progress_routes` and `benchmark_primitives` in `fast-unsteady describe` for GUI
  feature detection.
- Added the supported `--stop-after-hours <HOURS>` CLI flag across all routes with strict
  validation (exit 2 on `<= 0`, `NaN`, or `Inf`), fail-closed refusal when the requested duration
  exceeds the plan simulation window (exit 3, `run.stop_after_hours_exceeds_window`), clean early
  termination writing a valid HDF marked `unqualified` (`run.truncated_window`), and backwards-compatible
  `FAST_UNSTEADY_STOP_AFTER_HOURS` fallback (CLI flag takes precedence).

### Compare all five solvers in one capability check

`fast-unsteady capabilities PLAN_HDF --all-solvers` opens the bundle once and reports
each solver's support, qualification, availability, opt-in keys, warnings, refusals
and individual exit code. The [solver matrix](docs/all-solvers.md) recommends an
available solver with a short hint based on the plan and host, or returns `null`.
Exit 0 means at least one solver can run here, including with the listed opt-ins.
Exit 3 still returns the matrix when no solver can run here.

### Clearer diagnostics for rejected 2D models and shared execution files

- When a 2D model build returns the generic `route.model_rejected` key, `capabilities` and `solve`
  show the reader's reason and omit provisional refusals for features such as structures and
  calibration regions. Independent refusals still appear. Build errors with specific keys such as
  `geometry.sa_2d_crest_below_cells` keep their existing diagnostics. Both commands still exit
  with code 3 and `solve` writes no output.
- A mismatched plan short ID in the execution sidecar (`.x##`) now names both plans. If `--x` selects
  a different geometry suffix, the message suggests correcting or removing the override. For a shared
  file, it explains how preparing another plan can overwrite it. Reuse with `--x-from-sibling-plan`
  requires the geometry and schematic checks to pass and marks the run unqualified.
  The default validation failure still exits with code 2.

### Diffusion wave: `strict_volume` post-solve check and Fenchel gate conservation fixes

- `FAST_UNSTEADY_STRICT_VOLUME=1` no longer retains HEC-RAS's pre-solve pass-0 acceptance in the
  full-mesh (`dw.rs`) or local partial-grid (`dw_partial.rs`) diffusion-wave loops, so pass-0
  overshoots across dry-bed subgrid troughs that exceed `volume_tolerance` are re-tested and
  iterated post-solve across all cells. It also keeps the experimental Fenchel outer gate closed so
  outer polish passes are not skipped under strict volume checking. Default HEC-RAS parity is
  unchanged.
- `FAST_UNSTEADY_2D_FENCHEL_GATE=1` no longer applies the G1 first-solve skip on steps with a
  nonzero residual (which discarded gentle inflows across steps), and G2 now requires
  `limits.is_empty()` so volume-limited withdrawals are always re-evaluated on outer iteration 2.
  Zero-residual steps still exit without a solve, and G2 outer-iteration skipping on plain steps
  remains intact.

## [0.7.1] - 2026-12-31

### Units in the comparison report

- `harness/compare.py` names metres and m^3/s in the settled-cell part of the report of two SI results. It wrote ft and
  cfs beside those numbers. Numbers and verdicts are unchanged.

### Weir-equation overflow inside a 2D area, and Courant steps beside SA/2D connections, need no opt-in

- An SA/2D connection without gates inside one 2D area now runs by default when its overflow follows the weir
  equation (`Use 2D for Overflow = 0`), and, with either kind of overflow, with Courant steps and beside an area
  precipitation hydrograph with an SCS curve-number and percent-impervious layer. Before, such a plan ran with the
  warnings `geometry.same_mesh_experimental` and `plan.2d_adaptive_time_step`. The hydrograph's own warning stays
  ([the form](docs/same-mesh-connections.md#connections-without-gates)).
- The weir flow follows HEC-RAS's own rules for the stage at the face points, for neighbouring faces of one cell and
  for the crest line, and its faces no longer count in the Courant number. The BaldEagle dam plan that was up to 0.06 ft
  off at the flood front is now within 0.0021 ft over 72 h. With Courant steps the complete step record of every compared
  plan equals HEC-RAS's bit for bit ([figures](docs/same-mesh-connections.md#courant-steps-without-gates)).
- Not everything passes. A weir-equation crest that the tail water drowns (submergence 0.95 or more under more than 0.01 ft of water) ends the run with a
  warning and is recorded as unqualified: HEC-RAS does not repeat its own result there, by up to 3 ft for 0.1 cfs more
  inflow ([drowned crests](docs/same-mesh-connections.md#drowned-crests)). On the stock BaldEagle dam plan two optional
  `Face Flow` rows in the still pool are 1.3e-3 off, against the 1e-3 limit. With rain on that plan one tail-water value
  of a levee is 3.4 ft off where no water flows over it
  ([figures](docs/same-mesh-connections.md#courant-steps-without-gates)).
- A 2D flow line that withdraws water (a negative hydrograph) under rain now takes the rain of the step too, as HEC-RAS
  does, on fixed and Courant steps. Before, compared plans were up to 0.34 ft off, and 1.5 ft or more where the line
  emptied its cells. A line that asks for far more than its cells hold still misses L2 on flow, by 0.4 to 4.9 % on one
  face ([figures](docs/2d-rain-adaptive.md#flow-lines-that-withdraw-water-under-rain)). `gpu-amg-vram` refuses such a
  plan.
- A diffusion-wave plan with a weir-equation crest, without culverts, more than 0.005 ft below a cell bed is now refused. HEC-RAS raises such a crest
  by a rule that is not known.
- Still behind `geometry.same_mesh_experimental`: culverts, the energy-grade weir reference, a submergence decay exponent
  other than 1, a crest that ends on the area's perimeter, SWE-ELM, Courant steps after an initial-condition ramp-up, and
  gridded rain with Courant steps or a loss layer. A breach with Courant steps still needs `plan.breach`.
- `gpu-amg-vram` refuses the weir equation inside a mesh with Courant steps, because its Courant number still counts those
  faces. `gpu-amg` and the CPU solvers run it.

### Reuse a sibling plan's execution sidecar

- `--x-from-sibling-plan` accepts a different plan short ID in a sibling's `.x##` file only after
  checking the HEC-RAS release, geometry, schematic and boundary conditions. The run records both
  short IDs and reports `unqualified`. Without the flag, the short IDs must match.
- `solve-ensemble` honors the flag when comparing meshes, preparing manifest members and writing
  campaign packs and checkpoints.
- HEC-RAS 6.6 plans with only out-of-system lateral structures and no storage areas or storage-area
  connections no longer trigger a false `geometry.pool_network` warning.

### Independent diffusion-wave areas and per-area precipitation

Fixed-step, US customary HEC-RAS 7.0 plans can now solve multiple independent 2D
diffusion-wave areas on one clock. Each area can have its own regular precipitation
hydrograph or stay dry. Rain stops after the final interval. No feature opt-in is needed.

Results include per-area and overall volume accounting, shared boundary-condition
links and the native area order in the computation block. Duplicate and unknown
rain targets are refused. Courant stepping on independent areas remains outside
the [qualified form](docs/2d-independent-areas.md).

### Vary inflows and outlet stages on one 2D plan

`solve-ensemble PLAN_HDF --manifest members.json --out-dir runs` accepts named members
with constant `flows` and `stages` by boundary line in the plan's units. A stage can
replace normal depth or an existing stage hydrograph. The summary, solve receipt and
full HDF provenance record each member. A manifest without a positional plan still
lists separate plans.

### Start an area precipitation hydrograph with inflow already present

- A fresh 2D plan with no ramp or warm-up steps can start with nonzero inflow and
  an area precipitation hydrograph. This works on fixed and Courant steps for
  diffusion wave and SWE-ELM, under the existing feature opt-ins.
- The first output row reports the imposed discharge on the inflow line and its
  faces. Normal-depth outlets start at zero discharge, including below an initial pool.
  A withdrawal at time zero requires diffusion wave and an initial pool.

### Look at a 2D plan before HEC-RAS prepares it

- New command `fast-unsteady early-check Model.p01 [--ruleset 6.6|7.0]` for a 2D plan that HEC-RAS has not prepared yet.
  It reads the text of the plan and flow file and the geometry HDF beside them, and names what no solver runs whatever is
  opted in to: connections inside a 2D area, mixed equation sets, and infiltration and impervious layers. It takes a
  fraction of a second, where preparing a large plan can take hours. Exit 3 when something is refused, else 0.
- Exit 0 does not say that the plan can run. Only `capabilities` on the prepared plan does
  ([Early check](docs/early-check.md)).
- `describe` lists the command. Results, `capabilities` and `solve` are unchanged.

### Redo diffusion-wave steps that run out of solves

- A diffusion-wave step whose volumes did not balance within `2D Maximum Iterations` solves stopped the run with
  `volume balance did not converge`. By default it is now a step that did not converge like any other: it is taken again
  in halves, down to 1/16 of the step, on the CPU solvers and on `gpu-amg-vram`. If the smallest piece does not balance
  either, it is accepted as HEC-RAS accepts it and the run warns.
- eBFE Spring at a one-minute step, prepared by HEC-RAS 6.6, stopped at 1 h 8 min on `gpu-amg-vram`, `gpu-amg` and `faer`.
  It now finishes with every step converged, closer to a run with a 5 s step than HEC-RAS is
  ([figures](docs/converged-steps.md#what-it-changes)).
- Runs with `--follow-ras-exactly`, and plans whose steps all converge, are unchanged. The CUDA plugins are unchanged.

## [0.7.0] - 2026-12-29

### Release highlights

- **Convergence by default.** The 2D solver retries a failed step in halves down to 1/16.
  Measured overhead was 0–11% on the benchmark runs, 49% on Spring with a one-minute step
  and about 2× on MIDG02 with a five-second step. Use `--follow-ras-exactly` for comparisons
  with unconverged native steps. A retry sets the `Fast Unsteady Redone Steps` attribute
  and caps the tier at `unqualified` under `steps.redone`. [Details](docs/converged-steps.md)
- **Solvers and output.** The zero-FMA checks cover CPU executables built with faer and
  oneMKL and the CUDA plugins' host code and user-kernel PTX. The pure-Rust HEC-DSS 7
  writer returns exit 0 for complete supported output. Results retain the solver, tier
  and provenance in HDF and expose the run in GUI `Compute Messages (rtf)` and `Compute Processes`.
- **2D physics.** Mode 2b (`ras2025-explicit`) includes CPU and CUDA execution, including
  multi-area runs, and remains experimental. Supported `plan.breach` cases run by default,
  including unequal left and right side slopes.
- **Performance and parity.** [PERF-1](docs/perf1-qualification.md) reduced mean wall time
  by 10.02% in paired diffusion-wave runs with identical HDF files. PARITY-1/2/3 address
  startup and boundary flows, including the first output row, zero-flow normal depth and
  gated warm-up. The entries below give the comparisons and remaining differences.
- **Public contributions #52–#59.** Choose a HEC-RAS version with `--ruleset`. Overriding
  the originating rules marks the result unqualified. The 1D changes cover crossing tables,
  network start flows, culverts without rating tables and retrying non-finite iterations.
  Builds use hdf5-reader 0.13.1 and support Clippy 1.101. CI and release jobs use GitHub-hosted
  runners, including the optional Windows CUDA build.

### Mode 2 results name only the proofs they use

- **`FormalProofPacks`** in a Mode 2 result and receipt listed every formal pack of the crate, whichever engine made the
  result. It now lists those of that engine. A `solve --physics swe-sx` run gives
  `floodproofs:PR#58;rattle:fdonor,fktab`. No computed value changes.
- Unit tests now fail when a kernel copied from a proved program is edited: by checksum for the C++ and CUDA headers, and by
  the bits of its results for the Rust copy.

### Match 2D boundary ramps and gated warm-up flows

Diffusion wave and SWE-ELM now round the boundary ramp weight once. Courant runs form
the starting interval in hours, which can change the initial ramp by one step. Same-mesh
gates carry the last flow evaluation into each ramp step. Breach output follows the
gate's iterative stage weights, and the HEC-RAS 6.6 rule set carries combined warm-up
volumes into the first two calibration region rows.

BaldEagle p03 now meets L2 on the fixed-step 6.6 control with faer. The 6.6 oneMKL run
and the 72-hour Courant control still exceed the water-surface limit near the gate.
On Weise SWE-ELM the downstream face flows in SI units remain outside L2.
The existing opt-ins and grade thresholds are unchanged.

### Stage lines and `Face Flow` on the first output row

- **Fixed: `Face Flow`, `Face Water Surface` and `Face Shear Stress` of stage-boundary faces on the first output row**
  now follow HEC-RAS. On diffusion wave `Face Flow` was up to 28 cfs off (0.22 % of the peak), which alone kept such a
  result from L2. Every perimeter face is now within 0.0005 cfs on five HEC-RAS 7.0.2 references (diffusion wave, SWE-ELM
  and SWE-LIA). Interior faces still differ by up to 0.20 cfs on that row.
- **Who is affected:** 2D plans that name these variables in `HDF Additional Output Variables` and have a stage hydrograph
  line. Only the first row changes. The solution and the standard outputs do not.
- **Limit:** `--solver gpu-amg-vram` still writes the first row's `Face Water Surface` of those faces at the cell stage,
  up to 0.02 ft off.
- **Tests for dry starts.** The first row of dry flow lines and of stage lines with `Use Initial Stage` off now has unit
  and native-reference tests.

### faer is the default solver of the standalone 2D diffusion wave

- **What changes:** without `--solver`, a standalone 2D diffusion-wave plan now runs on faer, on the threads of
  `--threads`. The results stay L2 but are no longer those of oneMKL to the last bit. `--solver mkl` runs oneMKL as
  before. Every other plan keeps its default.

### Diffusion-wave runs on large meshes use their threads

- **faer factors in parallel from 16,000 cells** with 4 or more threads (from 40,000 cells with 2 or more), over a
  nested dissection order. The results are the same at any of these thread counts and differ in the last bits from a
  run on fewer threads. `FAST_UNSTEADY_FAER_MESH_PARALLEL=0` turns this off.
- **Small meshes use their threads too, but few:** the loops run on several threads from 2,048 cells, where it was
  8,192, on at most 4 threads below 10,000 cells. The results do not change.
  `engine_report.threads` reports the count used.
- **oneMKL no longer starts more threads than there are CPUs.** 8 threads on 4 CPUs made a run up to 45 times longer.
- A local grid that returns in a later step keeps its matrix analysis. The mesh and its tables are read and checked on
  several threads. HEC-RAS stores the hydraulic tables of a mesh one column at a time, which was the slow part of
  reading a large plan. Neither changes a result.

### Shorter diffusion-wave runs on the GPU

- **Fixed: every solve accepted on its error estimate ran at least 8 iterations**, also where 3 to 5 were enough. The
  tests that end a solve are unchanged. Results change within the solver's tolerance.
- Local grids of up to 256 cells are factored on the host, which takes some tens of microseconds, and not in one block
  of the GPU.
- The host no longer computes face terms that the device computes itself, does its remaining work on several threads,
  and starts the device while the plan is read.

### Receipts account for the whole run

- **Fixed: `total_s` left out the time before the solve**, from the start of the process to the end of the checks of
  the plan. It is now the wall time of the run.
- **New:** `timing` splits the run into phases and counts the time steps, and `engine_report.work` counts the analyses,
  factorizations and solves of the direct solver.

### A crash or a full disk loses less

- **Campaign packs are saved during the run:** `solve-ensemble --campaign-pack` writes the pack after every storm, so a
  run that ends early keeps the storms finished so far. `--campaign-checkpoint N` writes it after every N storms, `0`
  only at the end.
- **A full disk ends a solve at the next output row**, with the reason, and not at the end of the plan.

### Warm-up steps of plans without connections

- **Before:** a 2D-only plan without connections ran without its `1D-2D Number of Warmup Steps`, except under an
  area rain record on fixed-step SWE-ELM. Its first rows could be far from HEC-RAS: 0.33 ft on the median cell of a
  138k-cell rain plan, and up to 3.0 ft on small derived plans that start without a ramp.
- **Now:** the engine takes those steps as HEC-RAS 7.0.2 does, on diffusion wave and SWE-ELM, with fixed or
  Courant steps, on the CPU and on the GPU. They have their own time step (never longer than the computation interval) and their own theta.
- The step count comes from the boundary file (`Number Warmup Steps`), as HEC-RAS reads it.
- Area-wide rain falls in these steps, and a loss layer takes its part of it. Gridded rain does not fall in them.
- A warm-up theta that differs from the run's theta is accepted on these plans.
- **Results change** for a plan without connections whose warm-up step count is above 0. Other plans keep theirs.
- Still skipped, because no HEC-RAS result covers them: warm-up steps after a restart file or a prior water
  surface, and beside a 1D reach.

### Computation intervals below one second

- `0.1SEC`, `0.2SEC`, `0.5SEC` and the like now run on fixed-step 2D-only plans without connections. Before, the plan was
  refused with "unsupported interval unit".
- Courant stepping, 1D reaches, connections, bridges, restart files and written warm-up rows refuse such an
  interval and say so.

### Output intervals that do not divide a Courant-stepped window

- Such a plan (for example 4-minute rows in a 66-minute storm) now runs. Before, it was refused.
- Rows end at the last whole interval, as in HEC-RAS. `DSS Hydrograph Output` can hold one more row, after the end
  of the run: HEC-RAS extends the last two rows in a straight line, and the engine writes the same values.
- A Courant-stepped window that is not a whole number of base steps is refused.

Details and figures: `docs/known-gaps.md`, "Warm-up steps, short steps and windows of part intervals".

### GPU SWE warm-up forks and off-centred SWE-ELM

A fused pressure solve that rejects a warm-up correction now tries assembled
Jacobi before multigrid. The lead storm can finish even when its solver history
cannot be shared. Followers restore the accepted history or run independent warm-ups.

The experimental GPU solver accepts theta from 0.5 to 1 for standalone SWE-ELM
without structures. CPU and GPU now fit stage-line momentum before reporting the
transport mean. Rebuild the CUDA plugin for theta below one. The explicit
`solver.gpu_swe` opt-in remains required.

### The lowest stage of a reference line counts its dry faces

- **Fixed: `Water Surface Min` of a 2D reference line on diffusion wave.** It is the lowest stage over every face of
  the line, dry ones included, as in HEC-RAS 7.0.2. Before, dry faces were left out, so a line over partly dry
  ground reported a minimum that was too high. `Water Surface` and `Water Surface Max` were already right.
- **Evidence:** on derived Chippewa_2D p02 and BaldEagle p18 with lines over dry low ground all three series are now
  bitwise and both plans are L2 (before: 0.40 ft and 10.43 ft off in the minimum).

### A still 2D mesh no longer lengthens the Courant time step

- **Fixed: a step in which nothing moves restarts the count to double**, as in HEC-RAS 7.0.2 and 6.6, on diffusion
  wave and SWE-ELM. Before, only 6.6 diffusion-wave plans did this. Other plans that start dry doubled their step
  too early and then ran on different steps from HEC-RAS. Results of such plans change.
- **Evidence:** on a derived Chippewa_2D p02 with a dry start, the diffusion-wave run is now L2 at 0 ft (before:
  5.51 ft). The SWE-ELM run is still not at L2 (0.66 ft, before 0.76 ft): it keeps the HEC-RAS steps until after
  HEC-RAS accepts steps that did not converge.

### A HEC-RAS 7.0 plan with only an infiltration override table runs

- **Added: `Geometry/Infiltration` holding only `Base Overrides` is admitted under the 7.0 rule set** when every 2D area
  has its compiled per-cell curve numbers. HEC-RAS 7.0.2 does not read the table then: BaldEagle p06 is bitwise
  the same with it and without it. Any other member is still refused.

### Choose the HEC-RAS version to solve as

`--ruleset 6.6` and `--ruleset 7.0` solve a plan under the rules of that HEC-RAS release, whatever release
wrote it. A plan prepared by HEC-RAS 6.4.1, refused before, can now be solved as 6.6 or 7.0.2 would solve
it. The result is unqualified and the solve report says so. Three public example plans, each prepared by
6.4.1, 6.6 and 7.0.2 and solved under both rule sets, are L2 against HEC-RAS in all 18 combinations.
Without the option nothing changes. `describe` lists the rule sets. See `docs/rulesets.md`.

### An unstable step steps back from a state it cannot solve

When an iteration of a HEC-RAS 6.6 1D step has no finite solution, the next one starts halfway back to the
state the step began with. Before, the step ended there and could keep a state far from any solution,
which stopped the run a step later with `engine.nonfinite_solution`. Steps whose iterations are all
finite are unchanged.

### Storage connections with a culvert and no rating table

A HEC-RAS 6.6 plan may join two storage areas by a weir with a culvert group that HEC-RAS solves at every
step (internal boundary type 8). The engine now solves the barrels there, in both directions, instead
of stopping on the missing rating table. The plan's `1D-2D Weir Flow Submergence Decay Exponent` is a
power on the submergence factor of the crest of such a connection.

### Start flows of a river network without entered flows

A HEC-RAS 6.6 plan whose reaches meet at junctions no longer needs entered start flows. A reach takes
the flow that the reaches above bring to its head, and the point and uniform side inflows are added on
the way down, by the same shares as during the run. Such a plan stopped because the reach below a
junction has no hydrograph of its own.

### A rated crossing is found by its place on the river

A bridge or culvert takes the rating table that the preprocessor's own lookup (`NODE2NRC`) gives its
node. Deleting a crossing and compiling the geometry again renumbers that lookup, but leaves the old
`IB Curve Number` attribute on the other tables. Such a plan stopped on a duplicate number, or could
have read the table of another crossing. Files without the lookup keep using the attribute.

### Clippy 1.101 passes

Every CI lint configuration now passes on Rust 1.101 as well as the pinned 1.99.1. Solver
and engine code is unchanged: the loops and lazy defaults the newer clippy flags carry
`#[allow]` attributes, the convention the solvers already use. A test module in
`fast-unsteady-results` moves to the end of its file, and one test loop iterates its slice.

### hdf5-reader 0.13.1, as in ras-commander-fast-hdf 0.5.3

The workspace pin of `hdf5-reader` moves from 0.13.0 to 0.13.1 (`hdf5-core` is already 0.13.1), the
version ras-commander-fast-hdf 0.5.3 pins, so a build that holds both compiles one copy of the
reader. The 0.13.1 reader refuses malformed dataspaces, undersized or out-of-file contiguous and
compact storage, and overlapping B-tree and symbol-table nodes, and fixes fractal-heap reads of
direct blocks under child indirect blocks. Solve results on the local HEC-RAS bundles are
unchanged.

### The computation and mapping intervals come from the `.b##`

- **Fixed: a plan whose `.b##` and plan HDF disagree now runs on the `.b##`,** as HEC-RAS 7.0.2 does. The computation
  interval is `Computation Interval`; the mapping interval is the last field of the record under
  `Computation Level Output`. Before, the engine read both from the plan HDF. A merged plan with `4MIN` in its `.b01` and
  `5MIN` in its HDF wrote its rows at other times than HEC-RAS.
- **A warning names each interval that differs,** on stderr and in the receipt's `warnings`.
- **Unchanged:** plans whose two files agree, which is what the HEC-RAS interface writes. A `.b##` without the
  record leaves the HDF value in use. The start and end of the simulation still come from the HDF, as in HEC-RAS.
- **Refused:** a blank mapping interval. HEC-RAS then writes every computation step, which the engine does not do.
- **Evidence:** HEC-RAS 7.0.2 runs of one 7.3k-cell plan with one field of its `.b01` changed at a time: mapping interval,
  computation interval, blank mapping interval and end date.

### Stage lines of diffusion-wave and SWE-ELM plans start as in HEC-RAS

- **Fixed: the initial stage of a stage line wets every cell on the line,** also behind a higher perimeter face, for every
  2D equation set and theta. Before, only SWE-ELM with theta below 1 did so. On a 1.13M-cell estuary plan on diffusion
  wave, four cells were above 0.01 ft; now none is, and the largest difference is 6e-8 ft.

### The grids of a diffusion-wave step follow HEC-RAS on stage lines and under rain

- **Fixed: a dry cell that rain fills seeds the step's active grid, as a wet cell does.** Before, such a cell outside the
  grid made the engine drop it for the whole mesh, and with it the size limit of the local re-solve grid.
- **Changed default: the ghost cells of a stage line no longer seed a local re-solve grid.**
  `FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED` is now on; `0` restores the earlier rule. On three variants of a 7.3k-cell
  plan the largest stage difference falls from 0.002-0.004 ft to 0, and every step takes HEC-RAS's iteration count.
- **Added: `FAST_UNSTEADY_CN_LOSS_DIVIDES=1`,** off by default. The Windows and Linux builds of HEC-RAS 7.0.2 round the
  curve-number loss rate differently on the same input. The default matches the Windows build bit for bit; the switch
  matches the Linux build. Use it to compare with a Linux result ([docs](docs/2d-infiltration.md)). On a 293k-cell rain plan
  against the Linux build, two cells were 0.012 ft off; with the switch every reported water surface is equal.
- **Not changed on `gpu-amg-vram`:** the device engine keeps the earlier seeding rules for stage-line ghosts and for rain.

### Boundary lines that HEC-RAS leaves out

- **Fixed: a 2D boundary-condition line whose `Node Index` is not that of a 2D flow area.** HEC-RAS 7.0.2 goes by
  this number, not by the area's name, and leaves such a line out without a message: no water enters or leaves
  there. The engine now does the same and warns. The report lists such lines (`misnumbered_boundary_lines`).
  Before, it applied them.
- **Who is affected:** plans written by a script. HEC-RAS writes the right number, and every saved plan that came
  from HEC-RAS has it. The number is the area's row in `Geometry/GeomPreprocess/Node Info/Node Attributes`, where
  storage areas count too.
- **Effect:** a merged basin model of 5.37 million cells numbers its 152 normal-depth lines 1 to 152, so HEC-RAS
  applies only the first. v0.6.0 differed by more than 0.01 ft in 7,194 cells, summed over the six output rows,
  by up to 2.36 ft. Now no cell differs: every water surface is bitwise equal. The same holds when the 152 numbers
  are corrected in the file and HEC-RAS applies all lines.
- **To apply the lines anyway:** correct the number in the plan, or pass `--correct-bc-node-index` (native defect
  ND-5). The run then differs from HEC-RAS there, and its report and result file say so.
- **Refused:** a line with the number of another 2D flow area (`bc.2d_node_index`). HEC-RAS puts it on that area
  or stops with an error.

### Breaches inside one 2D area run by default

- **What runs now without `plan.breach`:** a breach of a connection inside one 2D area, or from a storage
  area into a 2D area, on a CPU solver. The plan must be 2D only with one 2D area, diffusion wave on a
  fixed step, HEC-RAS 7.0, US Customary units, no precipitation, no 2D bridge and a computed start.
- **Levees:** a connection without gates still needs `geometry.same_mesh_experimental`, with or without a
  breach. It no longer needs `plan.breach` beside it.
- **Report:** such a breach is not listed under `unqualified_features_used`, also when the key is given.
  The run reports no accuracy tier, and `accuracy_tier_cap` names `plan.breach`, because not every graded
  breach run is within L2 and none was made on Windows.
- **Still an opt-in:** GPU solvers, breaches between two 2D areas, lateral weirs and other 1D structures,
  SWE-ELM, Courant steps, precipitation, SI units and HEC-RAS 6.6 plans.
- Results do not change: a plan run with the key before gives the same output without it.

### Feet of nearly vertical breach sides

- **Fixed: the wetted perimeter of a mesh face just after a breach has cut it.** While the sides of the
  opening are almost vertical, HEC-RAS 7.0.2 measures them along their float32 line, which can pass the
  bottom corner several feet above or below the bottom. The engine measured them from the bottom. It now
  follows the HEC-RAS line, for a breach of a connection inside one 2D area.
- **Effect:** against 20-second HEC-RAS output of BaldEagle p04 with its levee breach slowed to 40 hours, the
  largest water-surface difference falls from 0.0831 ft to 0.0005 ft and the run passes L2. On six more
  derived p04 breaches it falls from up to 0.40 ft to at most 0.0003 ft. In p02 with a 2-second step the
  row after the breach starts falls from 0.0197 ft to 0.0004 ft.
- **What gets worse:** on derived p03 (Sayers Dam) one step of the breach flow moves away from HEC-RAS by
  0.22 of 530,000 cfs, and the largest differences stay as they were. Of 42 derived Chippewa_2D runs, two
  get a larger breach flow difference, by at most 0.002 cfs, and 22 a smaller one.
- `plan.breach` stays an opt-in.

### Unequal left and right breach side slopes

- **Supported across all breach routes:** user-entered breaches with unequal non-negative left and
  right side slopes (`left_slope != right_slope`, including vertical walls where one slope is `0.0`)
  are now parsed, grown, cut, integrated, and reported independently across 1D inline/lateral
  structures, coupled lateral-to-2D weirs, storage-to-2D connections, same-mesh connections,
  two-mesh connections, and Mode 2 SWE (CPU and CUDA).
- **Orientation and growth:** boundary sidecar geometry fields 4 and 5 map to the low-station
  (`Left Side Slope`) and high-station (`Right Side Slope`) sides respectively. Piping breaches
  grow left and right side slopes independently after collapse at `left_slope / remaining` and
  `right_slope / remaining`; overtopping breaches apply final left and right slopes from the first
  step. Equal-slope runs (`left_slope == right_slope`) remain bitwise unchanged.
- **Admission and verification:** default-ON 2D diffusion-wave CPU breach admission admits unequal
  side slopes without `--allow-unqualified-feature plan.breach`. Graded directly against single-core
  native HEC-RAS 7.0.2 on `BaldEagleCrkMulti2D p19` variants `(0.25, 0.75)`, `(0.75, 0.25)`, and
  `(0.0, 0.6)` at strict L2 parity (`max |dWSE| <= 0.00104 ft`, exact breach start time, peak
  breach flow within `0.16 cfs` / `5.2e-7` relative, and bitwise `Left Side Slope` / `Right Side Slope`
  series on all 245 open rows).

### A campaign pack names the corrections of each storm

- **Before:** a `--campaign-pack` file held no trace of a `--correct-*` flag or of an unqualified feature. Once
  separated from its run summary, a corrected pack looked like one that reproduces HEC-RAS.
- **Now:** `Campaign/Storms/Corrections` and `Campaign/Storms/Unqualified Features Used` hold one text per storm, with
  the same names as in a result file. Both are always written; empty text means none.
- **Older packs still read.** The schema name and every earlier dataset are unchanged. A pack without the two datasets
  comes from an earlier version and does not show whether its storms were corrected.

### 2D steps that do not converge are redone in smaller pieces

- **Changed default:** a 2D step that reaches the plan's iteration limit without converging is no longer accepted as it
  is. It is taken again in halves, down to 1/16 of the step. Steps that converge are not touched, so plans whose steps
  all converge give the same bits as before.
- **Added: `--follow-ras-exactly`** (`FAST_UNSTEADY_FOLLOW_RAS_EXACTLY=1`) accepts every step as HEC-RAS 7.0.2 does, unstable
  cells included. This is what every earlier release did.
- A run that redid a step says so in the solve report (`engine_report.converged_steps`), in a warning and in the results
  attribute `Fast Unsteady Redone Steps`, and reports the tier `unqualified`. Steps that still do not converge are
  listed with their hour.
- **CUDA plugin:** rebuild it. The device keeps the state before each step (`fu_gpu_dw_undo_step`, `fu_gpu_swe_undo_step`).
  With an older plugin a GPU run needs `--follow-ras-exactly`.
- Evidence: 18 plans of the benchmark set give the bits of the release before with the switch, 15 of them by default too. The other
  three (MIDG02, Cummins and Tuolumne, full momentum) end with no step over the tolerance, stay within 0.0073 ft of HEC-RAS and take 0 to
  11 % longer. On plans with a step that is too long, the default leaves no step over the tolerance: GalIs at 2 s (143 of
  180 steps before), Kalamazoo at 5 s (142 of 720) and eBFE Spring at 1 min (99 of 180). See `docs/converged-steps.md`.

### Dry cells under a widening breach

- **Fixed: a mesh cell whose bed a breach lowers while the cell is dry.** When the opening of a breach inside one
  2D area cuts below a dry cell, HEC-RAS 7.0.2 gives the cell no water. The next step starts with an empty cell
  whose water surface is still at the old bed. The engine counted the water between the two beds, so the
  cell stayed up to 35 ft too high.
- **Fixed on the CPU solvers: a wet cell outside the local grid that ended the step.** It also keeps its old volume
  until the next step. `--solver gpu-amg-vram` does not follow this second case.
- **Effect:** on three derived BaldEagle p03 plans the largest difference from HEC-RAS 7.0.2 falls from 35.27, 33.63
  and 35.10 ft to 0.70, 0.18 and 0.18 ft. The plans in which no dry cell is cut keep every result bit.
- On `--solver gpu-amg-vram`, a plan with a breach inside its 2D area takes its rain rates from the host.
- `plan.breach` stays an opt-in.

### Water made by draining diffusion-wave cells

- **Native defect ND-4.** When a cell gives away more water than it holds in a step, HEC-RAS 7.0.2 raises it back to
  its bed and keeps the difference as new water. The default reproduces it: on a 20-cell channel at theta 0.6 both
  make 10,540 ft³ and every stored water level is equal bit for bit.
- **Added: `--correct-drying-cell-mass`.** A cell gives no more than it holds, and each step books the water its faces
  carried. The same plan then balances to 1e-8 ft³ and stays within 0.0011 ft of HEC-RAS. It covers standalone
  diffusion-wave plans on the CPU solvers and `gpu-amg` without internal structures, internal
  boundary lines or evapotranspiration and is refused elsewhere (`correction.drying_cell_mass`).
- **Added: a warning** when the water balance of a diffusion-wave area is off by 0.1 % or more. Results do not change.
- **Fixed, library: a flux out of a dry mesh no longer returns a zero volume residual.** `DiffusionWave::step` reports
  the volume that was not delivered. The command line limits such a withdrawal to zero before the step, as before.

### Correction flags are refused where they do nothing, and recorded wherever they act

- **Changed: a `--correct-*` flag on a route that does not have the correction stops the run** (exit 3, nothing
  written, `correction.face_courant_record`, `correction.bc_withdrawal_volume` or `correction.si_swe_gravity`).
  Before, the flag was ignored without a word. The first two cover standalone 2D diffusion-wave plans, the third
  standalone SWE-ELM plans. Leave the flag out to run the other plans as before.
- **Fixed: `--correct-bc-withdrawal-volume` was not recorded on fixed time steps.** It changed the volume
  accounting, but the report and the result file listed no correction. Results do not change.
- **Added:** `solve-ensemble` and `solve-dag` list the corrections of each solve (`corrections`), also under
  `provenance`.
- **Fixed: `FAST_UNSTEADY_DW_ASPIN` and `FAST_UNSTEADY_DW_OUTER2_SKIP` left no mark.** They change when a
  diffusion-wave step is accepted. A run with either is now marked unqualified and lists it under
  `assumption_switches`. Both stay off by default.
- **Help:** `solve --help` lists every `--allow-unqualified-feature` key. Twelve were missing, and `units.si`, which
  is not a key, was listed.
- The policy for flags and native defects is in `AGENTS.md`, and tests hold the flags, the help and
  `docs/native-defects.md` to it.

### Same-mesh connections on the GPU with Courant stepping (BaldEagle p06)

- **Added: `--solver gpu-amg-vram` runs same-mesh connections on the Courant clock**, with their gates,
  culverts, weir equations and combined warm-up, and writes every additional 2D output variable of such a
  plan. Before, stock BaldEagle p06 was refused. Fixed-step plans with a same-mesh connection also write
  the additional outputs now. The path stays experimental and needs `solver.gpu_dw_vram`.
- **Added: the HEC-RAS 6.6 step ending beside a gate** in the device engine (new optional plugin function
  `fu_gpu_dw_set_empty_grid_rule`). A 6.6 plan that needs it is refused with an older plugin.
- **Fixed: the first device step starts from the sampled inflow lines**, as on the CPU, on fixed and Courant
  steps. Before, it started without a line stage. On BaldEagle p06 three inflow faces were off by up to
  1.8e-4 ft/s in the first step.
- **Fixed: `Percent Active Cells` of the starting row** is 100 on the device path of a run without a
  warm-up, as in HEC-RAS. It was 0.
- **Fixed: a warm-up withdrawal limit on the Courant device path** uses the length of the warm-up step taken.
- **Changed: `capabilities` reports `solver.vram_resident_unavailable`** for a plan whose form the
  resident solver refuses, when the opt-in is given. Before, only `solve` said so.
- **Evidence:** no GPU was available. The engine ran as a CPU emulation; the figures and the open GPU check
  are in `docs/gpu-dw-vram.md`.

### Grading: boundary lines, small flows and the verdict

- **Fixed: `harness/compare.py` graded water levels as flows** when the name of a boundary line held `inflow`,
  `outflow` or `flow`. A dataset is now sorted by the name HEC-RAS gives it (`... - Stage per Face`,
  `... - Flow per Face`), and the stage and flow columns of a line's own table are graded apart.
- **Fixed: boundary lines that are in only one of the two files now fail L1 and L2.** So does a gap in `Cum Inflow` or
  `Cum Outflow` over the volume tolerance.
- **Changed: a floor for small flows.** A flow series that peaks below 0.2 % of the largest boundary-line flow of the
  HEC-RAS run is measured against that share and not against its own peak. The report lists those series. The share
  is set from Muncie, where still water at 0.002 cfs beside a 2,000 cfs inflow failed L2.
- **Added:** the report names the dataset of the largest relative flow difference beside that of the largest absolute one.
- **Added: `--dw-native-8`**, the L3 gate against an eight-core HEC-RAS run for diffusion-wave plans. No plan has been graded
  with it yet.

### Corrections of native defects

- **Fixed: `capabilities` with a `--correct-*` flag** refuses the plans that `solve` refuses, under the same key (exit 3).
- **Fixed: a run with a correction reports the accuracy tier `unqualified`** and no evidence. It could report `L2` before.
- `--correct-drying-cell-mass` is in the synopsis of `solve --help`, and the documentation gives its effect on three real models:
  up to 0.044 ft and 1.4 to 2.8 times the run time.

### 1D steps without a finite solution

- **Fixed: a 1D finite-difference step checks its solution before it changes the state.** A 7.0.x plan stops with
  `engine.nonfinite_solution` at the step that has no finite solution, and no longer one step later. A 6.6 plan
  retries a later failed iteration halfway back and restores the best finite state at the limit.

### Mode 2: rain, levels and breaches

- **Fixed: `--physics swe-sx` could run a rain plan dry.** When the result file held no excess depth the rain was taken as zero.
  Now precipitation is used where the plan has no losses, and everything else is refused before a step is taken. The receipt
  names the rain as `rain_forcing`.
- **Changed, library: the defaults of `LtsConfig` are `l_max` 5 and `f_cfl` 0.7**, as on the command line (they were 3 and 0.85).
  An area with structures or breaches is refused with one to three levels at 0.7 or more: with three, BaldEagle p01 went unstable
  after 66 h.
- **Fixed: a breach whose growth table ends before its formation time** no longer divides by zero when the pipe falls in after that.
- **Fixed:** breaches that share a storage area ask for its stage once, so a small mesh is not refused by the GPU library.

### Pull request checks

- The evidence ledger, corrections, diagnostics, provenance, flag policy and Mode 2 rain tests now run on every pull request.

# Permanent solver provenance in result HDFs

- **Every computed run now records which solver ran, where, and at what tier, inside its
  own HDF.** `Results/Unsteady` gains `Fast Unsteady Solver`, `Fast Unsteady Execution
  Target`, `Fast Unsteady Accuracy Tier` and `Fast Unsteady Provenance` (compact key-sorted
  JSON: producer, physics, linear solver, target, tier, unqualified features, assumption
  switches, corrections, rain scale). The tier is the receipt's `accuracy_tier`, from the
  evidence table, including `unqualified` on a run that took steps again in smaller pieces.
  `Results/Summary/Compute Messages (text)` opens with the standard one-line tag
  `[ras-commander-fast-unsteady <version> | solver=.. | target=.. | physics=.. | tier=..]`,
  with a `*** EXPERIMENTAL / UNQUALIFIED RUN ***` line on unqualified or corrected runs.
  The record is deterministic (no times or ids), so byte-identical repeats are unchanged;
  the parity harnesses ignore the `Fast Unsteady *` metadata native HEC-RAS never writes.
- **GUI-visible compute log and complete 2D identity.** `Compute Messages (rtf)` now wraps
  the same banner text for the HEC-RAS runtime-messages viewer, `Compute Processes` holds a
  one-row zero-time table in the native schema, standalone 2D results record the standard
  `Results/Unsteady` identity attributes, and the prototype writer's stale
  `Fast Unsteady Not Computed` mark no longer reaches a written result.

### Levees inside one 2D area run by default

- **What runs now without `geometry.same_mesh_experimental`:** a connection without gates or culverts inside one
  2D area whose overflow goes through the mesh, with or without a breach. The plan must be 2D only with one 2D
  area, diffusion wave on a fixed step, HEC-RAS 7.0, US Customary units, no precipitation (or gridded rain alone), no 2D bridge and a
  computed start. A breach also needs a CPU solver.
- **Water above the crest table needs no key** (`geometry.same_mesh_crest_above_last_knot`) in any 2D-only
  HEC-RAS 7.0 diffusion-wave plan. On SWE-ELM and HEC-RAS 6.6 the run still stops there;
  `geometry.same_mesh_experimental` now lifts that stop too, so one key is enough.
- **Evidence:** 22 new runs with eleven crest shapes under water, at 20 s and 5 s, are within 0.0001 ft of HEC-RAS
  7.0.2 on every step, on the CPU and on both GPU solvers. BaldEagle's levee plans give the same output as with the keys.
- **Fixed: head- and tail-water stage in the connection report.** When several crest points share the lowest elevation
  the report refers to the middle of them, as in HEC-RAS 7.0.2, not to the first. When the low point is the very end
  of the connection it takes the same cells as HEC-RAS. Water surfaces and flows do not change.
- **Report:** such a run is not listed under `unqualified_features_used` and gives no accuracy tier;
  `accuracy_tier_cap` names `geometry.same_mesh_overflow`.
- **Still an opt-in:** rain other than gridded rain alone, Courant steps, SWE-ELM, several 2D areas, a gated connection in the same area, SI units
  and HEC-RAS 6.6.

### Levees inside one 2D area run by default with gridded rain

- **What runs now without a key:** a connection without gates or culverts inside one 2D area, in a plan with gridded
  rain and no precipitation hydrograph, infiltration layer, storage area or breach. The other conditions are those of
  the plain levee: 2D only, one 2D area, diffusion wave on a fixed step, HEC-RAS 7.0, US Customary units.
- **Corrected: the 4.9 ft difference.** Levees with rain used to stop because one large plan was up to 4.9 ft off. That
  is an effect of its 3-minute time step, at which HEC-RAS reaches its iteration limit on 97 of 100 steps and
  differs from itself by 1.4 ft between one and eight cores. At 30 s the difference is 1.2 ft and at 10 s 0.01 ft.
- **Evidence:** eight Chippewa_2D plans with gridded rain are within 0.0001 ft of HEC-RAS 7.0.2 on every step, on the
  CPU and on both GPU solvers. On a 138,005-cell rain model the connection flows agree to 1.2e-7 of their peaks, and
  up to three cells far from the connections, which fill and drain between output rows, differ by up to 0.76 ft for a
  while (CPU and both GPU solvers).
- **Levees with a precipitation hydrograph** run with a warning, as that record does without a levee.
- **Not compared, still outside the default:** rain with an infiltration layer, with Courant steps or with a breach
  beside such a connection, and HEC-RAS 6.6 with rain.

### The smaller local grid of a diffusion-wave step is the one HEC-RAS takes

- **Fixed: when a step's local grid gives way to a smaller one.** The ghosts that join a step with a local grid
  now seed the next choice once, compared with their stage at the start of the step. The next grid may also grow
  past the edge of the one in use; faces that were cut stay cut. Before, the engine often left its first local
  grid at the second local outer iteration where HEC-RAS 7.0.2 keeps it, or took a smaller one.
- **Fixed: `Percent Active Cells` of such a step** is the size of the last local grid, as in HEC-RAS, not of the first.
- **Evidence:** on derived BaldEagle p02, with every step started from the HEC-RAS stages, all 274 steps with two
  local outer iterations that decide the question and all 476 with more now end on the HEC-RAS grid (before: 0 and 357).
- `--solver gpu-amg-vram` keeps the earlier rule for now.

### Mode 2: levee breaches inside one 2D area

- **Fixed: the tables of a face that a breach cuts (`swe-sx` with local steps, CPU and GPU).** Above the last
  knot such a face widens only by the parts that are wet at that knot. Crest level with the last knot conveys
  nothing beside the opening. This is the rule Mode 1 already has.
- **Fixed: the piping stage.** A pipe never grows past the crest, and it falls in within the step in which its
  last top and the growth of the step reach the crest, also when the crest is under water.
- **Fixed: the start of a breach.** The higher of the two cells beside the breach is the head water, and no
  breach starts in the first step of a plan.
- **Effect:** on derived Chippewa_2D breaches cut 1 ft deep, the RMS flow difference over the opening falls from
  193.2 to 18.6 cfs (900 ft wide) and from 16.3 to 5.3 cfs (100 ft wide) against SWE-EM, and from 221.2 to
  55.2 cfs (900 ft wide) against SWE-ELM. Cuts 0.8 ft deep stay as they were.
- **What gets worse:** the cut 100 ft wide moves from 2.2 to 11.1 cfs against SWE-ELM.
- **What stays:** the BaldEagle p01 levee breach is the same as before, because the river stays below the levee
  crest there. It peaks at 13,147 cfs. HEC-RAS 7.0.2 gives 19,358 cfs with SWE-ELM and 11,408 cfs with SWE-EM on
  the same model, which points to the scheme and not to the breach rules.

### HEC-RAS 2025 explicit scheme (experimental)

- `--physics ras2025-explicit` runs a prepared HEC-RAS 2025 `0.1.0.5048-dev` file on the CPU or
  CUDA with `--allow-unqualified-feature physics.ras2025_explicit`. The results are experimental
  and unsuitable for regulatory use.
- Supports perimeter stage hydrographs, turbulent mixing, `GlobalStepping`, supported box and
  circular culverts, uniform and gridded rain, and multiple independent 2D flow areas. Each area
  has its own output tables and volume ledger. Inter-area connections and infiltration are refused.
- Migrated flat cells can use a one-row volume table. The CUDA engine computes step limits in
  parallel and reuses the current rain rates. Rebuild the companion library for ABI 3.
- [HEC-RAS 2025 explicit scheme](docs/ras2025-explicit.md) describes the comparisons and known gaps.
- It refuses files whose unit declarations disagree or whose projection is not in feet, two boundary lines on one
  face (by both names and the face), and data that is not finite or does not rise. It writes a file only from finite
  values, under its own provenance, and never over another file.
- The writer of the other Mode 2 physics (`write_results`) refuses a `ras2025-explicit` provenance and engine names
  Mode 2 does not have.
- A run no longer fails when 11 to 19 ticks of 100 ns are left of a base time step at a stable step of 10 ticks.

### HEC-RAS 2025 explicit scheme on CUDA (experimental)

- **Added: `--solver gpu` for `--physics ras2025-explicit`** (the same
  `--allow-unqualified-feature physics.ras2025_explicit` opt-in). It runs the explicit scheme on a
  CUDA device through a library of its own, `libfast_unsteady_gpu_ras2025` (`fu_gpu_r25_*`, built by
  `build_plugin.sh` / `build_plugin.ps1` with `-fmad=false`), and writes the bits of the CPU run
  with provenance `engine = "gpu"`. With no library or no device it refuses before writing
  anything; the CPU stays the default.
- An overdrawn cell stops the advance on the device itself: later kernels of the step return at
  once, and the refine/retake loop never comes back to the host mid-step.
  `FAST_UNSTEADY_R25_GRAPHS=1` replays one advance as a captured CUDA graph while the level lists
  keep their shape.
- No other physics changes: `swe-sx` and its CUDA engine are untouched, and every Mode 1 result
  keeps its bits.

### Outlet rating curves of connections inside one 2D area

- **Fixed: a connection's outlet rating curve is now applied.** Before, the engine left it out without a message. On
  a 2D flood model whose gated connection has such a curve, the highest water surface was up to 3.6 ft off and the
  connection's flow 80 %. It is now within 0.0024 ft at every cell, and the flow within 0.65 %. At a saved time,
  54 of 322,546 cells differ by more than 0.01 ft; 52 of them flip in HEC-RAS too or lie beside such cells.
- **Who is affected:** 2D plans with `Outlet Rating Curves` on an SA/2D connection. The form that runs is one sluice gate
  group with a curve against stage and overflow through the 2D equations, on HEC-RAS 7.0 diffusion wave. Its flow
  misses the 0.1 % limit, so the plan stops unless `--allow-unqualified-feature geometry.same_mesh_experimental` is
  given ([docs](docs/same-mesh-connections.md#outlet-rating-curve)).
- **Refused:** an outlet rating curve or outlet time series the engine cannot apply (`geometry.structure_outlets`, or
  `geometry.same_mesh_connection` inside one 2D area). Such plans ran before, without the outlet.
- **Changed: gates that pass weir flow run at any submergence and in both directions.** Before, the run stopped once the
  tail water rose above the head water. The same model confirms the law there.
- **Fixed: gate groups whose openings lie beside more than one pair of cells.** Their reported stages, area and submergence
  now follow HEC-RAS.

### Stage lines on the first output row

- **Fixed: a stage line with `Use Initial Stage` off reports the starting water surface on the first row** of a
  diffusion-wave plan without warm-up or ramp, as HEC-RAS does. Before, that row held the hydrograph's stage, up to
  63 ft higher on a dry line. Later rows and the solution do not change.

### The project DSS file is written

- **Added: a plan with `Write DSS File = T` gets its HEC-DSS 7 file**, beside the results HDF and under the name in the
  `.b##`: 2D boundary lines, storage areas, SA/2D connections with their gates, culverts and breach, reference lines and
  reference points. Pathnames, units, times and types are those of HEC-RAS 7.0.2. Other records of an existing DSS 7 file
  are kept. See [project DSS file](docs/dss-output.md).
- **Changed: exit code.** A run whose only omission was the DSS file now exits 0 instead of 4. Records without a writer
  (1D cross sections, inline and lateral structures, bridges, pump stations, pipe networks), SI Units plans and ensemble
  storms still give a `dss_output` omission and exit 4, and its `detail` says what is missing.
- **Added: `--no-dss`** leaves the file unwritten; the omission and exit 4 stay. The solve receipt has a `dss_output`
  block. The writer is behind the cargo feature `dss`, which `release` includes.
- **Evidence:** the rules reproduce the DSS files of four native 7.0.2 runs bit for bit from the results HDF of the same
  run. Engine runs of Muncie and BaldEagle p19 give the native catalog (12 and 60 records) with every stage identical and
  flows within 0.008 cfs. The write takes 13 to 31 ms.

### A river that drains into a 2D area matches HEC-RAS

- **Fixed: how the river's end flow is shared among the faces of the 2D area.** Each face takes the
  conveyance of its part of the end section. Where the water stands in several pools, HEC-RAS 7.0.2 treats
  the last pool of the whole section as a subsection of its own and joins the pools before it; the engine
  now does the same. Before, all pools in a face's range were one.
- **Fixed: the starting water surface.** The warm-up of the 2D area is repeated with the flow shared at the
  new end stage until that stage stands still. Before, the shares of the first estimate were kept, and the
  river end started 0.005 ft low.
- **Fixed: repeated 1D/2D iterations.** A step is repeated only while the 2D area moves the river's end stage
  by more than the plan's 1D/2D water surface tolerance; after a repeat the flow tolerance must hold too.
  Before, every step was repeated at least once.
- **Effect** (BaldEagle p15 without its dam, against HEC-RAS 7.0.2 Linux): the largest 2D water-surface
  difference falls from 0.089 ft to 0.0017 ft at a 20-second step and 0.0068 ft at 5 seconds, and from
  0.101 ft to 0.0085 ft with every step written. These runs are now L2, and so is the one with up to three
  1D/2D iterations (0.0028 ft). At 10 seconds one cell is 0.0186 ft off in one of 865 rows.
- **What runs now:** such a plan runs with a warning instead of stopping, because only one river was compared
  and none on Windows. A river that starts in a 2D area still stops, and its results are unchanged.

### Plans with a feature nobody has compared with HEC-RAS now run, with a warning

- **Before:** any feature that is not qualified against HEC-RAS stopped the plan until you gave its
  `--allow-unqualified-feature` key.
- **Now:** such a plan runs without the key when the feature was never compared, or matched in the few runs compared.
  A warning on stderr names the feature, says what is known of it and asks you to share your own comparison as a pull
  request. The report and the receipt list it under `run_with_warning`, and the results are marked unqualified.
- **Still stops:** a feature that a comparison showed to differ from HEC-RAS. The hint now says what differs. Its key
  runs it, as before.
- **Unchanged:** a plan that ran without a key gives the same results, and every key is still accepted. Solvers, rules
  and other physics stay your choice.
- **New flag:** `--qualified-only` refuses every feature that is not qualified, as before this change. Use it in
  scripts that rely on exit code 3 to find such plans.
- Which key does what: `docs/known-gaps.md`, "Run with a warning, stop, or a choice". What a comparison should hold:
  `CONTRIBUTING.md`, "Share a comparison with HEC-RAS".

### Sparse opening sweeps and pressure solves on the GPU

- The experimental resident SWE solver can use compact cell and face lists on a partial
  opening sweep. On a full opening sweep it filters stationary, closed interior faces.
  Set `FAST_UNSTEADY_GPU_SWE_SPARSE=0` to disable these additions and the empty pressure
  blocks. The existing `FAST_UNSTEADY_GPU_SWE_COMPACT=0` disables all list work.
- Matrix-free Jacobi checks the two-step bound during the first product, keeps the
  reduction order and still verifies the physical correction in binary64.
- Fixed-step standalone runs with reference lines gather only the required cells and
  faces between output rows by default. Set `FAST_UNSTEADY_GPU_SWE_LINE_WATCH=off` to
  disable this. The switch now accepts the standard solver boolean settings.
- Multi-plan ensembles can vary Manning’s n and curve numbers on one mesh. Each
  storm retains its own roughness and losses. A change to elevation, area or wetted
  perimeter still stops the batch before any storm runs.

### Parity gap closure: 0-FMA across GPU DW and CPU `faer`, GPU SWE warm-up theta transition, and `--cn-loss-mode`

- **0-FMA across all CUDA plugins (`agmg_plugin.cu`, `dw_vram_engine.cu`, `ensemble_agmg.cu`, `swe_vram_engine.cu`, `gpu_io_stream.cu`, Mode 2):**
  Enforced `-fmad=false` and disabled host FP contraction across every CUDA compilation unit in `build_plugin.sh` and
  `build_plugin.ps1`, replaced remaining fused-multiply-add paths (`rtz_qd_minus_x_sign`, `cbrt_no_fma`, `dadd(dmul(...))`),
  and added `scripts/check-cuda-no-fma.py` to check user-kernel PTX for FMAs. SASS counts are reported separately.
- **GPU SWE pressure solves end close to round-off:**
  The multigrid pressure solves of `--solver gpu-amg-vram` on SWE-ELM plans now end at a relative residual of `1e-12`
  and nothing else. The earlier stop could leave enough error in cells that don't settle to change the number of
  iterations of a step: on the 508k-cell window `MIDG02 SWE` 52 of 1,081 steps took another number than HEC-RAS and 914
  dry boundary-face stages were off. Now every step takes the iterations of HEC-RAS and the largest cell difference is
  `0.00003 ft`. Seven SWE windows pass L2 and take 12 % to 54 % longer. `FAST_UNSTEADY_GPU_SWE_CERT_STOP=1` selects the
  earlier stop. Diffusion wave is unchanged. See `docs/gpu-swe-vram.md`, "Stop of the pressure solves".
- **0-FMA CPU `faer` solver (`0` FMA instructions, down from `39,298`):**
  Removed `faer/std`, `faer/rayon`, and `private-gemm-x86`, routed sparse LU/simplicial Cholesky directly without
  `pulp::x86::V3` FMA codegen, and implemented pure-Rust 0-FMA blocked dense supernodal kernels (`faer_0fma.rs`) with
  bitwise-identical SSE2, AVX2, and AVX-512F (`vmulpd`/`vaddpd`) paths. Extended CI and release FMA scans to verify
  `0` FMA instructions on the `faer`-enabled `--features release` binary on Windows and Linux. Controls (`Muncie DW`,
  `BaldEagle p19`, `Kalamazoo DW`) are L1 bitwise identical to the baseline `faer` build and L2 against native HEC-RAS 7.0.2.
- **GPU SWE-ELM warm-up-to-run theta transition (`fu_gpu_swe_set_theta`):**
  Added `fu_gpu_swe_set_theta(handle, double theta)` across the CUDA plugin, C ABI header, dynamic loader (optional
  symbol for backward compatibility with older plugins), VRAM driver, and `swe_elm` model so plans that warm up at
  `theta = 1.0` and run at `theta < 1.0` (such as the 138k-cell SWE plan, `theta = 0.6`) transition cleanly on the device.
- **Documented CLI flag `--cn-loss-mode windows|linux`:**
  Promoted `FAST_UNSTEADY_CN_LOSS_DIVIDES` to `--cn-loss-mode windows|linux` (default `windows`, preserving the
  environment variable fallback), recorded in the receipt (`cn_loss_mode`, `cn_loss_divides`) and
  `accuracy_tier_inputs.cn_loss_mode`. Achieves `0.0000 ft` bitwise L2 on `UPGU3 DW` (292,677 cells) against Linux
  HEC-RAS 7.0.2 directly via CLI.
- **`MIDG02 DW` 4-cell pit (`cell 355078`) root-cause isolation:**
  Documented cell-by-cell geometry and 5-way SHA-256 evidence proving native HEC-RAS 7.0.2 itself fails L2 on cell
  `355078` (`3.228 ft`–`3.290 ft` between 1c and 8c; `0.751 ft` between two 8c runs of the identical Linux binary on
  Xeon vs EPYC). With 0-FMA `faer` and default `--cn-loss-mode windows`, the transient row-12 difference drops to
  `0.882 ft` vs Lambda 8c (`0.821 ft` vs OCI 8c) and re-converges to `<= 0.000031 ft` across all 507,853 cells at row 16.

## 0.6.0 (2026-12-27)

This release adds support for HEC-RAS 6.6 finite-difference 1D plans, certified CPU SWE-ELM
solves, ensemble output controls and GPU fixes.
See [output and ensemble options](docs/output-and-ensembles.md) for examples and restrictions.

- Choose full, FIM-slim or envelope output. SI plans and in-place writes require full output.
  A campaign pack retains successful storms and reports failed ones, including with CPU workers.
- A staged receipt becomes final when the copy completes. Failed copies leave the local result
  available for recovery. Writer queues limit bytes in flight. Mesh caches verify the complete
  input and run table certification on hits. Network plans are read into memory.
- The compact GPU SWE sweep refreshes face areas when reading sections. Both MIDG02 windows
  reach strict L2. GPU SWE remains opt-in. Rebuild the CUDA plugins for the per-session
  breach stop (DW ABI 5). Concurrent waits on a single DMA ticket are rejected.
- The experimental Fenchel gate requires an explicit feature grant. Reference lines and points
  written by default no longer appear among omitted outputs.
- HEC-RAS 7.0 plans with compiled `Geometry/Infiltration` overrides use the per-cell values. Unknown layer members still stop the run.
- Plan outputs and campaign packs preserve the input `Projection` and units, including when geometry is shared.
- HEC-RAS 7.0 treats a minimum infiltration rate of `-9999` as zero and skips blank, empty calibration regions beside valid regions.

### Step-start active grid in the device-resident diffusion-wave driver

- **`Percent Active Cells` of `gpu-amg-vram` was 100 on every row.** The driver never chose the step-start active
  grid of the host engine, so neither the wet cells nor the levee rule limited it, and a local re-solve grid could
  hold 30 percent of the whole mesh. The fixed-step driver for one area now chooses that grid on the device, from
  the wet cells, the cells beside gates, culverts and weir equations, and the boundary-condition cells. Dry connections
  without outlets add no cells, as on the CPU and in HEC-RAS.
- **Effect:** the reported active cells equal those of HEC-RAS 7.0.2 on all 3,121 one-minute rows of a derived
  BaldEagle p05 with four mesh-overflow connections (before: 211), and on all 433 rows of p03 with its gated dam, with
  and without the breach (before: 345 and 350). In two runs of that p05 with ten times the inflow they differ on one row
  of 2,642, by 5 cells. The water surface is unchanged bit for bit in all five.
- The Courant driver and the driver for several areas still take the whole mesh and report 100.
- The plugin has one new optional export, `fu_gpu_dw_set_active_seeds`. An older plugin still loads; the engine says
  that it bounds local grids by the whole mesh.

### Reverse flow through a breach that is still a pipe

- **Fixed: runs no longer stop when the tail water rises above the head water at a piping breach** of a connection inside
  one 2D area, on diffusion wave and SWE-ELM. The pipe flows back by the same law, and `Breach Flow` and velocity are
  negative, as in HEC-RAS 7.0.2. Beside a gate the pipe moves that water; without one the flow is only reported.
- **Fixed: which water starts such a breach and opens its pipe.** It is the higher of the two cells at the breach, on
  either side of the connection. The engine always read the head-water side.
- **Fixed: such a breach no longer starts in the first step of the run**, also when the water starts above the trigger.
- **Fixed: the pipe's area is reported at level water.** It was zero.
- **Changed: beside a gate, a pipe that draws from a cell that has run dry stops the run**, in either direction. Forward
  flow went on before, with wrong results (`docs/2d-breach.md`, "Reverse flow through a pipe").
- Reverse flow through a two-mesh breach stops the run, as before. `plan.breach` stays an opt-in.

### The GPU plugin's Windows tests see the settings they change

`build_plugin.ps1` builds the plugin's test programs with the DLL C runtime (`/MD`), as it builds the
plugin. With the static runtime, `test_c_abi` and `test_dw_vram` each failed a check on Windows because
the plugin did not see settings the test had changed. The plugin itself is unchanged.

### Breach flow with water above the dam crest

- CPU SWE now checks the hydraulic radius before reusing a cached friction term. A breach
  changes that radius even when the water level stays the same.

- **Fixed: how much of a cut dam face carries water once the crest is under water.** HEC-RAS 7.0.2 builds a table for
  the cut face in steps of at least 0.5 ft. When a step lands exactly on the crest top, the crest beside the opening
  carries nothing, at any water level; otherwise the whole face carries water. The engine always used the whole face.
  This applies to breaches of same-mesh connections, on diffusion wave and SWE-ELM.
- **Fixed: the breach report.** `Breach Flow` and `Breach Flow Area` now add up every face the opening reaches, whole,
  as the step read it. In the step in which the pipe collapses that is the uncut face, where the engine reported zero.
- **Fixed: when a pipe under a drowned crest opens.** It opens in the step in which it would reach the crest, not only
  when it reaches the head water, and its top never passes the crest. Many of these plans used to stop with `reverse flow
  through a piping breach`. This applies to same-mesh breaches only.
- `plan.breach` stays an opt-in.

### Repeated solves write the same file, except for the measured run time

- Repeated solves of a plan with a finite-difference 1D reach gave files that differed in bytes and in
  size. The only content that differs is the line `Engine wall time (s):` in the compute messages. The
  text is stored compressed, so another time changes its length and moves what is stored after it.
- The time is a real measurement and stays in the file. Compare such files with
  `harness/tree_compare.py`, which masks that line only, and not by file hash. Repeated solves of a
  finite-volume 1D plan and of 2D-only plans gave byte-identical files.
- A new test solves a plan several times and requires byte identity outside that line. See
  [repeated runs](docs/results-schema.md#repeated-runs). No result changes.

### Multirate stepping is withdrawn: rerun results made with it

- **What to do.** Rerun every result made with the opt-in multirate mode. Leave the plan unchanged and
  use the default solver, which keeps the plan's own time step.
- **Releases that contain it.** 0.2.0-exp, 0.3.0-exp and 0.4.0-exp, and development builds made
  between 17 December 2026 and this change. The mode was off unless a command asked for it, and
  results made without it are not affected.
- **How to find such results.** The attribute `Fast Unsteady Unqualified Features Used` of
  `Results/Unsteady/Summary` in the result file contains `solver.multirate_screening`.
- **Why it was withdrawn.** It could return wrong results without a message. It kept steps whose
  equations had not been solved in the fast cells, and the residual it reported left those cells
  out, so water could appear or disappear. Nothing kept the exchange between fast and slow cells
  stable. It also moved slow cells with longer steps than the plan asks for.
- **What old commands do now.** `--allow-unqualified-feature solver.multirate_screening`,
  `--screening-ratio`, `--screening-macro-dt`, `FAST_UNSTEADY_SCREENING_MULTIRATE=1` and
  `FAST_UNSTEADY_2D_FLUXREG_IMR=1` end `capabilities`, `solve`, `time`, `solve-ensemble`,
  `solve-dag` and `advise` with exit code 3 and a short message, before a plan is opened or a file is
  written. The key in the `allow` list of a `solve-dag` node does the same.
- **Runs without the mode are unchanged.** For the public BaldEagle plans p03, p06, p18 and p19, whole
  events, the result files are byte-identical to those of the build before this change, with oneMKL
  and with faer (single-rate, one thread).
- **The code** is kept for experiments only, on the branch
  `experimental/multirate-not-for-project-use` of the public repository.

### Known gap recorded: steps accepted with a cell outside the balance tolerance (diffusion wave)

- Across four public plans, 2 of 71,157 audited area steps ended with a cell outside the plan's
  balance tolerance. On p03 a cell drained and its balance was off by 58 ft³. On p18 a cell stayed
  wet and was off by 324 ft³ after the last correction. The solver accepted that correction without
  checking the new balance again. No message reports such a step. The behaviour is not new and has
  not changed. See the [known gaps](docs/known-gaps.md#solvers-and-platforms).

### Streamed 2D series no longer stay in memory

- **Output memory no longer grows with the number of output rows.** On full-output diffusion-wave
  runs of 2D plans of 50,000 cells or more, each finished row of a wide base series is written to
  the output file and then dropped from memory. A series is wide when one row holds 50,000 values
  or more. The series are `Water Surface`, `Face Velocity`, `Face Flow`, `Face Water Surface`,
  `Face Shear Stress` and the cell cumulative rain and loss depths. Before, the solve kept every row
  until the end, and the results copied them again. On BaldEagleDamBrk p02 (87,039 cells, 145
  rows), the peak working set fell from 2,361 MiB to 2,129 MiB. The output file is byte-identical
  to the previous release's. The saving grows with the number of output rows, and a long 1-minute
  run no longer needs memory for its whole time series. Nor is that memory reserved before the
  first row: inside a staged solve each wide series reserves one row.
- **Same file.** Values, attributes (including `Maximum` and `Minimum Value of Data Set`), layout
  and stored chunks are unchanged. A streamed series that is incomplete or does not match its
  dataset stops the write, and nothing is published.
- **Not yet streamed:** series narrower than 50,000 values, cell velocity, eddy viscosity, boundary
  lines, summaries, and all SWE-ELM, SWE-LIA and coupled-SWE output. See
  `docs/streaming-output.md`.
- The solve report's `hdf_staging` adds `streamed_series` and `streamed_rows`.

### Breach of a lateral weir into a 2D area (opt-in)

- `--allow-unqualified-feature plan.breach` now admits one breach, piping or overtopping, of a lateral weir
  from a river reach into a 2D diffusion-wave area. Stock Muncie p03 and p04, refused before, run. Against
  one-core HEC-RAS 7.0.2 the breach flow is within 0.032 % and 99.85 % of 2D cells are within 0.01 ft; neither
  plan is at L2, so results stay unqualified
  ([docs/2d-breach.md](docs/2d-breach.md#lateral-weirs-into-a-2d-area)).
- Still refused: several 2D areas, 1D/2D iterations, a gate or culvert group in the breached weir, and the
  SWE-ELM and 1D finite-volume coupled routes.

### Calibration regions on coupled plans

- The coupled 1D + 2D diffusion-wave route writes the `Calibration Regions` series of a mesh that gets wet.
  Before, the run stopped after the solve with "coupled calibration output requires a dry mesh in every
  region".

### Programs can ask the CLI what it can do, and follow a run

- `fast-unsteady describe` prints JSON (`fast-unsteady-describe/v1`): the version, the commands, each
  solver and whether this build has it, whether the CUDA plugin loads, the opt-in keys and the exit
  codes. The lists come from the code that uses them. It opens no plan.
- `solve --progress` prints one JSON line a second to stderr (`fast-unsteady-progress/v1`) with the
  simulated and total hours, the steps and the wall time. It covers 2D-only diffusion-wave plans; other
  plans run without such lines. Results do not change. `FAST_UNSTEADY_PROGRESS=1` still prints the
  one-minute text heartbeat.

### Completed HEC-RAS plan files are accepted

- **What changed.** A plan HDF that HEC-RAS has already run can hold the groups `Computation Block`,
  `DSS Time Series` and `Unsteady Time Series` beside `Results`. `capabilities` and `solve` refused
  such a file under `input.unknown_root_group`. They now treat the three groups like `Results`: as
  the output of an earlier run, which is ignored and not copied to the new file.
- **What stays refused.** Every other unrecognised root group, for example those of sediment and
  water-quality runs.
- **Check.** The public Chippewa 2D plan p02 with sediment off, solved from the completed file and
  from the pre-solve file, gives the same root groups and byte-identical datasets (oneMKL, one
  thread).
- `strip-results` removes the same four groups as before.

### Predict the cheapest and the fastest configuration: `advise`

- **`fast-unsteady advise <PLAN_HDF>`** (experimental) reads a 2D plan's mesh and its storm and, in a
  build with faer, the exact size and work of its Cholesky factor. It predicts seconds, cost and memory
  per storm on rented machines and on this one. `--probe-steps N` also runs up to N solving steps from
  the start of the plan and, when that leaves the mesh dry, from the peak of its rain and inflow.
- The probes count the solves and the wet share, and the report names the solver that ran them. The
  iterations of a multigrid solver are sampled on the first solving step and at intervals after it,
  for a minute at most; a short storm gives few samples. A GPU of this machine runs the same steps if the
  build has `gpu-amg` and its plugin, the plan is supported and `--gpu-probe` is not `off`. The report
  warns of a dry start, of a mesh that is stiff for multigrid and of the memory native HEC-RAS needs;
  SWE-ELM plans have constants of their own, good to a factor of about two.
- A probe is a process of its own that can hand back only the record of its steps, so it never writes a
  result, and in the library it is refused inside a linked solve. It ends by the clock, dry steps
  included. Plans that couple a 2D area to a 1D reach are not probed, and variables that start
  with `FAST_UNSTEADY_PROBE_` are refused in every run.
- On meshes left out of the fit the mean error is 17 % over 146 runs with a device probe, and about 34 %
  for GPU times without one. **This is not a blind test:** the later meshes were in view while the method
  was worked out. The 21 runs on rented machines were scored blind at 21.5 % and then led to one change
  of the model, with which they are at 19 % ([docs/advise.md](docs/advise.md)).
- `FAST_UNSTEADY_STEP_STATS=<FILE.csv>` records the wet cells, solves and times of every 2D step.

### `solve-dag` with cores of its own for each solve

- **`solve-dag --cpu-workers W`, `--cpu-threads-per-worker T` and `--cpu-pin auto|ccd|none`** run the
  solves of a linked watershed on W workers, each with its own threads and cores, as `solve-ensemble`
  does. The results are the bits of the sequential graph with as many threads per solve, one or several.
  Three linked basins with four storms took 84 s instead of 100 s on an 8-core node.

### Less work on dry cells

- The diffusion-wave engine skips blocks of faces and cells whose water did not change since the last
  step, reads curve-number losses from a compact table and interpolates gridded rain in one pass.
  A 1,512k-cell plan with 1 % of its cells coupled runs its time loop in 35 s instead of 42 s on eight
  threads, and a GPU batch of four of its storms takes 46 s instead of 55 s. Wetter plans gain nothing
  measurable. The results are the same bits.

### API, plugin and settings hardening

- **Slices are checked before the CUDA plugin sees them.** A short or long slice given to the safe
  wrappers let the plugin read or write past it. Each handle now keeps the lengths the plugin holds
  and refuses any other.
- **`FAST_UNSTEADY_PROFILE_REPEAT` deletes nothing it did not make.** The repeated runs go to a
  directory of their own beside `--out`; only the last one writes the result and prints its receipt.
- **A flag that takes one value may be given once.** A second `--out` used to win silently and is now
  a usage error (exit 2). `--allow-unqualified-feature` may still be repeated.
- **One grammar for solver settings,** in the command line, the library and the plugin: `1 true on yes
  0 false off no` in any case, whole numbers in range, and nothing empty. `FAST_UNSTEADY_DW_DIAG=OFF`
  no longer turns the device diagnostics on, and a value that cannot be read is refused in place of a
  default. The host reader of `FAST_UNSTEADY_DW_DIAG` still takes `false` and `no` for on.
- **`GpuPrecision` names the five preconditioner precisions,** and `FAST_UNSTEADY_GPU_AMG_PRECISION`
  means the same at every entry point. A contradiction with `_FP64` or `_V_FP32` is refused.
- **A slab run or an injected state needs `--allow-unqualified-feature run.slab_checkpoint`.** In the
  library a slab run returns `Outcome::SlabState` and no longer ends the calling process.
- **`RainScale` stays on its thread.** The guard is no longer `Send`; `with_rain_scale` runs a closure
  under a multiplier and puts the previous one back, after a panic too.
- **Every call of a device SWE session runs on the session's card** and gives the caller's card back.
- **The Schur-Collatz and row-sum stops** (opt-in) no longer certify a row without a margin. On a
  3-cell chain they had certified 1e-7 ft where the error was 1.8e9 ft.

### `--physics`, and one record of what a run did

- **`--physics`** defaults to the native parity path. Experimental Mode 2 requires
  `--physics swe-sx --allow-unqualified-feature physics.swe_sx` and a result with a saved initial
  state and output times. Local time stepping uses the CPU by default. A GPU-enabled build with
  the matching plugin can run CUDA LTS at L5 and CFL 0.7. The CLI still refuses `swe-hll-tsg`.
- **The receipt, the result HDF and the batch summaries agree.** All three are written from one record:
  physics, linear solver, execution target, granted keys, unqualified features used, assumption
  switches and rain scale ([docs/results-schema.md](docs/results-schema.md#marks-of-a-run)). The
  receipt's `unqualified_features_used` now lists the assumption switches too, as the HDF did. The HDF
  gains `Fast Unsteady Assumption Switches` and `Fast Unsteady Rain Scale` when they apply; the results
  of a default run keep their bytes.
- **Batch entries give a numeric `exit_code`,** and `rain_scale` is 1 where it was `null`.
- **In the library** `Backend::method` and `Backend::target` give the linear method and the execution
  target of a solver choice, and `ResultsTree::record_run_marks` replaces
  `record_unqualified_features`.

### Tail water on the sloping side of an open breach

- **Fixed: the flow over a breach side that is partly out of the water.** The submergence of the side was
  computed from the tail water beside its wet part. HEC-RAS 7.0.2 uses the mean of the tail water at the two
  ends of the whole side. The rule is the same for a breach out of a storage area or between two meshes, and
  for a sloping crest without a breach.
- **Effect:** the largest water-surface difference of BaldEagle p19 with its breach, against 20-second
  HEC-RAS output, falls from 0.1113 ft to 0.0004 ft, and against the
  stock output from 0.0104 ft to 0.0001 ft, so both now pass L2. The other compared breach plans
  keep their grades, and p18 without a breach keeps its result.
- The SWE-ELM breach run of p19 stays off L2: its water-surface difference does not change.
- `plan.breach` stays an opt-in.

### Certified PCG for CPU SWE-ELM

- Standalone SWE-ELM uses Jacobi-preconditioned conjugate gradients by default with a direct
  fallback. The certified defaults reach L2 on the [graded configurations](docs/cpu-swe-jacobi.md).
  Choose a direct solver with `--solver mkl`, `--solver faer` or `--solver direct`.
  Other experimental features still need their own grants.

### Checked end of the GPU pressure solve (opt-in)

- **`FAST_UNSTEADY_GPU_DW_CERT_MODE=enclosure`** (and `FAST_UNSTEADY_GPU_SWE_CERT_MODE=enclosure`): a linear solve
  stops as with `schur-collatz`, and the solution it is about to return then has to pass a check that uses only
  the matrix, the right side and the solution. If it passes, every exact solution is within the tolerance in
  every cell. The statement is machine-checked, rounding included, for the program the check was copied from;
  the CUDA copy is tested against it, not proved. See `docs/gpu-dw-vram.md`.
- A solution that fails gets up to 24 more iterations. One that still fails is accepted as before and
  counted: the receipt has `cert_enclosure.{shown, not_shown, extra_iters}`, `null` in the other modes.
- The default stop and its results don't change.

### GPU solvers run nearly every form the CPU runs

- **`gpu-amg` now also solves the pressure systems of SWE-ELM, SWE-LIA and coupled 1D-2D plans**, with the
  physics on the host as before. It refused them.
- **`gpu-amg-vram`, diffusion wave**: internal flow lines, evapotranspiration, additional and reference
  outputs, loss restarts, mode-32 bridges, and several areas with pools and two-mesh breaches run through
  a host loop. They were refused.
- **`gpu-amg-vram`, SWE-ELM**: Coriolis, uniform wind, bridge drag, reference lines, calibration regions,
  additional face outputs, storage-area breaches and same-mesh crests that do not change.
- **Still refused, by name**: 1D-2D coupling and the 6.6 rules on the resident engines, and same-mesh
  breaches on resident SWE-ELM. Kalamazoo p44 does not converge on `gpu-amg`.
- **The default iteration limit of the GPU solvers is 1000** (was 100).
- [docs/gpu-feature-parity.md](docs/gpu-feature-parity.md) has the before and after table and the measured
  differences.

### Multigrid hierarchy rebuilds on the GPU for a storm alone on its card

- **`gpu-amg-vram` rebuilds its multigrid hierarchy on the device** when a storm has the card to itself,
  on plans with 16,384 or more cells, for diffusion wave and SWE-ELM. The matrix no longer goes to the
  host and back: the GPU forms the products, source maps and values, and ranks the candidate pairs. One
  host thread still runs the pairing, whose result depends on its order, on a compact list. The
  hierarchy, and so every result, is the same bit for bit (`cuda/test_device_setup.cu`).
- **On a Quadro P2200** a 1,512k-cell storm takes 46.4 s instead of 49.7 s, and its 17 rebuilds 3.4 s
  instead of 6.6 s. Two such storms at once took 78.4 s instead of 76.4 s with rebuilds on the device,
  because the card was busy already, so storms that share a card keep rebuilding on the host.
  `FAST_UNSTEADY_GPU_AMG_SETUP` (`auto`, `device` or `host`) sets the side
  ([docs/gpu-dw-vram.md](docs/gpu-dw-vram.md)).
- **On a Quadro RTX 6000** (14 host CPUs) the default setting takes 34 s instead of 45 s on that storm (17
  rebuilds in 3.3 s instead of 14.4 s) and 7 to 10 % less time on GalIs, UPGU1 and DMF_1. Twelve storms
  at once take the same time as before, within the spread of the runs. All results are byte-identical.

### GPU output transfers beside the solver

- Fixed-step `gpu-amg-vram` runs copy their output rows through two page-locked buffers on a CUDA
  stream of their own, while the next step runs. Results are unchanged bit for bit.
- SWE summaries accumulate in device memory and are read once, at the end of the run, in place of a
  state readback every step.
- On a GTX 1660 Ti, SWE plans of 48k to 1.51M cells take 7 to 20 % less wall time with one storm.
  Diffusion-wave times do not change.
- The area warm-up of a Courant diffusion-wave run no longer reads the state back every step.
- `--output-profile envelope-only` now accepts 2D SWE plans on `gpu-amg-vram`.
- `FAST_UNSTEADY_GPU_IO=sync` restores the blocking transfers. The receipt reports both kinds as
  `vram_io`. See [output transfers](docs/gpu-output-transfers.md).

### GPU shallow water with compact sweeps and a shared warm-up

- Partial sweeps after the first use ordered lists below 25% active cells. The terminal
  velocity fit runs at acceptance.
- Point-Jacobi pressure solves now default to the Schur-Collatz estimate with a tolerance
  factor of 1. The bound rejects any complement row lacking positive margin, even at zero
  residual. Multigrid remains the default preconditioner.
- Opt into experimental matrix-free CG with `FAST_UNSTEADY_GPU_SWE_FUSED=1` and Jacobi.
  Difficult solves fall back to multigrid.
- `solve-ensemble --warmup-fork` can share a fixed-step Jacobi warm-up across storms
  on one GPU. See [supported plans and restrictions](docs/gpu-swe-vram.md).

### GPU-resident structures and storm clustering

- Same-mesh breaches, gates, culverts and weir equations run on `gpu-amg-vram`
  (ported from the same-mesh breach-links work), and a breached session now
  selects the Schur-Collatz certified stop by default: the default estimate is
  not a bound at the lowered, near-dry cells a breach cut couples to wet
  neighbours, which cost both p03 breach plans one cell at 0.0129 ft.
- The VRAM DW dry-step rule is documented as device parity with
  `FAST_UNSTEADY_DW_SKIP_DRY_STEP` (it already ran on the device; the docs
  still said it did not).
- SWE-ELM on `gpu-amg-vram` accepts same-mesh connections: a breach's cut
  faces upload their crest tables before the step that reads them
  (`fu_gpu_swe_set_cut_faces`), and interior outlets ride those ordered cut
  faces. Two-mesh links still refuse by name.
- GPU-resident ensembles cluster storms by default. CPU ensembles preserve input order by
  default. Use `--cluster-storms` or `--no-cluster-storms` to override. Bundles with
  independent inputs can share a wave.

### Breaches, gates, culverts and weir equations of same-mesh connections on `gpu-amg-vram`

- **The experimental VRAM-resident diffusion-wave engine runs every same-mesh connection form on a fixed
  step**: breaches, gates, culverts, piping breaches and weir equations. It refused them before. The
  structure formulas run on the host in the code the CPU solvers use; the mesh solve stays on the GPU.
- **BaldEagle p03, breach to the bed (530,806 cfs) and a smaller breach**: the peak structure flow
  matches HEC-RAS 7.0.2 within 0.32 cfs and the peak pool exactly. On a Quadro RTX 6000 it is 2.7 times
  faster than `gpu-amg`. Repeated runs are byte-identical. Both runs miss L2 by one cell in one row
  before the breach (0.0129 ft against 0.01 ft); see
  [docs/2d-breach.md](docs/2d-breach.md#p03-with-the-amg-solvers).
- **Calibration regions beside a same-mesh connection on `gpu-amg-vram`**: the gate flow now counts in
  `Net Inflow - Internal`, and the first row carries the perimeter flows of the last warm-up step, as on
  the CPU solvers. On BaldEagle p03 with its region the largest flow difference from HEC-RAS 7.0.2 fell
  from 1,285 cfs to 1.6 cfs.
- **Not covered**: same-mesh connections on the Courant clock, or beside a storage-area or two-mesh
  connection, still refuse and name the form. Use `gpu-amg`, `mkl` or `faer`.
- **The default iteration limit of the GPU solvers is 1000** (was 100). `FAST_UNSTEADY_GPU_AMG_MAX_ITERS`
  still sets it.

### HEC-RAS 6.6: 1D finite-difference plans

- **What runs now without an opt-in.** 1D unsteady finite-difference plans compiled by HEC-RAS 6.6, with
  bridges, culverts, inline structures and gates, lateral structures, pumps, rules, junctions and networks
  of storage areas. The engine refused every one of them before.
- **Measured agreement.** Of 44 public example plans admitted by default, 43 are L2 or better against
  HEC-RAS 6.6 with oneMKL and the HEC-RAS math library, 32 of them bitwise files, and 39 with the default
  solver. BaldEagleDamBrk p04 is within 0.00024 ft and misses the flow limit. The table is in
  [docs/rulesets.md](docs/rulesets.md#66-1d-qualification-on-2026-12-27).
- **New 6.6 rules** for start profiles, lateral and inline crests, gates, submergence exponents, energy
  grade references, diversion curves, Manning's n by elevation, reverse flow, storage areas without a
  starting level, and warm-up. Each has a row in the rule table of the same page.
- **Storage-area networks** (`geometry.pool_network`) need no opt-in under 6.6. They keep it under 7.0.
- **New stop `engine.nonfinite_solution`** for 6.6 plans that diverge until no finite solution is left.
- **HEC-RAS 7.0 results are unchanged.** All 11,386 datasets of the public 1D regression plans, and the 2D
  files of BaldEagle p03, p06, p18 and p19, hold the same bytes before and after this change.
- **Still refused under 6.6:** finite-volume 1D and coupled 1D + 2D plans.

### HEC-RAS 6.6 diffusion wave: rain, Courant stepping, curve numbers and gates inside the mesh

- **What runs now without an opt-in.** 2D-only diffusion-wave plans compiled by HEC-RAS 6.6 with gridded
  rainfall, a curve-number layer, Courant-controlled time steps, or a gated SA/2D connection inside one
  2D area. The engine refused them before. The measured agreement with HEC-RAS 6.6 is in
  [docs/rulesets.md](docs/rulesets.md#66-qualification-on-2026-12-26).
- **New 6.6 rule for a gate inside the mesh.** From the third outer iteration on, HEC-RAS 6.6 accepts a
  step when no cell moves by more than the stage tolerance, even while the gate flow still changes.
  HEC-RAS 7.0.2 keeps iterating. On BaldEagle p06 the largest water-surface difference from HEC-RAS 6.6
  falls from 5.14 ft to 0.00012 ft.
- **New 6.6 rule for Courant stepping from a dry start.** A step in which nothing moves no longer counts
  toward doubling the time step.
- **Regional-model inputs under 6.6.** The `Base Overrides` table of the infiltration layer, an empty
  minimum infiltration rate (-9999), and a `1D Theta` other than 1 in a plan without 1D parts no longer
  stop a run.
- **Connections inside the mesh without a gate** run under 6.6 with `geometry.same_mesh_experimental`, as
  under 7.0. They are not at parity on the two regional models tested.
- **GPU.** The opt-in `gpu-amg-vram` solver takes 6.6 plans.
- **HEC-RAS 7.0 results are unchanged.** BaldEagle p03, p06, p18 and p19, and a regional model with three
  connections, give byte-identical result files before and after this change.
- **Still refused under 6.6:** coupled plans, the other loss methods, evapotranspiration, restart files,
  2D bridges, and rainfall, losses or connections inside the mesh with the shallow-water solver.

### Dry levees no longer enlarge the diffusion-wave active grid

- **Fixed: which cells a step solves for beside a dry levee.** The cells along a same-mesh connection without a
  gate, culvert or weir-equation overflow were put in the step-start active grid. HEC-RAS 7.0.2 leaves them out
  until they are wet. The grid was too large, and so was the limit for solving only the cells that still move, so
  some steps took that shorter solve where HEC-RAS solves the whole grid.
- **Effect:** derived BaldEagle p02 now passes L2 over its first 24 hours at a 2 s step, with a largest
  water-surface difference of 0.0052 ft. Before, 126 settled cells were off by more than 0.01 ft. `Percent Active Cells` now equals that of HEC-RAS on every saved row of seven derived
  p04 runs. Grades of the other compared plans do not change.
- Connections with outlets, and bridges, still seed the grid, as in HEC-RAS: p03 results are bit for bit the same.
- p02 at its stock 10 s step stays off L2. HEC-RAS does not converge there while one cell at the toe of the dam
  alternates from step to step; the difference is gone at 2 s.
- `plan.breach` stays an opt-in.

### Smaller diffusion-wave tables on the GPU, and the volume balance summed there

- **The subgrid tables of `gpu-amg-vram` are stored without padding.** Cells and faces were grouped by
  32 and every group was as long as its longest curve. Each curve now keeps only its own rows, with one
  32-bit offset. On a 1,512k-cell plan a Quadro P2200 needs 2,661 MiB instead of 3,237 MiB. An A10 was
  reported to need 568 to 578 MiB less, for one storm or for a batch of 12. The lookups and the results
  are the same bits.
- **`FAST_UNSTEADY_VOLUME_BALANCE` on `gpu-amg-vram` sums the cells on the device** instead of reading
  every stage back after each step, and also balances each step against the device's own boundary flows
  ([docs/volume-balance.md](docs/volume-balance.md)). It stays off by default.

### Boundary stages, culverts and volume checks closer to HEC-RAS

- **Flow-hydrograph lines with zero flow report HEC-RAS's stages**, on the CPU and the
  VRAM-resident GPU engines. On a derived Cummins2D plan (1,512k cells, diffusion wave, 20 minutes of
  peak rain) all 27 water-surface and flow series of its three output rows are now bitwise those of
  HEC-RAS 7.0.2. The run is L2, not L1: 192 of 216 datasets are bitwise with oneMKL and faer, 189 with
  `gpu-amg-vram`. In the first 3 hours of the plan's own storm one cell is 0.017 ft off, and on SWE-ELM
  the lines are within 0.109 ft. Before, they were up to 4.639 ft off on the derived plan and 12.729 ft on
  SWE-ELM. Water surfaces in the cells do not change ([docs/known-gaps.md](docs/known-gaps.md)).
- **A culvert of a 2D connection leaves inlet control when its tailwater drowns the barrel**, as in
  HEC-RAS. A projecting metal pipe had passed up to 57 cfs too little and is now within 0.6 cfs. Two
  dam plans with culverts go from 5.9 and 6.5 ft to 2.0 and 1.8 ft; they are still not at parity.
  Culverts of 1D structures are unchanged.
- **Two faces between the same two cells** were counted twice in the partial-grid iterations of the
  diffusion wave, on the CPU and the GPU. The mesh of every benchmark has none, so their results are the
  same bits.
- **`--correct-bc-withdrawal-volume` also works with `gpu-amg-vram`.**
- **The CPU AMG solver factors its coarsest grid faster** when that grid falls apart into separate
  wet areas. The results are the same bits.
- **`FAST_UNSTEADY_VOLUME_BALANCE`** reports the water balance of every step of a 2D-only plan over all
  cells. Plans that couple a 2D area to a 1D reach, and one file for several plans solved at once (1D
  plans included), are refused. The file is wrong after a slab restart, and library calls at once can
  damage it.
- **`FAST_UNSTEADY_STRICT_VOLUME=1`** also tests the dry cells for convergence, which changes the result.
  On the command line it also needs `--allow-unqualified-feature solver.strict_volume`; in the library
  `Switches::strict_volume` alone turns the test on. The report names it. Both variables are off by
  default ([docs/volume-balance.md](docs/volume-balance.md)).

### Closer to HEC-RAS on dams with culverts, connection-rich rain plans and estuaries

"Off" below means a cell more than 0.01 ft from HEC-RAS 7.0.2 at any saved time.

- **Weir-equation overflow of a 2D connection** follows the water line along the face, between the
  stages at its two end points and its middle, instead of the two cell stages. On the three derived
  dam plans that flow over such a weir, cells off fall from 29% to 6 of 24,718, from 1,287 to 7 and
  from 1,650 to 10.
- **A culvert opening that spans several cells** takes the mean stage of those above its invert and
  shares its flow between them. Before, one cell got all of it.
- **A drowned culvert barrel of a 2D connection** starts its outlet-control solve from the flow
  under inlet control, as HEC-RAS does. A projecting metal pipe was up to 0.52 cfs off on those
  rows and is now within 0.0072 cfs.
- **Beds beside a connection.** A dry cell whose bed lies above the crest beside it starts at the
  crest, and faces take the step between the cells' own beds, not the lowered ones.
- **Collapsed cells** (two faces, no area) sit at the mean of their face points in the water-surface
  slope. Face velocities beside them were up to 35% low.
- **Rain from an area hydrograph on fixed steps** falls at the period's constant rate. A
  138,005-cell plan is now L2, at 0.005 ft. Which arithmetic HEC-RAS uses for that rate is not fully
  known: 16 of 22 measured periods match to the last digit, the others are one digit high.
- **A 300,219-cell rain plan with 17 connections** goes from 3,105 cells off to 1,094. It is not at
  parity. HEC-RAS itself does not converge there on two of three steps, and the plan amplifies
  round-off: two runs of this engine that differ in the last digit of a few rain rates end with
  1,506 cells apart.
- **Diffusion-wave plans with `2D Theta` below 1** solve again on the cells that still move, as they
  already did at theta 1, on the CPU and the VRAM-resident GPU engine. Plans at theta 1 keep the
  same bits.
- **Initial stages of a stage line** also reach the cells behind a raised perimeter face. With the
  theta change an estuary plan of 1.13 M cells goes from 0.480 ft and four cells off to L2 at
  0.0005 ft with `faer`.
- **First output row.** A flow-hydrograph line that starts at zero reports the cell stages after the
  connection warm-up, and an area that has taken no step reports its pool level before the stage
  lines flood it.

### AMG solvers finish where they stalled

- **AMG solvers (`amg`, `gpu-amg`, `gpu-amg-vram`) keep small groups of cells joined by a very
  conductive face.** The coarse grid had dropped them, and the residual then stalled. On the
  300,219-cell plan the hardest system goes from no convergence in 100 iterations to 23, and the GPU
  run no longer stops at its 1,000-iteration limit.
- **`--solver amg` accepts a solve at its rounding floor** when every correction is proven within
  1e-6 ft. A setting of `FAST_UNSTEADY_AMG_TOL` turns that off. It also stops early while the volume
  residual is still far from its tolerance, as the GPU engine does.
- **The dam breach to the bed** (BaldEagle p03 derivative) finishes with `--solver amg` in 326 s.
  Before, it stopped at hour 44.5. One cell is 0.0194 ft off, as with `faer`; `mkl` is L2.

### Checks

- **`FAST_UNSTEADY_HTAB_AUDIT=1`** checks the hydraulic tables of a 2D area and reports what it finds.
  The results do not change. `FAST_UNSTEADY_HTAB_STRICT=1` with `FAST_UNSTEADY_STRICT_VOLUME=1`
  refuses a table that fails.
- **SWE-ELM reference that converges.** The published Bald Eagle p19 without its breach is L2 with
  `faer` and on the GPU, at 0.0066 ft over 72 h.

### Stop rain at the end of a short storm

Recheck runs with a nonzero final area precipitation depth and a longer simulation window.
Earlier Courant runs could keep applying that depth after the record ended. Fixed and
Courant steps now follow the HEC-RAS step-end rule for regular area records. A delayed
record takes its first rate from the second ordinate, so use zero there for a dry lead.

Gridded rain contributes only the part of a step inside the record. Crossing the start or
end alone no longer requires a straddling-step opt-in on meshes with structures. CPU and
GPU VRAM runs use the same time selection.

### Cell volume tables with a repeated elevation

- **The 2D engine runs plans it refused before.** When two neighboring rows of a cell's volume table have
  the same single-precision elevation, HEC-RAS 7.0.2 rebuilds the table and runs. The engine stopped with
  `invalid curve`. It now rebuilds the table the same way when it reads the geometry.
- **Where such pairs come from:** the HEC-RAS 5.0.7 preprocessor, when two elevations round to one value
  (48 of 343,014 cells in the eBFE Spring model). A search of the CLB file server found them in 13 of 14
  meshes prepared by 5.0.7 and in none of 88 meshes (34 million cells) prepared by 7.0.2, whose
  preprocessor leaves out the lower row of the pair. A plan needs this only when it carries tables made
  by 5.0.7.
- **Still refused:** a pair in the first two rows, three rows at one elevation, and elevations that fall.
  HEC-RAS 7.0.2 never fills the cell in the first case and goes unstable in the second.
- Models without such pairs are read as before.

### `harness/compare.py` grades 2D plans on the cells that settle

A 2D plan that misses L2 only on water levels, wet/dry extent or flows at cells that don't settle can now reach
`L2-settled`: HEC-RAS converged on every step, and every cell that settles in HEC-RAS is within 0.01 ft. Cells that
flip up and down in HEC-RAS, and cells within 2 faces of one, are listed but not graded. So are flows that differ
only at the faces of those cells. A plan on which HEC-RAS did not converge is `not graded`. L1, L2 and the volume
check are unchanged. The rules are in `docs/settled-parity.md`.

### SI Units plans and the Linux qualification of the 2D diffusion wave (experimental)

- **SI Units plans solve on the 2D-only diffusion-wave and SWE-ELM routes**: fixed time step, flow
  and stage hydrographs, normal-depth lines, and on the diffusion wave gridded precipitation in
  millimetres with or without curve-number infiltration. HEC-RAS computes an SI plan in US
  Customary units. The reader presents the plan in those units, the engines are unchanged, and the
  result is written in SI units. An SI plan with 1D reaches, on a coupled route or with another
  feature stays refused (`units.si`), and so does any other unit system (`units.other`). See
  `docs/si-units.md`.
- **An SI solve reports `accuracy_tier` `unqualified`**, with the reason in `accuracy_tier_cap`. It
  equals HEC-RAS 7.0.2 on the same plan written in US Customary units: to the bit on Chippewa_2D
  relabelled SI, on the diffusion wave and on SWE-ELM, with oneMKL and with faer. HEC-RAS's own SI
  run keeps its converted tables in double precision and differs from its US Customary run of the
  same plan by up to 0.29 m in 0.6% of the cells of a rain-on-grid watershed plan, so the SI
  results are not all within L2 of it.
- **Native defect ND-3: gravity of an SI plan on SWE-ELM.** HEC-RAS 7.0.2 solves the SWE-ELM
  equations of an SI plan with 32.174 m/s^2, the plan's `Gravity` converted from metres to feet a
  second time. The default reproduces it; `--correct-si-swe-gravity` solves with the plan's gravity.
- **Linux x86_64: a 2D-only diffusion-wave solve reports `accuracy_tier` `L2`** with `--solver mkl`
  and with `--solver faer`, when the plan uses only the features of the graded rows: fixed and
  Courant time steps, flow and stage hydrographs and normal-depth lines. The reference is the
  HEC-RAS 7.0.2 Linux solver on one core, and the graded rows give the same bytes on one, two and
  four threads. Rain on grid reports `unqualified` on Linux: BaldEagle p06 is L2 there, and two
  events on an 87k-cell watershed mesh are not (28 to 102 cells over 0.01 ft at some output time,
  with flow, volume and every peak water surface within L2). HEC-RAS on two cores leaves the same
  bound against its own one-core run in 61 cells of that mesh. A plan with reference lines reports
  `unqualified` too: their series are not written by default. See `docs/linux-qualification.md`.
- **Accuracy-tier entries can name their scope.** An entry of `accuracy_tiers.json` may list the
  capability keys of the rows it counts and the keys it excludes, each with a reason. A solve
  outside them reports `unqualified`, and `accuracy_tier_cap` gives the feature and the reason.
- **US Customary results are unchanged.** BaldEagle p03, p06, p18 and p19 and Chippewa_2D (fixed
  step, Courant stepping and SWE-ELM) have the same bytes as before, on Linux with oneMKL and with
  faer and on Windows with oneMKL and the Intel math library. So has an 87k-cell rain-on-grid
  watershed plan on Linux with both solvers.
- **Harness.** `harness/compare.py` grades SI results in metres. `harness/si_us_view.py` writes an
  SI plan in US Customary units as the reader presents it, and
  `harness/si_us_result_compare.py` compares an SI result with a US Customary result of that plan.

### SWE-ELM breach at a converged step

- **The SWE-ELM dam breach of BaldEagle p19 is at L2 where HEC-RAS 7.0.2 converges.** With 2, 5 and 10 second
  steps the largest water-surface difference is 0.0052 ft. At 2 seconds both programs converge on every step.
- The miss recorded before belongs to the stock 20 second step, where HEC-RAS accepts 645 of 12,960 steps over
  its tolerance. That run is now documented as unstable behaviour, not as a parity result.
- Documentation only. `plan.breach` stays an opt-in.

### GPU shallow water: one mesh copy per card, opt-in Jacobi solves, threaded host rain

- `solve-ensemble` sessions of one mesh share its static device arrays in the shallow-water engine, as
  they do in the diffusion-wave engine. Results do not change by a bit.
- `FAST_UNSTEADY_GPU_PRECOND=jacobi` (or `auto`) solves the shallow-water pressure systems with
  point-Jacobi conjugate gradients, at a tolerance 0.01 times the usual one, and goes back to multigrid
  where a solve takes more than 64 iterations. The default stays multigrid. See `docs/gpu-swe-vram.md`.
- The strict stage-error bound of the GPU solvers (`schur-collatz`) gives no bound where a cell without
  margin lies outside its sliver set, also when the residual there is zero. It took such a cell as exact.
  The default stop does not use it.
- `--threads` now also covers the rain, loss and summary loops of a shallow-water step. The thread count
  does not change the results.

### More 2D plans and outputs written as HEC-RAS does

- **Reference lines and points are written by default** on 2D-only plans, on diffusion wave and SWE-ELM,
  with every series HEC-RAS 7.0.2 writes for them. They no longer count as an omitted output; a plan
  that also asks for a DSS file or detailed output still exits 4 for those.
  `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=0` leaves them out as before
  ([docs/omitted-outputs.md](docs/omitted-outputs.md#2d-reference-locations)).
- **`HDF Write Warmup = True` with warm-up steps runs** on fixed-step 2D-only plans and writes the
  warm-up rows in front of Base Output (BaldEagle p18: 885 rows). It was refused before.
- **An output interval that does not divide the run** is accepted on fixed-step diffusion-wave and
  SWE-ELM plans: Base Output ends at the last whole interval, as in HEC-RAS. All 21 Kalamazoo River
  plans are now admitted on both equation sets.
- **Connections between two 2D areas without gates** run on diffusion wave: weir only, or with culvert
  groups, with an ogee or a broad crest, whose spans may slope. Three derived BaldEagle p18 plans are
  L2 (6.1e-5 ft).
- **A long full culvert barrel of a 2D connection that ends above its tailwater** passes HEC-RAS's flow.
  It had passed 16% too much. Culverts of 1D structures are unchanged.
- **Opt-in: weir-equation overflow of a connection inside one SWE-ELM area**
  (`geometry.same_mesh_experimental`), and a flow line with an energy slope of 0. Millstone River p19,
  p23 and p24 are L2; p08, whose weir overtops, is not (0.126 to 0.138 ft).
- **Opt-in: flow hydrographs on internal boundary-condition lines on SWE-ELM**
  (`bc.2d_internal_line`).

No result that an earlier version gave changes, apart from the added reference series and the long
barrel above ([docs/known-gaps.md](docs/known-gaps.md)).

### Shared warm-up for SWE-ELM storms, peaks in memory, and library fixes (experimental)

- **`solve-ensemble --warmup-fork`** takes the initial-condition warm-up of a fixed-step
  SWE-ELM plan once by default. Use `--no-warmup-fork` to disable sharing. The others start from its end state, with the
  same results bit for bit. Two storms share a warm-up only when everything it reads is equal,
  byte for byte, and the snapshot stands at the same transition step. Any other storm takes its
  own, and its receipt (`engine_report.warmup_fork`) says why. See `docs/warmup-fork.md`.
- **`--output-profile envelope-only` for SWE-ELM and SWE-LIA**: the peak water surface and its
  time, without time series.
- **Peaks in memory.** With `Switches::envelope_only`, `route::solve_with` also returns
  `Solved::envelopes`: the peak water surface, its time and the greatest depth of each cell in
  `Arc` slices. Nothing is written. See `crates/fast-unsteady-2d/examples/envelope_in_memory.rs`.
- **The library no longer ends the calling process.** A slab-state run returned from the process
  with `exit(0)`. `solve_with` now returns `Outcome::SlabState` with the path of the state file.
  The command still exits 0, and prints a receipt with `verdict: slab_state_written`.
- **The factor cache keeps at most 256 MiB per solver thread by default** (was 2,048). Eight storms
  of one plan at once peaked at 3.5 instead of 15.4 GiB, with the same files and wall time. The
  results never depend on it. `FAST_UNSTEADY_SPD_CACHE_MB=2048` restores the earlier limit.
- **Factor-cache counts belong to one solve.** `engine_report.spd_reuse` came from counters of
  the whole process, so storms solved at once reported each other's hits and misses.

## 0.4.0-exp (2026-12-23)

Throughput and coverage release: CPU ensembles packed by cache domain, linked watersheds solved in
one process, faster GPU engines, and more same-mesh structures, 2D bridges, boundary lines and warm-up
forms. Not for regulatory use (see the README). HEC-RAS example projects and models published by
FEMA, USGS and state programs are named; other mesh sizes are anonymous benchmark watersheds.
Parity is graded against one-core HEC-RAS 7.0.2 runs of the same window unless an entry says
otherwise.

### Highlights

- **CPU ensembles packed by L3 cache domain (opt-in).** `solve-ensemble --cpu-workers`,
  `--cpu-threads-per-worker` and `--cpu-pin ccd|auto|none` run several storms at once, each on its
  own pinned cores, over one shared read of the plan. Four storms use 39% to 53% less memory than
  four separate processes at equal or slightly higher throughput, and every storm's file is
  byte-identical to the same storm run alone.
- **AVX2 and AVX-512 kernels chosen at run time.** The faer supernode solve and the CPU AMG use the
  widest instructions the host has, in the scalar order of operations, so the bits do not change.
- **Linked 2D watersheds (opt-in, experimental).** `solve-dag` solves plans that feed each other in
  one process and passes the flows in memory. See [linked watersheds](docs/linked-watersheds-dag.md).
- **Ensembles of distinct plans.** `solve-ensemble --bundles` and `--manifest` run one storm per
  plan on a shared mesh, and `--output-profile envelope-only` writes compact summary files.
- **Faster GPU engines.** SWE pressure solves stop earlier, the coarsest multigrid level solves
  faster with the same bits, a stalled local diffusion-wave solve falls back to an exact host
  factor, and the plugin can be built for A10, L4, A100 and H100 cards.
- **Stock BaldEagleCrkMulti2D p06 runs by default** at L2: a gated same-mesh dam, a calibration
  region, curve-number losses with percent impervious, and Courant stepping in one plan.
- **More same-mesh structures (opt-in).** Weir-equation overflow, circular and box culverts, 2D
  bridges, and breaches under SWE-ELM.
- **SWE-ELM.** Boundary-line output follows HEC-RAS 7.0.2, plans that start nearly dry now run, and
  the initial-condition ramp takes the native step count.
- **Streaming full output.** On 2D plans of 50,000 cells or more, full-output HDF5 files are written
  while the solve runs. The final write phase is 15 to 20 times shorter on a 1.51M-cell plan, with
  the same values; the whole run changes by a few percent at most.
- **Parallel file input and output.** HDF5 chunks are inflated and compressed on their own thread
  pool, with byte-identical files for any thread count.

The sections below are the entries of this release.

### CPU ensembles packed by L3 cache domain, and AVX2/AVX-512 solver kernels

- **`solve-ensemble --cpu-workers N`, `--cpu-threads-per-worker N` and
  `--cpu-pin ccd|auto|none`** (experimental) run several storms at once on the CPU. Each worker has
  its own threads for the solver and for HDF compression. The storms share one read of the plan and
  its immutable geometry and tables, and can reuse the first faer ordering on an identical matrix
  pattern. Factors, hydraulic state and output buffers stay private. Without any of these options
  the ensemble modes behave as before.
- **Pinning (Linux).** `auto`, the default once a CPU option is given, takes the CPUs the process
  may use, picks one hardware thread per physical core and spreads the workers over the L3 cache
  domains (one per CCD on many AMD EPYC processors). If the topology cannot be read or is too small
  it warns and runs unpinned. `ccd` requires the placement, and `none` leaves affinity alone. The
  final JSON lists the CPUs of each worker under `solve_ensemble.cpu_packing.masks`. NUMA memory
  policy is not set.
- **Measured** with `--solver faer` on eight cores of one L3 domain (Xeon W-1370P): four diffusion-wave
  storms on four two-thread workers, against four separate pinned processes without the change.
  One run per entry, including start-up and file output, so differences of a few percent can be
  noise. Every HDF is byte-identical to the separate run.

  | Plan | Window | Storms/h, separate / packed | Memory, separate / packed |
  |---|---|---:|---:|
  | GalIsWGalBay, 534k cells | 30 min | 191.7 / 194.2 | 6.56 / 4.00 GiB |
  | 413k cells | 1 h | 175.2 / 181.3 | 9.48 / 4.50 GiB |
  | Cummins2D, 1.51M cells | 3 h | 115.0 / 117.2 | 34.19 / 18.68 GiB |

  Memory is the largest sum of resident pages over the processes, which counts pages shared between
  separate processes more than once. Placement over several L3 domains is unit-tested and has not
  been timed on hardware with several.
- **Run-time dispatched SIMD.** The faer backward supernode solve pairs independent columns with
  AVX-512F, and the CPU AMG's product and residual kernels use AVX-512F or AVX2 on runs of
  independent rows. Both keep the scalar order of operations. On the one large system replayed the
  AMG solve was not faster (3% to 5% slower, one core).
  `FAST_UNSTEADY_SUPERNODE_SIMD` and `FAST_UNSTEADY_AMG_SIMD` take `base` or `avx2` to cap the
  width. The AVX-512F paths need Rust 1.89 or later at build time; the minimum toolchain is still
  1.88.
- See [CPU ensembles](README.md#cpu-ensembles) in the README.

### Linked 2D watersheds in one process: `solve-dag`

- **`fast-unsteady solve-dag --graph FILE.toml|FILE.json --out-dir DIR`** (opt-in, experimental)
  solves a set of 2D plans that feed each other. The graph names the plans and the outlet or
  reference line of one plan whose flow enters an inflow line of another. The flows reach the
  downstream solve in memory: no DSS file is written and no plan is edited. Several upstream
  flows can feed one line (`aggregate = "sum"`), each with a `scale` and `time_shift_seconds`.
- **Same results as a chain through files.** By default the downstream solve uses the float32
  table its plan HDF would hold had the upstream flows been written into it, and its `Results`
  are bitwise those of that solve. `transfer = "f64_native"` works in float64 instead and has no
  such baseline. Linked runs have not been compared with HEC-RAS runs linked through DSS.
- **`--dag-mode wave`** (the default) runs independent branches at the same time and starts a
  downstream solve when its flows are complete. **`stream`** starts it with the first flow row and
  lets it advance behind the upstream solve. Every mode gives the same bits.
- **Several storms** (`[[storms]]` or `--rain-scales`) go through the whole graph in one run, on
  the CPU or with `--solver gpu-amg-vram`; the storms of a plan share its mesh as in
  `solve-ensemble`.
- **Graphs that cannot run are refused before any solve starts** (exit 3). Models that feed each
  other are refused with `dag.cycle_unsupported` and the edges of the cycle. `--check` validates a
  graph without solving it.
- `--output-profile envelope-only` is refused, because a downstream plan reads the full results, and a
  boundary on an internal 2D boundary-condition line cannot be linked.
- See [linked watersheds](docs/linked-watersheds-dag.md).

### Zero 1D-2D warm-up step, wet first rain ordinate, multi-plan ensembles, opt-in hints

- **A stored zero `1D-2D Warmup Time Step` runs.** A plan whose warm-up step is 0 (the plan
  text's `UNET DtIC= 0`, left blank in the editor) ramps its 2D initial conditions at the
  computation interval, as HEC-RAS 7.0.2 does; it was refused (`route.model_rejected`, invalid
  warmup time step). Graded on one-core 7.0.2 recompiles of the published Kalamazoo River plans
  (48,124 cells, 6 h ramp at a 10 s step): p44 diffusion wave keeps every water surface within
  6.1e-5 ft (one float32 step) and every flow within 1.5e-5 cfs, with a 3e-8% volume gap
  (L2 once the two reference points the engine does not write are removed from both runs).
  p52 on SWE-ELM is not at L2; its figures are under the SWE-ELM ramp entry below.
- **A wet first ordinate of an area precipitation record runs** (behind
  `bc.2d_precipitation_hydrograph`) when the record starts at time zero or one record interval
  after it. HEC-RAS 7.0.2 reads no depth from that ordinate: San Gabriel 503 runs with the
  ordinate as compiled, 0.5 in and 0 are bitwise identical in both forms, and so are the
  engine's. A wet first ordinate at a later start stays refused.
- **`solve-ensemble --bundles P1,P2,...` and `--manifest FILE`** run one storm per plan, for
  ensembles of distinct hyetographs on one mesh (design-storm AEP sets). The plans must have
  identical `Geometry` groups, compared byte for byte before any storm starts (exit 2 otherwise);
  their storms share one host read of the mesh and its tables and, on the GPU, the static device
  arrays, while each plan keeps its own rain and boundary forcing. `--rain-scales` is unchanged.
  On San Gabriel 503 (122,457 cells, VRAM-resident GPU engine, GTX 1660 Ti), four plans with
  their own hyetographs ran concurrently with one mesh read and 138 MB of static device arrays
  held once (416 MB saved), and every storm's results are bitwise identical to the same plan
  run alone; so are a manifest run and `--rain-scales` runs, which also match the previous
  build bit for bit.
- **`capabilities` names the opt-in keys that would admit a refused plan.** It assesses the plan
  again with the unqualified opt-ins and reports, on each refused feature it can admit, the
  `opt_in_keys`, plus an `opt_in` block (keys, flags, the verdict with them, the refusals no key
  admits) and one stderr hint line per refusal. The verdict and exit code are unchanged;
  `--no-opt-in-hints` skips the extra assessments.

### `solve-ensemble` plans compiled at different times share one mesh

- **`solve-ensemble --bundles` and `--manifest` no longer refuse plans on one mesh that HEC-RAS
  compiled at different times.** The plans' `Geometry` groups are still compared byte for byte
  before any storm starts, every dataset and every attribute, except the eight attributes in
  which HEC-RAS records when it compiled the geometry and read its terrain and layers
  (`Geometry Time`, `Data Date`, `Property Tables Last Computed`, and the `File Date` and
  `Date Last Modified` of the terrain, land cover and infiltration layers). These are skipped
  only when they hold a `DDMMMYYYY HH:MM:SS` string in both plans. No value the storms share is
  read from them. The four GalIsWGalBay AEP plans (10-, 25-, 100- and 500-year), compiled a few
  minutes apart, differed in these six times and nothing else, and were refused with
  "Geometry: attributes differ". They now run as one ensemble, and each storm's results are
  bitwise identical to the same plan run alone. Plans on different meshes are refused as before
  (exit 2), for example San Gabriel 503 with Kalamazoo p44.

### Compact result files, shared GPU mesh arrays and background result writing

- **`--output-profile envelope-only`** on a 2D diffusion-wave `solve` or `solve-ensemble` writes a
  compact HDF with the summary results only. Full plan output remains the default.
- Concurrent diffusion-wave storms share the immutable mesh arrays on the GPU, and a bounded
  background thread writes their result files.
- Gridded rain is still routed on the host by default. `FAST_UNSTEADY_GPU_VRAM_RAIN=1` routes supported
  grids on the GPU with an ordered sum, and `FAST_UNSTEADY_GPU_HOST_RAIN=1` overrides that opt-in.
  Uniform rain is unchanged.

### Full output is written while the solve runs

- **Streaming HDF5 output for 2D plans of at least 50,000 cells.** The plan's stored chunks are
  copied, and each finished row of the large diffusion-wave time series is compressed and written,
  during the solve. The metadata, indexes and remaining results follow at the end, and the file
  appears under its name only when it is complete. Smaller plans and the compact output profiles are
  written as before. There is no option to set.
- **Same output.** The writer is pure Rust and keeps the HDF5 1.8-compatible layout. In 55 pairs of
  runs before and after the change, no value or attribute differed. Chunks sit at other addresses in
  the file, so file hashes differ from those of earlier versions. The files were read back with
  libhdf5 1.8.17; they have not been opened in HEC-RAS or RAS Mapper as part of this check.
- **Measured** on the 1.51M-cell Cummins2D plan (3 h window, GPU diffusion wave, GTX 1660 Ti), the
  final encode and write phase fell from 0.99 s to 0.05 s for one run (20 times), from 1.46 s to
  0.09 s for a batch of four and from 1.59 s to 0.11 s for a batch of eight. Most of that work now
  overlaps the solve, so whole runs change little: 25.8 s to 24.7 s for one run, and between about 4%
  faster and 1% slower in the other cases.
- With the CPU worker options of `solve-ensemble`, each worker compresses and writes its own files on
  its own cores.
- The solve report adds `hdf_staging` and `phases_s.writer_handoff`.

### HDF5 chunks are inflated and deflated on a pool of their own

- **Reading the plan HDF and writing the results HDF no longer run on one thread when the
  solver does.** Inflating the plan's compressed chunks and compressing the result chunks now
  run on a thread pool of their own, sized by `FAST_UNSTEADY_IO_THREADS` (default: every CPU;
  `1` keeps them on the calling thread). Before, they ran on rayon's global pool, which
  `RAYON_NUM_THREADS=1` (the setting for one-thread and GPU runs) cut to one thread. Every
  chunk is still a zlib stream of its own, so the files written are byte for byte the same for
  any thread count. On the 1.51M-cell Cummins2D plan (3 h window, GPU diffusion wave, one
  solver thread, 8-core host) the host time outside the time loop fell from 12.0 s to 8.3 s (plan
  read and setup 7.9 s to 5.7 s, results write 4.1 s to 2.5 s), and the run from 28.1 s to
  24.3 s. The results file is byte-identical.

### Fewer GPU SWE pressure iterations, rebuild opt-ins, A100 and H100 plugin code

- **GPU SWE pressure solves stop earlier.** The VRAM-resident SWE-ELM / SWE-LIA engine now uses an
  inexact Newton tolerance and a stage-error stop, as the diffusion-wave engine does. On a Quadro
  P2200 a 534k-cell plan takes 42.9 s instead of 52.2 s and a 413k-cell one 110.3 s instead of
  139.2 s, with 24 % fewer Krylov iterations. `FAST_UNSTEADY_GPU_SWE_CERT_STOP=0` restores the
  earlier stop bit for bit. See [GPU SWE](docs/gpu-swe-vram.md).
- **Three opt-ins against host AMG work, for larger cards.** All are off by default, where the
  diffusion wave is bitwise identical to the earlier build. `FAST_UNSTEADY_GPU_REBUILD_BACKOFF` skips
  hierarchy rebuilds that cannot help: a 292k-cell plan goes from 134 rebuilds to 53 and from 44.3 s to
  36.0 s, but one water-surface value leaves the 0.01 ft tolerance, and a 413k-cell plan is 5 % slower.
  `FAST_UNSTEADY_GPU_PG_PCG_CAP` gives local grids a longer Jacobi-PCG: it helps one plan and slows
  another. `FAST_UNSTEADY_GPU_AMG_W_REGIME` moves to the relaxed W-cycle after slow solves: slower on
  the cards tested. See
  [GPU diffusion wave](docs/gpu-dw-vram.md).
- **`CUDA_ARCH=cloud` adds sm_80 (A100) and sm_90 (H100) machine code.** Apart from the changed SWE
  assembly kernel, the machine code for sm_61, sm_75, sm_86 and sm_89 is unchanged.
- **`--threads N` reaches oneMKL on large SWE meshes.** With `--solver mkl` on Linux, SWE-ELM and
  SWE-LIA factorizations were held at one thread. From 50,000 cells they now use N threads; the
  default is still one. `FAST_UNSTEADY_2D_SWE_MKL_THREADS=0` restores the hold.

### Faster GPU coarsest solve and factor, plugin builds for A10 and L4 cards

- **The GPU AMG's coarsest level solves in one warp.** The dense triangular solves at the bottom
  of every preconditioner cycle ran on a whole block with two block barriers and a global load per
  row; one warp now holds the rows in registers and passes each pivot value by shuffle, so the
  solve needs no barrier. The coarsest factorization (at most 64 rows by default) runs in shared
  memory instead of global memory. Both keep every row's operations and their order, so results
  are bitwise identical to the previous plugin; only the latency changes. On BaldEagle p19
  (SWE-ELM, 3,439 cells) a run takes 90.3 s instead of 99.1 s on a Quadro P2200 (1.10x) and
  76.1 s instead of 76.6 s on a GTX 1660 Ti (1.007x); a 250k-cell SWE-ELM plan, 292k- and
  980k-cell rain-on-mesh diffusion-wave plans and one- to four-storm ensembles of 292k- and
  413k-cell plans stay within 0.5% of their previous time on the GTX 1660 Ti. Every result is
  bitwise identical to the previous plugin.
- **`build_plugin.sh` / `build_plugin.ps1` take `cloud` and explicit card lists.**
  `CUDA_ARCH=cloud` (`-Arch cloud`) builds machine code for Pascal and Turing cards (sm_61, sm_75) and
  the common cloud cards, Ampere sm_86 (A10, RTX 30xx) and Ada sm_89 (L4, L40S, RTX 40xx), with
  compute_89 PTX for newer cards; a list such as `sm_75,sm_86,compute_86` builds exactly those
  entries. Every entry is checked against the architectures the installed nvcc can build
  (`nvcc --list-gpu-code`), so an unsupported card stops the build with its name. `release` and
  `dual` are unchanged. With nvcc 12.4 the sm_61 and sm_75 machine code of a `cloud` build is
  identical to that of a `dual` build.

### Submerged storage-area crest on the VRAM-resident SWE engine

`--solver gpu-amg-vram` refused every plan with a storage-area crest unless
`FAST_UNSTEADY_SWE_SUBMERGED_CREST=0` was set, even when the crest never submerges, as on BaldEagle
p19 with its breach disabled. The refusal is gone. The host computes the submerged crest from the
stages it already reads back each step, with the CPU engine's rule. A breach, reference lines,
calibration regions and the additional face outputs are still refused by name.
[GPU SWE](docs/gpu-swe-vram.md) has the measured
agreement.

### SWE-ELM dry starts, exact fallback for stalled GPU local solves

- **SWE-ELM plans that start nearly dry now run.** A standalone SWE-ELM step whose opening
  selection (the wet cells, the prescribed ghosts and five layers of halo) covers at most 30% of
  the mesh stopped with "opening SWE-ELM partial sweep needs a prior momentum state". HEC-RAS
  7.0.2 opens such a step on that selection, and so does the coupled step already. The standalone
  step now does the same on the CPU and on the GPU: the cells left out are dry beyond the halo,
  so their faces carry no transport and keep their velocity, which is zero on the first step.
  Runs that previously succeeded take exactly the same path. The 12.9k-, 981k- and 1.51M-cell
  benchmark plans of this kind now run; the 12.9k-cell plan's 2D cell water surfaces are
  bitwise identical to HEC-RAS 7.0.2.
- **The GPU diffusion-wave local re-solve falls back to an exact factor.** When the AMG solve of
  a local grid larger than 256 rows misses its 1e-9 relative tolerance, the grid is now factored
  exactly on the host (sparse Cholesky in reverse Cuthill-McKee order, at most 32 Mi stored
  entries) and that factor serves the grid until its matrix changes; the run's later local grids
  go to the host factor first. The tolerance is unchanged, and a run whose AGMG solves all
  converge is unchanged. Kalamazoo p44 (48,124 cells) stopped in its warm-up
  on an 11,548-row local grid of 8,366 separate pieces with floating, highly conductive clusters
  that no Krylov setting brought below about 2e-9 in 1,000 iterations; it now runs on the GPU.

### Stock BaldEagle p06 runs by default (gated same-mesh dam, calibration region, curve number with percent impervious, Courant stepping)

Stock BaldEagleCrkMulti2D p06 (g09) now runs with no opt-in. Before, `capabilities` refused it
under `plan.2d_adaptive_time_step`, `event.2d_rainfall`, `geometry.same_mesh_experimental`,
`geometry.2d_percent_impervious` and `geometry.2d_infiltration`. Against a one-core HEC-RAS 7.0.2
result (Linux build, oneMKL, one thread) it is L2, not L1: water surface within 0.00067 ft, flow
within 5.2e-6 relative, volume within 3.8e-7 percent, 137 of 246 datasets bitwise. Cumulative
infiltration and precipitation are bitwise and the Courant step clock is bitwise. Its derivations
are L2 too: without the inactive breach record (identical on 246 of 246), without its loss
layers, without its region, and on a fixed 20 s step with and without its loss layers.

- **Gated same-mesh connections are qualified.** One sluice gate group in the documented form
  runs by default on diffusion wave, with rain, Courant stepping and a curve-number layer
  (`route::admitted` switch `SAME_MESH_GATED_RAIN_COURANT_CURVE_NUMBER` and its four parts). The
  opt-in `geometry.same_mesh_experimental` is still needed for a connection without a gate, a
  gate on a user curve, a `Use RC Family` that selects no curve, and a gated connection under
  Courant stepping on a plan with an initial-condition ramp-up (new detail
  `same_mesh::COURANT_AFTER_RAMP`: derived p03 under p06's Courant controls fails L2 at 2.52 ft on
  6 cycling cells).
- **Gate coupling, read off HEC-RAS 7.0.2 results.** The gate flow is held with no tangent at
  every head; flow, Gate Area and submergence are relaxed with the same weights; the gate is
  settled when two consecutive evaluations differ by less than 0.001 cfs, scaled by the
  warm-up outflow fraction in a combined warm-up step, which also scales the moved flow; the
  local re-solve grid starts while gate flows still move; the segment reports the law at the last
  evaluation. Derived p03 is L2 at 0.00995 ft and the four Manning's-n p03 plans at 6.1e-5 ft
  (with `geometry.same_mesh_crest_above_last_knot` only). The derived p03 piping breach (now with
  `plan.breach` alone) moves from 0.0088 to 0.00995 ft, still L2; the p04 breaches are
  unchanged. During an initial-condition ramp-up
  HEC-RAS takes one outer iteration per step once the gate flows, by a rule not established; the
  engine keeps its iterated coupling there.
- **Courant output rows beside a connection.** `FAST_UNSTEADY_COURANT_ACCEPT_NATIVE` is on by
  default on a Courant plan with a same-mesh connection (`0` turns it off). The fixed DSS rows of
  the connection series are resampled from the adaptive rows by the calibration-region rule.
- **Inflow faces.** A flow face that has carried water keeps its stored stage, and so its drop
  into a perched cell, once the line stage falls below it (p06 inflow recession).
- **Curve number under Courant stepping.** `RAIN_COURANT_CURVE_NUMBER_RESET` and
  `RAIN_COURANT_PERCENT_IMPERVIOUS` are on: stock p06 (24 h reset in a 120 h run) and derived
  Chippewa_2D p02 plans with a 0.5 h reset, with and without percent impervious, are L2 with the
  infiltration series bitwise.
- **Calibration regions.** The region writer follows stock p06 on all 30 region datasets (5
  bitwise, the rest within the plan's own difference). HEC-RAS 7.0.2 does not read the region's
  override table in the solve: it acts only through the preprocessed face and cell Manning's n,
  which this engine already reads. See
  [calibration regions](docs/calibration-regions.md).

Unchanged, bit for bit against the build before this change: Chippewa_2D curve number, Green-Ampt,
deficit-and-constant with percent impervious and evapotranspiration, and BaldEagle p18 and p19.
Stock p06 with an active breach stays refused (Courant stepping and gridded rain with a breach).
The gated form is capped at L2 in `accuracy_tier`. See
[same-mesh connections](docs/same-mesh-connections.md), [2D infiltration](docs/2d-infiltration.md)
and [known gaps](docs/known-gaps.md).

### Same-mesh weir-equation overflow, culvert groups, and 2D bridges beside them (experimental)

- An ungated same-mesh SA/2D connection on diffusion wave may overflow by the weir equation
  (`Use 2D for Overflow = 0`, broad crest): each crest face
  replaces its mesh flux with the weir flow over its own crest pieces. `Weir Variables` and the
  four-column `Structure Variables` are written; the structure stages refer to the middle of the
  first run of lowest centerline-profile points (or of the first culvert group's barrels).
- An ungated same-mesh connection may hold culvert groups (circular charts 1 and 2, box chart 8,
  entrance scales 1 to 3, uniform lining), beside either overflow method, with the 1D engine's
  culvert hydraulics, `Culvert Groups/<group>` rows and Total Culvert Flow. A barrel invert below
  its cells is refused.
- `geometry.2d_bridges` plans may hold same-mesh connections that the same-mesh route admits; each
  needs `geometry.same_mesh_experimental` beside the bridge opt-in. The bridges-only `dwbr`
  derivative still grades L2 (0.00055 ft).
- Refused, with the reason in the `geometry.same_mesh_connection` detail: gated
  weir-equation overflow, culverts beside a gate group, other culvert shapes, charts,
  linings and blocked depths, and SWE-ELM with weir-equation overflow or culverts.
- On two large corpus plans relabelled to HEC-RAS 7.0.2 with the 7.0 reference default, refused
  same-mesh connections fall from 64 to 12 and from 70 to 29.

### 2D bridges (experimental, opt-in `geometry.2d_bridges`)

- A mode-32 SA/2D bridge (`Bridge Opening`) inside one 2D area now has its own refusal key,
  `geometry.2d_bridges`. `--allow-unqualified-feature geometry.2d_bridges` runs a fixed-step,
  2D-only diffusion-wave or SWE-ELM plan with such bridges, with the rating-curve drag controller on
  the bridge faces and the `2D Bridges` output, and reports the run as unqualified.
- The BaldEagleCrkMulti2D p05 bridges-only derivative is L2 on diffusion wave: 0.00055 ft water
  surface and 3.6e-7 relative flow. On SWE-ELM it is not at parity: one wetting front away from the
  bridges reaches 1.76 ft. Stock p05 stays refused.
- On SWE-ELM a dry imposed-flow face's ghost cell is floored at the face invert in the solve only on
  plans run with this opt-in, where that rule was graded.
- See [2D bridges](docs/2d-bridges.md).

### Same-mesh gate table reports the evaluation stages

The `Gate Groups` rows of a same-mesh SA/2D gate now report Stage HW and Stage TW at the
stages the gate law was last evaluated at. `Structure Variables` keeps the
accepted stages. Derived BaldEagle p03 (HEC-RAS 7.0.2, 30 s output): the gate Stage HW is exact
on 4478 of 5281 rows, up from 4124, and Stage TW on 1039, up from 725. Cell, face and flow results
are unchanged, and plans without a same-mesh gate give the same output bit for bit.

[2D breaches](docs/2d-breach.md) records the breach parity analysis. It covers the first wet step of the
40-hour levee breach, the mesh-solve limit on the 20 s p18 and p19 runs, and the face-point
wet rules that were tested and rejected for the p02 Lower Levee row.

### SWE-ELM: same-mesh breaches (opt-in) and submerged storage-area crests by default

- **Same-mesh breaches** run on a fixed-step SWE-ELM plan of one 2D area under `plan.breach` and
  `geometry.same_mesh_experimental`, with the breach laws of diffusion wave. BaldEagleDamBrk p01 runs
  its 72 hours as authored with four opt-ins and is **not** at L2: 7.36 ft at one cell, with 90.7% of
  cells within 0.01 ft and the pool stage within 0.0007 ft. A derived Chippewa_2D p02 piping breach
  is within 0.00995 ft, with the breach flow about 40% low. See [2D breaches](docs/2d-breach.md).
- **A storage-area crest under tail water** is computed by default, flow back into the storage area
  included; the run stopped there before. `FAST_UNSTEADY_SWE_SUBMERGED_CREST=0` restores the stop.
- **Crest-face velocity** divides by the wetted crest area, as HEC-RAS 7.0.2 does. On the BaldEagle
  p19 storage breach this moves the largest difference from 0.228 to 0.211 ft, still not at L2.
  `FAST_UNSTEADY_SWE_CREST_WETTED_AREA=0` restores the earlier area.
- **Calibration regions** on SWE-ELM may stand beside storage-area and same-mesh connections, still
  behind `geometry.calibration_region_output.2d_swe_elm`.

### SWE-ELM boundary-line stages, internal flow lines, energy-grade weir reference

- **SWE-ELM boundary-line output follows HEC-RAS 7.0.2.** An imposed-flow face's ghost cell is
  written at the higher of its cell stage and the face invert on every row, whatever the sweep
  left there. A first row with no warm-up reports each flow face at its cell stage with the
  unramped first ordinate, and each normal-depth face at its invert when it passes no flow and at
  the higher of its cell stage and invert otherwise. The normal-depth line stage takes the same
  precipitation rule as the diffusion-wave writer. On the SWE-ELM benchmark meshes (3 h, one-core
  7.0.2 natives), the largest water-surface difference over every compared dataset falls from
  11.94 to 0 ft on m012k (every boundary dataset bitwise), 123.7 to 0.87 ft on m293k, 81.1 to
  8.76 ft on m413k, 20.5 to 1.42 ft on m553k, 130.6 to 2.19 ft on m623k and 25.5 to 12.7 ft on
  m1512k. Where a difference remains it is in the cells (unchanged: 99.80%, 94.37%, 81.27% and
  99.68% of cells within 0.01 ft), except on dry normal-depth faces and zero-flow hydrograph
  lines, where native writes stages below the face inverts by a rule not established (m981k
  508 ft, its row 0 now matching; m1512k 12.7 ft). The 0.391 ft of GalIs SWE-ELM is a cell
  difference and is unchanged.
- **The first row of a 2D area with no connection and no ramp holds the unramped first
  ordinate** of each inflow line (+0.0 on dry faces), as 7.0.2 writes on the 12,926-cell m012k area in
  both equation sets (74.98 and 116.77 cfs); it was 0. Diffusion-wave m012k's boundary flow goes
  from 1.0 to 1.7e-7 relative.
- **Internal boundary-condition lines, opt-in.** `--allow-unqualified-feature
  bc.2d_internal_line` runs a flow hydrograph on a line drawn inside a 2D area (`Type =
  Internal`) on a 2D-only diffusion-wave plan: the flow enters the cells the line crosses as
  volume sources split by length, and the line writes `Flow per Cell`, per-cell stages and the
  totals; calibration regions count it in `Net Inflow - Internal`. Derived Silver Creek p10 (14
  internal lines, 27,125 cells), refused before, is within 0.0013 ft of one-core 7.0.2 on every
  cell, flow 2.1e-5 relative, every internal-line dataset bitwise.
- **Calibration-region warm-up rows.** Row 0 of a region's rates books warm-up rates only after a
  connection warm-up; after an area-only initial-condition ramp it is 0, as 7.0.2 writes.
- **Energy-grade weir reference on diffusion wave, opt-in.** A same-mesh connection with `Use WS
  for Weir Reference = 0` (every HEC-RAS 6.x compile) runs under `--allow-unqualified-feature
  geometry.same_mesh_experimental` with water-surface heads: 7.0.2 writes bitwise identical
  results for 0 and 1 on four derived BaldEagle plans (gate, weir-equation overflow, culverts). Stock
  p06 with the flag 0 is L2 (0.00067 ft); as stored, the West Fork Calcasieu p05 and Upper Calcasieu p44
  probes refuse 12 and 29 connections instead of 63 and 68.

### SWE-ELM ramp step count, inert percent impervious, internal boundary-line refusal

- **A standalone SWE-ELM area ramps its initial conditions for the diffusion-wave step count.**
  On a fixed step and under Courant stepping it now takes steps of the warm-up length until the
  next would reach the ramp time, one step fewer than the quotient when the step divides the
  ramp; it rounded the quotient before. The level-pool route keeps its own count. On Kalamazoo
  River p52 (48,124 cells, a 6 h ramp at 10 s) that is 2,159 steps, not 2,160. Graded against
  the one-core HEC-RAS 7.0.2 recompile, the first-row cells that are not bitwise fall from 22,313
  to 4,222. The cell that was 0.0325 ft off on every row, alternating between two states, now
  follows native's phase. Bitwise datasets rise from 65 to 77 of 126, and flow is within 1.1e-6
  relative. The plan is still not at L2, with two isolated cells above 0.01 ft: 0.0251 ft on
  the first row and 0.0103 ft on the last.
- **A percent-impervious layer with no infiltration layer is inert without precipitation.** In a
  HEC-RAS 7.0 2D-only plan with one diffusion-wave or SWE-ELM area and no precipitation input,
  the native three-member layer with no loss layer beside it no longer refuses
  `geometry.2d_percent_impervious`. HEC-RAS 7.0.2 gives bitwise the same 164 result datasets
  with and without it, on Millstone River at Blackwells Mills p08 (USGS ScienceBase, SWE-ELM).
  That plan stays refused for its same-mesh weir-equation overflow under SWE-ELM.
- **A boundary condition on an internal 2D boundary-condition line has its own refusal,
  `bc.2d_internal_line`.** It was reported as `route.model_rejected` (missing external face
  mapping). On Silver Creek at Scott AFB (USGS ScienceBase), 14 of the 27 flow-hydrograph lines
  are internal. The published plans stay refused first for their 35 to 49 same-mesh culvert
  and bridge connections.

### Diffusion wave: stage boundaries under an implicit weight below 1

- A stage-boundary face now weights the start-of-step and end-of-step gradients the same way in its
  discharge, its boundary report and its velocity envelope, on the CPU and on the GPU. Fully implicit
  runs (the default) are unchanged.
- A plan with an explicitly zero initial-condition ramp and zero warm-up steps no longer refuses for
  a warm-up theta that nothing reads.

### Warning for a wet first precipitation ordinate

`solve` warns, on stderr and under `warnings` in its receipt, when an area precipitation
hydrograph (`bc.2d_precipitation_hydrograph`) has a depth in its first ordinate. That depth is
not read, as HEC-RAS 7.0.2 does not read it. A `PER-CUM` depth belongs to the period that ends at
its time, so when the record starts at the simulation start, row 0 has no interval inside the
run. HEC-RAS 7.0.2 also drops it, without a warning, when the record starts one interval late, as
the published San Gabriel 503 p04 does. To have that depth fall inside the run, prepend a row of
0 in at the simulation start. Results are unchanged.
[2D rain](docs/2d-rain-adaptive.md) and [known gaps](docs/known-gaps.md) describe both forms.

### 1D/2D lateral weirs: decay exponent, tailwater line, bridge pieces, reverse-flow union

- Lateral weirs into a diffusion-wave area apply the plan's `1D-2D Weir Flow Submergence Decay
  Exponent` to each crest piece's submergence factor (3 on BaldEagle p13; it was taken as 1).
- Each half of a crest piece split at its tailwater interval midpoint takes the tailwater at its
  centre, linear between the receiving cells' stages held at their interval midpoints.
- A crest piece whose headwater section pair straddles a river bridge or other in-reach structure
  passes no flow, as HEC-RAS 7.0.2 reports on p13's RS 21200 (3,400 cfs before).
- The XS `Flow Lateral` series books mesh-lateral flow beside storage pools.
- Reverse flow over a partly wet 1D lateral crest piece takes the river's mean over the union of
  the river-wet and tailwater-wet parts. The shortened 1D BaldEagleDamBrk plans stay L2
  (5.3e-4 relative flow at most), and a lateral flow of the directly coupled BaldEagle p17
  derivative goes from 3.63e-3 to 1.84e-3.
- The BaldEagle p13 derivative with fine output (opt-in `geometry.coupled_2d_multiple_areas`)
  grades 0.0104 ft and 9.3e-3 relative flow, from 0.138 ft and 0.270. Muncie p03 and p04 stay bitwise.

### Lateral weir reverse flow over an overlapping wet union; evidence rows

- The lower surface of a reverse flow over a lateral crest piece whose river-wet and tailwater-wet
  parts overlap is no longer taken below the river's mean over the whole piece, the surface that
  chooses the direction. A piece that turns reverse no longer jumps in flow. Stock Baxter p02
  (`geometry.pool_network`) goes from 0.0028 ft and 5.8e-3 relative flow to L2 (0.00043 ft,
  1.4e-4), and BaldEagleDamBrk p09 from 1.7e-2 to 1.7e-3. The shortened BaldEagleDamBrk
  plans are unchanged. See [1D pool networks](docs/1d-pool-network.md).
- The evidence table (`equivalence/evidence.json`) grows from 118 to 138 rows, with one entry per
  row in `native-results.json`:
  - Stock BaldEagleCrkMulti2D p03 (oneMKL L2, 0.00995 ft) and p04 (L2, 6.1e-5 ft) are no longer
    refused, under `geometry.same_mesh_experimental` and `plan.breach`.
  - New stock rows: ModPulsRoutingTes p03, Bald Eagle Creek p01, ContExp p01 and p03, and Baxter
    p02. The Pumping Station with Rules p01 stock result was already credited, in the pump
    derivatives row.
  - The Muncie p03 FV1D + DW row is labelled the breach-disabled derivative, and the stock row
    keeps its `plan.breach` refusal.
- Near misses traced against HEC-RAS 7.0.2 (Beav_Lateral p01, StPaul p03, BaldEagleCrkMulti2D p19
  and the p05 `dwnb` derivative) are listed in [known gaps](docs/known-gaps.md).

### 1D stock-corpus closure: gate-schedule bound, 1D-only warm-up theta, submerged pool start

- The `.b##` gate-schedule header's ordinate total is read as an upper bound: HEC-RAS 7.0.2 also
  counts the `.u##` series of gate groups the geometry does not define (BaldEDmbrk p01 writes
  `1 252 1 0` above one 126-ordinate group). The plan no longer fails as an invalid bundle;
  `capabilities` and `solve` both refuse it under `plan.breach` (a Simplified Physical Breach).
- A multi-step warm-up whose `1D Theta Warmup` differs from `1D Theta` is admitted on a plan
  without 2D areas: HEC-RAS 7.0.2 does not read the warm-up theta there. Derived Ungaged_area p03
  (4 steps, 0.8 against 0.6) and JunctionHydraulics p01 (20 steps, 0.6 against 1) are whole-file
  L1. Beside 2D areas the refusal stays.
- A lateral weir into a storage area that starts above its crest no longer refuses the plan
  (`structure.lateral_submerged_start` is gone): the start takes the submerged crest law, and the
  first storage-area row books the spill of every such weir (Baxter p02 Southside, -81.51 cfs).
- `structure.inline_gate_regimes` evidence: stock BaldEagleDamBrk p08 is L2 with it (9.6e-4
  relative flow); p11 is not.
- The Linux misses on LatWeirCulverts p01 and Overflow p04 are not regressions: 0.1.0-exp built
  on Linux writes the same bits as 0.3.0-exp, and both part from HEC-RAS 7.0.2 at one-ulp
  differences of the Rust math library in the first rows.

### Release workflow cleanup

The release workflow's last step, which removes the job's Cargo build folder, no longer fails on a
folder without `CACHEDIR.TAG`. The crates.io job of 0.3.0-exp failed there after all ten crates
had published.

## 0.3.0-exp (2026-12-21)

Coverage and performance release: 1D structures, 2D hydrology, lateral structures into 2D areas,
breaches, faster CPU engines and new GPU engines. Not for regulatory use (see the README). Mesh
sizes below are anonymous benchmark watersheds; BaldEagleDamBrk, Muncie and Chippewa_2D are public
HEC-RAS example projects. Parity is graded against HEC-RAS 7.0.2 runs of the same window.

### Highlights

- **Faster CPU direct solver (default).** With `--solver faer --threads 8`, a 980k-cell plan (3 h)
  runs in 372.8 s, 11.9x one-core and 2.83x eight-core HEC-RAS (646.6 s in 0.2.0-exp), and a
  292k-cell plan (6 h) in 45.8 s (5.41x / 1.88x). The better nested dissection ordering, path
  refactorization and the parallel non-solver loops of diffusion wave, SWE-ELM and SWE-LIA give
  results that do not depend on the thread count.
- **Faster VRAM-resident GPU diffusion wave (opt-in, `--solver gpu-amg-vram`).** The 980k-cell
  plan runs in 185.3 s on a GTX 1660 Ti, 23.9x one-core and 5.70x eight-core HEC-RAS; the
  292k-cell plan in 34.8 s (7.13x / 2.47x). Plans with several 2D areas, storage pools,
  two-mesh links, outlet-free same-mesh connections (fixed step), a Prior WS start or a restart
  now run on the device.
- **VRAM-resident SWE-ELM and SWE-LIA (experimental, opt-in,
  `--allow-unqualified-feature solver.gpu_swe`).** Single-area plans step on the device: a
  252k-cell SWE-ELM plan with rain runs 5.86x faster than the 8-core CPU engine on the same
  node. See [GPU SWE](docs/gpu-swe-vram.md).
- **Batched multi-GPU ensembles.** Storms of one ensemble share one host copy of the plan and the
  static mesh arrays on the device, and storms that run at once spread over every visible CUDA
  device. Every storm is bitwise the same storm run alone.
- **1D structures by default.** Pump stations with pump curves, ramps and operation rules, inline
  culverts, inline weirs without gates, encroachments and slice limits; all ten stock
  BaldEagleDamBrk 1D plans solve.
- **2D hydrology by default, on the graded forms.** Green-Ampt with dry spells (soil water
  redistributes behind the wetting front) on fixed-step diffusion-wave and SWE-ELM plans with
  gridded rain; a constant evapotranspiration rate beside deficit-and-constant; deficit-and-constant
  beside percent impervious; curve-number restart files on fixed-step diffusion wave.
- **Lateral structures into 2D.** One sluice-gate group or one circular culvert group beside a
  plain lateral weir into a diffusion-wave area runs by default in the one-reach, one-area form,
  at L2 against HEC-RAS 7.0.2 on derived Muncie plans.
- **2D breaches (opt-in `plan.breach`).** Storage-to-2D breaches in the native piping,
  face-total and open-breach forms, and breaches of same-mesh and two-mesh connections; breach
  faces report the native face velocity. [2D breaches](docs/2d-breach.md) lists the parity.

The sections below are the entries of the pull requests in this release.

### FD 1D: pump station rules and ramps, encroachments and inline culverts by default

- **Pump station operation rules** of a pool-fed station (`Turn Pump On`, `Turn Pump Off`,
  `WSEL On`, unconditional or behind a stage condition) and **pump start-up and shut-down times**
  now run by default. On the HEC-RAS 7.0.2 Pumps example p01 and seven derived fixtures the base
  is whole-file L1 and the other seven are L2 at 1.5e-5 ft and at most 3.5e-6 relative flow. A
  station flow limit that could bind, any other rule and a reach-fed station stay refused.
- **Encroachments** (`plan.encroachments`, `geometry.encroachment_tables`) of a 1D
  finite-difference plan with both markers run by default. A stage above an encroached property
  table extends each subarea with `K = Kt (A / At)^(5/3)` at the last row's wetted perimeter; other
  tables keep the linear extension. UnsteadyEncroachment p03 is L2 at 0.0015 ft (it was 0.0140 ft)
  and p02 stays whole-file L1. The eleven encroachment analysis datasets HEC-RAS writes are not
  written and are listed as the omitted output `encroachment_output` (exit 4).
- **Inline culverts** of a structure without gates run by default and now write
  `Culvert Groups/<name>` and the `Total Culvert Flow` column of `Structure Variables`.
  Two derived ContExp fixtures (a submerged box and a free circular outlet) are L2 against
  HEC-RAS 7.0.2 at 0.0040 and 0.0078 ft, with every native dataset written.
- **`1D Maximum Iterations Without Improvement`** ends a step's iterations after that many
  iterations without a lower error and keeps the best one. BaldEagleDamBrk p06 now solves; it is
  L2 over its first 25 and 33 hours and misses L2 on flow over the whole plan (1.8e-4 ft, 1.8e-3
  relative flow at one drowned lateral weir segment). All ten unsteady BaldEagleDamBrk plans
  (p02 to p11) now solve; p06 and the others below L2 keep the pool network an opt-in.

### 2D: Green-Ampt, evapotranspiration and SWE-LIA additional outputs

- **Green-Ampt** infiltration runs by default on fixed-step diffusion-wave and SWE-ELM plans with
  gridded rain. A pause in the rain redistributes the soil water behind the wetting front (after
  Ogden and Saghafian), and the rain that follows enters through a second front that joins the
  first. Every HEC-RAS 7.0.2 reference is L2: ten continuous storms and eighteen with dry spells
  on diffusion wave, and four on SWE-ELM, at 0 ft except one clay storm at 6.1e-5 ft.
- **Evapotranspiration** (a constant rate in in/hr) runs by default beside a deficit-and-constant
  layer on a fixed-step diffusion-wave plan with gridded rain. Standing water gives up the potential
  depth first. On a step whose rain is below 1e-10 ft/s, the soil gives up the rest: the deficit
  grows by it, up to the maximum. Eight HEC-RAS 7.0.2 references are L2 with zero water-surface
  difference and flow within 5.3e-8 relative, two of them graded unadjusted. `mm/day`, Green-Ampt
  and a plan without a loss layer stay refused.
- **SWE-LIA with `HDF Additional Output Variables`** on a fixed step without rain runs by default
  (L2, 0.0052 ft). The Coriolis term, additional outputs beside rain or Courant stepping, and
  wind stay opt-in: they are measured outside L2.
- **Wind** (`event.wind`, opt-in): the boundary-face depth is the area over the face length, and
  Large and Pond uses its linear law at every speed up to 25 m/s. Six of thirteen HEC-RAS 7.0.2
  references are L2; strong winds are not, so the key stays opt-in.

### FD 1D: inline weirs without gates (default)

- An inline weir with no gate groups or culverts, not operated by rules, elevation controls,
  navigation or observed operation, is admitted by default and reported as the supported feature
  `structure.inline_weir_only`. `--allow-unqualified-feature structure.inline_weir_only` is no
  longer an opt-in key. The execution sidecar reader now finds the crest of a structure without
  gate groups (it sits after the empty gate section, and after any culvert groups). L2 against
  HEC-RAS 7.0.2 on derived ContExp p01 fixtures with the gate removed: 0.0020 ft and 3.7e-4
  relative flow; 0.0002 ft and 8e-5 with the crest lowered.
- Without the opt-in, an operated inline weir without gates is refused under
  `structure.inline_weir_only` instead of ending as an invalid bundle.

### FD 1D: slice limits on 1D plans (default)

- `1D-2D Maximum Number of Time Slices` other than 20 and `1D-2D Minimum Time Step for
  Slicing(hours)` other than 0 are admitted on a 1D finite-difference plan without 2D flow
  areas and reported as supported under `plan.time_slicing`. HEC-RAS 7.0.2 wrote bitwise the same
  result with 5, 20 and 50 slices and 0.005 or 0.01 hour minimums on derived 3ReachUnsteady
  fixtures with critical-boundary slicing (up to 28 slices a step) and without it; the solve of
  each is bitwise on all graded datasets. `HDF Write Time Slices` and the plan-level slicing
  switch stay refused.

### FD 1D: encroachment and inline structure opt-ins

- New opt-in `--allow-unqualified-feature plan.encroachments` (FD 1D) admits an encroachment plan
  whose property tables were built with the encroachment stations; the steady initial profile
  blocks the ground outside each section's stations. On UnsteadyEncroachment p03 it is 0.0140 ft
  and 4.1e-4 relative flow against HEC-RAS 7.0.2, outside L2, so it stays off by default.
- `structure.inline_culvert`: the crest of a culvert-only inline structure is now read; graded
  against two derived fixtures (0.0038 ft and 1.05e-3; 0.49 ft and 5.2e-2), still opt-in.
- With `structure.inline_gate_regimes`, a rule-operated broad-crested sluice gate (Method 0) is
  read, and a rule opening above the gate height is taken at the gate height. The stock "Pumping Station with Rules" plan still stops at
  its steady initial profile (`ic.inline_regime`); the pump-rule opt-ins stay off by default.

### FD 1D: cross section minor loss (default rule)

- The FD 1D route applies a non-zero cross section `Minor Loss` instead of refusing the plan
  under `geometry.xs_minor_loss`, which now reports the key as supported on that route. The
  steady initial profile adds `K` times the section's velocity head over the reach to the next
  section downstream (the coefficients are read from the execution sidecar's minor loss section);
  the unsteady momentum equation adds `K V|V|/(2 g dx)`, with the section's velocity, to the
  friction slope of the segment that ends at the section, beside the contraction/expansion loss.
  Graded against HEC-RAS 7.0.2 (Linux Wine build): bitwise on three derived 3ReachUnsteady
  fixtures; ContExp p04 at 0.0026 ft and 1.9e-4 relative flow. Other routes keep the refusal.

### 2D: WS max/RMS/stalling tolerances with advanced convergence off

- `plan.2d_ws_convergence_tolerance` is raised only while `2D Advanced Convergence` is on: with
  the test off, HEC-RAS 7.0.2 writes a result bitwise identical to the stock plan's whatever the
  three tolerances hold (derived Chippewa_2D fixture), and the solve grades as the stock plan.
- New opt-in `--allow-unqualified-feature plan.2d_advanced_convergence` (2D-only diffusion wave)
  solves a plan with the test on using the standard water-surface test, reported unqualified.

### FD 1D: broad-crested sluice gate regimes (opt-in)

- New opt-in `--allow-unqualified-feature structure.inline_gate_regimes` evaluates the closed,
  sill, blended and submerged regimes of a broad-crested sluice gate (Method 0, Head Reference 0)
  instead of stopping under `structure.gate_regime_unqualified`. Free flow is unchanged to the bit.
  Not at L2 on the derived fixtures (gates fully open: 0.0071 ft, 3.2e-3 relative flow), so it is
  off by default. `FAST_UNSTEADY_GATE_REGIME_LAW=mesh` selects the 2D gate law's partially
  submerged sluice head for qualification.

### 1D plans: several storage areas in one river network (opt-in)

- `--allow-unqualified-feature geometry.pool_network` runs a 1D finite-difference plan that joins a
  river with several storage areas: two or more plain lateral weirs, linear-routing connections
  between storage areas, and a storage area that heads a reach. Levels, river stages and flows are
  solved in one matrix. Without the opt-in the plan is refused as before, under
  `geometry.storage_areas` and `geometry.structures`.
- Three shortened BaldEagleDamBrk runs (p04 for 25 and 32 hours, p05 for 41 hours) are at L2
  against HEC-RAS 7.0.2. The whole plans are not: near-level submerged weirs change flow from step to
  step in both programs, and not at the same steps. See `docs/1d-pool-network.md`.

### 1D inline and lateral structure breaches (opt-in)

- `--allow-unqualified-feature plan.breach` now also covers 1D plans: piping and overtopping
  breaches of an inline structure with an ogee crest and prescribed gates, and overtopping
  breaches of a plain lateral weir into a storage area. Progression tables of up to 21 points and
  several records per plan are read. `Breaching Variables` is written for each structure.
- Three derived BaldEagleDamBrk p05 breaches (inline piping, inline overtopping, lateral
  overtopping) are at L2 against HEC-RAS 7.0.2. The stock breach plans are not. See
  `docs/2d-breach.md`.
- A breach taller than wide grows at the rate of its height, and the width stops at its final
  value. This also applies to the storage-to-2D route, where no native result covers it.

### 1D finite difference: closer to HEC-RAS 7.0.2

These rules apply to every 1D plan. The 90 retained plans that the previous build and this one both
solve keep bitwise identical results.

- Upstream flow hydrographs are read from the boundary sidecar text, as HEC-RAS reads them.
- A uniform lateral inflow is shared by the segments without a bridge, culvert or inline structure.
  Before, the share of the structure segments was lost.
- When a step reaches the iteration limit, the lateral structure rows are those of the iteration
  that is kept.
- A lateral weir that flows back to the river takes the mean river stage of the whole crest piece in
  its submergence ratio.
- The submergence of an inline structure uses the velocity head of the section below it.

### Lateral gates into a 2D area; lateral culverts and gates by default in the one-area form

- A prescribed sluice-gate group through a finite-difference lateral structure into a
  diffusion-wave area now runs. The group is method 0, broad-crested, with its head referenced
  to the gate invert. Each opening discharges between the reach water line at its station and
  the width-weighted held stage of the 2D cells its width crosses. The flow enters the reach
  solve with its slope at the cross section upstream of the crest piece that holds the station,
  and enters the area through each crossed cell's face, shared by width. The run writes
  `Gate Groups/<name>`, the total gate flow in `Structure Variables`, each opening's flow in its
  `HW TW Segments` segment and in the cross-section `Flow Lateral`, and the mean opening station
  as `Weir Sta for WS HW/TW`.
- A lateral culvert into 2D now also books its flow in the cross-section `Flow Lateral`, as
  HEC-RAS 7.0.2 does.
- Lateral culvert and gate groups run by default with one finite-difference reach and one
  diffusion-wave area. On derived Muncie p03 fixtures against HEC-RAS 7.0.2 (Linux, one core),
  one culvert and four gate plans grade L2: within 0.0066 ft, 1.7e-4 relative flow and 1.0e-4 %
  volume. The gate plans cover free flow, submerged tailwater, and a second opening on and
  either side of a tailwater face point. On the multi-area lateral route they stay opt-in under
  `structure.lateral_culvert_to_2d` and the new `structure.lateral_gate_to_2d`. A
  centerline-referenced gate head refuses under `structure.lateral_gate_type`. Several gate
  groups on one lateral, or a gate group beside a culvert group, refuse under
  `structure.lateral_gate_to_2d`. See [lateral gates into 2D](docs/2d-lateral-gates.md).

### Lateral culverts into a 2D area (opt-in); downstream direct split by section slices

- `--allow-unqualified-feature structure.lateral_culvert_to_2d` runs a circular culvert group
  through a finite-difference lateral structure into a diffusion-wave area, on the one-area and
  multi-area lateral routes. The barrels discharge between the reach water line at their station
  and the tailwater cell of the weir interval that holds them (HEC-RAS `Culvert CL Cell TW`).
  The culvert flow enters the reach solve with its slope and the area through that interval's
  face. The run writes the culvert group series, the outlet cell, and structure totals of weir
  plus culvert. On derived BaldEagle p13c against HEC-RAS 7.0.2, the outlet cell matches and
  the culvert flow is within 0.01 cfs while the base plan still agrees, up to 269 cfs. The
  route stays opt-in because the base multi-area plan misses L2. See
  [lateral culverts into 2D](docs/2d-lateral-culverts.md).
- A mesh lateral whose user-defined headwater connectivity names other sections than the
  default now cuts its segments and reports its headwater on the override axis, as HEC-RAS
  7.0.2 does (BaldEagle p13 RS 74000: 22 segments, as native, not 23). A station-only override
  keeps the default axis.
- A downstream reach end attached directly to a 2D area now splits the reach-end flow over
  the mapped faces by the end section's conveyance between each face's fractions along the
  section, at the reach water surface. On derived BaldEagle p15e0x against HEC-RAS 7.0.2 the
  largest 2D water-surface difference falls from 0.921 ft to 0.089 ft, cross-section flow from
  2.4e-4 to 2.7e-5 relative, and bitwise datasets rise from 56 to 62 of 156. The route stays
  opt-in. `FAST_UNSTEADY_DIRECT_XS_SPLIT=0` restores the split by face conveyance.
- BE17b's Lock Haven 35300 lateral flow difference (3.63e-3, 1.84e-3 before the pool-network
  work) is traced to the 1D lateral-weir lower surface for a reverse flow over a partly wet crest
  piece. The current whole-piece rule is kept, because the wet-part rule breaks the L2 1D p04
  breach plan cut at 32 seconds.

### Coupled 1D/2D: downstream reach-end attachment and several laterally coupled areas (opt-in)

- A reach whose downstream end drains directly into a 2D area (BaldEagle p15) now runs on the
  direct route under `--allow-unqualified-feature geometry.direct_1d_2d_interface`, reported
  `unqualified`. The area takes the reach-end flow through the mapped perimeter faces, split
  by face conveyance at the reach water surface. The reach closes at the conveyance-weighted
  water surface of the wet interface cells. The area warms up with the reach's initial flow
  first, and its interface stage closes the reach's initial profile. On derived p15e0x
  against HEC-RAS 7.0.2, cross-section flow is within L2 (2.4e-4 relative). Water surface
  misses it: 0.120 ft on the reach, 0.921 ft in one 2D cell.
- One reach laterally coupled to two or more diffusion-wave areas, with or without storage
  pools beside them (BaldEagle p13 without its breaches and its 2D-to-storage connection),
  now runs under the new opt-in `--allow-unqualified-feature
  geometry.coupled_2d_multiple_areas`, reported `unqualified`. The interleaved pool and area
  storage elements, unauthored pool starting levels and area starting levels are read in
  element order. Result labels come from the compiled node attributes. On derived p13d
  against HEC-RAS 7.0.2, 137 of 491 datasets are bitwise. It misses L2: cross-section water
  surface 0.498 ft, area water surface 4.79 ft.
- Lateral structures with culverts or gates into a 2D area stay refused under
  `structure.lateral_to_2d`. A derived HEC-RAS 7.0.2 reference (p13c) is recorded for a later
  port.
- The one-area lateral-coupled route and the upstream direct route are unchanged.

### Deficit-and-constant infiltration admitted by default on diffusion wave and SWE-ELM

A 2D deficit-and-constant layer without a percent-impervious layer now runs without an opt-in on a
fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall.
Against HEC-RAS 7.0.2 (one core, oneMKL, Linux) the diffusion-wave reference is L2 with 72 of 88
datasets bitwise and bitwise loss series, and the SWE-ELM reference is L2 at 0.00153 ft. SWE-ELM
rainfall keeps its own opt-in. Beside a percent-impervious layer on SWE-ELM the layer keeps
`--allow-unqualified-feature geometry.2d_infiltration_deficit_constant`.

### Green-Ampt 2D infiltration behind an opt-in

`--allow-unqualified-feature geometry.2d_infiltration_green_ampt` runs a Green-Ampt layer (the
eight native members, no percent-impervious layer) on the same plan form, with the cumulative
infiltration and excess depth outputs. Loam, clay and sand references are L2 on diffusion wave and
loam is L2 on SWE-ELM; a soil near saturation is not (0.0777 ft), so the method stays opt-in. See
`docs/2d-infiltration.md`.

### Prior water surface start for one 2D area

A plan whose `Startup Mode` is `Prior WS` (the preprocessor's per-cell water surface and face
velocity under `Initial Conditions`) is now detected and reported as `ic.prior_ws` instead of a
generic per-cell initial-conditions refusal. A fixed-step single-area 2D-only diffusion-wave
plan on HEC-RAS 7.0 now starts from those values by default, with no warm-up: against HEC-RAS
7.0.2 it is L2 at 0.00916 ft with a bitwise first output row. SWE-ELM keeps
`--allow-unqualified-feature ic.prior_ws` (0.049 ft after 17 bitwise rows). See
`docs/2d-prior-ws.md`.

### 2D losses: Green-Ampt drainage, deficit and constant with percent impervious, curve-number restarts

- **Green-Ampt** now drains the initial soil water below the wetting front at the Brooks-Corey
  conductivity of the initial water content (from the residual water content and the pore-size
  index), after each step with rain. Every continuous-rain reference against HEC-RAS 7.0.2
  (loam, clay, sand and seven near-saturation variants) is now L2 on diffusion wave with zero
  water-surface and flow differences; the near-saturation case was 0.0777 ft. Green-Ampt stays
  behind `--allow-unqualified-feature geometry.2d_infiltration_green_ampt`: after a dry spell,
  native infiltration recovers by a rule not yet established.
- **Deficit and constant beside percent impervious** runs by default on the fixed-step
  diffusion-wave and SWE-ELM routes. The reported cumulative percolation depth is now scaled by
  the pervious fraction, as infiltration is. Against HEC-RAS 7.0.2 the loss series are bitwise and
  the hydraulics L2 (zero differences on diffusion wave, 0.00055 ft on SWE-ELM).
- **Curve-number restart files.** The two unidentified values of the loss trailer are identified
  (the step-start water depth, and the excess rate times the cell surface area). A fixed-step
  diffusion-wave plan with a curve-number layer without percent impervious now writes and reads
  2D restart files. Engine-written files match HEC-RAS 7.0.2 files of the same time to within
  6.4e-11 ft in stage and 1e-16 ft in the loss state.
- **Evapotranspiration** refuses with `event.meteorology` and a specific reason. HEC-RAS 7.0.2
  references with a constant rate document where it is stored and how large its effect is; the
  rule is not established.

### Curve number without precipitation and under Courant stepping; same-mesh connections under Courant stepping

- A qualified curve-number layer in a plan without precipitation input (no gridded rainfall and
  no precipitation hydrograph) now runs by default on a 2D-only HEC-RAS 7.0 plan with one 2D area,
  on diffusion wave or SWE-ELM, fixed or Courant step, with or without its native
  percent-impervious layer. HEC-RAS 7.0.2 leaves such a layer inert: on derived BaldEagle p03
  the native result with the curve-number and percent-impervious layers is bitwise equal to
  the result without them, on all 144 datasets (fixed step) and all 204 (Courant step). The engine
  skips the layer the same way: its result is bitwise equal to the run without the layers, and
  the plan reaches L2 against its native (water surface within 0.0088 ft). Other layers and
  contexts keep the `geometry.2d_infiltration` refusal.
- The curve-number layer under diffusion-wave Courant stepping
  (`route::admitted::RAIN_COURANT_CURVE_NUMBER`) is now admitted by default in the qualified form
  (one 2D area, gridded rain, no structures), for a run shorter than the layer's reset time and
  without a percent-impervious layer. A Chippewa_2D reference is L2 against HEC-RAS 7.0.2 with
  water surface, flow and the three cumulative loss series bitwise, on the native step clock.
  A run that reaches the reset time, and a percent-impervious layer, stay refused under Courant
  stepping. The percent-impervious refusal no longer depends on
  `FAST_UNSTEADY_CN_ROUNDING_NATIVE`; only its gate does.
- The diffusion-wave Courant loop now steps same-mesh connections, with their gates and crest
  faces taken over each accepted step. Their results are written in the four Courant output
  blocks: base, DSS hydrograph, DSS adaptive hydrograph and DSS profile. As HEC-RAS 7.0.2 does
  under Courant stepping, the DSS hydrograph block holds one row of zeros for the `HW TW Segments`
  flow and water surfaces. The plan still needs
  `--allow-unqualified-feature geometry.same_mesh_experimental` and
  `plan.2d_adaptive_time_step`. On derived BaldEagle p03 and p06 the step clock is bitwise
  against HEC-RAS 7.0.2, but the water surface fails L2:
  - p03: 8 cells whose native stage swings by up to 2.3 ft between rows.
  - p06: cells far from the dam during the rain recession. The same plan on a fixed step fails
    there by the same amount.

  Two-mesh and storage-area connections are still refused under Courant stepping
  (`route.model_rejected`).

### 2D restart: curve-number loss state and the saved next step are decoded

The DW restart reader now reads the form a native 7.0.2 file takes for a plan with a
curve-number infiltration layer: the mesh state followed by two per-cell loss records instead
of the plain footer. It returns, per physical cell, the infiltration rate of the last step, the
infiltrated depth, excess and rainfall since the last reset, the dry-period time, the surface
excess rate and the running excess total (the second record is kept whole, including two values
that are not identified). It also returns the step recorded after the save time. HEC-RAS 7.0.2 does not continue with
that step: a restarted Courant run starts its ladder at the starting step. Every marker and
both cell counts are checked; a file that fits both forms refuses as ambiguous. A run started
from such a file restores the curve-number state into the area's loss model, and a file whose
loss state does not match the plan's infiltration layer refuses. Restarts of plans with
infiltration stay refused (`ic.restart_file`) until a restarted curve-number storm is graded
against native.

### 2D diffusion-wave restart files are written without a template

The standalone diffusion-wave engine now writes the restart file a 2D plan requests in the
HEC-RAS 7.0.2 Windows form, built from the plan and the accepted state alone.
`FAST_UNSTEADY_2D_RESTART_TEMPLATE` is removed. The writer records the plan's
`Initial Storage Elev` and the starting step: the base interval, or the Courant ladder's
starting step. It also writes the running clock, the day clock and the following-step time.

Admitted plans: 7.0.2 Windows, US Customary, 7.0 rule set, one standalone area from computed
initial conditions, fixed or Courant stepping, with or without precipitation. Such plans no longer
carry the `restart_write` omission. Refused plans keep the omission and name the reason
(`restart.write_2d_version`, `restart.write_2d_scope`, `restart.write_2d_backend`,
`restart.write_time_unaligned`, `restart.write_2d_missing_step`, `restart.write_2d_state`). A
Courant write time must be a whole multiple of the ladder's largest step, which is where HEC-RAS
writes it. `capabilities` reports the planned 2D write.

Measured on Chippewa_2D p02 derivations:

- The written files have the native bytes outside the mesh state.
- HEC-RAS 7.0.2 started from a written file matches HEC-RAS started from its own file. Every
  hydraulic dataset is bitwise for the fixed and rain Courant plans; the rain fixed-step plan is
  L2.
- 26 retained native files decode and re-encode byte for byte.

Reading a 2D restart (behind `--allow-unqualified-feature ic.2d_startup_mode`) now admits
precipitation and Courant stepping. A Courant restart starts its ladder at the starting step, as
HEC-RAS 7.0.2 does; the saved following step is not used. Rain and Courant restarts are L2
against the HEC-RAS 7.0.2 restart from the same file. Infiltration layers stay refused on both
read and write.

### 2D output flags: `HDF Write Warmup` without warm-up steps runs by default

- A 2D plan with `HDF Write Warmup = True` and no warm-up steps (`1D-2D Number of Warmup Steps`
  absent or 0) is no longer refused under `plan.hdf_output_flag`. HEC-RAS 7.0.2 writes the
  standard result set for it: every `Results` dataset is bitwise equal to the flag-off result on
  six derived Chippewa_2D plans (diffusion wave and SWE-ELM; fixed step, Courant stepping and
  gridded rain), and the Rust solves grade as their flag-off bases do.
- With warm-up steps the plan still refuses, and the detail now names the step count. HEC-RAS
  prepends one Base Output row per warm-up step at negative times (BaldEagle p18 with 20 steps:
  885 rows against 865), which the 2D writer does not produce.
- `HDF Face Node Velocities` keeps its refusal. HEC-RAS 7.0.2 neither stores nor honours it, so
  it can only come from another release.

### 2D wind forcing (opt-in)

- The bundle reader recognises the HEC-RAS 7.0.2 wind record (`Event Conditions/Meteorology/Wind`
  with `Wind Speed`, `Wind Direction` and `Air Density`) instead of refusing every wind plan as
  unknown meteorology.
- `--allow-unqualified-feature event.wind` runs uniform Eulerian wind on one 2D-only SWE-ELM area
  without structures, with the Hsu, Garratt, Large and Pond or Andreas drag law the plan names.
  Against HEC-RAS 7.0.2 on derived Chippewa_2D Courant plans it is L2 at 10 ft/s and at 30 ft/s
  under three of the four drag laws, and not L2 at 30 ft/s under Hsu or at 60 ft/s. The run is
  recorded as unqualified.
- Diffusion-wave wind, Lagrangian wind, gridded wind and wind beside structures stay refused
  under `event.meteorology`.

### SWE-ELM `Face Flow`: starting row on stage boundaries

- On the first output row a stage-boundary face's `Face Flow` is now its written `Face Velocity`
  times the face area at its starting `Face Water Surface`, which is how HEC-RAS 7.0.2 writes it.
  Native values put through that product reproduce the native first-row `Face Flow` within
  0.023 cfs, where the boundary flow written before differed by up to 24 cfs. The
  diffusion-wave writer is unchanged: the same product leaves 11 cfs there.

### Calibration regions

- No change in admission. `docs/calibration-regions.md` records why no public HEC-RAS 7.0.2
  fixture with a calibration region in an admitted 2D-only form exists yet, and what would close
  it.

### Calibration regions on by default; breach crest cut; direct handover; 1D_Q2D_VEL

- The 2D-only diffusion-wave route now writes `Calibration Regions` output by default, with
  fixed or Courant stepping, rain, infiltration, same-mesh gates, storage-area connections and
  two-mesh links. A connection or link flow enters on the mesh boundary faces and is booked on
  the region perimeter, with `Net Inflow - Internal` zero, as HEC-RAS 7.0.2 books it on derived
  BaldEagle p18 and p19 plans. `geometry.calibration_region_output` is now listed only beside
  another refusal; the opt-in `geometry.calibration_region_output.2d_diffusion_wave` is accepted
  and changes nothing. The SWE-ELM writer keeps its opt-in and is refused with pools or links.
- A region's first row after a warm-up reports the last warm-up step's perimeter rates, as
  HEC-RAS 7.0.2 does (BaldEagle p03 with its region: 26.25 cfs in, 31.26 cfs out); before, the
  row was zero.
- The open breach is now cut from the crest, not from the lower of the crest and the water
  surface. Fed the native stages, the crest cut matches HEC-RAS 7.0.2 Breach Flow Area on 644 of
  646 fully formed p19 rows; in the full run 636 rows now match bit for bit, up from 195. The p19
  peak water-surface difference stays at 0.010437 ft, so the breach stays an opt-in.
- The direct 1D-2D reach-end exchange now hands the mesh the binary32 sum
  `f32(theta * dz) + z_start` by default. On BE17b the mesh water surface stays within 1e-4 ft
  of native through base row 38 (row 2 before). Against the same HEC-RAS 7.0.2 result, the
  peak differences on the integrated build fall from 0.01007 ft to 0.00916 ft on water
  surface. On flow they rise from 2.95e-3 to 3.63e-3, all on the Lock Haven 35300 lateral
  structure (2.42 cfs); the handover's own branch measured 0.00903 ft and 1.84e-3.
  `FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER=0` restores the earlier accumulator.
- The `1D_Q2D_VEL` extra command is admitted on HEC-RAS 7.0 plans whose 2D areas are all
  diffusion wave. HEC-RAS 7.0.2 runs of BaldEagle p15 with and without it write bitwise-identical
  results (165 datasets stock, 162 with the breach off). It stays refused on SWE-ELM areas.

### Breach-face velocity of storage-to-2D and two-mesh breaches (opt-in `plan.breach`)

- A flowing pipe now adds its flow but not its area to the face it discharges to, on storage-to-2D
  and two-mesh connections, as HEC-RAS 7.0.2 does. The face then reports the critical-section
  velocity of that flow. On derived BaldEagle p04 the dam's breach face read 24.8 against
  31.3 ft/s and now matches within 0.0031 ft/s.
- On the head-water side of a two-mesh breach, a face that holds gates now reports the segment flow
  over the area of the open breach and crest pieces on it, without the gate area, once the breach
  flows there. It reported zero before. On derived BaldEagle p18 that face read 0 against 21.7 ft/s
  and now matches within 0.01 ft/s on every output row. Water surface and flow are unchanged.

### SWE-ELM: mesh-overflow connections beside a storage-area connection (opt-in)

- A fixed-step SWE-ELM plan may now hold one storage-to-2D connection beside same-mesh connections
  that overflow through the mesh, under `geometry.same_mesh_experimental`; such plans were refused
  with "same-mesh connections are admitted in 2D-only plans". The storage-to-2D breach of such a
  plan runs under `plan.breach`. BaldEagleDamBrk p01 with its breaches off follows HEC-RAS 7.0.2
  within 0.0043 ft for 17.7 hours and then stops, because a submerged storage crest is not computed
  on SWE-ELM. A same-mesh breach on SWE-ELM stays refused, so stock p01 is still refused.
- The SWE-ELM check for connection momentum transfer (`Use Velocity into 2D`) read only plans with
  one structure and refused every other plan with a storage-area connection. It now refuses only a
  plan where a structure turns the option on.

### Merge of the 2D breach route with the shared breach model

- The 2D breach route now reads its records through the shared breach model of the 1D route
  (growth of the opening, piping law, crest cut), with the native forms of the same-mesh and
  two-mesh breaches unchanged.

### Storage-to-2D breach (opt-in): native piping, face-total and open-breach forms

- The piping weir term corrects the weir coefficient first, then scales it by the opening width
  and the head to the 1.5 power. All 38 piping rows of BaldEagle p19 now match the HEC-RAS 7.0.2
  breach flow bit for bit. Before, the first difference was at minute 1843; it is now at the pipe
  collapse (minute 1873).
- The breach transfer and the other transfers of its receiving face are totalled in float32,
  breach first, then gate openings, then crest spans. This matches the native segment flow of the
  breach face.
- After collapse the open trapezoid is cut into the level crest span that holds the breach. Each
  side slope runs from the crest down to the bottom and is clipped at the water surface. Every
  half-face piece adds to one running discharge and flow area, in station order. Fed native
  stages, this matches the native flow area on 645 of 646 fully formed rows (150 before). A
  breach whose full cut does not lie on one level crest span is now refused.
- `plan.breach` stays an opt-in. The peak water-surface difference on BaldEagle p19 is unchanged:
  0.010437 ft against stock HEC-RAS 7.0.2 and 0.111267 ft against the 20-second reference (20 s
  base and hydrograph output, regenerated and archived). Both peaks come from one convergence
  decision at 70.5 hours, which ulp-level flow-area differences while the open breach widens
  carry forward. Plans without a breach are unchanged bit for bit (BaldEagle p18 two-area and p19
  no-breach solves are identical to the previous build).

### SA/2D two-mesh route: two or more 2D flow areas

- The two-mesh route now takes any number of diffusion-wave areas in a 2D-only plan, joined only
  by qualified SA/2D connections. Two areas stay admitted by default. Three or more need
  `--allow-unqualified-feature geometry.2d_multiple_areas`, because no HEC-RAS result with three
  areas has been compared, and the run is recorded as unqualified. Weir-only and culvert
  connections between areas stay refused.

### Breaches of same-mesh and two-mesh SA/2D connections (opt-in)

- `--allow-unqualified-feature plan.breach` now also admits breaches of connections inside one 2D
  area (with `geometry.same_mesh_experimental`) and between two 2D areas. This supersedes the line
  "The same-mesh and two-mesh breaches stay refused" in the same-mesh gate coupling entry. Without
  the opt-in every active breach is still refused.
- Parity with HEC-RAS 7.0.2 at the stock output interval: derived BaldEagle p03 (Sayers Dam inside
  the mesh) reaches L2 at 0.0088 ft, p04 (Upper Levee inside the mesh) at 0.0039 ft and p18 (dam
  between two meshes) at 0.0031 ft. Derived p02 (Upper Levee beside a storage-area dam) misses L2:
  its breach flow is within 0.22 cfs, but a 40-minute transient at the dam, hours before the breach,
  is up to 0.1653 ft off. With output at every step, p03, p18 and a levee breach that
  forms over 40 hours exceed 0.01 ft in a few rows. `docs/2d-breach.md` has the table.
- An open breach inside a mesh is cut into the crest tables of the mesh faces. Where the cut goes
  below a cell's bed, the cell takes the cut as its bed, as HEC-RAS does. A pipe on a connection
  without a gate is reported but moves no water, also as HEC-RAS does.
- A plan may hold several breach records, and a formation table may have any number of points.
- A crest face cut by the breach no longer stops the run when it is read above its last knot. All
  other faces keep the stop.

### Storage-to-2D breach: the pipe discharges to one face

- The pipe of a storage-to-2D breach now discharges to the one perimeter face that holds the breach
  station. It was split over every face the pipe crossed. On derived BaldEagle p04 the largest
  water-surface difference falls from 3.43 ft to 0.0004 ft. BaldEagle p19 is unchanged.

### Storage area beside same-mesh connections; submerged and reversed storage crest

- A diffusion-wave plan may have one storage-to-2D connection beside connections inside the same 2D
  area. Such plans stopped with "DW coupling requires one storage area and one connection". Derived
  BaldEagle p04 with breaches off reaches L2 at 0.00006 ft and 0.016 cfs. The connections inside
  the mesh still need `geometry.same_mesh_experimental`.
- On diffusion-wave plans a storage-area ogee crest now runs with its tail water above the crest,
  where it stopped before. It takes the Small Dams submergence factor. Where the tail water is above
  the pool, water flows back into the storage area. SWE-ELM plans keep the stop.
- Water that flows back into a storage area is limited to what its mesh cell holds at the start of
  the step plus the inflow through the cell's other faces, as HEC-RAS limits a withdrawal at a flow
  boundary. The inflow is counted again at each outer iteration. The connection still reports the
  flow of the crest law.

### Local re-solve grid of the diffusion-wave solver (default)

- When a step needs several outer iterations on a local grid, each one now solves with the storage
  slopes of the stages reached until its volume residual is in tolerance. If only a few cells still
  move, a smaller grid around them, inside the one in use, takes over. Before, one grid and the matrix of its first solve
  served the rest of the step. `docs/2d-breach.md` has the evidence. The experimental
  `--solver gpu-amg-vram` path keeps the earlier rule.

### Same-mesh gates: coupling, gate-face overflow and the submerged band

- Below 1.25 openings of head (weir flow and the transition), a same-mesh gate's flow is now held
  explicitly through each outer iteration, with no tangent on the headwater cell's diagonal. The
  sluice and orifice states keep the tangent. On the derived BaldEagle p03 plan (breach off,
  calibration region removed, one-core HEC-RAS 7.0.2 reference, oneMKL) the weir rows now take
  native's three outer iterations. The outer count matches on 428 of 433 rows, and the plan
  reaches L2: water surface within 0.0088 ft (was 0.405 ft), flows within 0.74 cfs and a volume
  gap of 3.9e-7 %.
- The mesh face that holds a gate keeps its crest flux beside the gate transfer, which now moves
  water between the two cells instead of replacing the face's flux. Weir Flow is the sum over
  every face, and the gate's segment reports the gate flow plus its face's overflow. On a derived
  p03 plan whose gate face overtops, native's Weir Flow is the segment total minus Gate Flow, and
  the engine matches it to 0.013 cfs. The crest stop above the last knot now checks gate faces
  too, and a calibration region books a gate face's overflow on its perimeter.
- `geometry.same_mesh_gate_range` now stops only outside the compared band: submergence of 0.67 or
  more with the tail water higher, or of 0.9 or more. Submerged sluice, orifice and transition
  states with the head water higher run. Derived p03 plans with Manning's n x40 and x80 cover them
  to S 0.88: Gate Flow within 0.45 cfs, cell water surface within 0.0097 ft.
- The diffusion-wave local grid now carries every transfer that moves water between two cells
  beside a face's own flux (the gate and the same-mesh culvert barrel). Before, it left them out.
  The same-mesh culvert results have not been graded again since this change.
- Crest reads above the last knot stay a stop by default. With
  `geometry.same_mesh_crest_above_last_knot`, derived p03 plans that read up to 9.12 ft above the
  knot reach L2 for Manning's n x5 and x40. Two miss:
  - x80, at 0.0115 ft on the connection's headwater samples before the crest overtops;
  - x15, at 0.019 ft on a cell far from the dam.

  Neither miss falls on a read above the knot.
- The same-mesh and two-mesh breaches stay refused. `docs/2d-breach.md` records what
  HEC-RAS 7.0.2 reports for them.

### Same-mesh connections: Structure Variables without outlets

- A same-mesh SA/2D connection without a gate, culvert or overflow equation now writes its
  `Structure Variables` (Total Flow, Weir Flow, Stage HW, Stage TW) with the native station
  attributes, where the dataset was left out and reported as an omitted output. The stages are the
  accepted stages of the headwater and tailwater cells of the face interval that holds the first
  lowest point of the connection's centerline profile, which is also the written `Weir Sta for WS
  HW/TW`; both flow columns are the sum of the segment flows. On two benchmark plans the rule
  matches all 19 such connections on every row when fed the native cell stages; the written
  datasets now have the native paths, shapes, dtypes and attributes (51 and 6 datasets).
- A connection without a centerline profile keeps the dataset omitted and reported.

### Diffusion wave: a dry, unfed step is not solved (default rule)

- `FAST_UNSTEADY_DW_SKIP_DRY_STEP` is on by default: a step that starts with every cell at its
  minimum elevation, with no cell source and no face term that brings water into a cell, keeps its
  stages, reports a zero discharge on every face but the prescribed fluxes, and records a step
  without a solve (no iteration, no residual or correction cell, status 0, the full domain
  active). Graded against HEC-RAS 7.0.2 on a same-mesh rain plan whose rain starts after
  30 minutes: native records exactly that for each step before the rain, while the solve moved
  water between dry cells over connection faces whose crest lies below both cells (0.149 ft in
  one cell before any rain). The first 16 three-minute rows now match the native water surface,
  and the worst connection flow error over six hours falls from 0.162 to 0.040 of the
  connection's peak. Plans that start wet or fed are unchanged bit for bit.
- `FAST_UNSTEADY_DW_SKIP_DRY_STEP=0` restores the solve and prints a note; the receipt records the
  value as `dw_skip_dry_step`. The VRAM-resident backend applies the same rule on the device
  (see "VRAM-resident backend: dry steps and the face-velocity envelope").

### SWE-LIA equation set

A 2D plan with the SWE-LIA (local inertia approximation) equation set now runs by default instead
of being refused, on a HEC-RAS 7.0 2D-only plan with one 2D area, flow and stage boundaries, and no
structures, storage areas or infiltration. Fixed and Courant steps are covered, with and without
gridded rainfall. Against one-core HEC-RAS 7.0.2 runs of Chippewa_2D p02 all six fixtures reach L2:
at most 0.0052 ft of water surface and 1.9e-4 of peak flow, with no wet/dry disagreement. With a
1 min fixed step water surface and flow are bitwise. The engine name in the reports is
`2d_swe_lia`.

`--allow-unqualified-feature plan.2d_equation_set` also runs SWE-LIA with the Coriolis term or with
additional output variables, which miss the L2 flow limit, and with a normal-depth boundary, which
has not been compared. Other SWE-LIA forms stay refused under `plan.2d_equation_set`. SWE-ELM
results are unchanged. See `plan.2d_equation_set` in [known gaps](docs/known-gaps.md#major-gaps).

### SWE-ELM Coriolis

A 2D-only SWE-ELM plan with `2D Coriolis = True` and a latitude now runs with the Coriolis term
(`f = 2 Omega sin(latitude)`, an implicit rotation of the departure velocity at unit weight)
instead of being refused under `plan.2d_coriolis`. Against one-core HEC-RAS 7.0.2 runs of
Chippewa_2D p02 at 30 and 45 degrees, the Courant-stepped plans reach L2 (WSE 0.00037 and
0.00031 ft, flow 3.2e-5 of peak). On the fixed 20 s step the engine's Coriolis response matches
HEC-RAS's to a regression slope within 0.0003 of 1 on water surface, face velocity and boundary
flow. A plan with
Coriolis off is bitwise unchanged. An unusable latitude and Coriolis on a SWE-ELM area coupled to
1D reaches still refuse. See `plan.2d_coriolis` in [known gaps](docs/known-gaps.md#major-gaps).

### Additional 2D outputs written

`Face Flow`, `Face Water Surface`, `Face Shear Stress`, `Face Eddy Viscosity` (with the two
`Cell Eddy Viscosity` series) and `Cell Velocity` named in `HDF Additional Output Variables` are
now written on the fixed-step and Courant routes of a standalone diffusion-wave area and of a
2D-only SWE-ELM area. Written names leave the `hdf_additional_output` omission, so they no longer
make the solve exit with code 4; a name not written stays listed. `Face Shear Stress` is new; `Cell Velocity` now also
covers SWE-ELM, and its face weight is the area the reported flow and velocity imply. On the
Courant diffusion-wave reference, whose water surfaces are bitwise, every additional dataset
matches HEC-RAS 7.0.2 to float32 rounding after the first output row. On that row a
stage-boundary face's `Face Flow` keeps the boundary flow, up to 28 cfs (0.22% of peak) from
HEC-RAS's value. See
[known gaps](docs/known-gaps.md#additional-2d-outputs).

### SWE-ELM rain follows the cells still changing, and prior water surface is on by default

A raining SWE-ELM step now opens on the full grid and narrows its later sweeps to the cells still
changing, as a dry step does. Against HEC-RAS 7.0.2 (one core, oneMKL, Linux) this takes the prior
water surface start from 0.0491 ft to bitwise water surface and flow, so it runs without
`ic.prior_ws`; deficit and constant goes from 0.00153 ft to bitwise, and the Courant rain reference
from 0.0072 ft to 0.000427 ft. Fixed-step SWE-ELM rain keeps its `event.2d_rainfall` opt-in. See
`docs/2d-prior-ws.md`.

### SWE-ELM Courant stepping with curve-number loss and reference locations

A standalone SWE-ELM area under Courant stepping now runs by default with gridded rain and an SCS
curve-number layer (no percent-impervious layer, a run shorter than the reset time): L2 with
bitwise water surface, flow and volume. Reference lines and points no longer stop such a plan; their
series are written with `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=1`. A SWE-ELM plan with rain and
Courant stepping, which `capabilities` reported as supported, is no longer refused by `solve`. See
`plan.2d_adaptive_time_step` in `docs/known-gaps.md`.

### Reference lines and points match HEC-RAS at time zero, and directions run 0 to 360 degrees

On both 2D equation sets the first row of a reference point now reports the state before warm-up,
and a reference line above the initial elevation reports its dry face stage (it was 3.4 ft off on
the diffusion-wave reference). Point `Direction` is written from 0 to 360 degrees instead of -180 to
180. See `docs/omitted-outputs.md`.

### SWE-ELM pool gates graded submerged; breach and same-mesh weirs behind opt-ins

Submerged gate flow of a level-pool connection is L2 under SWE-ELM on three derived BaldEagle p19
references. `--allow-unqualified-feature plan.breach` now also runs the storage-to-2D breach on
SWE-ELM; it misses L2 (0.0718 ft). `--allow-unqualified-feature geometry.same_mesh_experimental`
now also runs a mesh-overflow connection inside one SWE-ELM area: the water surface is within
0.00043 ft on a 2 min step, but HEC-RAS's connection flow at time zero is not reproduced. See
`docs/2d-breach.md` and `docs/same-mesh-connections.md`.

### SWE-ELM and SWE-LIA: threaded non-solver sweeps

- The step's face evaluation (area, known transport, weights, face stage and friction), its
  prior-target and iterate-storage rows, and its node, terminal and face velocity refreshes now
  run as deterministic element maps on the worker pool. Each element writes only its own slots.
  The first error reported is still the one at the lowest index.
- The residual and correction maxima are joined in index order from fixed chunks, so the value
  and cell picked match the serial scan at any thread count. Results are bitwise unchanged.
- The per-step scratch vectors and a spare state are kept between steps instead of reallocated.
  SWE-LIA skips the node-sector refresh it never reads.

### Diffusion wave: opt-in Fenchel dual gate and multirate alias (both off by default)

- `FAST_UNSTEADY_2D_FENCHEL_GATE=1` (with `FAST_UNSTEADY_2D_FENCHEL_KAPPA`) computes the
  M-matrix bound `|d|_inf <= max_i |r_i| / A_i` on plain steps. These are steps with no interior
  cells, held cells, moving gates, ASPIN block or native iteration cap.
- When the bound is below kappa times the stage tolerance, the gate skips the unconditional
  first solve or a further outer iteration. A `[fenchel-gate]` line reports the steps, checks,
  skips and solves.
- The gate is not bitwise, so it stays off by default.
- `FAST_UNSTEADY_2D_FLUXREG_IMR=1` is an alias of `FAST_UNSTEADY_SCREENING_MULTIRATE=1`. Either
  still needs `--allow-unqualified-feature solver.multirate_screening`.
- With both switches off, diffusion-wave output is unchanged.

### CPU faer: better nested dissection ordering by default, wider supernode solves

- The faer direct path orders systems of 20,000 rows or more with a refined nested dissection:
  several separators are tried at each step and the smallest is kept. Factorization work falls
  from 2.99 to 1.86 Gflop on a 292k-row system and from 13.09 to 7.02 Gflop on a 980k-row one.
  A new ordering is a new factorization, so last bits differ from earlier releases. The ordering
  does not depend on the thread count. `FAST_UNSTEADY_FAER_ORDERING=nd1` restores the earlier
  one, `nd2` names the new one, and `amd` selects faer's AMD. Path refactorization works with
  either order and stays bitwise the full factorization.
- The supernode triangular solves pick AVX2 or AVX-512 loops at run time, without fused
  multiply-add. Results are bitwise those of the baseline loops.
  `FAST_UNSTEADY_SUPERNODE_SIMD` (`base`, `avx2`, `avx512`) caps the width.

### 2D engines: parallel non-solver loops

- Diffusion wave: with several threads, the right-hand side, diagonal and residual scan of a
  Newton iteration run in one parallel pass over the rows; the Courant sweep and infiltration
  routing also run on the worker pool. Results are bitwise unchanged.
  `FAST_UNSTEADY_2D_OFF=fused_rows` restores the separate loops.
- Together with the new ordering, `--solver faer --threads 8` takes 372.8 s instead of 491.8 s on a
  980k-cell plan (3 h window) and 45.8 s instead of 55.2 s on a 292k-cell plan (6 h window). One
  thread takes 112.6 s instead of 127.0 s on the second. Both builds were timed on one machine
  (Xeon W-1370P).
- SWE-ELM: the node fit, continuity targets, storage rows and terminal velocities of a sweep run
  on the worker pool. Results do not depend on it.

### Path refactorization (on by default) and refined Path-Woodbury Newton solves (opt-in), CPU faer

Two ways to avoid a full factorization when a repeated Newton solve changes only some entries of
the last factored matrix:

- Path refactorization, now on by default (`FAST_UNSTEADY_FAER_PATH_REFACTOR=0` turns it off),
  refactors only the supernodes that hold a changed entry
  and their elimination-tree ancestors, and keeps the other blocks of the factor. The factor is
  bitwise that of a full factorization, at any number of changed entries. Results were bitwise
  equal to the default at the same thread count on a 36 h window of a 292k-cell plan and a 3 h
  window of a 980k-cell plan (4 and 8 threads), and on a 3 h window of a 1M-cell plan (4
  threads). At 8 threads the first takes 2,083 s instead of 2,375 s and the second 479 s instead
  of 573 s. A 6 h window of the 292k-cell plan is unchanged at 8 threads and 5% faster at one.
- `FAST_UNSTEADY_FAER_WOODBURY=1` (or a rank limit such as `128`) keeps the factor and applies a
  low-rank update along the elimination-tree paths of the changed diagonals. Each solution is now
  refined in FP64 on the residual of the new matrix, for at most two steps
  (`FAST_UNSTEADY_FAER_WOODBURY_REFINE`, `_REFINE_TOL`). The solver refactors when the
  componentwise backward error stays above `FAST_UNSTEADY_FAER_WOODBURY_TOL` (now `1e-14`; it
  was `1e-8` of the right-hand side's norm) or when the small solve magnifies rounding by more
  than `FAST_UNSTEADY_FAER_WOODBURY_AMP`. It is bitwise equal on the 3 h windows, but not on the
  36 h one: 6 of 13 water-surface datasets differ, by up to 2.4 ft, with the same envelope
  against HEC-RAS. The refined solutions there are more accurate than those of the default
  factorization, which is not refined, so they do not have its last bits, and the model
  amplifies the difference. The default itself differs by up to 4.3 ft between 1 and 4 threads on
  that window. It stays off by default.

`FAST_UNSTEADY_DW_NEWTON_DIAG=1` now also counts the changed diagonal entries of each repeated
solve by its position in the step.

### Parallel residual scan and summary extrema

The diffusion-wave residual scan and the per-step summary extrema (stage, error and face
velocity) run on the worker pool, with results bitwise equal to the serial loops. On the
980k-cell plan they take 11.8 s instead of 25.1 s at 8 threads.

### VRAM-resident SWE-ELM and SWE-LIA (experimental, opt-in)

- `--solver gpu-amg-vram` now steps a 2D SWE-ELM or SWE-LIA plan on the CUDA device. Behind
  `--allow-unqualified-feature solver.gpu_swe` or `FAST_UNSTEADY_GPU_SWE=1`; without either, the
  solver value is refused on a SWE plan (`solver.gpu_swe`, exit 3). The default solver is
  unchanged.
- The new engine (`swe_vram_engine.cu`, `fu_gpu_swe_*` exports of the CUDA plugin) runs on the
  device, in binary64:
  - the outer sweeps;
  - the inner Newton pressure solves on the embedded AGMG;
  - the terminal velocity fit;
  - the partial-grid reselection;
  - the acceptance.

  The host samples the boundaries and the rain, and reads the accepted state back once per step.
- Admitted: one area, 7.0 rules, flow, stage and normal-depth lines, fixed or Courant stepping,
  uniform or gridded rain, and a storage-area connection without a breach. Refused, by name:
  Coriolis, wind, the 6.6 SWE rules, breaches, same-mesh and mesh-to-mesh connections, reference
  lines, calibration regions and the additional face outputs.
- `engine_report.gpu_amg.vram_swe` reports the device counters. The parity and timing measured
  against HEC-RAS 7.0.2 are in [docs/gpu-swe-vram.md](docs/gpu-swe-vram.md).

### VRAM-resident diffusion wave: several 2D areas, storage pools and two-mesh links

The VRAM-resident diffusion-wave path (`--solver gpu-amg-vram`, behind
`--allow-unqualified-feature solver.gpu_dw_vram`) now runs fixed-step plans with more than one
2D area, a storage pool connected to a 2D area, or a two-mesh link. No further opt-in is needed.

- Every area's cell solve runs on the device, inside the host multi-area driver.
- The host connection stepper computes the link and pool flows once per step from the
  step-start stages, as on the CPU solvers.
- Each area's host face forcing is uploaded as stage and flux faces.
- Each area keeps one device session for the run and is read back after every step.

Refused with a named reason under `solver.vram_resident_unavailable`:

- the Courant clock and same-mesh connections in such a plan;
- bridges, rain and infiltration;
- calibration-region, additional and reference outputs;
- rule sets other than 7.0, native-defect corrections, and assumed rules that change the device
  arithmetic;
- local-grid structure seeds;
- a restart that carries a loss state.

A breach still needs `plan.breach`, and no breached plan has been graded on this path.

Measured on a GTX 1660 Ti against HEC-RAS 7.0.2, with 0 wet/dry disagreements on both plans:

| Plan | GPU vs native, WSE | Wall, CPU / GPU |
|---|---|---|
| BaldEagle p18, two areas and a two-mesh link | 0.0028 ft summary, 6.1e-5 ft series | 67.6 s / 50.8 s |
| BaldEagle p19, storage pool to 2D, breach off | 0.0035 ft summary, 6.1e-5 ft series | 53.5 s / 30.1 s |

### VRAM-resident diffusion wave: the host local re-solve rule

The device's local re-solve grid now follows the host local rule of the same-mesh breach work
by default, so the CPU and GPU paths take the same rule:

- each outer iteration is solved to volume tolerance, with the storage diagonal refreshed
  after every solve;
- solves and outer iterations are counted as the host counts them;
- a grid that does not settle picks a nested grid from the cells that moved;
- cut faces keep the discharge they held.

`FAST_UNSTEADY_GPU_DW_LOCAL_RULE=solve` restores the earlier device rule, in which each local
solve counts as one outer iteration; `outer` or an empty value keeps the default, and any other
value is refused. `FAST_UNSTEADY_DW_DIAG=1` prints the local-grid counts.

On a 980k-cell rain-on-mesh plan, on the released build, the GPU's envelope difference from the
8-thread faer CPU step is 0.029 ft under the new default and 0.033 ft under the earlier `solve`
rule. Its largest water-surface difference from HEC-RAS 7.0.2 falls from 0.745 to 0.590 ft; the
envelope difference from HEC-RAS is 0.015 ft against 0.012 ft. BaldEagle p18 and p19 are bitwise
unchanged.

### Known gap: OB-Ref-2M west-boundary pocket, root cause narrowed

The 0.2253 ft Maximum Water Surface difference at four toe cells of the overtopped berm is
unchanged by the local re-solve rule, by the solver and by the iteration cap. Native never
reaches its iteration limit there.

The spill amplifies any difference about tenfold a minute from 1.68 h to 1.75 h. The engine's
own faer and `gpu-amg-vram` runs part by 0.42 ft in that window and then rejoin. Afterwards the
toe cells settle on one of two branches; the engine and native settle on different ones. See
`docs/known-gaps.md`.

### VRAM-resident diffusion wave: outlet-free same-mesh connections (fixed step)

`--solver gpu-amg-vram` now runs fixed-step plans whose only connections are same-mesh
connections without a gate, culvert or weir equation. Their overflow crosses the connection
faces through the installed crest tables, so every cell stays resident on the device. The host
receives a small per-step gather of the connection cells and faces (new plugin exports
`fu_gpu_dw_set_watch` / `fu_gpu_dw_read_watch`), from which it writes the connection rows,
runs the crest-read stop and keeps the crest cap-row tally. The device step follows the native
iteration-cap rules (`fu_gpu_dw_set_iteration_cap`), which the dispatcher turns on by default
for these plans. The start runs the combined connection warm-up, rain included, as the host does.
Gated, culverted or equation connections, an area warm-up followed by a combined warm-up, and
same-mesh connections on the Courant clock are still refused under
`solver.vram_resident_unavailable`. A plugin without the new exports refuses these plans.

### VRAM-resident diffusion wave: Prior WS, restart start and restart writes

The VRAM-resident diffusion-wave path (`--solver gpu-amg-vram`, behind
`--allow-unqualified-feature solver.gpu_dw_vram`) now admits more plan forms:

- **Prior WS starts.** The first row reports the prior state's ghost cells and flow-line faces,
  and the area warm-up is skipped, as on the host path.
- **Restart starts without an infiltration loss state.** The run uploads the saved cell stage,
  reports the saved state on its first row and runs the restart tail window.
- **Restart writes.** The run reads back the device state at each save time and writes the same
  2D restart file as the host diffusion-wave engine. This covers fixed and Courant stepping,
  with the same day clock and following-step time.

With the fixed step, the Courant assumed-rule switches are now ignored instead of refusing the
run. A plan that does not qualify now names the reason in
`solver.vram_resident_unavailable: ... : <reason>`; before, it gave a generic refusal.

These forms are still refused, each with a named reason:

- more than one 2D area, a storage area or a two-mesh connection;
- a restart start that carries an infiltration loss state;
- additional or reference outputs.

Both drivers keep their host routes for gridded rain, SCS curve number, Deficit-Constant and
Green-Ampt losses.

Measured on Chippewa_2D p02 derivations with the same binary on the host and VRAM paths, against
HEC-RAS 7.0.2. There were 0 wet/dry flips and no missing datasets in any case.

| Case | VRAM vs host, max WSE |
|---|---|
| Fixed restart start | 0.0013 ft |
| Rain restart start, fixed step | 6.1e-5 ft |
| Rain restart start, Courant | 6.1e-5 ft |
| Prior WS | 0.00055 ft |
| Deficit-Constant | 0 ft |
| Green-Ampt | 6.1e-5 ft |
| Fixed, rain fixed and rain Courant runs that write restarts | 0 ft |

The written restart files match the host and native files:

- the size and prefix bytes are identical;
- the clock, counter, following-step and step words are bitwise equal;
- the cell stage differs by at most 6.2e-8 ft and the face velocity by at most 1.1e-7 ft/s.

A 138k-cell rain-on-mesh plan with two outlet-free same-mesh connections runs its whole 88 h
window on the VRAM path with `FAST_UNSTEADY_GPU_AMG_MAX_ITERS=5000`. Against native, the Maximum
Water Surface envelope differs by at most 0.0004 ft. There are 0 wet/dry disagreements, and the
connection flows differ by at most 6.3e-6 of peak.

### VRAM-resident backend: dry steps and the face-velocity envelope

- The dry-step rule of the diffusion-wave engine now holds on the device. With
  `FAST_UNSTEADY_DW_SKIP_DRY_STEP` on (the default), a step that starts with every cell at its
  minimum elevation, no cell source, no prescribed inflow and no imposed stage above its cell keeps
  its stages, carries only the prescribed flows, and records a step without a solve, as the host
  engine does. The check costs one 4-byte readback per step while the rule is on; `=0` solves every
  step. `engine_report.gpu_amg.vram_dw` records the mode as `dry_step_skip` (`device`, `off`, or
  `unsupported` for a plugin without the switch, which solves dry steps and prints a warning) and
  the count as `dry_steps_skipped`.
- The summary Maximum and Minimum Face Velocity are folded on the device after every accepted
  step, with the host rule: the same binary32 output velocity, the first nonzero velocity only
  starting the Maximum record, magnitude ties keeping the earliest day, and a Minimum only from a
  step that names a correction cell. The records were sampled only at output readbacks before.
  No per-step readback is added: the envelope is read once at the end and merged with the sampled
  records. A plugin without the envelope exports keeps the readback sampling and prints a warning;
  `engine_report.gpu_amg.vram_dw.face_velocity_envelope` records `device` or `readback`.
- `FAST_UNSTEADY_GPU_VRAM_ENVELOPE_CHECK=1` reads the device state back after every step into
  separate buffers, rebuilds the host output velocity per step, and prints how the readback-sampled
  and the merged records compare with that per-step result. It is a diagnostic and leaves the run
  unchanged.

### CPU `amg`: persistent thread pool, Chebyshev smoother, binary32 V-cycle

- The CPU `amg` solver keeps persistent thread pools (feature `amg-parallel`, implied by
  `faer-parallel`) and lowers the parallel row threshold from 65536 to 8192
  (`FAST_UNSTEADY_AMG_PAR_MIN_N`). Two opt-ins: an l1-Chebyshev smoother
  (`FAST_UNSTEADY_AMG_SMOOTHER=chebyshev`, `FAST_UNSTEADY_AMG_CHEB_{DEGREE,RATIO}`) and a binary32
  V-cycle preconditioner inside the binary64 FCG (`FAST_UNSTEADY_AMG_V_FP32=1`, with a counted
  fallback to the binary64 cycle). The defaults (symmetric Gauss-Seidel, one thread, binary64)
  are unchanged.

### VRAM-resident backend: iteration cap no longer steers the solver, hierarchy rebuild guards, opt-in strict stop

- `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` is a cap only. The adaptive V-PCG probe is
  `min(max_iters, 160)` iterations (was 160 clamped to `max(16, max_iters / 2)`, so cap 100
  escalated at 50; `FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS` overrides it), K-top2 latches
  after two escalations in a row under every cap, and a latched solver re-probes V-PCG after 20
  K-solves or one fast K-solve (`FAST_UNSTEADY_GPU_AMG_K_REPROBE`). Solves that end below both caps
  give bitwise-identical results under caps 100 and 1000.
- The frozen AGMG hierarchy is also rebuilt on a wetting front (more than 2 % of the level-0
  off-diagonals that were zero at the build now nonzero, `FAST_UNSTEADY_GPU_AMG_REBUILD_WET_FRAC`),
  on a time-step drift beyond a factor 4 (`FAST_UNSTEADY_GPU_AMG_REBUILD_DT_RATIO`), and at tighter
  iteration-growth thresholds (`FAST_UNSTEADY_GPU_AMG_LEGACY_DEGRADE=1` restores the old ones).
- `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1` (default `0`) makes the early stop of the linear solve use
  a proven bound on its stage error, the 1-ring Schur-Collatz barrier, and forms the Q0.16 smoother
  weights with a round-down division. It is slower. The default keeps the faster
  `max |r_i| / max(surf_i, 0.1 |Omega_i|)` estimate, which is not a bound at sliver and dry cells
  (`docs/known-gaps.md`). `FAST_UNSTEADY_GPU_DW_CERT_MODE` (`legacy-floor`, `row-sum`,
  `schur-collatz`) selects the stop by itself.
- `engine_report.gpu_amg.vram_dw` adds `cert_mode`, the counts of how solves ended
  `cert_accept.{norm_only, cert_only, both, none}`, `cert_sliver_cells` and the hierarchy rebuild
  reasons `rebuilds.{wet, dt, iters}`, carried by a new optional plugin export
  `fu_gpu_dw_solver_stats`. New CUDA unit test `cuda/test_cert_rtz.cu` (built by
  `build_plugin.sh`) for the strict path, and a cap-invariance test in `test_c_abi`.

### VRAM-resident backend: exact RTZ smoother weights without a directed-rounding division

- Under `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1`, the RTZ Q0.16 smoother weights
  `floor(65536 |a_ij| / a_ii)` are now formed from one round-to-nearest reciprocal per row
  instead of one `__ddiv_rd` division per entry. The product is accepted when its fraction is at
  least `2^-30` from an integer, and is otherwise corrected with the exact sign of one fused
  multiply-add per step, so every stored weight is still the exact floor and strict results are
  bitwise unchanged. The device kernels and the host twin share the code and store bit-identical
  weights. The host form also no longer stores 65535 when `65536 |a_ij|` overflows while
  `|a_ij| / a_ii` is small. The default (`CERT_STRICT` unset or `0`) keeps the reciprocal
  product of the ensemble branch and computes no per-row reciprocal.
- `cuda/test_cert_rtz.cu` checks the floor against an independent `__ddiv_rd` reference on the
  2x2 counterexample, 500,000 boundary quotients and 120,000 adversarial values, and times the
  refresh kernel against the per-entry `__ddiv_rd` form.

### Multi-storm ensembles: one host copy of the plan and several GPUs

- The storms of one `solve-ensemble` open and decode the plan once and share its mesh, property
  tables, gradient stencils, upload arrays, rain and loss inputs and copied input datasets in host
  memory. Forcing, state and outputs stay separate, and every storm's result is the result of the
  same storm run alone. The summary reports the sharing as `host_shared`.
- Storms that run at once on the VRAM-resident backend are spread over every visible CUDA device,
  or over those named with `solve-ensemble --gpu-devices auto|N1,N2,...`. Each device has its own
  shared static arrays and its own memory gate. A storm goes to the device with the fewest storms
  that has room for it, and waits while it fits on none. The summary reports the device of each
  storm and the totals of each device as `gpu_devices`.
- Every storm of a `sequential` ensemble runs on a thread of its own.
- A result file is written to disk as it is encoded instead of being built in memory first, and
  `solve` reads the plan file once instead of twice.

### Multi-storm GPU ensembles: shared static arrays and a parallel hierarchy rebuild

- Concurrent `solve-ensemble` storms on the VRAM-resident backend hold one device copy of their
  equal mesh, property-table and fine-level matrix index arrays. Matrix values, state and the
  coarse solver levels stay separate. The ensemble summary reports the shared bytes as
  `gpu_shared_static`.
- A storm that does not fit in the free device memory waits for a running one to finish; it
  failed before.
- The host part of a GPU solver hierarchy rebuild runs on several threads and reuses its device
  and host buffers. The hierarchy does not depend on the number of threads.
  `FAST_UNSTEADY_GPU_AMG_HOST_THREADS` (1 to 64) sets the count, and a value that cannot be used
  is refused; `FAST_UNSTEADY_GPU_REBUILD_STATS` prints the time of each rebuild stage.
- The local solves of a step pass their GPU buffers and stream on to the next one instead of
  creating and freeing them each time.

## 0.2.0-exp (2026-12-17)

Performance and coverage release. Not for regulatory use (see the README). Mesh sizes below are
anonymous benchmark watersheds; Chippewa_2D is the public HEC-RAS example project. Parity is graded
against one-core HEC-RAS 7.0.2 runs of the same window.

### Highlights

- **CPU direct solver (default).** The faer supernodal Cholesky factors and solves disjoint
  elimination-tree subtrees in parallel with x86 subnormals flushed to zero on the solver threads
  (bitwise the serial factor in the runs checked). With `--threads 8`, a 980k-cell plan (3 h)
  runs in 646.6 s, 6.84x one-core HEC-RAS and 1.63x eight-core HEC-RAS, and a 292k-cell plan
  (6 h) in 71.4 s (3.47x / 1.20x), at the same parity as oneMKL.
- **Partial-grid one-shot solve (default).** The diffusion-wave local re-solve grid keeps a
  reusable workspace and a one-shot faer solver; results are bitwise the earlier partial-grid path.
- **VRAM-resident GPU engine (opt-in, `--solver gpu-amg-vram`).** The water-surface envelope is
  now folded into the Summary Output every accepted step on the device. With the exact Krylov
  stop the `Maximum Water Surface` gap to HEC-RAS falls from 0.137 to 0.00073 ft on the
  292k-cell plan and from 1.80 to 0.0142 ft on the 980k-cell plan. The certified-inexact Krylov
  stop at 1e-6 ft is the GPU default. With both, the 980k-cell plan (3 h) runs in 195.9 s on a
  GTX 1660 Ti (22.6x one-core and 5.39x eight-core HEC-RAS; 294.8 s on a Quadro P2200) with a
  0.041 ft envelope. The 292k-cell plan (6 h) runs in 40.4 s (50.7 s) with a 0.0020 ft
  envelope. The 816 h Chippewa_2D plan runs in 25.2 s (33.0 s) at L2 with a bitwise envelope.
- **Same-mesh structures.** A 138k-cell plan with two same-mesh connections runs its full 88 h
  window on faer 8c with cell WSE 0.038 ft, envelope 0.0003 ft and worst structure flow error
  6.3e-6 of peak.

### Defaults in this release

- On by default: faer subtree parallelism and subnormal flushing (`FAST_UNSTEADY_FAER_SUBTREE`,
  `FAST_UNSTEADY_FAER_FLUSH_SUBNORMALS`), the partial-grid workspace and one-shot solver
  (`FAST_UNSTEADY_PARTIAL_ONESHOT`), the per-step GPU envelope, and the GPU certified-inexact stop
  (`FAST_UNSTEADY_GPU_DW_CERT_TOL=1e-6`, inside the opt-in GPU solver).
- Opt-in, off by default: Front-ASPIN-Lite on CPU (`FAST_UNSTEADY_DW_ASPIN=1`) and GPU
  (`FAST_UNSTEADY_GPU_DW_ASPIN=1`), faer factor reuse (`FAST_UNSTEADY_FAER_REUSE`), chunked top
  updates (`FAST_UNSTEADY_FAER_TOP_CHUNKED`), the small-update kernel
  (`FAST_UNSTEADY_FAER_SMALL_UPDATE`), zero pruning (`FAST_UNSTEADY_FAER_ZERO_PRUNE`), the threaded
  top solve (`FAST_UNSTEADY_FAER_PAR_TOP_SOLVE`), the oneMKL subnormal flush
  (`FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS`), GPU Hilbert reordering (`FAST_UNSTEADY_GPU_HILBERT`),
  packed Q16 matrices (`FAST_UNSTEADY_GPU_PACKED_Q16`), the GPU outer-2 skip, the batched
  multi-storm GPU solver, multirate screening and slab checkpoints.

### Known scope

- The VRAM-resident GPU path refuses plans with same-mesh connections
  (`solver.vram_resident_unavailable`); such plans run on the CPU or on the hybrid `gpu-amg` path.
- The summary face-velocity envelopes of the VRAM-resident path are still sampled at output
  readbacks, not every step.
- 2D SWE-ELM stays inside its qualified scope; other SWE-ELM forms remain opt-in.
- Large regional plans outside the HEC-example qualified form are benchmarks, not qualified rows;
  check such results against HEC-RAS.

### VRAM-resident GPU engine: certified-inexact Krylov stop on by default

- Inside the opt-in `--solver gpu-amg-vram`, the embedded Krylov solve also stops once
  `max_i |r_i| / residual_area_i` is at most `min(1e-6 ft, 1e-3 x volume tolerance)`
  (`FAST_UNSTEADY_GPU_DW_CERT_TOL`, ft; `0` or `off` disables). On a 980k-cell plan (3 h) the
  run is 1.67x faster on a GTX 1660 Ti and 1.73x on a Quadro P2200 with no volume change; on a
  292k-cell plan (6 h) it is 1.45x / 1.54x faster. Those speed-ups were measured before the
  per-step envelope below. With that envelope, the stop widens the `Maximum Water Surface` gap
  to HEC-RAS: from 0.0142 to 0.041 ft (980k cells) and from 0.00073 to 0.0020 ft (292k cells).
  Set `FAST_UNSTEADY_GPU_DW_CERT_TOL=off` when the envelope matters more than wall time.
- The front-local nonlinear collapse (`FAST_UNSTEADY_GPU_DW_ASPIN=1`) and the unmasked outer-2
  skip (`FAST_UNSTEADY_GPU_DW_OUTER2_SKIP=1`) are opt-in.
- A GPU solve that misses its tolerance is an error, never an answer: the V-PCG probe is capped
  at `max_iters`.
- See `docs/benchmarks/2026-12-17-gpu-wave5.md`.

### VRAM-resident GPU engine: per-step water-surface envelope

- `--solver gpu-amg-vram` now folds every accepted step's stage into the Summary Output
  `Maximum Water Surface` and `Minimum Water Surface` on the device, as the CPU drivers record
  them. The engine had sampled them only where it read the state back (output and hydrograph
  rows and the first modeled step), so a peak between two readbacks was missed.
- The CUDA plugin exports `fu_gpu_dw_envelope_start`, `fu_gpu_dw_envelope_update` and
  `fu_gpu_dw_read_envelope`. An older plugin without them keeps the readback-sampled envelope and
  says so on stderr.
- The summary face-velocity envelopes are still sampled at readbacks.

### Release candidate 0.2 fold

- Front-ASPIN-Lite local nonlinear pre-collapse in the 2D diffusion-wave Newton loop, with a
  global polish solve unless the unmasked residual is below `1e-5` ft. It is **opt-in**
  (`FAST_UNSTEADY_DW_ASPIN=1`): full-length runs of a 36 h 292k-cell plan and a 216 h regional
  plan moved the water-surface envelope and the wet/dry count away from HEC-RAS with it on.
- The partial-grid workspace and the one-shot faer local solver are on by default; their
  results are bitwise those of the earlier partial-grid path.
- Guarded faer factor reuse (`FAST_UNSTEADY_FAER_REUSE=1`), column-chunked top-supernode updates
  (`FAST_UNSTEADY_FAER_TOP_CHUNKED=1`) and the small-update kernel
  (`FAST_UNSTEADY_FAER_SMALL_UPDATE=<madds>`) are opt-in; zero pruning and the threaded top
  solve stay opt-in.
- Optional batched multi-storm GPU AGMG solver (`ensemble`) and its bench. The single-storm
  path is unchanged.
- Experimental slab checkpoints for Courant-stepped 2D diffusion-wave plans: a byte-exact
  restart harness. `FAST_UNSTEADY_STATE_DUMP_DIR` with `FAST_UNSTEADY_STATE_DUMP_HOURS` writes
  state files during an ordinary run; `FAST_UNSTEADY_STATE_OUT` (with `FAST_UNSTEADY_STATE_IN`,
  `FAST_UNSTEADY_SLAB_START_HOURS` and `FAST_UNSTEADY_SLAB_END_HOURS`) runs one slab from and
  to a state file; `FAST_UNSTEADY_STATE_INJECT` replaces the state at an hour. A slab or an
  injection marks the run `run.slab_checkpoint` and it is unqualified.

### Unified sprint branch

- One branch carries the VRAM-resident GPU engine defaults, the subtree-parallel faer direct
  solver with scoped subnormal flushing, the same-mesh parity closures, adaptive reference-line
  output, oneMKL `--threads`, and the opt-in multirate screening engine.
- `FAST_UNSTEADY_FAER_ZERO_PRUNE=1` and `FAST_UNSTEADY_FAER_PAR_TOP_SOLVE=1` are opt-in. Each one
  changes the last bits of the solve against the serial path.
- The qualification matrix is in `docs/benchmarks/2026-12-17-unified-sprint.md`.

### Same-mesh connections: the native diffusion-wave solve limit is on by default

- A plan solved with same-mesh connections (`geometry.same_mesh_experimental`), none of them
  gated, now limits each diffusion-wave step to `2D Maximum Iterations + 1` solves and accepts the
  state reached there (`native_iteration_cap`, recorded in `unqualified_features_used`). Graded on
  a 300,219-cell same-mesh rain plan with 17 connections against HEC-RAS 7.0.2: the native run
  reports 20 iterations (its maximum) on 97 of the 100 steps after the first hour, and the limit
  reproduces that count on the same 97 steps where the earlier default took up to 32 solves. The
  six-hour maximum cell WSE difference falls from 6.318 to 4.927 ft, cells off by more than 0.1 ft
  at 3 h from 115 to 53, wet/dry disagreements from 251 to 102 and the volume gap from 0.0025% to
  0.00049% of inflow.
- `FAST_UNSTEADY_SAME_MESH_ITERATION_CAP=0` restores the earlier default; any value other than
  `0`, `1` or empty is refused. A gated connection keeps the limit opt-in, and the two together
  stay refused (`switch_conflict.native_iteration_cap.geometry.same_mesh_experimental`). Plans in
  the qualified form have no structures, so their default is unchanged.

### Diffusion wave: reported face discharges see the floored stages (default rule)

- `FAST_UNSTEADY_DW_DISCHARGE_AFTER_FLOOR` is now on by default: each stage is floored at its cell
  minimum before the reported face discharges are formed. Graded against HEC-RAS 7.0.2 on a
  same-mesh rain plan: on a connection face whose two cells stay dry for six hours, native
  reports 7,206 cfs (the face conductance at the bed-limited stage times the difference of the
  two cell minimums); the engine now reports 7,190 cfs, where it reported -0.024. The worst
  connection flow error relative to its peak falls from 1.0 to 0.16, three other connections
  fall below 0.003, and the largest face-velocity difference at one hour falls from 47.9 to
  1.06 ft/s. The water surface is unchanged on a fixed step, and a Courant-stepped rain plan
  graded at L1 keeps every compared dataset bit for bit.
- `FAST_UNSTEADY_DW_DISCHARGE_AFTER_FLOOR=0` restores the earlier rule and prints a note; the
  receipt records the value as `dw_discharge_after_floor`. The VRAM-resident backend keeps its own
  device discharges.

### Diagnostics: per-step cell trace

- `FAST_UNSTEADY_TRACE_CELLS=<i>[,<j>...]` prints one `[trace]` line to stderr per listed cell
  after every diffusion-wave step: the step end time and length, the iteration count, the stage at
  the step start and end, and each face's neighbor, term and signed outflow. It never changes a
  result and is off when unset.

### Same-mesh connections: a crest below its cells keeps its printed section

- Face tables of a same-mesh connection with `Use 2D for Overflow` no longer raise a crest that
  lies below a face's cells to the higher cell minimum. HEC-RAS 7.0.2 logs such a raise for the
  weir, but its face results show the printed section: on a 26-face connection whose crest lies
  up to 18.33 ft below both cells of four faces, the reported face flow over the face velocity is
  the printed crest's section at the bed-limited face stage of the two dry cells (401.21 ft2 on
  both). The raised crest blocked those faces, ponded water on both sides of the connection and
  moved the water surface downstream.

### Courant stepping: no adaptive row at the start of a doubled step (default rule)

- With `FAST_UNSTEADY_COURANT_ACCEPT_NATIVE` off, a step longer than the one just taken writes the
  adaptive row at its start only where the switch's rule writes the last row before the instant
  (3a ≤ 2 dt + 0.072 s, dt the step just taken). A fixed `DSS Hydrograph Output` row inside a step
  interpolates between the last adaptive row written and the step end. HEC-RAS 7.0.2 writes no
  adaptive row at 1,680 s before a 240-s step that follows 120-s steps, and interpolates its fixed
  1,800-s row from the 0-s row; the earlier rule wrote one extra row and moved a calibration
  region's fixed WSE Max by 52.1 ft.

### 2D diffusion-wave CPU direct solvers

- `--solver mkl` honors `--threads N` on Linux for 2D diffusion-wave runs: oneMKL PARDISO runs on
  N threads through the GNU OpenMP layer, which the oneMKL fetch script now ships.
  `FAST_UNSTEADY_MKL_THREADS` overrides the count, and the run receipt records it.
- `FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS=1` flushes subnormals to zero during PARDISO calls. It is
  off by default, and the run receipt records it.

### 2D diffusion-wave CPU performance

- `--threads N` now applies to standalone 2D diffusion-wave runs: face assembly, matrix rows, the
  pressure product, stage updates and the face forcing run on N threads on meshes of at least 8192
  cells. The results are bitwise the one-thread results. The linear solver's threads are set
  separately.
- Release builds enable faer's multi-threaded factorization. It stays off unless
  `--faer-threads N` or `FAST_UNSTEADY_FAER_THREADS` asks for it.
- The default byte budget of the SPD pattern cache is 2048 MiB (was 256 MiB), so the analyses of
  large meshes are no longer evicted.
- Hydraulic table lookups try the last bracket first, and the active-domain search stops as soon as
  the domain is too large to use. Neither changes a result.

### 1D energy confluence, storage boundary volumes and pilot channels

- `FAST_UNSTEADY_ENERGY_JUNCTION_THETA=1` puts theta instead of 1 on an incoming reach end in the
  stage row of an energy-option confluence. The two differ only when theta is below 1.
- `FAST_UNSTEADY_STEP_BOUNDARY_VOLUMES=1` reports the boundary volumes of a 1D model with storage
  areas from the single-precision step volumes, as other 1D models do.
- `FAST_UNSTEADY_PILOT_BELOW_TOP_FROM_INVERT=1` scales a section with a pilot channel from its
  invert at a stage below the pilot top, where the run otherwise ends with an error. The lateral
  structure's velocity head takes the same scaling at those stages.
- All three are assumptions and ungraded, off by default, and the default arithmetic is
  unchanged. A value other than `0`, `1` or empty is refused (exit 2), and the solve receipt
  records each as `energy_junction_theta`, `step_boundary_volumes` and
  `pilot_below_top_from_invert`.

### Pool volume error percent counts storage drawdown without a breach

- A run with a storage area connected to a 2D area now adds the storage area's net release to the
  `Error Percent` denominator whether or not the model has a breach, as the 1D and 1D–2D percents
  already do. A stored HEC-RAS result without a breach (a 1D model) matches its percent only with
  the drawdown counted.
- No stored comparison changes: every stored pool result without a breach gains storage. No stored
  pool result without a breach loses storage, so for that case the rule is an assumption until a
  HEC-RAS result covers it.

### Pump rules, ramps and reach-to-reach pumps behind unqualified opt-ins

- `--allow-unqualified-feature bc.pump_rules` admits pump-station operation rules that turn pumps
  on and off, set a pump's on level or set a station flow limit that cannot bind.
- `--allow-unqualified-feature geometry.pump_ramps` admits a pump group's start-up and shut-down
  times.
- `--allow-unqualified-feature geometry.reach_pump` admits a pump from a cross section to a cross
  section beside one inline structure.
- `FAST_UNSTEADY_PUMP_SWITCH_ACCEPTED_STAGE=1` switches pumps once per step from the headwater
  accepted at the previous step. It is off by default and recorded in the solve receipt.
- All four are assumptions: no solve with any of them has been compared with HEC-RAS results. With
  them off, admission and arithmetic are unchanged.

### Two 1D storage-area layouts behind unqualified opt-ins

- `--allow-unqualified-feature geometry.pool_network` admits a reach with bridges beside two or
  more lateral weirs into storage areas. Each storage area keeps one level, fed by every weir that
  joins it. The plan is refused if a weir after the first would already be flowing in the computed
  start.
- `--allow-unqualified-feature geometry.lateral_gate_and_culvert` admits gates and one culvert
  group together on one lateral structure into a storage area.
- Both are assumptions: no solve with either has been compared with HEC-RAS results. With both off,
  admission and arithmetic are unchanged.

### 1D inline broad-crested sluice: starting trials and standard gravity, behind a default-off switch

- `--allow-unqualified-feature structure.inline_ic_native` (FD 1D) applies to an inline structure
  whose only outlets are free broad-crested sluice gates. The initial headwater search starts from
  the upstream critical stage and the stage at which the gates alone pass the flow, and the gate law
  takes standard gravity in place of the plan gravity. For a plan that stores 32.17405 the two are
  the same number, so there the switch changes the starting trials only. It is off by default
  and the default arithmetic is unchanged. No solve with the switch on has been run or graded.

### 1D inline culverts and gate-less inline weirs, behind default-off switches

- `--allow-unqualified-feature structure.inline_culvert` (FD 1D) admits culvert groups through an
  inline structure. They are solved with the lateral culverts' barrel routine, with energy on both
  sides and the headwater tolerance of a live lateral transfer. An inlet-controlled result whose
  downstream stage is high enough is solved again under outlet control. Lateral culverts are
  unchanged.
- Opt-in behaviour change, untested, only with `structure.inline_culvert`: the velocity head in the
  test for that second solve takes the plan gravity. No held plan has an inline culvert that can
  be solved. Without the opt-in nothing changes.
- `--allow-unqualified-feature structure.inline_weir_only` (FD 1D) admits an inline weir with no
  gate groups.
- Neither form has been compared with a HEC-RAS result. No culvert flow series is written; the
  structure total includes the culvert flow and the weir column does not. A downstream energy at
  or above an outlet crown with the downstream stage below it, a rising barrel in that state, and
  reverse flow are refused during the solve.

### 1D: Modified Puls routing reach, behind an unqualified opt-in

- `--allow-unqualified-feature geometry.modified_puls_experimental` admits a finite-difference 1D
  plan whose geometry routes the first sections of its one reach by Modified Puls. Those sections
  take their stage from their own rating tables and their flow from a half-weighted volume balance,
  and are written with zero velocity. The rule is an assumption: no solve with it has been graded.
- Only one reach with a flow boundary and no structures, storage, laterals, restart or time slicing
  is read; other shapes are refused under `geometry.routing_reach`. The coupled, 2D and
  finite-volume routes keep the refusal.
- With the key, a plan that asks for a restart-file write is refused under
  `restart.write_modified_puls`: what that file should hold for a routed section is unobserved.
- Without the key nothing changes. With it, the capability report and the solve receipt list the
  key in `unqualified_features_used`.

### SA/2D connections: stops and refusals for flow that was dropped or unraised

- `FAST_UNSTEADY_TWO_MESH_DRY_HEAD_STOP=1` (default off) stops the run as reverse crest flow
  when a two-mesh crest piece is at or below the crest on the head-water side while the wet
  tail-water line is above it. By default the piece still computes zero flow.
- A two-mesh crest below the cells of its saved segments is refused under
  `geometry.sa_2d_crest_below_cells`; HEC-RAS run logs report it raised, and our run computed
  on the stored crest.
- The weir part of a submerged broad-crested same-mesh gate follows the 1D broad-crested
  submergence curve from 0.76, so such a state no longer stops the run for lack of a law
  (experimental connections only; an assumption).
- `FAST_UNSTEADY_TWO_MESH_CREST_LAWS=1` (default off) admits forms that no HEC-RAS result has been
  compared with: reverse two-mesh crest flow, broad-crested and other-ratio ogee crests, sloped
  crest spans, the raised crest, the same-mesh gate law for two-mesh gates, and reverse-flow and
  above-design-head rules for storage connections. A 2D solve with it records
  `output.two_mesh_crest_laws_unverified`.

### 1D volume accounting: system flux totals split by sign, drawdown in the coupled percent

- `Total Boundary Flux of Water In` and `... Out` of the 1D and 1D–2D writers are split by sign, as
  HEC-RAS writes them: a withdrawing lateral or a negative storage-area hydrograph counts as flux
  out, and a reversed boundary counts toward the other total. Checked against a stored HEC-RAS 7.0.2
  result with a reversed outlet. Runs whose boundary volumes are all positive or zero write
  the same values as before.
- The 1D–2D `Error Percent` includes positive storage-area drawdown, as the 1D one already did.
  An assumption; no stored 1D–2D result has a river storage area, so none changes.

### 1D rules behind default-off switches

- `FAST_UNSTEADY_VOLUME_ERROR_TERM_ORDER=1` adds the terms of the 1D and 1D–2D volume error in
  another order. Only the rounding differs.
- `FAST_UNSTEADY_PROGRAM_SELECTS_FRICTION=1` admits the friction slope averaging option "program
  selects" in a finite-difference plan: the average friction slope where the downstream slope is
  negative or above the upstream one, else the harmonic mean. The start state keeps the average
  friction slope, which is an assumption.
- `FAST_UNSTEADY_LATERAL_HEAD_ABOVE_TABLE=1` forms a lateral structure's velocity coefficient again
  from areas and conveyances above the top of a cross-section table, where the default extrapolates
  it.
- `FAST_UNSTEADY_PILOT_TIE_FIRST_ROW=1` scales the first table row at a stage exactly on a pilot
  channel's top, where the default reads the pilot band.
- All four are assumptions and ungraded, off by default, and the default arithmetic of each is
  unchanged. A value other than `0`, `1` or empty is refused (exit 2), and the solve receipt records
  each as `volume_error_term_order`, `program_selects_friction`, `lateral_head_above_table` and
  `pilot_tie_first_row`.

### Direct 1D/2D route: a sliced step is refused; two default-off switches

- A plan on the direct reach-end route whose `Critical Flow` threshold would slice a step is now
  refused (`bc.critical_flow`). Before, the 2D area advanced a full base step for each slice.
- `FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER=1` hands the mesh the step-start stage plus theta times
  the change, each in binary32, in place of the accumulated stage. An assumption, ungraded. It
  also admits a 1D theta other than 1 on this route. It is off by default.
- `FAST_UNSTEADY_DW_DISCHARGE_AFTER_FLOOR=1` floors each diffusion-wave stage at the cell minimum
  before the face discharges are formed. It is an assumption that no solve has confirmed. It is
  off by default.
- A switch value other than `0`, `1` or empty is refused (exit 2). The solve receipt records
  both, as `direct_native_handover` and `dw_discharge_after_floor`.

### Same-mesh gates: held per outer iteration, submerged and reverse flow

Experimental same-mesh connections only (`geometry.same_mesh_experimental`).

- A gate is evaluated once per outer iteration, at the stage entering it, and held with the
  upstream cell's tangent. It was re-evaluated at every iterate. Through the opening-height
  blend the tangent weighs the two slopes, without the weight's own rise.
- Each gate group's flow is relaxed from one outer iteration to the next, and a step does not end
  while the flow still moves past the plan's `1D-2D` flow tolerances. These rules are this
  engine's own, and each is an assumption.
- A gated connection with `Use WS for Weir Reference` off (or absent) is refused before the run.
- The gate law continues past free flow: sluice flow with `3 (H - T)` from 0.67 of submergence,
  orifice flow with the gate group's `Orifice Coef`, a blend between them up to 0.8, weir flow
  with tail water above the invert up to 0.76, and reverse flow. Each of these is an assumption.
- A plan with a gated same-mesh connection is refused when `native_iteration_cap` and
  `geometry.same_mesh_experimental` are both on
  (`switch_conflict.native_iteration_cap.geometry.same_mesh_experimental`).
- `geometry.same_mesh_gate_range` now stops a run only on a submerged state it takes, where the
  law has no value, or on an opening above the gate height. A submerged stage the solver passes
  through no longer stops it.

### 1D river crossings: the initial condition, and a switch for states below the lowest submerged curve

- The initial condition at a rated crossing is the largest of the free-flow headwater (kept a
  small depth above the first point of the free-flow curve), the submerged headwater where the
  family applies, and the tailwater. Three `ic.crossing_regime` refusals end: a flow below
  0.001 cfs or reversed, a tailwater above the highest curve and below the free-flow headwater,
  and a flow above the upper curve's last flow with the tailwater at or above the free-flow
  headwater.
- At a tailwater exactly on a curve the initial condition takes the curve pair found from the
  lowest one. Exactly on the highest of three or more curves, and on the lowest curve with a flow
  at or above its last flow, it takes no submerged headwater.
- At every rated crossing of the 13 L1 bridge plans the new and previous initial conditions give
  the same headwater bit for bit, at the recorded row-0 flow and tailwater and from the engine's
  own initial condition where the plan computes one. Their solves are bitwise identical to the
  previous head's.
- `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP` (assumption, on by default; `0` turns it off): below the
  lowest submerged curve of its rating family, a rated bridge or culvert takes the free-flow row
  when the flow reaches that curve's last flow, and otherwise the headwater extrapolated from the
  two lowest submerged curves, and the stop `structure.bridge_family_gap_state` does not apply.
  With it at `0`, the lookup and the stop are as before. The solve receipt records it as
  `low_tailwater_lookup`; a note goes to standard error only when the variable is set.
- Over the 55 capability units with a rated crossing, solving with it on, with it at `0` and at
  the previous head gives bitwise identical results except for BaldEagle p01 (bundle and
  native-run inputs), which stops with it at `0` and solves with it on, grading L2 against its
  stored result. No stored L1 or L2 row moves.
- `--allow-unqualified-feature structure.bridge_curve_memory` (assumption, off by default) keeps
  each crossing's submerged curve pair from one lookup to the next, so at an exact tailwater tie
  the pair depends on the side the tailwater came from. A lookup at or below the lowest curve with
  a flow at or above its last flow leaves the stored pair unchanged. No retained result has a tie.
- In the experimental 2D bridge trial, `use_direct_bridge_lookup` (assumption, off by default)
  takes the rating lookup's headwater without the maximum with the free-flow headwater and the
  tailwater.

### Diffusion wave: two opt-in solver rules, one refusal, theta above 0.9999

- `--allow-unqualified-feature native_iteration_cap` limits each diffusion-wave step to
  `2D Maximum Iterations` + 1 linear solves and accepts the step there. Local re-solve grid solves
  count toward the same total. Without it nothing changes.
- `--allow-unqualified-feature dw.native_partial_structure_seeds` also seeds later local re-solve
  grids with the internal-structure cells. Without it nothing changes.
- A 2D plan with `2D Advanced Convergence` on is now refused as `plan.2d_advanced_convergence`
  (exit 3). The stalled-iteration test it turns on is not implemented.
- A diffusion-wave theta above 0.9999 is now treated as 1. No stored plan file of a plan compared
  with HEC-RAS has a theta between 0.9999 and 1.
- The two opt-in rules and the theta rule are assumptions and ungraded: no HEC-RAS 7.0.2 result
  has been compared with them.

### 2D output writers and calibration-region accounting

- A 2D flow-hydrograph line that withdraws water (negative flow) is now booked in neither the area
  inflow nor the outflow, as HEC-RAS 7.0.2 does; see the next entry.
- The dormant `Cell Velocity` writer uses the face normals the solver uses, and the dormant
  `Face Flow` writer writes a zero prescribed flow as +0. Both writers stay off.
- The calibration-region writer books gate flow by member cell in `Net Inflow - Internal` and
  counts crest faces as perimeter faces. Its plan conditions no longer exclude rain, infiltration,
  Courant stepping or same-mesh connections. An assumption, ungraded. The region admission
  switch stays off, so no plan is admitted that was refused before.
- A face shear stress function that takes the plan's float32 gravity is added. No writer calls it.

### Native defect ND-2: flow-hydrograph withdrawals in 2D volume accounting
- Native HEC-RAS books nowhere the water a 2D flow-hydrograph line withdraws (negative flow):
  the cells lose it, but `Cum Outflow` and `Total Boundary Flux of Water Out` exclude it and the
  reported `Error` absorbs it. The 2D accounting now reproduces this by default (292k-cell watershed, 0–24 h:
  `Error`, `Error Percent`, `Cum Outflow` and `Total Boundary Flux of Water Out` match 7.0.2
  bitwise). Before this change fast-unsteady booked the withdrawal as outflow.
- `--correct-bc-withdrawal-volume` keeps the corrected booking. The run lists it among its
  corrections. See [docs/native-defects.md](docs/native-defects.md).

### Capability sweep scripts read exit 4 (tooling only)

- `harness/caps/` holds the runner and the diff that sweep `fast-unsteady capabilities` over a list
  of plans. Exit 4 (supported, with requested outputs omitted) is now read as admitted: its report
  is parsed, and the summary counts it as `admitted-omitted-outputs`. Earlier sweeps recorded it as
  `error:4` with no verdict; the diff fills those rows from the stored reports, so they can be
  summarised again without a rerun. No engine change.

### 2D diffusion wave: five assumption switches, all off by default

Assumptions, ungraded. No HEC-RAS result has graded any of them. Each is one environment
variable that takes `0`, `1` or empty; any other value is refused (exit 2). With every switch off
the arithmetic and the output are unchanged. A run with a switch on lists it in the solve receipt
(`assumption_switches`), marks the result as using an unqualified feature and reports the
unqualified accuracy tier. See [2d-rain-adaptive.md](docs/2d-rain-adaptive.md#assumption-switches).

### 2D face split and warmup: three rules, each behind a default-off switch

All three are assumptions, ungraded. They are off by default and the default results do not
change.

- `FAST_UNSTEADY_FACE_SPLIT_INTEL_POWF=1`: the face split of a flow hydrograph takes the square
  root of the energy slope as `powf(slope, 0.5)` from the Intel library named by
  `FAST_UNSTEADY_INTEL_LIBM`, in place of `sqrt`. No effect without the library.
- `FAST_UNSTEADY_WARMUP_WEIGHT_INTEL_POWF=1`: the combined-warmup outflow weight takes its two 0.3
  powers and its square root from that library. No effect without it. The weight can then differ in
  its last bit on some warmup steps.
- `FAST_UNSTEADY_CAP_WARMUP_STEP=1`: in a fixed-step plan, a warmup step setting longer than the
  computation interval is cut to the computation interval, so the plan takes more, shorter warmup
  steps. Courant-controlled plans already cut the step to their starting step.
- A value other than `0`, `1` or empty is refused (exit 2). A solve receipt records
  `face_split_intel_powf`, `warmup_weight_intel_powf` and `cap_warmup_step`, and a 2D solve that
  has a rule on says so on stderr.

### 1D lateral weirs: two rules behind switches (assumptions, ungraded)

- `FAST_UNSTEADY_LATERAL_HEADWATER_CREST_POINTS=1`: each interior headwater station becomes a
  crest point, in order, interpolated in binary32 between its neighbours in the profile built so
  far; the original crest points keep their elevations. Without it the elevation at a station
  comes from the crest line's slope and intercept, as before.
- `FAST_UNSTEADY_LATERAL_TEXT_STATIONS=1`: connectivity stations are taken as the execution text
  holds them, in an eight-character field with as many decimals as fit, instead of the stored
  binary32 value of the HDF table. It applies to 1D lateral weirs and to laterals that discharge
  into a 2D area.
- Both are **off by default** and change solved values when on. A value other than `0`, `1` or
  empty is refused (exit 2). Both are assumptions about HEC-RAS 7.0.2; neither has
  been graded against its results by a solve, so no accuracy claim is made. The crest-point
  switch does not affect laterals that discharge into a 2D area.
- The solve receipt records them as `lateral_headwater_crest_points` and
  `lateral_text_stations` (`true` or `false`).

### Command-line usage errors exit 2

- A command-line usage error and an invalid `FAST_UNSTEADY_REQUIRE_INTEL_LIBM` value exit 2, the
  code for invalid input, instead of 1. Usage errors are: no command; an unknown command or flag; a
  missing or invalid flag value; a missing argument or `--out`; a solver or thread option the build
  does not have; and a command or flag that does not apply to the plan's route (`--placeholder`,
  `--ic-oracle`, or `time` on a 2D plan).
- Exit 1 remains for I/O and runtime errors, among them an output that already exists and an Intel
  libm that cannot be loaded. A script that tested for exit 1 on a usage error must test for 2.
- A value `FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED` does not accept exits 2 as well. It is now
  checked before the plan is opened, so it is refused on every command and plan, not only on a
  2D solve. Accepted values behave as before.

### Lateral structures: per-segment storage-area balance, behind a default-off switch

- `FAST_UNSTEADY_PER_SEGMENT_POOL_BALANCE=1` adds each lateral weir segment's flow and downstream
  slope to the receiving storage area's balance as the segment is assembled, instead of adding the
  structure subtotal once. Only float32 rounding differs. An assumption, ungraded. It is off by
  default and the default arithmetic is unchanged. A value other than `0`, `1` or empty is refused
  (exit 2).
- The solve receipt records which form ran, as `per_segment_pool_balance` (`true` or `false`).

### Evidence: sha256 of the HEC-RAS result behind each row

- New `equivalence/native-results.json` lists, by row position in `evidence.json`, the sha256 of
  the HEC-RAS result file each row was graded against, with how the hash is tied to the row
  (the retained final-sweep report names it, or a search found the file and the row's figure
  reproduces) and what is missing where a row is only partly held, not recorded, not credited, or
  refused (nothing compared). Rows whose reference is a breach-disabled run say it is derived from
  the HEC example. A data-free test, `native_results.rs`, checks that the file lines up with
  `evidence.json`. No engine, route or output change.

### 2D diffusion wave: first output row of a flow-hydrograph boundary line

- In a 2D area with a connection (storage pool, mesh link, same-mesh connection or bridge trial),
  row 0 of a flow line is the hydrograph's first ordinate when the plan has warm-up steps or a zero
  initial-condition ramp, else 0; row 0's `Time` is +0.0 with warm-up steps. Areas without a
  connection keep their row 0 unless `--experimental-first-row-rule` is given, and a run with it is
  marked unqualified (docs/known-gaps.md).
- In a same-mesh area that has taken no step, row 0 of a flow line reports each face at its cell
  stage, unfloored, and the line at its lowest face stage (BaldEagle p06; an assumption for
  another such plan).

### Omitted outputs: a run whose only omitted output is the DSS file exits 4

- Every run with an omitted-outputs entry now exits 4, the DSS output file included. Before, a plan
  whose only omitted output was the DSS file exited 0 while the record file still named exit code 4,
  and the exit code of a plan that also asked for Write Detailed output depended on whether the plan
  text sat beside the plan HDF. `warning_exit_code` is unchanged (4); the record, the stderr warning
  and the results HDF are unchanged. Hosts that treated 0 and 4 alike (results written) need no
  change. A plan with no omitted output the engine can see still exits 0; stage the plan text beside
  the plan HDF so `write_detailed` and `computation_level_output` can be checked.

### Direct 1D/2D interface route (opt-in, unqualified)

- `--allow-unqualified-feature geometry.direct_1d_2d_interface` now builds and runs the direct
  route (`1d_2d_direct_diffusion_wave`) for a plan with one finite-difference reach whose upstream
  end is attached to a 2D flow area's perimeter faces, as BaldEagle p17 (and the p17 variant with
  its lateral structures and pools removed). Without the flag the plan is refused as before.
  A plan the reader does not accept (a restart start, an encroachment, a second reach or area, a
  downstream attachment, rain, Courant stepping) is a typed `route.model_rejected` refusal, never
  a run on another engine.
- The route accounts the `Geometry/Structures` rows when they are exactly its lateral weirs and
  bridges, and the `Geometry/Storage Areas` rows when they are exactly its pools; each key is set
  independently, so a plan with a structure or pool the model does not hold keeps that refusal.
  The sidecar lateral inflows (the model reads storage-area and reach inflows) and, for a plan
  whose only structures are bridges, the `geometry.river_crossings` feature are accounted too.
- The route reports `unqualified` and has no accuracy-tier row. On the one-core Windows natives
  of BE17b and the lateral-free variant it did **not** meet the L2 bar: see
  `docs/known-gaps.md`.
- Before each solve the route adds the first river node's stage row into its flow row
  (binary32), as HEC-RAS does for a reach fed by a 2D area. Stated as an assumption and
  checked against HEC-RAS 7.0.2 results. This changes the route's solved values; the
  `docs/known-gaps.md` figures were measured before it and have not been re-measured.
- `FAST_UNSTEADY_IMPOSED_GHOSTS_DO_NOT_SEED=1` turns on an **assumption** that no solve has
  confirmed: in a diffusion-wave 2D area, the ghost of a face with an imposed stage (a stage
  boundary line or this interface) does not seed the local re-solve grid. It is off by default
  (unset or `0`); any other value is an error.
- Tests: the accounting is covered without project data; the retained-bundle build test and the
  FD replay ratchet (`FAST_UNSTEADY_FD_REPLAY_BASELINE`) are `#[ignore]` and read their inputs
  from environment variables. The qualification test takes `FAST_UNSTEADY_BE17B_SOLVER=faer` as a
  test-only solver switch.

### CPU AMG and CUDA AGMG solvers (opt-in, experimental)

- `fast-unsteady-linalg::amg`: an opt-in FP64 pairwise-aggregation AMG-FCG solver for the 2D
  diffusion-wave correction systems (a port of public main 9f44c6fc, `amg.rs` byte-identical).
  Settings `FAST_UNSTEADY_AMG_TOL` (default 1e-10), `FAST_UNSTEADY_AMG_MAX_ITERS` (100) and
  `FAST_UNSTEADY_AMG_THREADS` (1); systems of 256 unknowns or fewer use a dense direct solve.
  Always-on counters (`amg::run_stats()`) say how many solves ran, how many were dense and how
  many iterations they took, so a report can name what ran.
- New crates `fast-unsteady-accel-abi` (the accelerator plugin ABI) and
  `fast-unsteady-gpu-dw-cuda`: the hybrid `gpu-amg-spd` solver (systems of at least
  `FAST_UNSTEADY_GPU_AMG_MIN_N` unknowns, 4096 by default, solve on the GPU; smaller ones go to
  the CPU AMG solver). The CUDA plugin is loaded at run time, so a build needs no CUDA toolkit.
  A GPU failure is an error that ends the solve; there is no silent CPU fallback. Delegated
  solves are counted under their own name (`cpu_delegated_solves`) next to `solves`, so a device
  name is never taken for GPU work. A `solve` after `factor_solve` reuses the matrix, as the
  partial-pattern loop needs (the port from c76b8c6d failed there with "solve before factor"
  on a 3,359-cell area once the GPU was forced on). The `cuda/` sources are public c76b8c6d without
  the VRAM-resident engine: `cuda/dw_vram_engine.cu`, `cuda/test_dw_vram.cpp` and
  `cuda/agmg_internal.h` are removed, `cuda/agmg_plugin.h` loses the `fu_gpu_dw_*` C ABI,
  `cuda/agmg_plugin.cu` loses the internal bridge that only that engine used (and the two
  device-pointer refresh members, the one diagonal-refresh kernel and the external-stream hook that
  only the bridge called), and `cuda/build_plugin.sh` and `cuda/build_plugin.ps1` no longer build
  or test it. `cuda/test_c_abi.cpp` is unchanged. A plugin built from `cuda/` exports only the six
  `fu_gpu_agmg_*` entry points.
  The VRAM-resident diffusion-wave path is not in this release: not in the plugin, not bound by the
  Rust crate, and no setting enables it. A request through the retired `FAST_UNSTEADY_GPU_DW_VRAM`
  switch is refused with a message (`GpuAmgSpdSolver::analyze` errors; `vram_resident_request()`
  lets a caller ask first), never run on another path. See the known gaps.
- `fast-unsteady-2d`: `dw::amg_solver()`, `dw::gpu_amg_solver()` (feature `gpu-amg`, off by
  default) and the matching variable-pattern solver arms, with a parity test of the AMG solver
  against faer across wetting, drying and partial grids.
- `--solver amg` and `--solver gpu-amg` select them (not `--backend` or `--fv-backend`). Both are
  opt-in, experimental and capped at L2 (a run reports `unqualified` until the release grade of the
  shipped plugin file is recorded; the earlier L2 entry for `gpu-amg` came from a build that was
  never distributed), and are never the default. They run on the 2D diffusion
  wave and coupled diffusion wave engines only; every other route, SWE-ELM and every 1D route
  included, is refused with `solver.amg_route_unqualified` (exit 3, nothing written), by
  `capabilities` and by `solve`. `--solver gpu-amg` in a build without the `gpu-amg` feature is
  refused with `route.backend_unavailable`. The default solver and `--solver mkl` and `faer` are
  untouched: `capabilities` output for the 863-unit corpus is byte-identical to main.
- The `FAST_UNSTEADY_AMG_*` and `FAST_UNSTEADY_GPU_AMG_*` environment variables are read strictly
  by the CLI for the solver chosen: a value that cannot be used (unparsable text, a number out of
  range, an empty value) is refused with `solver.setting_invalid` (exit 3, nothing written, before
  the model is read) and never replaced by a default. The validated set is installed in the solver
  crates, so the report states the values the solver used.
- With `--solver amg` or `--solver gpu-amg`, a request for the VRAM-resident path
  (`FAST_UNSTEADY_GPU_DW_VRAM` set to anything but `0`, `false` or `off`, or a `--solver` value
  that names an AMG solver and that path, such as `gpu-amg-vram`) is refused with
  `solver.vram_resident_unavailable`, before the model is read. The default solver and
  `--solver mkl` and `faer` read none of these variables, so their behaviour, environment
  included, is main's; a `--solver` value that names only the VRAM path stays an unsupported
  solver, as before.
- `engine_report.solver` names the solver that ran: a `gpu-amg` run in which the GPU solved no
  system reports `amg`, and `solver_requested` names the one asked for. New `amg` and `gpu_amg`
  blocks state the settings in force and the counts: GPU solves and CPU-delegated solves, device,
  GPU iterations and time, the plugin path and size, the acceptance factor of the GPU solver (a
  solve is accepted when its squared residual is within 1.05 times the squared tolerance, a
  residual up to 1.0247 times the tolerance) and `"vram_resident_path": "absent"`. A `gpu-amg` run
  with some or all solves on the CPU says so on stderr.
- The accuracy tier of a `gpu-amg` run applies only when the GPU solved at least one system; a
  run with none reports `amg`, which has no tier entry.

### Courant stepping: assumed ladder top and output rows behind a default-off switch

- `FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1` turns on the four changes described below. They are our
  assumptions, checked against HEC-RAS 7.0.2 results. Unset, empty or `0` leaves them off, so
  default runs and capability reports are unchanged; any other value exits 2. With the switch on,
  `solve` prints a note and records `courant_accept_native` in its report.
- With the switch on, a 2D plan is refused at `capabilities` and `solve` (exit 3) if one of
  `FAST_UNSTEADY_2D_COURANT_FACE_VELOCITY`, `FAST_UNSTEADY_2D_COURANT_STEP_FROM_HOURS` or
  `FAST_UNSTEADY_2D_COURANT_LADDER_EDGES` is also 1: no test covers them together. The key is
  `switch_conflict.` followed by both variable names joined by `+`, and no opt-in waives it.

### Courant stepping: refuse bounds HEC-RAS 7.0.2 did not run (switch)

- `plan.2d_adaptive_time_step.courant_bounds` refuses a Courant-controlled 2D plan whose Min
  Courant is not below half of its Max Courant, at `capabilities` and `solve` (exit 3, nothing
  written). HEC-RAS 7.0.2 stopped such a plan at its data check and computed nothing, for a
  derived Chippewa_2D p02 with Min 5 and Max 10. Without the switch the engine does not apply this
  check.
- No opt-in waives the key, `--allow-unqualified-feature plan.2d_adaptive_time_step` included.
  Plans whose bounds pass the check are unchanged.

### Courant ladder: assumed largest step (switch)

- The Courant step controller climbs to a ladder period D = P / trunc(P / (b x 2^doublings)), with
  P the Plan Information `Base Output Interval`, instead of stopping at b x 2^doublings. D is our
  assumption. The two differ when P is not a whole multiple of b x 2^doublings: the ladder then
  allows one more doubling than the setting. For BaldEagle p18c (b = 20 s, one doubling) the
  HEC-RAS 7.0.2 run log reports a largest step of 42.857 s; without the switch the engine stops at
  21.43 s. Starting steps, halving and every step below b x 2^doublings are the same with and
  without the switch.
- A HEC-RAS 7.0.2 run that takes that rung agrees with the assumption. A derived Chippewa_2D p02
  (b = 20 s, one doubling, P = 1 min, Min Courant 5, Max Courant 11, so b x 2^doublings = 40 s and
  D = 60 s) ran in HEC-RAS 7.0.2 with 6 steps of 15 s, 5 of 30 s and then 236 of 60 s from 240 s:
  248 computation rows. The engine takes the same steps and writes the same clock bitwise; its
  result file passes L2 against the HEC-RAS result (flows within 2.4e-4 cfs) and not L1: 93 of 123
  datasets are bitwise equal, among them the computation clock and the water surface series.
- What "derived" means here, and what the run is. The plan is the stock Chippewa_2D p02 with its
  Courant controls and Base Output Interval changed to the values above. HEC-RAS 7.0.2 ran it on
  Linux, one core; it kept no pre-solve file, so the engine ran on a copy of the completed HEC-RAS
  plan file with the four root groups a pre-solve file lacks removed (Computation Block, DSS Time
  Series, Results, Unsteady Time Series). The same removal on a different plan's completed result
  matches that plan's real pre-solve file in 139 groups and datasets, with three attribute-only
  differences (dates and a file name). One plan, one mesh, one core, a short model; it is not a
  Windows run. It says nothing about steps of 0.288 s or less, which no HEC-RAS run we hold reaches.

### Courant stepping: a run-time stop at steps of 0.288 s or less (switch)

- `solve` stops a Courant run before its first step of 0.288 s or less: exit 3, `verdict`
  "failed", nothing written, the key `plan.2d_adaptive_time_step.short_step` in `refusals` and
  `error`. The row rule below is our assumption. HEC-RAS results agree with it on BaldEagleDamBrk
  p18c and stock p06 at the steps those runs take, and no HEC-RAS run we hold has a step this
  short, so the engine stops there.
  `--allow-unqualified-feature plan.2d_adaptive_time_step.short_step` runs the step instead and
  marks the run unqualified; `plan.2d_adaptive_time_step` does not. `capabilities` does not
  change: whether a run reaches such a step depends on its Courant numbers. A run whose steps all
  exceed 0.288 s does not reach the stop.
- The row test uses a predicted next step (an assumption): twice the step when one more
  low-Courant step would complete the count to double and a larger step exists, else the step
  itself. It changes no row of a run whose steps exceed 0.288 s.

### Courant stepping: assumed adaptive output rows (switch)

- `DSS Adaptive Hydrograph Output` and `DSS Profile Output` follow our row rule (an assumption,
  which matches HEC-RAS 7.0.2 row for row on BaldEagleDamBrk p18c, 6,913 rows, and stock p06,
  7,528 rows): after every step, a row at or past each instant, and the last row before it when
  3a ≤ 2 dt + 0.072 s and a < dt − 0.072 s, with a the time to the instant and dt the step just
  taken. The engine evaluates the test in double-precision hours.
- **What the default rule (switch off) gets wrong.** It leaves out a row of the HEC-RAS result
  without a warning (exit 0, run admitted) in three cases:
  - after a halving, when the next instant falls on the end of the halved step or past it, within
    two thirds of the step just taken (stock BaldEagle p06 at 39,280 s: 7,527 rows instead of
    7,528);
  - after a halving, when the next instant falls inside the halved step within 6.12 s of its end;
  - at a constant step shorter than about 18.4 s, for an instant more than 7.2 s past the step
    start and within 6.12 s of its end.

  It also writes an extra row after a doubling, and at a constant step longer than about 18.4 s,
  for an instant past two thirds of the step just taken. Every case needs a hydrograph or profile
  instant off the step grid.

  Plans admitted by default can reach these cases: HEC-RAS 7.0, 2D only, one area, diffusion
  wave, no structures or storage areas. The credited Chippewa runs do not. The row rule affects
  only the adaptive and profile blocks; the fixed `DSS Hydrograph Output` rows, `Base Output` and
  the summaries are not affected by it.

### `strip-results` skips the groups a native run writes

- `strip-results` drops `Computation Block`, `DSS Time Series` and `Unsteady Time Series` as well as
  `Results`, and skips all four without reading them. The one-core Wine natives write
  `DSS Time Series/Time` with two deflate filters, which the image reader refuses, so on those files
  the command stopped with `DSS Time Series/Time: unsupported filter pipeline (filter 1, client data
  [1])`. The stripped file keeps the root attributes, `Event Conditions`, `Geometry` and
  `Plan Data`. A file that had readable datasets in the three newly dropped groups used to copy them
  into the output and no longer does. The engine reads none of the four groups from a plan HDF
  (every use in the source is under `Results/`), so what `solve` reads from a stripped file does not
  change. A new test writes a file with the natives' pipeline and strips it through the command.

### 2D curve-number infiltration: 7.0.2 rounding forms, behind a default-off switch

- `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` takes five alternative rounding forms, which are our own
  assumptions: S = (1 / CN) x (1000 / 12) + (-10 / 12) with two assumed binary64 constants; the minimum rate
  times binary64 1/43200; the SCS denominator (Pcum - Ia) + S; the pervious fraction
  PI x (-0.01) + 1; the reported infiltration depth (depth x 12) x f. It is off by default, and with
  it off the arithmetic, the output and the capability report are unchanged. A value other than
  `0`, `1` or empty is refused (exit 2). A run with it on prints a note on stderr; every solve
  receipt records it as `cn_rounding_native`.
- The forms of S and of the SCS denominator move last bits of the hydraulics of curve-number plans.
  They are consistent with HEC-RAS 7.0.2 results, but the results do not single out their exact
  form: with either, Maximum Face Velocity of the curve-number case `c30` with Courant stepping
  becomes bitwise against its native and no dataset is lost on any native held, and another form of
  S does the same.
- The other three forms are assumptions: they give the same bits as the default forms on every
  native held. The 863-unit A/B and the native grades of every changed unit are in the retained
  comparison receipt.

### 2D curve-number infiltration with Courant stepping (engine, held)

- The loss state already advanced once per accepted step. The engine never repeats a Courant
  step (an assumption, consistent with the stored 7.0.2 results, whose time rows show no rejected
  step), so no rollback is needed. With the switch above on, the Courant result tree writes
  `Cell Cumulative Infiltration Depth` and `Cell Cumulative Excess Depth` at the base output rows,
  as the fixed-step tree does.
- New switch `route::admitted::RAIN_COURANT_CURVE_NUMBER`, **off**: a curve-number layer with
  Courant stepping stays refused (`geometry.2d_infiltration`) until a native reference is L2 or
  better. Default admission is unchanged.
- With the switch above on, that refusal is tagged `geometry.2d_infiltration.courant` when Courant
  stepping is the plan's only infiltration issue, so the gate measures the form without admitting a
  dry, multi-area, coupled or non-diffusion-wave plan.
- New switch `route::admitted::RAIN_COURANT_CURVE_NUMBER_RESET`, **off**: a run as long as the
  layer's `SCS Initial Loss Reset Time` or longer stays refused with `geometry.2d_infiltration`
  (gated) even after the curve-number switch opens, until an engine run is graded across a reset
  against the stock BaldEagleCrkMulti2D p06 native.
- New switch `route::admitted::RAIN_COURANT_PERCENT_IMPERVIOUS`, **off**: with the switch above on,
  a qualified percent-impervious layer under Courant stepping is refused with
  `geometry.2d_percent_impervious`, tagged `geometry.2d_percent_impervious.courant`.
- The solve report names `RAIN_COURANT_CURVE_NUMBER` as the qualified-form provenance only when
  that switch is on and the precheck leaves no infiltration refusal; a gate-admitted run has none.

### `capabilities` and `solve` under the experimental opt-ins (tests only)

- A new data-bound case in `capabilities_match_solve` runs both commands with the rule-set opt-in
  and the four experimental `--allow-unqualified-feature` keys on the bundles listed in
  `FAST_UNSTEADY_OPT_IN_BUNDLES`, and requires one verdict (and, for a refusal, one set of keys). It
  is the check that an opt-in does not admit a plan `solve` then rejects. The one data-bound CLI
  test that was not `#[ignore]` (`same_mesh_experimental_cli_marks_the_opt_in_and_refuses_by_default`,
  built with `mkl-link`) is now `#[ignore]` with its two variables named, so that it no longer
  passes silently when its data is missing. No library or CLI
  behaviour changes.

### Courant stepping refuses same-mesh connections

- The Courant (adaptive time step) loop for 2D-only plans now refuses a plan with a same-mesh
  connection, as it already refused two-mesh connections and the storage-area pool. Before, a
  plan admitted with `--allow-unqualified-feature plan.2d_adaptive_time_step` and
  `geometry.same_mesh_experimental` (BaldEagle p06's Sayers Dam form) ran its gates inside the
  area step but wrote no connection series. It now stops before the first step and names the
  connections it found.
- The 2D route asks the same question before it counts areas, so `capabilities` and `solve` now
  both refuse a Courant plan with a two-mesh, same-mesh or storage-area connection under
  `route.model_rejected`, with the loop's text, and write nothing. Default capability results
  do not change: the route precheck already refuses Courant stepping with structures.

### CLI integration tests: binary path and skipped data cases (tests only)

- The CLI integration tests run the binary named by `FAST_UNSTEADY_BIN` when it is set and the path
  Cargo compiled in otherwise, so a test executable built by CI can run on another host away from
  its build folder. The new `cli_binary_path` test says so when the binary cannot be found.
- A data-bound CLI test whose input variable is unset prints `skipping <what>: set <VARIABLE>` on
  stderr and returns, where it used to panic. A returning test passes, so a run that has to prove
  data was exercised uses `--nocapture` and counts those lines as skipped. No library or CLI
  behaviour changes.

### Admission scaffolding (no behaviour change)

- New module `fast_unsteady_2d::route::admission` holds the mechanisms the p06/p17 release slots
  share, with every switch off. `Gate` is an opt-in that waives only a refusal tagged with it
  (`Refusal::gate`), on 2D-only plans and, for the coupled gates, on plans with 1D reaches.
  `--allow-unqualified-feature` now also accepts `geometry.coupled_bridges`,
  `geometry.direct_1d_2d_interface`, `geometry.2d_infiltration.courant` and
  `geometry.2d_percent_impervious.courant`. A gate changes nothing until the pull request that
  tags a refusal with it and builds its route; the direct-interface gate selects the direct
  route, which is built in the "Direct 1D/2D interface route" block below.
- The single "with structures" and "with more than one 2D flow area" conditions of the rain and
  Courant scope are now lookups in a switch matrix (`admission::structures`), one `false`
  constant per structure form and feature combination. Reports are byte-identical to before.
- `Engine::DirectCoupledDiffusionWave` (`1d_2d_direct_diffusion_wave`) is declared and not built.
  `route::build_with(bundle, &BuildOptions)` replaces `build_with_breach` as the build entry
  (which stays as a wrapper); the coupled route builder moved to `route/coupled.rs` unchanged.
  `Route::counts` records what a route represents by structure kind. `admission::solver_refusal`
  is the one hook that refuses a solver backend for an engine; it is called by `solve` and by
  the dispatcher and refuses nothing yet.

### 1D inline gates: free-flow broad-crested sluice (Q-019)

- A prescribed Method 0 sluice gate on a broad-crested spillway with Head Reference 0 is admitted
  as a new `SluiceBroad` gate mode. Free flow is `Cs * sqrt(2 g) * width * opening * sqrt(head)`
  with the head measured from the gate invert, and the steady initialization brackets the
  headwater from the gate invert. BaldEagle p01 and ContExp p01, p03 and p04 no longer refuse
  under `geometry.inline_structure` for this gate; BaldEagle p01 refuses under the crossing key
  below, ContExp p04 under `geometry.xs_minor_loss`.
- Only free flow is qualified. A closed gate, a head below 1.25 openings or a tailwater fraction
  of 0.67 or more ends the solve with the typed `structure.gate_regime_unqualified` refusal
  (phase P2, a run-time stop; earlier text of this change called it `engine.structure_flow`,
  which now covers only a structure that cannot be assembled without a recorded gate test); the
  sill, blend and submerged equations are not implemented for this form. Every other inline
  refusal keeps its text.
- The `structure.gate_regime_unqualified` detail names the structure, the gate, the free-flow
  test the state failed, the opening, headwater and tailwater, and the step and simulation hour,
  for example "inline structure ..., gate ...: the head is below 1.25 gate openings (...)
  (opening 4 ft, headwater 593 ft, tailwater 589 ft); ... (step 12 of 480, simulation hour
  3.0000)". The abort detail keeps its format. A trial state of the Newton iteration outside the
  qualified regime also ends the solve, so a plan whose accepted states are all free flow can be
  refused (a false refusal, never a wrong result); `docs/known-gaps.md` says so.
- Evidence: the four retained native results use this gate for every row and never leave free
  flow (Linux census run). ContExp p01 and p03 differ from the Windows natives by at most
  0.0027 ft in stage and 3.4e-4 relative in flow on the Linux build; ContExp p04 is refused under
  `geometry.xs_minor_loss`. `docs/known-gaps.md` states the residuals and that the native
  initial-condition termination chain is not reproduced.
- Accuracy tier: a plan with this gate reports the supported feature
  `geometry.inline_gate_sluice_broad`, which is in `L2_CAPPED_FEATURES`. A Windows solve reports
  `accuracy_tier` `L2` and names the feature in `engine_report.accuracy_tier_cap`, not `L1`.
  Lifting the cap needs the Windows CI L1 result.
- Windows L1 gate (dispatch only, `q019-l1` job and `harness/q019-l1.ps1`; design note
  `docs/q019-l1-gate.md`): builds the release binary, checks the Intel libm path and SHA-256
  against the manifest pin first, reads the case inputs in place from a network share (or from a
  manifest-pinned tarball when the share is unreadable), re-checks every file's SHA-256 and grades
  each candidate against its retained Windows native. It runs on the Windows qualification
  runners' labels, never starts a HEC executable, and never commits or uploads model data.

### 1D river crossings: a state in the gap of the rating table ends the solve

- A bridge or culvert whose accepted state (each step, and the initial condition) has a tailwater
  below the lowest submerged curve of its preprocessor family and more than 0.1 ft above the
  free-flow headwater now ends the solve with `structure.bridge_family_gap_state` (phase P2; the
  detail names the river, reach and RS, the time step or IC, the tailwater (TW), the free-flow
  headwater (HW) and the first submerged curve's TW, and says no result is produced; a unit test
  pins the full text). The table has no entry for that state and the
  free-flow curve is not the control; native HEC-RAS 7.0.2 holds the headwater within 0.06 ft of
  the tailwater there, and the engine's free-flow row put it 1.0 to 1.1 ft below.
- Evidence: BaldEagle p01 RS 23828 is in the gap in 15 of 150 native rows (1.12 ft residual
  before this change, Linux census run). Over every accepted step and the initial condition
  of the 13 L1 bridge plans (Linux margin run), the Rio Grande de Manati RS 9.1 states below
  the lowest curve keep the free-flow headwater at least 4.08 ft above the tailwater, 4.18 ft
  short of the 0.1 ft trigger; no state in those plans reaches it, so they are unchanged.
  `capabilities` still reports the plan as supported, because the state is known only at solve
  time.

### 1D theta range guard (finite difference)

- `1D Theta` on the finite-difference route is admitted from 0.6 to 1 and refused outside it as
  `plan.theta` (unmeasured). Before, any value was admitted by `capabilities` without a range
  check, and the model read refused only values outside (0, 1] as an invalid bundle, so the two
  commands could disagree. L1 evidence against HEC-RAS 7.0.2 exists at 1 and at 0.6
  (Ungaged_area p03); a value strictly between is admitted as interpolated, not measured, and
  the feature detail says so. Float32-stored values within 1e-6 of 0.6 or 1 count as that end.
  Finite volume is unchanged: any value other than 1 is refused.
- `1D Theta Warmup` gets the same range under the new key `plan.theta_warmup`. The value is
  read, but a 1D-only finite-difference warm-up steps with `1D Theta`. The L1 evidence against
  HEC-RAS 7.0.2 is at warm-up theta 0.8 (Ungaged_area p03, ledger row 74, graded input
  u9e762e612600, one warm-up step); other admitted values are interpolated, and the feature
  detail says so. Finite volume refuses any value other than 1 because its solver does not read
  it.
- A finite-difference plan with more than one warm-up step and a warm-up theta different from
  `1D Theta` (including the default warm-up theta 1 against a lower `1D Theta`) is refused as
  `plan.theta_warmup`: "multi-step warm-up with warm-up theta ≠ 1D Theta: engine warm-up uses
  1D Theta; unmeasured", followed by the two values and the step count. Only one warm-up step at
  a different warm-up theta is measured. One step, or equal values, stays admitted. Lifting the
  refusal needs a derived native run with 3 warm-up steps at warm-up theta 0.8 and `1D Theta`
  0.6.
- `capabilities` and the finite-difference model read share one check
  (`fast_unsteady_bundle::theta`) and give the same key and detail. A not-finite theta is now
  refused by both; before, `capabilities` admitted it.
- In the retained 863-unit capability corpus no theta or warm-up theta is outside 0.6 to 1. Two
  units change admission, both under the multi-step rule: the JunctionHydraulics p04 theta
  variants at `1D Theta` 0.8 and warm-up theta 0.9 over 3 warm-up steps, which were admitted and
  are now refused. Neither is a credited ledger row's graded input.

### Guards for sidecar-only plan inputs

- The capability report reads the boundary sidecar for three plan inputs the plan HDF does not
  show, and refuses each by key instead of solving an ordinary run: `plan.auto_calibration`
  (Manning's n auto-calibration), `plan.flow_roughness_factors` (plan-level factor tables other
  than all 1.0, seasonal tables, or an unreadable block) and `bc.forced_stage_internal`
  (`IBCTYP` 10 internal boundaries). An unreadable sidecar refuses as
  `input.boundary_sidecar_unreadable`. Plans with none of these inputs report as before. See
  [known gaps](docs/known-gaps.md).

### 2D plans: nothing requested is dropped silently

- `plan.hdf_output_flag` refuses a 2D plan (diffusion wave and SWE-ELM) that switches on
  `HDF Write Warmup` or `HDF Face Node Velocities`, whose extra rows and datasets the 2D result
  writer does not produce. Plans with these flags off, absent or in the forms `False`, `0` are
  unchanged; the storage-layout `HDF *` flags never refuse. `HDF Write Time Slices` stays with
  `plan.time_slicing`.
- A plan that names `HDF Additional Output Variables` (BaldEagle p06 stores five), on the
  diffusion-wave or the SWE-ELM route, is not refused. The omitted-outputs record lists the
  request as family `hdf_additional_output`, output `additional_output_variables`, source
  `plan_hdf`, so the run exits 4 instead of 0 and `<RESULT_HDF>.omitted_outputs.json` names the
  variables. `inspected.plan_hdf` appears in the record only when the attribute is present, so
  every other record is unchanged. The verdict and `accuracy_tier` do not change.
- The solve report's `engine_report` carries `accuracy_l2_only_datasets` on the standalone
  diffusion-wave route (`2d_diffusion_wave`): `Computations/Percent Active Cells` (U2D-12,
  active-grid selection) is declared L2-only, not claimed bitwise (ruling D-3, 2026-12-09). No
  refusal applies and the tier is unchanged.

### SWE-ELM: refuse Coriolis

- `plan.2d_coriolis` refuses a SWE-ELM plan whose `Plan Parameters` attribute `2D Coriolis` is
  anything other than `False`. The engine has no Coriolis term; on derived Chippewa p02 SWE-ELM
  bundles with `2D Coriolis = True` (latitude unset, and 30.0) it ran and wrote all 84 result
  datasets bitwise equal to the Coriolis-off run, and still reported `accuracy_tier` L1.
- A latitude with `2D Coriolis = False` is not refused, and the Chippewa p02 and BaldEagle p19
  SWE-ELM bundles are unchanged (both store `False` and no additional-output attribute).
  Diffusion-wave plans are not affected.
- A SWE-ELM plan that names `HDF Additional Output Variables` is reported, not refused, the same
  way as a diffusion-wave plan (previous section): family `hdf_additional_output`, source
  `plan_hdf`, exit 4.
- A wind-forced plan was already refused: the `Wind Speed` meteorology group refuses as
  `event.meteorology` at `capabilities` and `solve` (exit 3). See [known gaps](docs/known-gaps.md).

### 1D routing reaches: refuse Modified Puls routing

- `capabilities` and `solve` refuse a plan whose execution sidecar (`.x##`) carries a
  `Modified Puls Routing` section, under `geometry.routing_reach`. The stock ModPulsRoutingTes
  p03 plan (geometry g02) was admitted and ran every reach dynamically while native routed the
  Modified Puls reach (max |ΔWSE| 3.971 ft, relative flow 0.0423). Geometries without the
  section, including ModPulsRoutingTes g03 (p06), are unchanged. A section title that names
  routing, Puls or Muskingum is refused alike; only the Modified Puls title has been observed.

### 1D pumps: refuse pump-station operation rules

- `capabilities` and `solve` refuse a plan whose boundary sidecar carries pump-station
  operation rules, under `bc.operation_rules`. The pump engine switches pumps on the geometry
  `WS On` / `WS Off` elevations and evaluates no rules, so the stock "Pumping Station with
  Rules" plan was admitted and ran with pumps off while native pumped from the first output step
  (max |ΔWSE| 0.416 ft, relative flow 0.338). Plans with an empty `Rules` block, including the
  qualified Pumping Station plan, and plans whose rules use inline or lateral structures are
  unchanged.

### Capabilities: per-cell initial conditions and cross section minor loss

- `ic.2d_initial_conditions` (new): `capabilities` and `solve` refuse, with this key, an
  `Event Conditions/Unsteady/Initial Conditions` that holds a `2D Flow Areas/<area>` dataset with
  a finite per-cell value (a prior water surface or other per-cell initial condition, which no
  route applies) or any member the engine does not know (anything but the storage-area triple,
  `IC Point Elevations`/`IC Point Names` and the `2D Flow Areas` group). On a 2D plan the key also
  names the `2D Flow Areas` group with every value NaN (the form HEC-RAS writes when none is set)
  and the IC point datasets, which the 2D model read has always refused as the untyped
  `route.model_rejected`. The model-read error now carries the key as well. A 1D plan with an
  all-NaN group or IC points is unchanged. `ic.prior_ws` (`Use Prior WS` in the `.u##`) is not
  covered: the `.u##` is not staged into the bundle.
- `geometry.xs_minor_loss` (new): a plan with a non-zero cross section `Minor Loss`
  (`Geometry/Cross Sections/Attributes`; NaN means not entered and zero adds nothing) is refused
  by `capabilities` and `solve`. No engine applies it: the finite-difference and finite-volume
  assemblies and the coupled routes read only the contraction and expansion coefficients, so the
  plan solved without the loss and said nothing. The refusal sits in the generic report, so it
  covers FD 1D, FV 1D and the coupled routes. The refusal is advisory: it does not stop the FD
  model read or the 2D model build, so a plan with an inline structure and a minor loss reports
  both keys, and a coupled plan reports the minor loss alone. Implementing minor loss is a
  separate item.
- The opt-in `capabilities_match_solve` tests gain a per-cell initial-condition class and a minor
  loss class (`FAST_UNSTEADY_IC_FINITE_BUNDLES`, `FAST_UNSTEADY_IC_NAN_BUNDLES`,
  `FAST_UNSTEADY_MINOR_LOSS_BUNDLES`, `FAST_UNSTEADY_MINOR_LOSS_ZERO_BUNDLES`).

### `capabilities` reports what `solve` refuses on FD 1D plans

- `fast-unsteady capabilities` and `inspect` now read the FD 1D model that `solve` reads and
  report the refusal it raises, under the same key. BaldEagle p01 (project `BaldEagle`, not
  `BaldEagleDamBrk`) and ContExp p01, p03 and p04 were reported `supported` and then refused by
  `solve` with `geometry.inline_structure` (an inline gate method with a broad-crested spillway
  that the FD model does not represent); they now report `refused` at both commands. The same
  read reports `ic.restart_file` (planned P5) when the plan restarts from a `.rst` whose header is
  not the HEC-RAS 7.0.2 Windows format: the legacy "Version 4.1.0" restart files shipped with the
  ScienceBase Toro Negro and Rio Grande Manati models were reported `supported` and then refused
  by `solve`. A plan that `capabilities` supports is a plan `solve` accepts. The check runs only on
  FD 1D plans the bundle report did not already refuse, so it reads the model once more before the
  solve (a read, not a solve). Malformed input still ends `solve` with exit 2 and is not a
  capability verdict. Run-time refusals that depend on the solution state (for example a gate
  leaving the regime in which its equation is qualified) cannot be known before the solve and
  still end it with exit 3.
- Both commands read the model through one function,
  `dispatch::read_fd_model(bundle, ic_oracle, options)`. A refusal that an opt-in lifts, such as an
  experimental inline gate form admitted by `--allow-unqualified-feature`, belongs in that
  function, so the opt-in reaches both commands together.
- Critical-boundary time slicing on a model with storage areas, pump stations, lateral or inline
  structures, operation rules or a computed-start warm-up is refused at model build with
  `bc.critical_flow` (planned P5) when the boundary data requests a slice, so `capabilities`
  refuses what `solve` refuses. Before, `solve` raised it in the step loop at the first sliced
  step and `capabilities` supported the plan. The model build replays the step clock against the
  flow hydrograph ordinates (each node's flow taken as the hydrograph value at the previous step
  end) and the lateral hydrograph ordinates; a plan whose boundaries never exceed the threshold
  is still admitted and solves unsliced, as before. The step loop keeps its own check for a step
  whose solved node flow departs from the imposed value across the threshold.
- On an FV 1D plan `capabilities` also reports what `solve` rejects about the backend it runs, as
  `route.solve_rejected` with the detail `solve` prints: a prescribed stage hydrograph on any
  backend but the linked oneMKL one ("FV downstream stage hydrographs require the linked oneMKL
  backend", for example MixedFlow p02 with a faer-only build) and a `--solver` backend the build
  lacks. `capabilities` now takes `--solver` as `solve` does. A build with mkl-link and the default
  solver is unaffected.
- A solve that stops at run time on the abort tolerance (`engine.abort`, a stage change beyond
  `UNET DZMax Abort`) still ends with `verdict` `failed`, exit 3 and `output_written` false. The
  stdout JSON now also carries it as the single entry of `refusals` (`feature`, `detail`,
  `planned_phase`), as every refused solve does, and the detail names the step and simulation hour
  of the stop. `error` is kept. A plan that aborts is admitted by `capabilities`: nothing in its
  bundle separates it from a plan that completes (the 12-hour MixedConfluence p02 aborts while the
  4-hour MixedConfluence4h p02, whose plan, geometry and flow files differ only in the simulation
  end time, is recorded L1 in the 2026-11-30 integration handoff).
- A new opt-in test, `capabilities_match_solve`, runs both commands on the bundles listed in
  `FAST_UNSTEADY_CAPS_SOLVE_BUNDLES`, `FAST_UNSTEADY_INLINE_GATE_BUNDLES` (inline gate class) and
  `FAST_UNSTEADY_CRITICAL_FLOW_BUNDLES` (`bc.critical_flow` class) and fails when the verdicts or
  the refusal keys differ; `FAST_UNSTEADY_ABORT_BUNDLES` lists admitted plans whose solve aborts and
  checks that the stop is a keyed receipt. A failing run lists every mismatch, not the first.

### 1D restart output

- The 1D finite-difference engine writes the HEC-RAS 7.0.2 restart (`.rst`) file that a plan
  requests at a fixed time or at the end of the simulation, for a single reach between an inflow
  and a stage hydrograph without structures, storage or warm-up. Other plans keep solving and
  report a typed refusal (`restart.write_*`) in the `restart_write` block of the solve receipt. The
  layout and the refusals are in [restart-write.md](docs/restart-write.md).
- A restart the writer writes is no longer reported as an omitted output: the `restart_write`
  entries leave the omitted-output record and the restart no longer sets exit code 4. A restart
  the writer refuses, skips or withholds stays in the record with exit code 4. `capabilities` and
  `inspect` report the same plan through a `restart_write` object (`request`, `steps`, `refusal`,
  `planned_outputs`) and drop the restart entries only when the writer will write the file. The
  `restart_write` omission reason now says the file was not written, not that no writer exists.

### Restart qualification

- Add a manual restart-window harness. It writes a native checkpoint at a selected time, runs
  native and Rust from the same checkpoint, and records the typed comparison and file identities.
- Add an explicit opt-in for the observed HEC-RAS 7.0.2 Windows 2D diffusion-wave restart form.
  The opt-in requires a single unconnected area, a fixed step, theta = 1, no precipitation and no
  2D infiltration.
- The 2D restart reader refuses a checkpoint whose file name or recorded clock time disagrees
  with the plan start, so a plan that starts at the wrong time cannot replay a saved state.
  A restart window that does not end on a computation step is refused when the bundle loads,
  so `capabilities` refuses what `solve` refuses.
- A 2D restart start with an infiltration layer is refused by name (`ic.restart_file`): a HEC-RAS
  7.0.2 restart file also carries the soil state (an assumption, ungraded), and this reader
  restores none of it.
- Add an opt-in midnight restart-file name form (`--allow-unqualified-feature
  restart.write_time_name`): a write at 00:00 is named with the previous date and `2400`, as held
  HEC-RAS 6.3.1 and 6.5 restart files are named. Not confirmed for 7.0.2 (assumption).

### Encroachment guard

- `Plan Data/Encroachments` now refuses under the typed key `plan.encroachments` instead of the
  generic `plan.unknown_group`. The native `Encroachment_L_R` property-table dataset refuses under
  `geometry.encroachment_tables`, so tables preprocessed with encroachment stations cannot run
  without the plan group that explains them. No retained plan HDF other than the
  UnsteadyEncroachment p03 bundle carries either marker (2,866 retained plan HDFs checked), so no
  supported row changes.
- The 1D finite-difference, 1D finite-volume and 2D library readers refuse the same inputs, so a
  direct library caller cannot reach the solvers without the capability report. The finite-volume
  path refuses both keys whatever their support class.

### Capabilities: refuse the 1D-2D decay exponents and Extra Commands the solve never reads (Q-007)

- `capabilities` and `solve` now refuse, with a typed key, a plan whose
  `1D-2D Gate Flow Submergence Decay Exponent` is not 1.0 while a structure has a gate group
  (`plan.gate_submergence_decay_exponent`), a plan whose
  `1D-2D Weir Flow Submergence Decay Exponent` is not 1.0 while a structure is a `Connection`
  (`plan.weir_submergence_decay_exponent`; only direct-coupled lateral weirs read it), and a
  boundary sidecar whose `Extra Commands` lists any command but `SOFT_LINK`
  (`plan.extra_commands`). No retained plan changes verdict: in the 381 distinct pre-solve
  bundles the four admitted plans with an exponent of 3.0 (Chippewa_2D p02) and the two Muncie
  plans with a weir exponent of 3.0 (p03, p04) have no gate and no connection, and the one
  admitted `Extra Commands` value is `SOFT_LINK`.
- `1D-2D Water Surface Tolerance`, `Reproducibility Mode` and the `2D Implicit Solver *` keys are
  not refused. Both tolerance values (0.01 and 0.02) occur in admitted plans, `Reproducibility
  Mode` is 0 in every pre-solve bundle, and the implicit-solver keys act only on a non-PARDISO
  matrix solver, which is already refused as `plan.2d_matrix_solver`.

### Rain and Courant stepping: L2 tier report

- A solve that uses `event.2d_rainfall` or `plan.2d_adaptive_time_step` reports
  `engine_report.accuracy_tier` `L2` and names the feature in `engine_report.accuracy_tier_cap`.
  Before, default-admitted rain and Courant solves reported the diffusion-wave route's `L1`,
  which no native comparison supports for these features. Solves without them are unchanged.
- `docs/2d-rain-adaptive.md` records the D-4 native parity table, the edge cases, and the
  correction that the "12/12 L1" footer is a Rust-versus-Rust regression, not a native result.

### Omitted-output report

- A plan that requests outputs the engine does not produce is no longer a silent success. The
  engine reads the `.b##` Job Control lines `Write Restart File` and `Write DSS File`, and, when the
  plan text sits beside the plan HDF, `Write IC File*`, `Write Detailed` and `Computation Level
  Output *`. The run is not blocked and the results HDF is byte-identical to a run without the
  report. For each omitted output the CLI writes `<RESULT_HDF>.omitted_outputs.json` (schema
  `fast-unsteady-omitted-outputs/v1`), prints one stderr warning line, and exits with the new code
  **4** instead of 0. `capabilities` and `inspect` carry the same `omitted_outputs` record, and
  `capabilities` exits 4 for a supported plan with omissions. Parity covers the results HDF only. See
  [omitted outputs](docs/omitted-outputs.md).
- `Write DSS File = T` is the value in every `.b##` sidecar of the oracle mirror, so every solve of
  such a bundle now exits 4. Callers that treated any nonzero exit as failure must accept 4: the
  release-parity launcher, `stock_sweep.py`, `sciencebase_sweep.py`, `check_fv_pair.py`,
  `restart_window.py`, `regress_rain12.ps1` and `run_p0_exit_gate.ps1` are updated.

### 2D mesh-authoring groups admitted beside a built mesh

- `capabilities` classifies the `2D Flow Area Break Lines` and `2D Flow Area Refinement Regions`
  geometry groups at the bundle level. They are mesh-generation inputs; the solver reads the
  stored mesh. An empty or populated group is admitted as `geometry.2d_mesh_authoring` when every
  2D flow area carries its built-mesh datasets, and no longer depends on whether the route builds.
  A bundle that has the group but no built mesh is refused as
  `geometry.2d_mesh_authoring_unbuilt`.
- Evidence: four derived variants of the Bald Eagle p18 bundle (groups removed, emptied,
  refinement regions added, break-line coordinates perturbed) solve bitwise-equal to the
  unmodified bundle (L1, 202/202 checked datasets).
- `IC Points` remain refused by default; they change results. The 2D ineffective-area layer
  (`Ineffective Flow Areas`) is admitted and not read by the solver.

### Capabilities: refuse plan keys the solve never reads (Q-006 audit)

- `capabilities` and `solve` now refuse, with a typed key, a plan whose setting the engine does
  not read and cannot honour: `plan.time_slicing` (`1D-2D Maximum Number of Time Slices` other
  than 20, `1D-2D Minimum Time Step for Slicing(hours)` other than 0, `HDF Write Time Slices`
  true, or the `.b##` `Time Slicing Parameters` flag set), `plan.2d_ws_convergence_tolerance`
  (a non-zero `2D WS Max`, `RMS` or `Stalling Tolerance`), `plan.friction_slope_method_br`
  (anything but `Average Conveyance`), and the unread `.b##` sections `bc.old_river_diversion`,
  `bc.ground_water_interflow` and `bc.stage_flow_ungaged` when not at their default. Every one
  of these carries its default in all 654 distinct plan configurations and 169 distinct `.b##`
  sidecars of the retained corpus, so no retained plan changes verdict. Critical-boundary
  time slicing is unchanged.

### Parity harness: argmin-threshold rule

- At L2, `harness/compare.py` grades a 2D `Computations/Min Water Surface` or
  `Max Water Surface` row by membership when it fails the 0.01 ft test and its selected cell
  differs between the files. See [the argmin-threshold rule](docs/argmin-threshold-rule.md).
  The report lists every graded row, and the verdict reads
  `L2 (argmin-threshold rule: N rows)`. The `verdict` field in `report.json` stays `L1`, `L2` or
  `not at parity`; the new `verdict_detail` field carries the annotated text. L1 is unchanged.

### 2D reader: direct reach end and breach

- The 2D reader refuses a request for both the direct reach-end path and the opt-in breach
  route before reading the bundle. No current caller requests both; each route is qualified
  on its own.
- The 2D bridge trial is refused in combination with either of those routes, for the same
  reason.

### Coupled 1D and multiple 2D areas

- Report a dedicated refusal for the fixed-step FD and three-area DW topology in
  BaldEagle p13. The mixed solver remains guarded pending exchange and results
  qualification.

### FD inline gates

- Add a library qualification reader for prescribed broad-crested sluices with opening-centerline
  head. The CLI refuses this form with `geometry.inline_structure`.
- The BaldEagle p18 DW fixture is L1 against the Windows HEC-RAS 7.0.2 frozen-geometry capture.

### Direct-coupled FD qualification

- The opt-in FD component reader binds active storage rows and their named initial levels in a
  single reach fed by a 2D area. It starts unauthored pools at their minimum elevation, binds
  existing rated bridges together with river-to-storage laterals, and reads the plan's
  weir-flow submergence decay exponent. A caller supplies the head discharge at each FD step.
  The regular CLI continues to refuse direct reach-end coupling.
- A coupled driver can restore the accepted river, storage, rated-crossing, and lateral
  state before retrying a trial. Discarded trials still count in the iteration diagnostics.
- The direct DW/FD exchange sums the mapped face discharges in binary64 and rounds once to
  binary32 for FD feedback. Its DW step, step record and direct outlet tally use the nominal
  computation interval; the binary32 FD clock applies only inside the FD solve and ledger.

### Direct reach-end coupling preparation

- Diffusion-wave face forcing can apply an internal stage to mapped perimeter faces, including
  during area warmup. Existing routes leave this input unset. It produces no external boundary
  series or volume tally.

### Coupled plans

- Direct finite-difference reach attachments to 2D flow areas report
  `geometry.direct_1d_2d_interface` with the reach end, area, and compiled face-map status.

### 2D calibration-region output

- The fixed-step 2D-only diffusion-wave model can write all 20 `Calibration Regions` datasets
  for plans without connections. See [calibration-region accounting](docs/calibration-regions.md)
  for the perimeter flow, storage and water-surface calculations. CLI admission remains guarded
  by `geometry.calibration_region_output`. The coupled dry-mesh writer shares the HDF layout code.
- A 292k-cell watershed with calibration regions (0–24 h) matches one-core HEC-RAS 7.0.2 bitwise on all 20 region datasets,
  with matching shapes and attributes. The other HDF objects match the main-build comparison
  after masking the volatile wall-time line in the compute messages.

### 2D bridge geometry

- Decode mode-32 bridge topology and rating curves and apply bridge drag in an opt-in DW trial.
  The production route refuses mode-32 bridge solves pending hydraulic qualification.
- The bridge trial runs the combined 1D-2D warm-up after the area warm-up, seeds bridge deck
  cells in the active grid, and writes native-layout `2D Bridges` series with their hard links.

### 2D percent impervious beside curve-number infiltration
- A 2D area's percent-impervious layer (`Geometry/2D Flow Areas/<area>/Percent Impervious`,
  exactly its three native members) is admitted beside a qualified SCS curve-number layer, in the
  curve-number plan context. Native 7.0.2 rules: pervious fraction f = 1 - PI/100 (PI >= 0), the
  curve-number loss runs on the gross rain where f > 0, the surface excess is
  max(r - f x infiltration rate, +0), and `Cell Cumulative Infiltration Depth` is binary32 of
  (f x 12) x depth. With f = 1 every product is exact, so curve-number plans without the layer are
  unchanged.
- Basis: two disclosed derivations of the Chippewa_2D curve-number fixture against HEC-RAS 7.0.2
  at one core: L2, 68/87 and 69/87, with water surface, flow, infiltration and precipitation
  bitwise and the excess bitwise or within 9.76e-18 in. BaldEagleCrkMulti2D g09 (p03, p06) has
  exactly this form.
- Deficit and constant: the engine carries the 7.0.2 rules (as assumptions), but the layer
  stays refused (`geometry.2d_infiltration_deficit_constant`) until native references qualify
  it. Percent impervious beside it keeps `geometry.2d_percent_impervious`.
- Like curve-number infiltration, this runs only where gridded rainfall runs
  (`event.2d_rainfall` is still opt-in).

### Review fixes (no qualified result changes)

- The routed-model cache (`route.rs`) is keyed by the open bundle instance instead of its path,
  so a different bundle written to the same path is never solved with a stale model.
- Record the ND-1 face Courant correction in the solve report and the HDF
  `Fast Unsteady Corrections` attribute only when the run applies it. Fixed-step runs omit the
  attribute when `--correct-face-courant-record` has no effect.
- Prototype Courant driver (`RunOptions::courant`, not used by the CLI or route): a halved retry
  restarts the gridded-rain interpolation from the accepted step instead of the rejected trial.
- The 1D engine (`fd1d::Model`) refuses bundles outside the 7.0 rule set when called directly
  (the CLI already refused them).
- The geometry-level `Geometry/Infiltration` group refusal (unchanged) is documented with its
  reason in [2d-infiltration.md](docs/2d-infiltration.md) and `docs/known-gaps.md`.
- faer `configure()` now applies the small right-hand-side fast-path option.
- Corrected the documented SPD cache capacity to 4096.

### Breach admission

- Admit phantom and inactive breach records using the bundle geometry and the
  native boundary sidecar. Capability and solve reports identify each ignored
  record. Active or unresolved breach data still cause a default refusal.
- Add a diagnostic-only opt-in for one user-entered piping breach on a
  fixed-step 7.0 diffusion-wave storage-to-2D connection. Write the breach
  series on the three native output clocks. See [2D breach routing](docs/2d-breach.md).
- Include positive net pool release in the plan volume error percentage on the
  guarded breach route.

### Private CI

- Pull requests run formatting, lint, unit tests, solver checks, and smoke tests on one CLB Linux
  runner using a cached CI profile. Full Windows and Linux release qualification runs on main
  and on manual dispatch. Native model fixtures remain in the release-parity harness.

### 2D rainfall and Courant stepping: default admission in the qualified form (HEC-RAS 7.0.2)

- Gridded rainfall (`event.2d_rainfall`) and Courant-controlled stepping
  (`plan.2d_adaptive_time_step`) are admitted by default inside one qualified form: the HEC-RAS
  7.0 rule set, a 2D-only diffusion-wave plan with one 2D flow area, no structures and no storage
  areas (`route::QUALIFIED_FORM`). The capability report marks them `supported` and names the
  form. Outside it they stay refused with the same keys, and the detail names the first property
  outside the form (for example `with structures` or `outside the HEC-RAS 7.0 rule set`).
- Admission is switched per form in `route::admitted`: rain alone (fixed step), Courant stepping
  alone, rain with Courant stepping, and rain with a qualified curve-number layer. Each switch can
  be turned off on its own; a form whose switch is off is refused with a detail naming the form.
- `--allow-unqualified-feature` still admits either key outside the qualified form for
  qualification runs, unchanged.
- Evidence: the public Chippewa_2D example (HEC-RAS 7.0.2, docs/2d-rain-adaptive.md). Courant
  stepping without rain is L2 122/123 (one float32 ulp in one face of the summary `Maximum Face
  Courant`); fixed-step rain and rain with Courant stepping are L2 with every water-surface and
  flow series bitwise. Default-admitted runs are bitwise to the opted-in runs.
- Per-cell gridded rain uses native's four-lane stencil sum, `(lane0 + lane2) + (lane1 + lane3)`,
  instead of a sequential sum (#21). `Cell Cumulative Excess Depth` is now bitwise on the three
  curve-number fixtures, and `cn_clamp_m2` is whole-file L1 (87/87; the reset fixtures 69/87 and
  71/87, up from 68 and 70). The Chippewa rain and Courant levels and the control are unchanged.
- Scope caveat: default admission follows the HEC-example policy (Chippewa_2D). Admission of
  large regional plans rests on that evidence until the large-watershed coverage comparison
  (Linux HEC-RAS 7.0.2, L2) is in; see [docs/known-gaps.md](docs/known-gaps.md).
- The 2D solve report names a default admission through the form under `qualified_form`: the
  `route::admitted` switch, the HEC-RAS 7.0 rule set, the form and its evidence ("Chippewa_2D
  p02, L2"). `null` otherwise. Report only; the HDF output is unchanged.

### 2D curve-number infiltration: admission basis
- [docs/2d-infiltration.md](docs/2d-infiltration.md) records the HEC-example basis for default-on
  admission (no engine change). BaldEagleCrkMulti2D g09 is the only HEC example with 2D
  infiltration; p06 stays refused after its breach is removed (same-mesh dam, percent impervious,
  calibration-region output, Courant stepping), so the basis is the disclosed Chippewa_2D p02
  derivation, re-run with unchanged counts.
- The remaining `Cell Cumulative Excess Depth` residue (issue #21) followed four or five cells,
  whatever their parameters, so it came from the per-cell gridded rain rate; the four-lane rain
  stencil sum (below) closes it. Curve-number infiltration is default-on with rainfall in the
  qualified form (approved 2026-12-06).

### Documentation
- `docs/known-gaps.md`: the `ruleset.hecras_6_6` row now agrees with `docs/rulesets.md` (6.6 diffusion
  wave is qualified and admitted by default; 6.6 SWE-ELM only in the HEC-RAS 6.6 build).
- `docs/libm.md`: corrected the example `libmmd.dll` path.

### Same-mesh 2D connections: experimental opt-in (design C, gate C2)

The diffusion-wave engine offers experimental routing for this same-mesh SA/2D connection form:
- routing type 1;
- ogee or broad-crested crest with `Use 2D for Overflow`;
- at most one sluice gate group; no culverts or breach;
- a 2D-only diffusion-wave plan under the HEC-RAS 7.0 rule set.

Derived BaldEagle p03 **fails L2** against one-core HEC-RAS 7.0.2 (0.042 ft > 0.01 ft; 1.457% > 0.1%). With oneMKL, the maximum
water-surface difference is 0.0424 ft. The row-0 upstream inflow differs by 1,000 cfs (1.457%).
The default refusal key is `geometry.same_mesh_experimental`.
`--allow-unqualified-feature geometry.same_mesh_experimental` admits the experimental route.
The capabilities and solve JSON and the HDF unsteady summary record use of the opt-in.

Every other same-mesh connection keeps its `geometry.same_mesh_connection` refusal, and opting in
does not admit it. A plan under the 6.6 rule set is refused with
`rule set hecras_6_6 (HEC-RAS 7.0 only)`. See
[docs/same-mesh-connections.md](docs/same-mesh-connections.md).

- **Overflow.** The crest overflows through the connection's ordinary mesh faces. Each crest face
  uses an exact section of the crest profile at the current stage (area and wetted perimeter at the
  water surface, vertical steps included, `R = A/P`), with the face table's first-row Manning's n.
  Linear interpolation between sparse table knots had put face velocities off by up to 2.1x.
- **Gate group.** Each opening transfers flow between its headwater and tailwater cells with the
  native regimes: weir `Cw W h^1.5` up to the opening, sluice `sqrt(2g) Cs W B sqrt(h)` from
  1.25 openings, a linear transition between, and no flow when the tailwater submerges the opening.
  The transfer is Newton-coupled: every solve after the first re-evaluates it at the current
  iterate and adds `dt dQ/dH` to the headwater diagonal.
- **Warm-up and wetting.** The connection's headwater and tailwater cells seed the
  diffusion-wave active grid at level 0, like wet cells (five hops; boundary-condition cells start
  one hop out), and the area takes the connection warm-up steps. With this seeding, `Percent Active
  Cells` matches native on 403 of 433 rows; the other 30 are steps where native reports the local
  grid of an extra outer iteration at the gate (see Parity).
- **Outputs.** `2D Flow Areas/<area>/2D Hyd Conn/<name>` and the DSS-path block
  `SA 2D Area Conn/<area> <name>` in the native layout without `Weir Variables`: total, weir and
  gate flow, headwater and tailwater stages, gate area and submergence, and the segment flows and
  stages.
- **Parity.** On the derived BaldEagle p03 (no breach, calibration region removed; its own HEC-RAS
  7.0.2 reference), both backends miss the L2 limits for water surface and the row-0 upstream
  inflow sample. The first water-surface difference is row 0 (end of warm-up), cell
  13372, 0.0084 ft. Whole-file maxima: water surface 0.043 ft, face velocity 0.22 ft/s, both near
  the gate transition; rows after 228 agree within one float32 ulp. Inner iteration counts equal
  native on 8552 of 8641 steps. While the gate is in the weir regime with a nearly dry headwater
  cell, native takes three outer iterations per step and evaluates the gate one outer iterate
  behind the final stage; the engine converges in one, which accounts for the first difference.
  The connection geometry datasets are bitwise; gate and segment flows are within 0.8 cfs and
  stages within 0.02 ft. faer is at the same level (same first difference and water surface
  maximum; 121 rows bitwise against oneMKL). L1 is open. See
  [docs/known-gaps.md](docs/known-gaps.md).
- Two-mesh connections, the storage-area connection and every plan without a same-mesh connection
  are unchanged (release-parity matrix bitwise against 0.1.1-exp).

### Release-parity tree compare
- `harness/tree_compare.py` (now in the repository, with tests in `harness/test_tree_compare.py`)
  compares the compute-message text dataset as decoded text, with storage padding stripped and the
  `Engine wall time (s):` line masked. A wall time that gains a digit widens the fixed-length string;
  that alone no longer reports `DIFFERS`. Every other dataset, attribute and message line is still
  compared bitwise.

### 2D SCS curve-number infiltration (HEC-RAS 7.0.2)

- An SCS curve-number infiltration layer is admitted on a 2D-only diffusion-wave plan with one 2D
  area, a fixed step and gridded rainfall. The layer must hold exactly the native per-cell
  datasets and the single `SCS Initial Loss Reset Time` property. They run by default
  with gridded rainfall in its qualified form (see the default-admission entry above).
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
  differed by at most two roundings of the rain rate times the step (1.95e-17 in), and only where
  native excess is zero; the four-lane rain stencil sum (#21) makes it bitwise.

### Same-mesh 2D connections: layout reader (design C, gate C1)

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

### Same-mesh 2D connections: typed refusal (design C, gate C0)

SA/2D connections whose two sides are the same 2D flow area are now refused in the 2D route
precheck, before any model is built, with the stable key `geometry.same_mesh_connection` and one
detail per connection. Before, they reached the model reader and were refused as
`route.model_rejected`. The detail lists every property outside the qualified form:

- routing type 1 (`Weir/Gate/Culverts`) with no rating-curve family;
- overflow through the 2D equations (`Use 2D for Overflow`), broad-crested or ogee crest;
- at most one conventional sluice gate group;
- no culverts, breach, override HW/TW connectivity or velocity transfer into 2D;
- a 2D-only diffusion-wave plan.

A connection in that form is still refused, as pending admission at gate C2. Two-mesh connections
and the storage-area connection are unchanged. No result changes.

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
- **Harness.** The release-parity matrix, its 2D fixture oracles, and the sweep, timing and FV-pair
  scripts run with the requirement. See [docs/libm.md](docs/libm.md).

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

### Performance

- The diffusion-wave step keeps each cell's storage volume and wetted area between iterations and
  steps, and evaluates the cell's volume table again only when its stage changes. Most cells keep
  their stage from one iteration to the next. Results are unchanged bit for bit;
  `FAST_UNSTEADY_2D_OFF=storage_cache` evaluates every cell on every iteration, as before.
- A local (partial-grid) diffusion-wave correction no longer copies the full mesh's matrix pattern.
- The `phase-profile` build counts table evaluations per step instead of probing every call through
  a hash map, so its timings no longer include that probe's cost.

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
  (`Section - Storage Area Connection Data`), where 6.6 writes them. Further 6.6 rules:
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

Admitted outside the qualified form only with `--allow-unqualified-feature event.2d_rainfall` or
`--allow-unqualified-feature plan.2d_adaptive_time_step`.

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
- Measurements and method: perf-review FAER.md (outside the repository).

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
