# Local time refinement for the 2D diffusion wave

**Experimental. NOT HEC-RAS parity.** This method aims to reduce time-step error relative to a
shorter-step diffusion-wave solution. It changes the hydraulic solution and can cost more than a
coarse run. Use it for numerical experiments. It carries no HEC-RAS comparison or regulatory
qualification.

## Running an experiment

The feature is off by default. Give the key explicitly to both commands. Automatic admission
never selects it.

```text
fast-unsteady capabilities plan.hdf --solver faer --allow-unqualified-feature solver.dw_local_substep
fast-unsteady solve plan.hdf --out refined.hdf --solver faer --allow-unqualified-feature solver.dw_local_substep
```

The following environment variables tune an explicitly requested run. Setting them alone
leaves the normal solver unchanged. With the key granted, `capabilities` and `solve`
reject invalid settings with exit code 2 before opening the plan.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `FAST_UNSTEADY_DW_LOCAL_TOL_FT` | 0.003 | Positive finite temporal error threshold in feet |
| `FAST_UNSTEADY_DW_LOCAL_M` | 8 | Equal pieces per refined interval, a power of two from 2 through 64 |
| `FAST_UNSTEADY_DW_LOCAL_RINGS` | 2 | Minimum number of neighboring cell rings, from 2 through 64 |
| `FAST_UNSTEADY_DW_LOCAL_MAX_FRACTION` | 0.05 | Fraction of active cells available for local refinement, greater than 0 and at most 1 |
| `FAST_UNSTEADY_DW_LOCAL_ESTIMATOR` | `stage` | Use `stage` or `hydraulic` for the temporal error test |
| `FAST_UNSTEADY_DW_LOCAL_CONVERGENCE` | `roundoff` | Choose `roundoff` or `volume` for the fine Newton solve |
| `FAST_UNSTEADY_DW_LOCAL_FULL_CLOSURE` | 1 | Use whole-mesh balance by default. Set to 0 for patch-only balance |

For example, in PowerShell, `$env:FAST_UNSTEADY_DW_LOCAL_M = '4'` selects four pieces.
The receipt records `tol_ft`, `m` (also `M`), `rings`, `max_fraction`, `estimator`, `convergence` and `full_closure`
in `engine_report.dw_local_substep`.

## Scope

Use a standalone 2D diffusion-wave plan with one flow area, theta 1 and a CPU direct
backend (faer or oneMKL). Both fixed and Courant-adaptive plan clocks are supported.
The ordinary plan eligibility checks still apply, including any separate opt-ins for rain
and losses. The plan can have rain on the mesh, SCS curve-number infiltration with or without
percent impervious, land-cover calibration regions, and external inflow, stage and
normal-depth lines. The computation uses the engine's internal feet, seconds and cubic feet.
An external line touched by a refinement joins in full. Other lines retain their
coarse discharges, volume transfers and pending stage memory.

The precheck refuses connections, storage coupling, bridges, gates, culverts, internal lines,
other infiltration methods, evapotranspiration, restart input, slab runs and state injection.
The option is incompatible with `--follow-ras-exactly`, the
drying-cell mass correction, AMG and GPU backends. Initial-condition warm-up stays on the
normal solver.

## Courant stepping

The existing controller chooses each coarse interval on the plan's tick clock. It reads
the whole-mesh Courant number **before** any local replacement and advances once per
accepted interval. A piece never advances the ladder. The estimator uses the actual
interval length in seconds, including a shortened last step. For the next comparison it
stores the rate from each cell's accepted change, using the accepted rainfall excess.

After refinement, the next whole-mesh solve starts at the combined accepted state. Its
Courant number and subsequent step times can therefore differ from a coarse-only run.
Disabled runs and runs with no marks and no convergence failure keep the original stages,
flows, timestamps and step count bit for bit. A coarse convergence failure always takes
the full-mesh safety path, even at a large marking tolerance.

## How an interval advances

1. Solve the usual implicit step from the accepted stage `z_n` to `z_star` over `dt`.
   Keep its signed face discharges. A failed coarse convergence check immediately selects a
   full-mesh retry. No failed iterate supplies a frozen border.
2. Mark a cell when `abs(new - old) * dt / 2 > tol_ft`. The first accepted interval
   establishes the old rate. Each rate uses its own interval length. With `stage`, the
   rate is `(z_end - z_start) / dt`. With `hydraulic`, it is
   `(V(z_end) - V(z_start) - excess_rain_ft3) / (plan_area_ft2 * dt)`.
   A change in rain alone can raise stage quickly in narrow, shallow cells. Subtracting
   the water added after infiltration isolates the net hydraulic transfer. With no
   marks the original converged step and its bookkeeping pass through unchanged.
3. Group face-connected marks and try clusters in decreasing order of peak error,
   breaking ties by lowest cell index. The cell budget is
   `ceil(max_fraction * active_cells)`, counting cells wet at either coarse endpoint.
   It covers the union of all selected cells, including dry buffer cells. A fully dry
   interval has zero budget. A positive budget can still be too small for one cluster.

   Grow the configured rings around the marks. A line at a mark or its direct neighbor
   joins in full, as does any line reached later by the buffer. Buffer the whole line.
   Include shared cells only once. If a cut crosses a wet/dry transition, or a cell's
   combined outward cut volume for one piece could exhaust starting storage, include
   only the outside neighbors of the offending cell. Do the same if the absolute
   exchange across its cut exceeds half its storage or its absolute flux divergence
   exceeds a quarter of storage over the interval. Repeat until safe. If the union
   would exceed the budget, discard that candidate and try the next cluster. Dropped
   cells keep their converged coarse result.
4. Start a trial at `z_n` with its own rain cursor and boundary stage memory. Re-evaluate
   rain over each piece and selected hydrographs at its end. Refresh the normals on all
   faces incident to the patch, including cut faces with exterior stages at `z_n`.
   At each attempt, seed tangential stencils with the coarse normals, including
   exterior faces that belonged to earlier patches. The default whole-mesh balance
   mode repeats sparse analysis for local solves so the solver can split components
   by their current nonzero coefficients. Patch-only balance and full retries reuse
   one analysis per attempt.
   Each interior face contributes one transfer with opposite signs. A cut face has
   no pressure coupling. Its prescribed contribution to the inside cell is
   `-sign * (Q_coarse * dt) / M`. The power-of-two division preserves the coarse transfer
   to floating-point precision. The exterior already includes the opposite transfer.
5. Keep the coarse stage outside and the coarse discharge on cut and exterior faces. Use
   the final fine stage and discharge inside, including the refined external lines. Book
   the actual volumes over all fine pieces alongside coarse exterior fluxes and rainfall excess.
   On cut faces, water-surface and shear reports retain the coarse section stage and
   gradient. A solved face whose stencil includes a cut uses the fine gradient and
   fine cell history for `Face Shear Stress`. These values expire at the next update.
   Output times and summary sampling remain on the plan clock. Peaks between saved
   steps can be missed.

### Fine convergence and conservation

Every piece checks the nonlinear storage residual again after solving, including dry cells.
Both convergence modes require a stage correction within the plan tolerance and an absolute
volume residual per cell no larger than `volume_tolerance * surface_area`. The default
`roundoff` mode also requires that residual to be at most
`32 * f64::EPSILON * max(surface_area, max(abs(stage), 1) * diagonal)`, with the
diagonal taken from the Newton matrix. The opt-in `volume` mode omits that additional
test. It can save a Newton iteration but may change stages and flows, increase the balance
error or cause a trial to fail the independent interval closure check. The coarse solver,
wetting safeguards and closure limits stay the same in both modes.

A below-bed iterate, a front reaching the cut, a failed solve or a failed interval balance
discards the entire trial. When the coarse step converged, retain it unchanged and count
all clusters in the failed trial as dropped. **Only coarse non-convergence triggers a
whole-mesh retry.** This safety solve is exempt from the local budget. It restarts from
the original state in `M` pieces and doubles that count up to four times if needed.
A failure at that limit stops the run.
No negative-volume clamp or unconverged refined interval is accepted.

By default, `FAST_UNSTEADY_DW_LOCAL_FULL_CLOSURE=1` checks the whole mesh. It adds
exterior rainfall excess to the fine total in cell order, books exterior lines and
compares net external transfers with storage change across all physical cells.
Cut fluxes cancel. Set the variable to `0` to check only the patch. This compares
the selected storage change with rainfall excess, signed external line volumes and
the net prescribed cut volume. Each trial runs just the selected check, with limit
`1e-11 * max(1 ft³, initial storage + absolute external transfers + rainfall excess + abs(net cut volume))`.
Exterior residuals and the larger storage scale can change which intervals pass.
Coarse steps retained without marks keep their original convergence and volume rules.

On refined steps, `record_refinement` in `dw.rs` reports iteration diagnostics for
the refined cells only, even with whole-mesh balance. This includes `Cell Last Iteration`,
`Outer Max Water Surface Correction`, `Outer Status` and `2D Iterations`. The scan
costs `O(N_patch)`. These diagnostics do not affect hydraulic stages, flows or volumes.

## External withdrawals

A negative ordinate on an external flow line uses the DW withdrawal limiter. Each
piece starts with the water stored in the cell plus that piece's rainfall excess.
The limit includes incoming flux through other faces, recalculated on each iteration
and using prescribed discharges on cuts. A dry cell receiving no rain gives nothing.
Physical closure uses the actual volume taken. The existing ND-2 correction setting
determines whether the volume appears as outflow or only in the balance.

## Rain, infiltration and calibration regions

Every attempt starts with the rain cursor and per-cell storm history at the beginning of
the coarse interval. Each piece routes gross rain through the same cumulative SCS
curve-number method, including the cell's abstraction ratio, minimum rate and pervious
fraction. The hydraulic source is the resulting excess. Reported precipitation remains
gross. Fine rain stencils and storm records contain only selected rows. Each row
keeps its original stencil order. The accepted rain cursor carries the column identities
needed to rebuild changed interpolation brackets on the next coarse step.

A successful trial replaces the loss record only for those cells. Exterior cells keep
their coarse record. Finer sampling can change when abstraction is satisfied or a minimum
rate binds. Summing the pieces can also differ slightly from one coarse evaluation due to
rounding. A discarded attempt commits no rain, infiltration or perimeter totals. A
whole-mesh retry starts over with the original storm history.

Reference lines integrate signed discharge over every accepted piece for `Volume Cumulative`.
The instantaneous `Flow` sample still uses the discharge at the end of the interval.
A discarded trial contributes nothing to the line volume.

Calibration regions integrate the accepted perimeter discharges over each piece, tracking
inflow and outflow separately. Cut and exterior faces retain the coarse discharge. The
existing output blocks use the combined accepted stage for storage and water-surface
statistics. The ordinary region volume-error convention still includes the effect of
rainfall excess. Use the whole-run water balance to check conservation.

## Reading the receipt

`capabilities` and `solve` record the grant under `unqualified_features_used` and explain
the departure in `known_differences`. `describe` lists the option without opening a plan.

| Field under `engine_report` | Meaning |
| --- | --- |
| `substep_steps` | Number of refined computation intervals, including full retries |
| `marked_cell_fraction_mean` | Mean fraction of physical cells marked by the error test before adding lines or rings, over all accepted intervals |
| `marked_cell_fraction_max` | Largest such fraction. Intervals without an error estimate contribute zero to these two fields |
| `dropped_clusters` | Count of raw clusters excluded by the budget or discarded after a failed local solve |
| `widened_steps` | Intervals where an admitted cluster needed targeted safety widening |
| `full_mesh_fallbacks` | Whole-mesh retries caused by coarse non-convergence. Each interval counts once |
| `substep_seconds` | Wall-clock seconds spent on trials and their commit, including rejected attempts and full retries. Excludes the coarse solve and mark selection |
| `substep_full_fallbacks` | Same count as `full_mesh_fallbacks` |
| `substep_largest_count` | Largest number of pieces in an accepted interval, zero without refinement |
| `substep_marked_cell_fraction_mean` | Mean fraction of physical cells solved again over refined intervals, counting full retries as 1 |
| `substep_marked_cell_fraction_max` | Largest such fraction |
| `substep_mass_closure_ft3` | Sum of absolute balance errors in cubic feet over accepted trials, measured on the patch or on the combined mesh when full closure is enabled |

`fraction_mean` and `fraction_max` are aliases of the buffered
`substep_marked_cell_fraction_mean` and `substep_marked_cell_fraction_max`.
A run can have marks and dropped clusters with zero refined intervals.

The `dw_local_substep` object repeats `substep_seconds` and splits that wall time into
four non-overlapping phases. Their sum is at most the total, which includes timing overhead.

| Field under `engine_report.dw_local_substep` | Work measured in seconds |
| --- | --- |
| `substep_forcing_seconds` | Rain, losses, face and boundary forcing, withdrawal limits |
| `substep_assembly_seconds` | Compact CSR construction, matrix and right-hand side assembly, residuals and corrections |
| `substep_solve_seconds` | Symbolic analysis, numerical factorization and linear solves |
| `substep_closure_copy_seconds` | Patch setup, stage and flow copies, volume accounting, closure checks and commit |

Mesh-indexed buffers are allocated on the first trial and reused. The initial coarse
solve and error estimator still cover the mesh. The piece loop visits patch cells,
incident faces, selected lines and any requested reference and region faces. Full
retries and the default whole-mesh balance check also visit the entire mesh.

## Reproducing the synthetic check

```text
cargo test --locked -p ras-commander-fast-unsteady-2d --lib substep_ -- --nocapture
```

The test builds a 30 by 24 cell sloping valley with 80 ft cells, a lower central channel,
piecewise-linear storage, uniform rain at 2 in/h and a sudden 120 ft³/s release.
The first accuracy test explicitly allows a 50% budget for this small domain. At the
first downstream cell, the maximum on common 30 s output rows was 104.71549 ft for 30 s
steps, 104.19032 ft with local refinement and 104.19000 ft for a uniform 3.75 s reference.
All seven refined intervals stayed local. On the single-thread faer run, the mean refined
fraction was 13.29% and the whole-window relative mass error was 6.54 × 10⁻¹⁴. These are
results for this synthetic case. The short-step run is a numerical reference only.

With the default 5% budget and the same 30 s coarse clock, the stage estimator
refined one interval, dropped six clusters and produced a 104.27115 ft crest.
The hydraulic estimator refined two intervals, dropped 14 clusters and produced
a 104.27890 ft crest. Neither run retried the whole mesh. Relative whole-run mass
errors were 5.68 × 10⁻¹⁴ and 4.25 × 10⁻¹⁴ respectively. The smaller budget
trades some crest accuracy for fewer local solves in this example.

The moving-front check starts from a partly wet valley at 103.9 ft with no rain.
The west boundary release wets a dry cell. Both clocks exercise local and full
retries with both balance modes. A separate one-cell
case crosses the storage curve's 2 ft break. The default roundoff test takes two
Newton updates and the volume option takes one. Both meet the interval closure limit.

The fixed and adaptive tests run the disabled solver and both estimators with a
tolerance high enough to leave every cell unmarked. They compare the output bits directly
within the same build. The adaptive test also compares stages and discharges after each
of 11 steps, including halving and doubling, along with every computation timestamp.
It repeats with per-cell curve numbers, abstraction, minimum infiltration rate and a mix
of fully pervious and partly impervious cells. Numerical results can differ in the last
bits across platforms.

At the default tolerance with the 50% test budget, both adaptive variants refined 9 of 10 intervals locally.
Relative whole-run mass error was 4.76 × 10⁻¹⁴ without infiltration and 2.92 × 10⁻¹⁴ with
infiltration. A forced balance failure checks that the coarse result and loss history
survive unchanged. A calibration-region test checks both output blocks
and the falling limb of the pulse on the two clocks.

A moving 3 by 3 patch on a wet cross-slope checks every incident face against
fresh whole-mesh forcing over four pieces at each of two positions. Both
positions previously had 48 mismatched face evaluations. The regression
requires exact agreement for conductance, implicit weight, pressure factor,
area and stage.

On one Windows faer build, four adaptive runs with whole-mesh closure matched
`02bca557` bit for bit on every accepted stage, face discharge and timestamp,
as well as closure, curve-number and calibration outputs. The runs combined
two initial conditions with two patch budgets. Starting dry, the 50% and 5%
budgets gave 9 and 1 refined intervals and 0 and 8 dropped clusters. Starting
at 103.9 ft gave 7 and 2 refined intervals and 6 and 12 dropped clusters.
A separate 4,992-cell mesh with two disconnected patches matched on all
2,392 selected stages, 4,634 interior discharges and the whole-mesh residual.
These are synthetic comparisons between solver revisions.

A separate one-second interval starts from a wet, gently sloping water surface.
Two raw clusters compete for 29 cells. The higher-error cluster takes 27 cells,
including the complete nearby line. The other line stays on the coarse clock.
With a 120 ft³/s inflow, the volume error relative to initial storage was
3.57 × 10⁻¹⁵. With a 0.76 ft³/s withdrawal it was 1.15 × 10⁻¹⁵. These values
include residuals inherited from the coarse exterior. A separate dry-cell check
requests 100 ft³/s and verifies that the line can take only the available rainfall
excess.

The cut transfers cancel independently of the coarse exterior residual. For
example, extending that wet interval to 30 s while keeping its end time fixed
gave whole-mesh relative errors of 1.74 × 10⁻¹³ and 3.63 × 10⁻¹³. Summing storage
change plus signed face volumes on the unchanged exterior accounted for those
errors to within 2 × 10⁻¹⁷ of initial storage. A local solve cannot remove an
existing exterior residual while preserving exterior stages and cut flows.
