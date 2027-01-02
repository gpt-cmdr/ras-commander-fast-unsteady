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
| `FAST_UNSTEADY_DW_LOCAL_CUT_GUARD` | `full` | Check all four cut hazards, only wetness and face openings or closings (`wet_dry`), or none (`off`) |
| `FAST_UNSTEADY_DW_LOCAL_CUT_ACTION` | `drop` | Leave a part with an unresolved fine cut hazard coarse, or finish the trial with `keep` |

For example, in PowerShell, `$env:FAST_UNSTEADY_DW_LOCAL_M = '4'` selects four pieces.
The receipt records `tol_ft`, `m` (also `M`), `rings`, `max_fraction`, `estimator`, `convergence`, `full_closure`, `cut_guard` and `cut_action`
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
The ordinary coarse retry policy runs first on both clocks. A rejected attempt
does not contribute an error estimate or advance the rate history. Each accepted
coarse piece supplies its own interval for the steps below. With refinement off or
with no cells marked, stages, discharges, timestamps and retries agree bit for bit,
even when the ordinary solver accepts a piece at its iteration limit.

## How an interval advances

1. Solve the usual implicit step from the accepted stage `z_n` to `z_star` over `dt`.
   Keep its signed face discharges after any ordinary retries.
2. Mark a cell when `abs(new - old) * dt / 2 > tol_ft`. The first accepted interval
   establishes the old rate. Each rate uses its own interval length. With `stage`, the
   rate is `(z_end - z_start) / dt`. With `hydraulic`, it is
   `(V(z_end) - V(z_start) - excess_rain_ft3) / (plan_area_ft2 * dt)`.
   A change in rain alone can raise stage quickly in narrow, shallow cells. Subtracting
   the water added after infiltration isolates the net hydraulic transfer. With no
   marks, keep the original accepted piece and its bookkeeping. If at least one
   cell is marked and the accepted coarse piece misses the stage or volume tolerance
   or reports non-convergence, refine the entire mesh. Never freeze a cut using
   that iterate. An ordinary fatal solver error still stops the run.
3. Group face-connected marks and try clusters in decreasing order of peak error,
   breaking ties by lowest cell index. The cell budget is
   `ceil(max_fraction * active_cells)`, counting cells wet at either coarse endpoint.
   It covers the union of all selected cells, including dry buffer cells. A fully dry
   interval has zero budget. A positive budget can still be too small for one cluster.

   Grow the configured rings around the marks. A line at a mark or its direct neighbor
   joins in full, as does any line reached later by the buffer. Buffer the whole line.
   Include shared cells only once. By default, widen across any cut where a cell wets or
   dries or the face opens or closes. A face opens when the higher of its two
   stages rises above the face minimum elevation. A raised ridge can therefore
   open or close even when both cells stay wet. Both checks apply even at zero flow.

   A frozen uphill transfer is unsafe when the head exceeds the plan stage
   tolerance **and** the absolute transfer exceeds 1% of the smaller starting
   cell storage. For flow from A to B, the two tests are
   `z_B - z_A > stage_tolerance` and
   `abs(Q_coarse * duration) > 0.01 * min(V_A(z_n), V_B(z_n))`.
   Reverse the head test for negative flow. Use the coarse duration during
   selection and the fine piece duration during a trial. Both compare with
   storage at the start of the coarse interval. If one cell starts dry,
   the storage threshold is zero. The volume test prevents a reversed
   numerical trickle between wet cells from rejecting a part.

   Compare both cells at the start, then both at the coarse end. Comparing
   a rising interior with a stale exterior can reverse the apparent slope.
   The diagnostic `wet_dry` setting skips both opposing-head tests throughout
   selection and fine stepping. The `off` setting also skips cell wetness and
   face opening or closing. These switches can admit an uphill transfer or a
   moving front at a frozen cut even when the volume ledger closes.

   In every mode, include the outside neighbors of a cell if
   its combined outward cut volume for one piece could exhaust its starting storage,
   its absolute cut exchange exceeds half that storage or its absolute flux divergence
   exceeds a quarter of storage. Repeat until safe. If the union exceeds the budget,
   discard that candidate and try the next cluster. Dropped cells keep their
   converged coarse result.
4. Split the admitted cells into independent parts. Cells sharing an interior
   face or belonging to the same selected external boundary line stay together.
   This includes connectivity through buffer cells and through distant segments
   of one line. Count the raw seed clusters in each part before trying it.

   Solve each part independently from `z_n` with its own boundary memory. Re-evaluate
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
   After **every** fine piece `k = 1..M`, repeat the enabled checks. Compare
   the solved interior stage with the exterior stage at the same time,
   `z_n + (k / M) * (z_coarse - z_n)`, using the exact coarse endpoint at
   `k = M`. This interpolation is only for the guard. The exterior forcing
   stencil stays at `z_n` and the prescribed transfer stays fixed.

   On the first hazard, collect the outside cells of **all** offending faces.
   Complete newly touched external lines and follow newly exposed unsafe cuts
   across as many rings as needed. Retry that part once from `z_n` only if the
   union of accepted, active and pending cells fits the budget. Additions must
   avoid blocked cells and cannot overlap or share a face with another part.
   An infeasible expansion leaves the mask and ownership unchanged.

   By default, an unresolved hazard after that retry or an infeasible expansion
   leaves the part coarse. With diagnostic `keep`, finish the remaining pieces
   of the current attempt and record each hazard. In both modes a failed solve,
   invalid stage or failed balance still rejects the trial. Selection and its
   budget checks are independent of the fine-trial action. Continue with the
   other parts.
5. Keep the coarse stage outside and the coarse discharge on cut and exterior faces. Use
   the final fine stage and discharge inside, including the refined external lines. Book
   the actual volumes over all fine pieces alongside coarse exterior fluxes and rainfall excess.
   On cut faces, water-surface and shear reports retain the coarse section stage and
   gradient. A solved face whose stencil includes a cut uses the fine gradient and
   fine cell history for `Face Shear Stress`. When a closed perimeter cell drains
   beside a cut, `Face Velocity` and `Face Courant` use the retained gradient from
   that side of the cut, fine inside and coarse outside. These values expire at
   the next update.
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

A below-bed iterate, a failed local solve or a failed local balance check drops
only the affected part. No negative-volume clamp or unconverged refined interval
is accepted. **Only a marked, unconverged accepted coarse piece triggers whole-mesh
refinement.** This safety solve is exempt from the local budget. It restarts from
the original state in `M` pieces and doubles that count up to four times if needed.
A failure at that limit stops the run.

Every local part checks storage change against its own rainfall excess, signed
external line volumes and prescribed cut volume. A neighboring part cannot mask
a residual by contributing more storage or an opposite error. The default
`FAST_UNSTEADY_DW_LOCAL_FULL_CLOSURE=1` also checks the whole mesh **once** after
collecting all locally successful parts. It adds the remaining coarse rainfall
excess in mesh order, books the remaining coarse lines once and checks the
combined storage change. Cut volumes cancel. A failure of this final check
discards all provisional successes together. Earlier drops keep their own reason.
Set the variable to `0` for independent part checks alone. A full-grid safety
retry has no cut and checks its balance once.

Each check allows an absolute error of
`1e-11 * max(1 ft³, initial storage + absolute external transfers + rainfall excess + abs(net cut volume))`.
The receipt sums absolute errors for the accepted parts in patch-only mode
and records the combined error per refined interval in whole-mesh mode.
Unrefined coarse steps keep their original convergence and volume rules.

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

All parts use the same `M`-piece rain clock. The accepted state adopts that clock
once if at least one part commits. Only accepted cells replace the coarse storm
history. Rejected attempts cannot advance a boundary line or book a withdrawal.
A whole-mesh retry starts over with the original storm history. Finer sampling
can change when abstraction is satisfied or a minimum rate binds. Rounding can
also cause small differences from a single coarse evaluation.

For reference lines and calibration perimeters, start with the coarse discharge
integrated once over the entire interval. Each part accumulates only changes from
that baseline on its own solved faces, piece by piece. A rejected part contributes
no changes. Split positive and negative flows before subtraction so a flow reversal
still contributes to both calibration totals. Reference lines report signed
`Volume Cumulative` and sample instantaneous `Flow` at the end of the interval.
Cut and exterior faces retain the coarse discharge. Existing output blocks
use the combined accepted stage for storage and water-surface statistics. The ordinary region volume-error convention still includes the effect of
rainfall excess. Use the whole-run water balance to check conservation.

## Reading the receipt

`capabilities` and `solve` record the grant under `unqualified_features_used` and explain
the departure in `known_differences`. `describe` lists the option without opening a plan.

| Field under `engine_report` | Meaning |
| --- | --- |
| `substep_steps` | Number of refined computation intervals, including full retries |
| `marked_cell_fraction_mean` | Mean fraction of physical cells marked by the error test before adding lines or rings, over all accepted intervals |
| `marked_cell_fraction_max` | Largest such fraction. Intervals without an error estimate contribute zero to these two fields |
| `dropped_clusters` | Raw clusters excluded during selection or discarded with a rejected local trial |
| `widened_steps` | Intervals where an admitted cluster needed safety widening during selection |
| `full_mesh_fallbacks` | Marked intervals refined globally because the accepted coarse piece missed convergence. Each interval counts once |
| `substep_seconds` | Wall-clock seconds spent on trials and their commit, including rejected attempts and full retries. Excludes the coarse solve and mark selection |
| `substep_full_fallbacks` | Same count as `full_mesh_fallbacks` |
| `substep_largest_count` | Largest number of pieces in an accepted interval, zero without refinement |
| `substep_marked_cell_fraction_mean` | Mean fraction of physical cells solved again over refined intervals, counting full retries as 1 |
| `substep_marked_cell_fraction_max` | Largest such fraction |
| `substep_mass_closure_ft3` | Sum of absolute balance errors in cubic feet over accepted trials, measured on the patch or on the combined mesh when full closure is enabled |

`fraction_mean` and `fraction_max` are aliases of the buffered
`substep_marked_cell_fraction_mean` and `substep_marked_cell_fraction_max`.
A run can have marks and dropped clusters with zero refined intervals.

The nested `engine_report.dw_local_substep` object repeats `dropped_clusters`.
Its `dropped_clusters_by_reason` counts each dropped seed cluster once. The final
failure of a part counts only the clusters in that part. A successful retry
contributes no drops.

| Reason | When counted |
| --- | --- |
| `budget` | Initial cluster, complete lines and rings do not fit the remaining budget |
| `unsafe_border` | Safety widening cannot clear a cut within the budget |
| `failed_solve` | A fine solve fails, goes invalid or produces a below-bed iterate |
| `front_at_cut` | The default `drop` action leaves a part coarse because a fine cut hazard could not be resolved |
| `closure` | A part fails its own balance check or the combined mesh fails the final check |

The nested `cut_hazard_counts` records **fine pieces** with a hazard, including
a first attempt followed by a successful retry and pieces continued with `keep`.
Selection-time widening is excluded. Each cause counts at most once per piece,
even if several faces trigger it. One piece can trigger several causes.
These counts need not sum to `front_at_cut`, which counts dropped clusters.

| Field in `cut_hazard_counts` | Cause |
| --- | --- |
| `cell_wet_dry` | Either cell changed wetness |
| `face_open_close` | The higher stage crossed the face invert |
| `opposing_start_head` | A significant frozen transfer opposes the starting head beyond tolerance |
| `opposing_end_head` | A significant frozen transfer opposes the head at the end of the fine piece beyond tolerance |

| Field under `engine_report.dw_local_substep` | Interpretation |
| --- | --- |
| `part_widened_retries` | Parts that actually started a second attempt after a cut hazard |
| `part_widened_recovered` | Retried parts committed after all applicable checks passed, including any also accepted with `keep` |
| `cut_hazard_accepted_parts` | Committed parts whose final attempt retained a hazard under `keep`. A clean second attempt contributes zero |
| `cut_hazard_accepted_clusters` | Number of admitted seed clusters in those committed parts |
| `coarse_steps` | Accepted computation intervals, including ordinary retry pieces and intervals later refined |
| `coarse_outer_iterations`, `coarse_inner_iterations` | Coarse diagnostics captured before fine results replace them. Excludes rejected coarse attempts |
| `coarse_outer_on_refined`, `coarse_outer_on_unrefined` | Split of the coarse outer total by whether refinement committed |
| `coarse_inner_on_refined`, `coarse_inner_on_unrefined` | Same split for the coarse inner total |
| `fine_substep_solves`, `fine_substep_solves_discarded` | Compact Newton linear solves in accepted and rejected trials, respectively, including whole-mesh retries |
| `max_local_residual_ft` | Largest accepted fine-piece absolute cell volume residual divided by the cell surface area, zero if none |
| `mass_closure_ft3` | Same sum of absolute errors on refined intervals as `substep_mass_closure_ft3` |
| `unrefined_coarse_balance_error_ft3`, `unrefined_coarse_balance_abs_ft3` | Signed sum and sum of absolute values of storage change minus physical net input on unrefined intervals |
| `run_volume_error_ft3`, `run_volume_error_acft` | Signed whole-run ending storage minus starting storage minus reported net inflow, in ft³ and acre-feet |
| `run_volume_error_percent` | Absolute error divided by starting storage plus inflow and sources, times 100, or zero for a nonpositive denominator |

The run totals use the HDF `Volume Accounting` convention before rounding to
single precision. One acre-foot equals 43,560 ft³. The step balances include
physical withdrawals even when ND-2 leaves them out of reported outflow. The
absolute refined errors can cover just the patch. Adding those errors to signed
coarse residuals cannot reconstruct the whole-run error.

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
incident faces, selected lines and the intersecting reference and perimeter faces.
The mesh mask is shared. No per-part mesh copy or full output scan is needed. Full
retries and the default whole-mesh balance check also visit the entire mesh.
Each independent part incurs its own sparse solver setup. The cost depends
on the number and size of the parts and on how many trials the guards reject.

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
refined one interval, dropped six clusters for budget and produced a 104.27115 ft crest.
The hydraulic estimator refined two intervals and produced a 104.27890 ft crest.
It dropped 12 clusters for budget and two more during safety widening. Neither
run retried the whole mesh. Relative whole-run mass errors were 5.68 × 10⁻¹⁴ and
4.25 × 10⁻¹⁴ respectively.

A two-part test pairs a nine-cell release patch with a 13-cell patch at a ridge.
With 22 cells available, only the ridge patch drops. With 23, one extra cell
recovers it. With a second ridge and room for 24 cells, the second hazard ends
the retry. In both balance modes the surviving release matches its single-part
control bit for bit in stage, discharge and volume. A separate test verifies
that two distant marks on one external line form one part with two seed clusters.

A rising and falling wave test moves both stages by 0.05 ft while preserving
a 0.02 ft difference. Neither selection nor a fine piece flags an opposing head.
Holding one cell fixed instead creates a real reversal that trips both tests.
A separate test follows two newly exposed ridges and checks rollback at the
budget, a blocked cell and an adjacent part. A two-cluster release checks
that `keep` completes all eight pieces both with and without a retry. An
unbalanced exterior rejects that trial and leaves both acceptance counters
at zero.

The moving-front check starts from a partly wet valley at 103.9 ft with no rain.
The west boundary release wets a dry cell. Both clocks exercise ordinary retries
and rejected fine trials. Separate tests cover a marked piece accepted at the
iteration cap, a raised ridge between wet cells and a reversal of the head
across a cut. A one-cell case crosses the storage curve's 2 ft break.
The default roundoff test takes two Newton updates and the volume option takes one. Both meet the interval closure limit.

The fixed and adaptive tests run the disabled solver and both estimators with a
tolerance high enough to leave every cell unmarked. They compare the output bits directly
within the same build. The adaptive test also compares stages and discharges after each
of 11 steps, including halving and doubling, along with every computation timestamp.
It repeats with per-cell curve numbers, abstraction, minimum infiltration rate and a mix
of fully pervious and partly impervious cells. Numerical results can differ in the last
bits across platforms.

At the default tolerance with the 50% test budget, both adaptive variants refined 9 of 10 intervals locally.
Relative whole-run mass error was 4.76 × 10⁻¹⁴ without infiltration and 2.92 × 10⁻¹⁴ with
infiltration. Forced solve and balance failures check that the coarse result and loss history
survive unchanged. A calibration-region test checks both output blocks
and the falling limb of the pulse on the two clocks.

A moving 3 by 3 patch on a wet cross-slope checks every incident face against
fresh whole-mesh forcing over four pieces at each of two positions. Both
positions previously had 48 mismatched face evaluations. The regression
requires exact agreement for conductance, implicit weight, pressure factor,
area and stage.

A separate 0.125 s interval starts from a wet, gently sloping water surface.
Two raw clusters compete for 29 cells. The higher-error cluster takes 27 cells,
including the complete nearby line. The other line stays on the coarse clock.
With a 120 ft³/s inflow, the volume error relative to initial storage was
1.04 × 10⁻¹⁵. With a 0.76 ft³/s withdrawal it was 9.58 × 10⁻¹⁷. These values
include residuals inherited from the coarse exterior. Over a full second,
the same cluster remains selected because the opposing transfers are small.
The corresponding errors were 3.57 × 10⁻¹⁵ and 1.15 × 10⁻¹⁵. A separate dry-cell
check requests 100 ft³/s and verifies that the line can take only the available rainfall
excess. A local solve preserves exterior stages and cut flows, so an existing
exterior residual can remain in the whole-run error.
