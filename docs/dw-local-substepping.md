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
leaves the normal solver unchanged.

| Variable | Default | Meaning |
| --- | ---: | --- |
| `FAST_UNSTEADY_DW_LOCAL_TOL_FT` | 0.003 | Positive finite temporal error threshold in feet |
| `FAST_UNSTEADY_DW_LOCAL_M` | 8 | Equal pieces per refined interval, a power of two from 2 through 64 |
| `FAST_UNSTEADY_DW_LOCAL_RINGS` | 2 | Minimum number of neighboring cell rings, from 2 through 64 |

For example, in PowerShell, `$env:FAST_UNSTEADY_DW_LOCAL_M = '4'` selects four pieces.
The recorded settings are in `engine_report.dw_local_substep`.

## Scope

Use a standalone, fixed-step 2D diffusion-wave plan with one flow area, theta 1 and a CPU
direct backend (faer or oneMKL). The ordinary plan eligibility checks still apply. The plan can
have rain on the mesh and external inflow, stage and normal-depth lines. The computation uses
the engine's internal feet, seconds and cubic feet. Each external line joins a refinement in
full so its distribution and hydraulic memory stay on one clock.

The precheck refuses connections, storage coupling, bridges, gates, culverts, internal lines,
infiltration, evapotranspiration, calibration regions, restart input, Courant stepping and
flow hydrographs with negative ordinates. These forms require additional state or a separate
water budget. A linked inflow that first becomes negative during a trial also stops the solve.
The option is incompatible with `--follow-ras-exactly`, the drying-cell mass correction, AMG
and GPU backends. Initial-condition warm-up stays on the normal solver.

## How an interval advances

1. Solve the usual implicit step from the accepted stage `z_n` to `z_star` over `dt`.
   Keep its signed face discharges. A failed coarse convergence check immediately selects a
   full-mesh retry. No failed iterate supplies a frozen border.
2. Compute `old = (z_n - z_previous) / dt_previous` from the last accepted interval and
   `new = (z_star - z_n) / dt`. Mark a cell when `abs(new - old) * dt / 2 > tol_ft`.
   The first converged interval establishes the slope. With no marks the solver accepts the
   original coarse result directly, including its usual bookkeeping.
3. Include the external lines and grow the buffer. Widen it again at a wet/dry transition,
   when the sum of outward border volumes for one piece could exhaust the starting storage,
   or when rapid exchange or flux divergence reaches the cut. The exchange and divergence
   thresholds are respectively one half and one quarter of starting storage over the interval.
   If the region exceeds half the number of cells wet at either endpoint, solve the full mesh.
4. Start a trial at `z_n` with its own rain cursor and boundary stage memory. Re-evaluate
   rain over each piece and hydrographs at its end. Forcing still uses the mesh-wide gradient
   stencils with exterior stages at `z_n`. Only selected cells enter the sparse implicit
   solve. Each interior face contributes one transfer with opposite signs. A cut face has
   no pressure coupling. Its prescribed contribution to the inside cell is
   `-sign * (Q_coarse * dt) / M`. The power-of-two division preserves the coarse transfer
   to floating-point precision. The exterior already includes the opposite transfer.
5. Keep the coarse stage outside and the coarse discharge on cut and exterior faces. Use
   the final fine stage and discharge inside, including the refined external lines. Book
   the actual volumes over all fine pieces alongside coarse exterior rain. Output times
   and summary sampling remain on the plan clock. Peaks between saved steps can be missed.

Every piece checks the nonlinear storage residual again after solving, including dry cells.
A below-bed iterate, a front reaching the cut, a failed solve or a failed interval balance
discards the entire trial. The full mesh retries from the original state in `M` pieces,
then doubles that count up to four times if needed. A failure at that limit stops the run.
No negative-volume clamp or unconverged refined interval is accepted. The interval closure
limit is `1e-11 * max(1 ft³, initial storage + absolute external transfers + rain)`.
Coarse steps retained without marks keep their original convergence and volume rules.

## Reading the receipt

`capabilities` and `solve` record the grant under `unqualified_features_used` and explain
the departure in `known_differences`. `describe` lists the option without opening a plan.

| Field under `engine_report` | Meaning |
| --- | --- |
| `substep_steps` | Number of refined computation intervals, including full retries |
| `substep_full_fallbacks` | Intervals ultimately refined on the whole mesh |
| `substep_largest_count` | Largest number of pieces in an accepted interval, zero without refinement |
| `substep_marked_cell_fraction_mean` | Mean fraction of physical cells solved again over refined intervals, counting full retries as 1 |
| `substep_marked_cell_fraction_max` | Largest such fraction |
| `substep_mass_closure_ft3` | Sum of absolute storage-change minus net-input errors over refined intervals, in cubic feet |

The fraction and closure fields are zero when no interval is refined. Use the run's water
balance for the entire window.

## Reproducing the synthetic check

```text
cargo test --locked -p ras-commander-fast-unsteady-2d --lib substep_ -- --nocapture
```

The test builds a 30 by 24 cell sloping valley with 80 ft cells, a lower central channel,
piecewise-linear storage, uniform rain at 2 in/h and a sudden 120 ft³/s release. At the
first downstream cell, the maximum on common 30 s output rows was 104.71549 ft for 30 s
steps, 104.19032 ft with local refinement and 104.19000 ft for a uniform 3.75 s reference.
All seven refined intervals stayed local. On the single-thread faer run, the mean refined
fraction was 13.45% and the whole-window relative mass error was 6.32 × 10⁻¹⁴. These are
results for this synthetic case. The short-step run is a numerical reference only.
