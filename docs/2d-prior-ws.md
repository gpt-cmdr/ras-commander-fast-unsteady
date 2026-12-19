# 2D prior water surface start (`Startup Mode = Prior WS`)

A HEC-RAS plan can start its 2D areas from the water surface of an earlier run instead of
computing a start. The unsteady file names the prior result; the preprocessor then writes
`Startup Mode = Prior WS` on the plan and, for each 2D area, two datasets under
`Event Conditions/Unsteady/Initial Conditions/2D Flow Areas/<area>`:

| Dataset | Shape | Meaning |
|---|---|---|
| `Water Surface` | one per cell, ghost cells included | the prior water surface, binary32; `NaN` where the prior run had none |
| `Face Velocity` | one per face | the prior normal face velocity, binary32 |

The preprocessor writes these values only when the unsteady file names the prior result HDF
itself (for example `Chippewa_2D.p01.hdf`); with a plan file name alone the group is all `NaN`.
A bundle with `Startup Mode = Prior WS` but without the two datasets is refused under
`ic.prior_ws` with a request to re-run the preprocessor with the prior result HDF.

## What the engine applies

* **Cells.** Each physical cell starts at its prior water surface, raised to the cell's
  minimum elevation; a `NaN` prior value starts the cell dry at that elevation.
* **Faces.** SWE-ELM starts every face at its prior normal velocity. Diffusion wave computes
  its face flows from the starting stages, as HEC-RAS 7.0.2 does (its first-row face velocities
  are recomputed, not the prior ones).
* **No warm-up.** The area takes no initial-conditions warm-up: the first output row is the
  prior state. HEC-RAS 7.0.2 skips it even when the plan stores a ramp-up time.
* **First output row.** It reports
  * the physical cells at their starting water surface;
  * each ghost cell at its prior value raised to the invert of its boundary face (all 79 ghost
    cells of the reference, `NaN` prior values included, follow this rule);
  * each imposed-flow face with the hydrograph's start value, unramped, split over the line at
    the starting stages, at a stage equal to the face invert raised to the area's
    `Initial Storage Elev` from the unsteady file; a dry face reports +0.0, and the line stage is
    the lowest face stage.

These rules are fitted to one HEC-RAS 7.0.2 result; they are our own description of it.

## Scope

`ic.prior_ws` names a prior water-surface start in `capabilities` and `solve`. It is applied
only to one standalone 2D area on a HEC-RAS 7.0 plan: 2D-only, no structures or storage areas,
the diffusion-wave or SWE-ELM equation set, a fixed time step, and the prior group of that area
alone (no IC points). Any other form is refused under `ic.prior_ws`, with no opt-in. A prior
water-surface group without `Startup Mode = Prior WS` is refused the same way.

| Equation set | Admission |
|---|---|
| Diffusion wave | by default (`route::admitted::PRIOR_WATER_SURFACE_DIFFUSION_WAVE`) |
| SWE-ELM | by default (`route::admitted::PRIOR_WATER_SURFACE_SWE_ELM`) |

Gridded rain on a fixed-step SWE-ELM plan keeps its own opt-in, `event.2d_rainfall`, so the
reference plan below still needs that key on SWE-ELM.

A run given `--allow-unqualified-feature ic.prior_ws` records the key in its unqualified
features, on diffusion wave too.

## Reference

Chippewa_2D p02 (sediment-off derivative, gridded rain, fixed step), started from the p01
result of the same geometry; four hours, 2-minute output. One core, oneMKL, Linux,
`harness/compare.py`:

| Equation set | Max WSE diff (ft) | Max rel flow diff | Volume gap (% inflow) | Wet/dry | Bitwise datasets | Level |
|---|---:|---:|---:|---:|---:|---|
| Diffusion wave | 0.00915527 | 1.77e-5 | 8.80e-8 | 0 | 52/85 | L2 |
| SWE-ELM | 0 | 0 | 5.7e-11 | 0 | 67/85 | L2 |

On diffusion wave the first output row is bitwise. The water-surface difference is largest on
the first rows after it (0.00916 ft at minute 2, 0.0064 ft at minute 30) and falls below
0.00055 ft from minute 32 to the end of the run. The largest face-velocity difference, 0.16 ft/s on the second row,
is on closed boundary faces whose cell starts at or just above its invert beside a wet ghost
cell: HEC-RAS reports a small velocity there, the engine zero.

On SWE-ELM every water surface and flow is bitwise; the other 18 datasets are face velocities
within 1.2e-7 ft/s, residual and iteration diagnostics, and the first row's
`Percent Active Cells`.

An earlier form drifted by up to 0.049 ft from the eighteenth output row. The start was not the
cause: that row is the first with rain. The engine solved every sweep of a raining step on the
full grid, and a deficit-and-constant or Green-Ampt plan without a prior start drifted the same
way. A raining step opens on the full grid, but its later sweeps now narrow to the cells still
changing, as on a dry step. That rule is our assumption, checked against the HEC-RAS results here
and in [2d-infiltration.md](2d-infiltration.md).

The reference results are recorded in `equivalence/evidence.json` and
`equivalence/native-results.json`.

## Still to establish

* The SWE-ELM first-row `Percent Active Cells`.
* A prior start with more than one area, with structures or storage areas, under Courant
  stepping, or with IC points.
* The reported velocity of a closed boundary face whose cell starts near its invert beside a
  wet ghost cell, and the cause of the diffusion-wave water-surface difference of the first 30
  minutes.
