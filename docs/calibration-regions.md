# Calibration Regions output (2D diffusion wave)

HEC-RAS 7.0.2 writes a `Calibration Regions` group for each plan with land-cover calibration
regions (`LCMann Region` in the geometry). The fast-unsteady writers cover two paths:

- **Coupled 1D + 2D diffusion wave**, for a mesh that stays dry (constant series).
- **2D-only diffusion wave** (the rules below). CLI admission remains guarded by
  `geometry.calibration_region_output`.

The 2D-only writer's rain, infiltration, Courant-stepping and same-mesh forms are
static-confirmed, ungraded. Calibration-region output with storage-area connections, two-mesh
links or SWE-ELM requires further qualification.

With Courant stepping the tally runs after each accepted step with that step's hours. Base
Output and DSS Adaptive Hydrograph Output are written from it, and the fixed DSS Hydrograph
Output block is resampled from the adaptive rows.

## Layout

One group per output block, at
`Results/Unsteady/Output/Output Blocks/{Base Output, DSS Hydrograph Output}/Unsteady Time Series/Calibration Regions`,
with the attribute `Vol Accounting in = acre-ft`. It holds ten float32 datasets of shape
(rows, regions), each with a `Units` attribute:

| Dataset | Units | Meaning |
|---|---|---|
| `Flow Roughness Factor` | `-` | Always 1. |
| `Inflow - Perimeter` | `cfs` | Mean perimeter inflow over the block's last interval. |
| `Outflow - Perimeter` | `cfs` | Mean perimeter outflow over the interval. |
| `Net Inflow - Internal` | `cfs` | Mean net gate flow of same-mesh connections into the region's member cells (zero without a gate). |
| `Net Inflow - Perimeter` | `cfs` | Inflow minus outflow, from the float64 rates. |
| `Volume` | `acre-ft` | Region storage. |
| `Volume Error` | `acre-ft` label, **ft³ values** | Interval storage change minus net inflow volume. |
| `WSE Avg`, `WSE Max`, `WSE Min` | `ft` | Water-surface statistics of the member cells. |

Base Output has one row per output interval and DSS Hydrograph Output one per hydrograph
interval, both starting at the simulation start.

## Region geometry

The bundle's `Geometry/Land Cover (Manning's n)` group defines each region:

- **Members**: the `Internal Cells` rows of the region, in file order. Every member must be a
  physical cell.
- **Perimeter**: the `External Faces` rows of the region, in file order. Each face is oriented
  by its first member (in membership order) on either side: +1 when that member is the face's
  first cell, -1 otherwise. The signed face discharge is then the outflow from the region.
- **Reference elevation**: the running float64 minimum of the members' minimum elevations,
  starting from 3.4e38 rounded to float32.

## Per step

After each step, the region writer evaluates interior face discharge at the accepted stage
after the dry-cell minimum-elevation clamp. It multiplies the stage difference by the
inverse face distance and then applies the face's hydraulic factor. For boundary terms it
uses the accepted step's discharge. It sums the perimeter discharges in face order
in float64. Negative signed discharges contribute their magnitudes to inflow. Positive signed
discharges contribute to outflow. Each cumulative total grows by
`(rate × step hours) × 3600`, where the step hours are the step seconds divided by 3600.

The gate flow of a same-mesh connection is a cell source, not a perimeter flow. Each gate face's
flow counts as outflow of the internal total through its first cell if that cell is a member, and
as inflow through its second cell if that cell is a member, so the two cancel when both are
members. Crest overflow is an ordinary face flow and is booked on the perimeter, a gate face's
own crest flux included: the gate's transfer runs beside that face's flux, not in its place. The
internal total grows like the others. Status: static-confirmed, ungraded. HEC-RAS 7.0.2 p06
result: `Net Inflow - Internal` follows the total gate flow (1193.098 against 1193.1 cfs at row
695) and leaves out the weir flow (7,320 cfs at that row). The p06 gate face never overtops, so
the booking of a gate face's overflow on the perimeter is not tested.

The model clock is native's float64 hour clock: it grows by the step hours each step.

## Per output row

Each block keeps its own snapshot of the three cumulative totals, of the storage, and of the clock
at its previous row.

**Statistics.** They are computed once per clock value and shared by the two blocks:

- The storage of a member comes from native's cell-volume array. The solver refreshes that
  array at each volume-residual evaluation. A step that ends on the
  unconditional correction after a residual already in tolerance leaves the storage at the
  stage before that correction (the step start for a single-solve step). A step that ends on a
  converged residual test leaves it at the accepted stage. A local-grid correction leaves it at
  the stage before the last local solve. At the first row, the storage and the water surface
  are both the initial state.
- Region storage is the running sum of the member storages in membership order.
- A member enters the water-surface statistics once the **running** region storage is above
  zero. That is a cumulative test, so dry members after the first wet one are included at their
  stage.
- WSE Max and WSE Min are the maximum and minimum member stage among those entered.
- WSE Avg is the wet-area-weighted mean of `stage − reference`, plus the reference. A member's
  wet area is its storage slopes interpolated linearly in elevation between table rows (the
  slope of the first row below the table, the surface area above it), capped at the surface area.
- If no member entered, or the total wet area is zero, all three WSE values are the reference.

**Rates.** With `dt` the clock change since the block's previous row, in seconds:

- Inflow = `(Δinflow × (1 / dt))`, Outflow = `(Δoutflow × (1 / dt))`, where Δ is the change of
  the cumulative total since the snapshot.
- Internal = `(snapshot − cumulative) × (1 / dt)` (native's sign).
- The net outflow rate is `−Inflow`, plus Outflow, plus `(cumulative − snapshot) × (1 / dt)` of
  the internal total. Net Inflow - Perimeter is its negation.
- Volume = storage / 43560.
- Volume Error = `(storage − storage snapshot) + net outflow rate × dt`, in ft³.

At the first row of each block, the perimeter rates are the latest step's float32 rates (zero
before any step), Net Inflow - Internal is the negated internal total (`-0`), and Volume Error
is zero.

Every series is rounded to float32 after the float64 arithmetic above.

## Qualification

A 292k-cell watershed with calibration regions, a no-rain, 24-hour fixed-step run, matches one-core HEC-RAS 7.0.2 bitwise on all
20 datasets (25 Base rows and 49 DSS rows). Both groups and their datasets match native
attributes. The comparison used oneMKL and Intel libm.

The Volume Error of a plan with rain can be graded row by row; no whole run has been graded.
This writer defines it as the storage change plus the net outflow times the interval, from its
own storage and its own tallies. Rain and infiltration are not booked, so they stay in it. Its
spikes come from the storage lag described under "Statistics": a row's storage can be one
correction behind its stage, which shows in one row's error and reverses in a later one. A 10 h
p06 window of the writer on a trial branch agreed with the HEC-RAS 7.0.2 result within
9.55 ft³ where that result holds 29,693 ft³; the difference starts where the solved stages
start to differ. This window result is provisional pending re-verification.

Reading of HEC-RAS 7.0.2 outputs only (stock p06, 120 h, result sha256
673c906989b55345cad7887cadc6eb2268aa03736b419c9be911665de9ab6738, one region): the stored
Volume Error equals storage change plus net outflow times 600 s on all 720 rows, within float32
spacing. A difference of up to 924 cfs between the stored values and rain minus infiltration
comes from the stored per-cell cumulative infiltration depth decreasing, not from a Volume Error
term; the stored value at that row is 0.03 cfs.

The writer stays off by default behind the region admission switch.

### Default admission: not yet (December 2026)

Graduating the 2D-only forms (fixed step, rain with a curve-number layer, Courant stepping,
SWE-ELM) needs HEC-RAS 7.0.2 results of plans with calibration regions in those forms, on a
model that can be published. None is held:

- The Chippewa_2D geometry has no land-cover Manning's association (`LCMann Table=0`; the area
  takes its single `Storage Area Mannings`), so a region polygon added to its geometry text has
  no classes to calibrate, and the region's member cells and perimeter faces
  (`Geometry/Land Cover (Manning's n)`) are written by the geometry property preprocessing
  that the headless executor does not run. No such fixture was generated.
- The BaldEagleDamBrk geometries carry a region (`MainChannel`), but their 2D-only plans carry
  SA/2D connections (same-mesh on p06, a two-mesh link on p18), outside the writer's forms.

`geometry.calibration_region_output` therefore stays guarded, and the SWE-ELM writer stays behind
`--allow-unqualified-feature geometry.calibration_region_output.2d_swe_elm`. What would close
it: a public 2D-only model with a land-cover layer and one region, preprocessed by HEC-RAS 7.0.2
with regions, run once per form above, and graded dataset by dataset as in the qualification
above.

The opt-in `calibration_region_oracle` test compares all 20 datasets bitwise. Supply the
pre-solve bundle and matching native HDF through `FAST_UNSTEADY_CALREG_BUNDLE` and
`FAST_UNSTEADY_CALREG_NATIVE`.
