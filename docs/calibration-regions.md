# Calibration Regions output (2D diffusion wave)

HEC-RAS 7.0.2 writes a `Calibration Regions` group for each plan with land-cover calibration
regions (`LCMann Region` in the geometry). The fast-unsteady writers cover three paths:

- **Coupled 1D + 2D diffusion wave**, by the same rules as the 2D-only path. Stock Muncie p04 grades it
  ([lateral weirs into a 2D area](2d-breach.md#lateral-weirs-into-a-2d-area)): region water surface
  within 0.0048 ft, volume within 0.05 % and perimeter flow within 0.25 %, as the plan's own hydraulics differ. The other coupled
  routes write it only for a mesh that stays dry (constant series).
- **2D-only diffusion wave** (the rules below), on by default. It covers fixed and Courant
  stepping, rain, infiltration, same-mesh gate connections, storage-area connections and
  two-mesh links. `geometry.calibration_region_output` is now refused only when the plan does
  not reach a diffusion-wave 2D route for another reason; the refusal detail says so. The
  former opt-in key `geometry.calibration_region_output.2d_diffusion_wave` is still accepted
  and changes nothing. Fixed steps with same-mesh gates, storage pools and two-mesh links, and
  Courant steps with gridded rain, curve-number infiltration and a same-mesh gate (stock
  BaldEagle p06), are graded against HEC-RAS 7.0.2 ([Qualification](#qualification)).
- **2D-only SWE-ELM**, fixed steps, standalone or beside storage-area and same-mesh
  connections but without two-mesh links, behind
  `--allow-unqualified-feature geometry.calibration_region_output.2d_swe_elm`. The result is
  marked unqualified. The perimeter flows are the accepted face discharges, a connection's
  flow included. A block's first row reports the last warm-up sweep's rates, as on diffusion
  wave. Stock BaldEagleDamBrk p01 grades it ([SWE-ELM](#swe-elm)).

The regions do not change the hydraulics. On every derived plan below, HEC-RAS 7.0.2 with and
without the regions wrote bitwise-identical hydraulic datasets (130 on a same-mesh plan, 125 on
a pool plan, 188 on a two-mesh plan); only the 20 region datasets were added. The same holds for
stock p06 over its full 120 h: with its region removed, only the 30 region datasets change.

With Courant stepping the tally runs after each accepted step with that step's hours. Base
Output and DSS Adaptive Hydrograph Output are written from it, and the fixed DSS Hydrograph
Output block is resampled from the adaptive rows.

## Where the override Manning's n is

A region carries two things in the plan HDF: its shape (the cell and face lists below) and an
override Manning's n per land-cover class (`Geometry/Land Cover (Manning's n)/Calibration Table`).
The unsteady solver uses only the shape, for the output group. It takes the roughness from the
preprocessed face and cell tables (`Geometry/2D Flow Areas/<area>`), like any other plan's. So an
override acts only once the geometry preprocessor has written it into those tables, and this
engine reads those tables too: it needs no rule for the override table, and refuses nothing for it.

Three derived BaldEagle p06 plans show it (36 h, one-core HEC-RAS 7.0.2 each):

| Plan | Changed from the control | HEC-RAS results that differ from the control |
|---|---|---:|
| k0 | the control: stock p06 cut to 36 h | - |
| k1 | the region's override table only | 0 of 246 |
| k2 | the override table and the preprocessed face and cell Manning's n inside the region (both 0.09) | 125 of 246 |

The engine, run with no opt-in, is L2 on both distinct plans: k0 166 and k2 174 of 246 datasets
bitwise, water surface within 6.1e-5 ft. (k0 also has the inactive breach record removed, which
changes no native dataset.) In stock p06 the preprocessed faces inside the region
hold the base roughness, not the override: the stored tables were not built with the override. The
engine reports what the stored tables give, as HEC-RAS does. To make an override act, run the
geometry preprocessor again.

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

### Regions without cells

A region that owns no cell can have a row with a blank `2D Area Name` and no rows in `Internal Cells`,
`External Faces` or `Internal Faces`. HEC-RAS 7.0.2 leaves such a region out of the output, and so
does this engine. The other regions keep their order. Variants of stock BaldEagle p06 that differ only
in these rows were solved over the full 120 h (one core, Linux build):

| Region rows | HEC-RAS 7.0.2 result |
|---|---|
| none changed (the reference) | 246 datasets, one region column |
| blank empty region added before the stock one | 246 of 246 bitwise, one column |
| blank empty region added after the stock one | 246 of 246 bitwise, one column |
| blank empty region between two regions | 246 of 246 bitwise against the same two regions alone, two columns |
| blank empty region only | 216 of 216 other datasets bitwise, no `Calibration Regions` group |
| empty region that names the 2D area | 216 of 216 other datasets bitwise, a second region column |
| blank name on the stock region, cells kept | the solver stops with an error at the start |

Every other form is refused (`route.model_rejected`): a blank name on a region that owns a cell or a
face, a name that no 2D area has, and a named region without cells. A plan whose only region is a blank
empty one keeps the `geometry.calibration_region_output` refusal.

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
internal total grows like the others. Graded on derived p03 runs (see
[Qualification](#qualification)): the internal series follows native within the gate flow's own
difference. HEC-RAS 7.0.2 p06 result: `Net Inflow - Internal` follows the total gate flow (1193.098 against 1193.1 cfs at row
695) and leaves out the weir flow (7,320 cfs at that row). The p06 gate face never overtops, so
the booking of a gate face's overflow on the perimeter is not tested.

A storage-area connection or a two-mesh link is not a cell source. Its flow enters the mesh as a
flux on the mesh's boundary faces, so a region whose external faces include those faces books
it on the perimeter like any boundary flow, and `Net Inflow - Internal` stays zero. HEC-RAS
7.0.2 books it the same way: on a pool plan (BaldEagle p19 with the breach off and a region at
the dam toe) and a two-mesh plan (BaldEagle p18 with one region in each area), the native
`Net Inflow - Internal` is zero on every row while the connection flow shows in
`Inflow - Perimeter` (up to 95,308 cfs on the pool plan).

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

In HEC-RAS 7.0.2 the first row of each block gives the latest step's float32 perimeter rates, Net
Inflow - Internal is the negated internal total (`-0`), and Volume Error is zero. After a
connection warm-up (the combined connection warm-up or the two-mesh warm-up) the latest step is
the last warm-up step, evaluated at the warm-up's final stage; the totals still start at model
start. HEC-RAS 7.0.2 on derived BaldEagle p03 with its region writes 26.25 cfs in and 31.26 cfs out
on that row. On a diffusion-wave area whose only warm-up is its initial-conditions ramp-up, and
without a warm-up, the rates are zero: HEC-RAS 7.0.2 on derived Silver Creek p10 (a 1 h ramp, no
connection, 19 regions) writes 0 in every region. The SWE-ELM writer keeps the last warm-up sweep's
rates (BaldEagle p01).

For a diffusion-wave area that takes its own combined warm-up steps, the 6.6 rule set
carries the volumes from those steps into both output blocks. The first row holds the
volumes and the first interval includes them again. On BaldEagle p03 the initial inflow
is 14,632.2 ft³. Over 600 s this adds 24.39 cfs to the interval's 29.42 cfs, giving
53.81 cfs. The area's initial-condition ramp contributes nothing to those totals.
Linked areas that warm up together retain the 7.0.2 behavior pending a 6.6 comparison.

An internal boundary-condition line (`bc.2d_internal_line`) is a cell source: the flow it puts
into member cells joins the internal term, so `Net Inflow - Internal` carries it (Silver Creek p10:
5 or 10 cfs in the regions its lines cross, bitwise).

Every series is rounded to float32 after the float64 arithmetic above.

## Qualification

A 292k-cell watershed with calibration regions, a no-rain, 24-hour fixed-step run, matches one-core HEC-RAS 7.0.2 bitwise on all
20 datasets (25 Base rows and 49 DSS rows). Both groups and their datasets match native
attributes. The comparison used oneMKL and Intel libm.

The Volume Error of a plan with rain can be graded row by row; no whole run has been graded.
This writer defines it as the storage change plus the net outflow times the interval, from its
own storage and its own tallies. Rain and infiltration are not booked, so they stay in it. Its
spikes come from the storage lag described under "Statistics": a row's storage can be one
correction behind its stage, which shows in one row's error and reverses in a later one. On stock
p06 (rain and infiltration, below) the writer's Volume Error is within 2.7 ft³ of the HEC-RAS
7.0.2 result on every row of every block.

Reading of HEC-RAS 7.0.2 outputs only (stock p06, 120 h, result sha256
673c906989b55345cad7887cadc6eb2268aa03736b419c9be911665de9ab6738, one region): the stored
Volume Error equals storage change plus net outflow times 600 s on all 720 rows, within float32
spacing. A difference of up to 924 cfs between the stored values and rain minus infiltration
comes from the stored per-cell cumulative infiltration depth decreasing, not from a Volume Error
term; the stored value at that row is 0.03 cfs.

### Stock BaldEagle p06 (default on)

Stock p06 (one region, gridded rain, curve-number and percent-impervious layers, the gated
Sayers Dam, Courant stepping, 120 h) runs with no opt-in. Against its one-core HEC-RAS 7.0.2
result (Linux build, oneMKL, one thread) the plan is L2 (0.00067 ft) and the 30 region datasets
of its three blocks (Base Output, DSS Adaptive Hydrograph Output, DSS Hydrograph Output) follow
it: 5 bitwise (`Flow Roughness Factor` in each block, `WSE Avg` and `WSE Max` in Base Output),
`WSE Avg`, `WSE Max` and `WSE Min` within 6.1e-5 ft, `Volume` within 4.9e-4 acre-ft (7.6e-8
relative), perimeter inflow and outflow within 0.125 cfs (2.1e-7 of their maxima),
`Net Inflow - Perimeter` within 0.048 cfs, `Net Inflow - Internal` within 0.0071 cfs (the gate
flow's own difference) and `Volume Error` within 2.7 ft³ (6.4e-5 of its largest native value).
Removing the region from the native changes only those 30 datasets.

### Derived BaldEagle plans (default on)

Each plan below was run through one-core HEC-RAS 7.0.2 (Linux) with its regions, and solved by
the default route (Linux build, oneMKL, one thread). Regions were added with a rectangle of
cells around a structure (their `Internal Cells`, `External Faces` and `Internal Faces` built
the way HEC-RAS builds the stock p03 region, which the rule reproduces exactly). Worst values are
over both blocks (Base Output and the one-minute DSS Hydrograph Output); relative values are to
the native series maximum (Volume Error: to the native Volume in ft³).

| Plan | Connection booked | Rows (Base / DSS) | Region datasets bitwise | Region WSE (ft) | Region flow (rel) | Volume, Volume Error (rel) | Plan hydraulics (cell WSE, ft) |
|---|---|---|---|---|---|---|---|
| p19, breach off, one region at the dam toe | storage pool, perimeter | 433 / 4,321 | 15 of 20 | 0 (all bitwise) | 5.3e-7 | 0, 5.0e-10 | 6.1e-5 |
| p18, one region in each area | two-mesh link, perimeter | 1,730 / 8,642 | 5 of 20 | 6.1e-5 | 9.5e-5 | 7.5e-8, 6.3e-8 | 6.1e-5 |
| p03, breach off, curve-number layer removed, its own region | same-mesh gate, internal | 433 / 4,321 | 2 of 20 | 0.0079 (Base), 0.0096 (DSS) | 2.4e-4 | 1.0e-7, 3.6e-8 | 0.00995 |
| p03 as above, plus a region at the gate | same-mesh gate, internal | 866 / 8,642 | 2 of 20 | 0.0079 (Base), 0.0096 (DSS) | 2.4e-4 | 1.0e-7, 4.3e-8 | 0.00995 |
| p19 with its breach (`plan.breach` opt-in), one region | pool and breach, perimeter | 433 / 4,321 | 6 of 20 | 3.7e-4 | 1.9e-4 | 2.4e-5, 2.2e-5 | 0.010437 (breach opt-in) |

On the pool plan, where the plan's hydraulics are bitwise but for two 6.1e-5 ft cell values,
the region series are bitwise but for `Net Inflow - Perimeter` (32 Base rows, up to 3.8e-6 cfs)
and `Volume Error` (up to 1.1e-4 ft³): both are differences of float64 totals whose float32
inflow and outflow match, so they show the last bits of the face sums. Elsewhere the region
series follow the plan's own hydraulic difference: the p03 region `WSE Max` (0.0096 ft) stays
inside the plan's cell difference (0.00995 ft), and `Net Inflow - Internal` follows the gate flow
difference (up to 0.31 cfs, 2.4e-4 of the series maximum). The p03 rows are default solves: the
gated connection needs no opt-in.

### SWE-ELM

Stock BaldEagleDamBrk p01 (SWE-ELM, 5 s step, 72 h, one region) was run as authored against one-core HEC-RAS 7.0.2 (Linux). The run uses the region opt-in beside the plan's own opt-ins ([p01](2d-breach.md#baldeagledambrk-p01)). Its hydraulics are the same as with the region removed, bit for bit in every graded figure. The region series:

- **6 of 20 datasets bitwise.**
- **`Inflow - Perimeter` and `Outflow - Perimeter`** within 2.4e-3 of the native series maximum, at the Dam's limit cycle (21.67 h). They match on the time-zero row, the last warm-up sweep's rates (20,400.64 cfs in against 20,400.643).
- **`Net Inflow - Perimeter`** within 13.5 cfs and **`Volume`** within 1.6 ac-ft. `WSE Avg`, `WSE Min` and `Net Inflow - Internal` follow the plan's own water-surface difference.
- **`Volume Error`** differs on 20 Base rows from 9.4 to 17.7 h, before the limit cycle. On those rows the HEC-RAS region `Volume` alternates by about 0.23 ac-ft around the engine's, while its net perimeter inflow agrees within 0.01 cfs. Its `Volume Error` therefore swings by about ±10,000 against the engine's steady values below 200.

The opt-in `calibration_region_oracle` test compares all 20 datasets bitwise. Supply the
pre-solve bundle and matching native HDF through `FAST_UNSTEADY_CALREG_BUNDLE` and
`FAST_UNSTEADY_CALREG_NATIVE`.
