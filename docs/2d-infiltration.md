# 2D infiltration (HEC-RAS 7.0.2)

Stage b of [2d-rain-adaptive.md](2d-rain-adaptive.md). The default infiltration form is an
**SCS curve-number** layer, optionally with its **percent-impervious** layer
([Percent impervious](#percent-impervious)), on a 2D-only diffusion-wave plan with one 2D flow
area, a fixed time step and gridded rainfall. **Deficit and constant** without a
percent-impervious layer is admitted by default in the same form, on diffusion wave and on
fixed-step SWE-ELM ([qualification](#deficit-and-constant-qualification)). **Green-Ampt** can be
enabled for qualification with its [opt-in](#scope-guard): it matches HEC-RAS 7.0.2 on the soils
graded, but not on a soil near saturation ([Green-Ampt](#green-ampt)).

Gridded rainfall is admitted by default inside its qualified form (HEC-RAS 7.0 rule set, 2D-only
diffusion wave, one 2D area, no structures, no storage areas; see
[2d-rain-adaptive.md](2d-rain-adaptive.md#default-admission)), and rain with a curve-number layer
has its own switch (`route::admitted::RAIN_CURVE_NUMBER`). The qualified curve-number form
is available by default.

## Methods in public models

HEC-RAS 7.0 offers three 2D infiltration methods on a land-cover-style layer referenced from the
geometry (`Geometry/2D Flow Areas/<area>/Infiltration`), plus an optional percent-impervious layer.
A scan of the public models available to this project:

| Method | Per-cell datasets | Public models |
|---|---|---|
| SCS curve number | Curve Number, Abstraction Ratio, Minimum Infiltration Rate; property `SCS Initial Loss Reset Time` | BaldEagleCrkMulti2D p06 (the only HEC example; refused, see [Admission basis](#admission-basis-hec-example-projects)), a large regional benchmark watershed (2D diffusion wave, 24 h reset) |
| Deficit and constant | Initial Deficit, Maximum Deficit, Potential Percolation Rate | regional benchmark corpus models, all SWE-LIA, SWE-ELM or mixed |
| Green-Ampt | Wetting Front Suction, Saturated Hydraulic Conductivity, Initial, Saturated and Residual Soil Water Content, Pore Size Distribution Index (no `Properties`) | none found |

The curve-number method was qualified first on diffusion wave. Deficit and constant followed
on diffusion wave and fixed-step SWE-ELM. Green-Ampt is behind its opt-in.

## Rules

These rules are our own, and their constants are assumptions until HEC-RAS results confirm them.
Some rules were identified by inspecting HEC-RAS program files and its behavior while running, then
checked against HEC-RAS results (the HEC-RAS 7.0.2 Windows runs below). Per cell and accepted step,
in binary64, with the step's gross rain rate r (ft/s), step dt (s) and depth P = r x dt:

- **Parameters.** The curve number is clamped to [30, 100]. Retention S = (1000 / CN - 10) / 12 ft;
  the initial abstraction is ratio x S; the minimum rate is in/hr / 12 / 3600 ft/s.
- **Loss.** The cumulative rainfall grows by P. While it does not exceed the initial abstraction,
  all of P infiltrates and the rate is P x (1/dt). Above it, the SCS excess of the cumulative
  rainfall is (Pcum - Ia)^2 / ((S + Pcum) - Ia), and the rate is the stored excess plus P less that
  SCS excess, times 1/dt, floored at the minimum rate and capped at P x (1/dt). The infiltrated
  depth grows by rate x dt; the stored excess becomes the cumulative rainfall less the infiltrated
  depth.
- **Reciprocal.** The engine multiplies by the reciprocal of the step instead of dividing. The two
  differ in the last bit, which is visible in the excess series against the native results (575 of
  42,834 values differ in the 24 h fixture with a division, 14 with the reciprocal).
- **Surface excess.** The excess rate routed to the cell is max(r - infiltration rate, +0). With
  the cap, the difference is one rounding of r either side of zero; the engine keeps the positive
  roundings and drops the negative ones.
- **Reset.** A step with P below 1e-30 ft is dry. When the dry time plus dt exceeds the reset time,
  the cumulative rainfall, infiltrated depth, stored excess and dry time return to zero; otherwise
  the dry time grows by dt. A wet step zeroes the dry time.
- **Coupling.** The excess rate replaces the rain rate as the cell source; the volume accounting
  books the excess volume as `Precip Excess` (gross rainfall stays in
  `Cell Cumulative Precipitation Depth`).
- **Outputs.** Two base-output series, rows by all cells, inches, ghost cells 0:
  `Cell Cumulative Infiltration Depth` (the infiltrated depth, restarting at a reset) and
  `Cell Cumulative Excess Depth` (the running sum of excess rate x dt, never reset). Each is
  binary32 of 12 x the binary64 depth in feet. Attributes, in the order the native results hold them: Can Interpolate =
  False, Can Plot, Columns, Coverage = Average, Location, Maximum and Minimum Value of Data Set,
  Name, Orientation, Rows = Time, Units = in.

The 7.0.2 runs below confirm every rule for the default rule set. The minimum-rate floor and the
rain-rate cap are both required to match 7.0.2 (removing either breaks the infiltration series).
The curve-number clamp range [30, 100] is an assumption: the `cn_clamp` fixture admits it but
cannot exclude every alternative.

### Native rounding forms (switch, off by default)

`FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` takes the rounding forms of S, the minimum rate, the SCS
denominator, the pervious fraction and the reported infiltration depth (see
[Percent impervious](#percent-impervious)) in alternative forms, which are our own assumptions. Unset, empty
or `0` keeps the default forms above; any other value is refused (exit 2). A run with the switch
on prints a note on stderr, and every solve receipt records it as `cn_rounding_native`. The
switch also lets the two gates of [Courant stepping](#courant-stepping) act.

| Value | Default form | Form with the switch on | Status of the switch form |
|---|---|---|---|
| Retention S (ft) | (1000 / CN - 10) / 12 | (1 / CN) x (1000 / 12) + (-10 / 12), with two assumed binary64 constants (the second is one unit in the last place toward zero from the nearest binary64 of -10 / 12) | Consistent with HEC-RAS 7.0.2 results, exact form not singled out |
| SCS denominator | (S + Pcum) - Ia | (Pcum - Ia) + S | Consistent with HEC-RAS 7.0.2 results, exact form not singled out |
| Minimum rate (ft/s) | in/hr / 12 / 3600 | in/hr x (1 / 43200) | Assumption |
| Pervious fraction f | 1 - (PI / 100) | PI x (-0.01) + 1 | Assumption |
| Reported infiltration depth (in) | (f x 12) x depth | (depth x 12) x f | Assumption |

On the native references held, the switch forms of S and the SCS denominator move last bits of the
hydraulics. The other three give the same bits as the default forms in every case.

## Fixture

Chippewa_2D p02 (HEC example project via `RasExamples.extract_project`), as the rain fixture:
sediment off, one core, 2-minute fixed step and 2-minute mapping interval, project projection set
with `RasMap.set_project_projection`, 4-hour run. Storm: one-minute gridded frames, uniform in
space, 1 inch over minutes 31-60 and 1 inch over minutes 121-150.

The curve-number layer is built from the project's land cover with RASMapperLib
(`LandCoverLayer.CreateCopy` for the SCS curve-number type, then per-class parameters), associated
with g01, and processed by `RasMap.recompute_property_tables`. Native references: HEC-RAS 7.0.2,
`RasCmdr.compute_plan(num_cores=1)`. Script: `infil/scripts/make_infil_refs.py` (outside the
repository).

| Variant | Parameters | Native Precip Excess |
|---|---|---|
| `cn_reset24_m2` | seven per-class (CN, ratio, minimum rate) sets, 24 h reset | 17.618528 ac-ft (0.6049639 in) |
| `cn_reset05_m2` | same, 0.5 h reset (the gap between the bursts resets) | 7.1055574 ac-ft (0.2439821 in) |
| `cn_clamp_m2` | 1 h reset; open water CN 25 (clamped to 30), deciduous forest CN 100 with ratio 0 and a 3 in/hr floor, woody wetlands CN 85 with a 1 in/hr floor | 4.8615274 ac-ft (0.1669293 in) |
| `noinfil_m2` | control: same storm, no layer | 58.246525 ac-ft (1.9999993 in) |

## Results

One core, oneMKL, Intel math library (`--require-intel-libm`):

| Variant | L1 | Water surface, flow | Infiltration | Precipitation, Precip Excess | Excess |
|---|---|---|---|---|---|
| `cn_reset24_m2` | 69/87 | bitwise | bitwise | bitwise | bitwise |
| `cn_reset05_m2` | 71/87 | bitwise | bitwise | bitwise | bitwise |
| `cn_clamp_m2` | **87/87 (L1)** | bitwise | bitwise | bitwise | bitwise |
| `noinfil_m2` (control) | 68/85 | bitwise | — | bitwise | — |

`cn_clamp_m2` is whole-file **L1**. The reset fixtures are **L2**: their remaining non-bitwise
datasets (residual and iteration diagnostics, face velocities near 1e-7 ft/s, and four
volume-error attributes) are the same as in the rain-only control and belong to stage a1.

Before #21 (#20 at merge: 68/87, 70/87 and 86/87), `Cell Cumulative Excess Depth` differed in 14,
14 and 246 of 42,834 values by at most 1.95e-17 in, in cells where native excess is 0 or within
two roundings of it. The cause was the per-cell gridded rain rate: native sums a cell's
interpolation stencil as a four-lane vector reduction, `(lane0 + lane2) + (lane1 + lane3)`, and the
sequential sum differed in the last bit in a few cells (the same cells in every variant). See
`GriddedRain::column`.

## Admission basis (HEC example projects)

Default-on admission is qualified on HEC example projects; large models (for example the
regional benchmark watersheds) are benchmarks and coverage only.

**HEC examples with 2D infiltration.** A scan of every geometry HDF in the HEC-RAS 6.6 and 7.0
example sets (`RasExamples`, 57 geometries each) finds one geometry with a 2D infiltration layer:
BaldEagleCrkMulti2D g09 (plan p06), which carries an SCS curve-number layer and a
percent-impervious layer. No HEC example uses deficit and constant or Green-Ampt.

**BaldEagleCrkMulti2D p06.** Not usable as a qualification basis yet. Turning its breach off is not
enough: the 2D precheck still refuses the plan for
- the Sayers Dam SA/2D connection inside the one mesh (`geometry.same_mesh_connection`);
- its land-cover calibration region (`geometry.calibration_region_output`);
- Courant-controlled stepping with infiltration (`geometry.2d_infiltration`, until
  `RAIN_COURANT_CURVE_NUMBER` is qualified, and, because its run reaches the 24-hour reset time,
  `RAIN_COURANT_CURVE_NUMBER_RESET`; see [Courant stepping](#courant-stepping));
- its percent-impervious layer under Courant stepping (`RAIN_COURANT_PERCENT_IMPERVIOUS`; it has
  a refusal of its own, `geometry.2d_percent_impervious`, only with the switch of
  [Native rounding forms](#native-rounding-forms-switch-off-by-default) on).

Its percent-impervious layer has exactly the admitted form ([Percent impervious](#percent-impervious)).
A disclosed p06 derivation (breach off, fixed 20-second step) becomes a qualification case once
the same-mesh connection and the calibration-region output are admitted. Until
then the basis is the Chippewa_2D derivation below.

**Chippewa_2D p02 (derived).** The basis for the curve-number admission. Disclosed derivation,
built only with ras-commander APIs:
- `RasExamples.extract_project`; sediment off; one core; fixed 2-minute step and mapping
  interval; `RasMap.set_project_projection`; a 4-hour run;
- a uniform two-burst gridded storm (1 inch over minutes 31-60, 1 inch over minutes 121-150);
- a curve-number layer copied from the project land cover with RASMapperLib, associated with g01
  and processed by `RasMap.recompute_property_tables`.

Native references: HEC-RAS 7.0.2 (Windows), `RasCmdr.compute_plan(num_cores=1)`. Re-run on
private `main` 7a1d82f with oneMKL, one thread and `--require-intel-libm`: 68/87, 70/87 and 86/87,
the same as at merge. With the four-lane rain stencil sum (#21): 69/87, 71/87 and **87/87**; the
control stays 68/85.

### Why L2, and what L1 takes

Issue #21 is closed. The `Cell Cumulative Excess Depth` residue followed four cells (five in the
clamp variant) whatever their curve-number parameters, so it came from the per-cell gridded rain
rate fed into the capped loss, r - (r x dt) x (1/dt). Native sums a cell's interpolation stencil
as a four-lane vector reduction; with that order every infiltration dataset is bitwise, and
`cn_clamp_m2` is whole-file L1.

The reset fixtures stay L2 for the same residual and iteration diagnostics as the no-infiltration
control (68/85): that is the rain-only gap of stage a1, which the rain rate does not affect. L1 for
them follows native 7.0.2's rain residual arithmetic.

### Gated form

Curve-number infiltration has no opt-in of its own. Inside the qualified form (above and
[Scope guard](#scope-guard)) it runs whenever gridded rainfall runs; outside it, it is refused.
Gridded rainfall is admitted by default in its qualified form
([2d-rain-adaptive.md](2d-rain-adaptive.md#default-admission)), so curve-number infiltration in the
qualified form is default-on with it (approved 2026-12-06; switch `route::admitted::RAIN_CURVE_NUMBER`).

**Condition.** Any change to the rain path re-runs the three curve-number fixtures and the
no-infiltration control. No L1 count may fall, and the `Cell Cumulative Excess Depth` differences
may only shrink. Met by #21: the excess differences went from 14, 14 and 246 values to 0.

## Percent impervious

HEC-RAS 7.0 can associate a land-cover layer as the geometry's **% Impervious** layer. Geometry
preprocessing then writes a per-area group, `Geometry/2D Flow Areas/<area>/Percent Impervious`,
with three members: `Cell Center Classifications`, `Face Center Classifications` and
`Percent Impervious` (binary32 percent per cell, after RASMapper's composite sampling). The
engine admits this group beside a qualified curve-number layer.

### Rules

Our own rules, with constants as assumptions, checked against HEC-RAS 7.0.2 Windows runs:

- **Pervious fraction.** The hydrology reader widens each cell's binary32 percent to binary64 and
  stores f = 1 - (PI / 100) where PI >= 0. Otherwise the default f = 1 stays.
- **Loss.** The curve-number step runs only on cells with f > 0, on the **gross** rain rate. Its
  state (cumulative rainfall, infiltrated depth, stored excess, reset) is that of a fully pervious
  cell. On a cell with f <= 0 the infiltration rate stays 0.
- **Surface excess.** The excess rate routed to the cell is max(r - f x infiltration rate, +0),
  and the cumulative excess sums that rate times the step.
- **Output.** `Cell Cumulative Infiltration Depth` is binary32 of (f x 12) x depth: the factor
  multiplies first, so the order matters when f is not 1.
- **Switch.** [Native rounding forms](#native-rounding-forms-switch-off-by-default) has the other
  forms of f and of the reported depth; no native reference held separates them from these.
- **f = 1.** Every product is exact, so a curve-number plan without the layer, or a fully
  pervious cell, is bitwise unchanged.

### Fixture and results

The only HEC example with a percent-impervious layer is BaldEagleCrkMulti2D g09 (p03, p06). Its
area BaldEagleCr carries exactly the qualified form: the three members (18,066 cells, binary32,
0 to 100, none negative) beside a curve-number layer with the single 24-hour reset row. Both plans
are still refused for other features, so the basis is two disclosed derivations of the
curve-number fixture `cn_reset24_m2` (same storm, step, mapping and curve-number layer):
per-class `Percent Impervious` set on the project land-cover layer with RASMapperLib, the
geometry's % Impervious association pointed at that layer, then
`RasMap.recompute_property_tables`. Native references: HEC-RAS 7.0.2,
`RasCmdr.compute_plan(num_cores=1)`.

| Variant | Mesh classes (open water, deciduous forest, woody wetlands) | Cells at 0 / 100 / partial |
|---|---|---|
| `pi_a_m2` | 0, 100, 40 percent | 126 / 4 / 224 |
| `pi_b_m2` | 20, 55, 100 percent | 0 / 9 / 345 |

Against the curve-number base, the layer changes native `Cell Cumulative Infiltration Depth` in
23,940 (`pi_a`) and 37,170 (`pi_b`) of 52,393 values, by up to 1.2 in, and the water surface by up
to 1.6 ft. Native infiltration is exactly 0 in every fully impervious cell.

One core, oneMKL, Intel math library (`--require-intel-libm`):

| Variant | L1 | Water surface, flow | Infiltration | Precipitation | Excess |
|---|---|---|---|---|---|
| `pi_a_m2` | 68/87 | bitwise | bitwise | bitwise | 3 values differ, at most 9.76e-18 in |
| `pi_b_m2` | 69/87 | bitwise | bitwise | bitwise | bitwise |

The level is **L2**, the same as the curve-number base (`cn_reset24_m2`, 68/87, re-run on the
same build). The other non-bitwise datasets (residual and iteration diagnostics, face velocities
up to 2.4e-7 ft/s, and the volume-error attributes, within 2e-8 acre-ft) are those of the
rain-only control and belong to stage a1. The excess residue is the curve-number one (issue #21),
and it shrinks with an impervious part.

### Scope

Admitted: exactly the three native members, beside a qualified curve-number layer, in the
qualified curve-number plan context. Refused with `geometry.2d_percent_impervious`: other
members, no infiltration layer, or a deficit-and-constant layer. The plan context refuses
through the curve-number key. Under Courant-controlled stepping, with
`FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`, the qualified layer is refused with
`geometry.2d_percent_impervious` as well, until
`route::admitted::RAIN_COURANT_PERCENT_IMPERVIOUS` (see [Courant stepping](#courant-stepping)).

## Deficit-and-constant qualification

The six Chippewa_2D p02 derivatives share a four-hour, single-area diffusion-wave plan
with sediment disabled, a fixed 120 s step, and a 1 in gridded storm from minute 30 to
minute 60. The mapping interval is 30 minutes, hydrographs and profiles use 10 minutes,
and computation output uses 2 minutes. The projection is NAD83 USGS Albers in US survey
feet. The three compiled land-cover classes use uniform authored parameters for each
variant. All six compiled layers retained their parameters in the HEC-RAS 7.0.2 output.

The base inputs are 0.25 in initial deficit, 1.0 in maximum deficit and 0.10 in/hr
constant rate. Four variants change the initial deficit to 0.50 in, the constant rate to
0.25 in/hr, the constant rate to zero, or the initial deficit to zero, respectively. The
rain-below-rate variant starts saturated and uses a 3 in/hr constant rate. Both solvers used each compiled bundle.
Native execution used RasSlurm and Wine. The engine used oneMKL. Both ran on one core.

| Variant | Max water-surface difference (ft) | Max relative flow difference | Volume gap (% of inflow) | Bitwise HDF datasets | Native execution (s) | Engine solve (s) |
|---|---:|---:|---:|---:|---:|---:|
| base | 0 | 0 | 6.12584e-11 | 72/88 | 8.149 | 0.818 |
| initial | 0 | 0 | 2.98975e-10 | 72/88 | 8.177 | 0.957 |
| rate | 0 | 0 | 0 | 71/88 | 7.960 | 0.679 |
| zero-rate | 0 | 0 | 4.82324e-10 | 72/88 | 7.441 | 0.681 |
| saturated | 0 | 0 | 2.29458e-10 | 72/88 | 9.653 | 0.561 |
| below-rate | 0 | 0 | 2.70364e-10 | 73/88 | 8.927 | 0.507 |

Native times come from the execution receipts. Engine times include container startup.
All six meet the 0.02 ft and 0.1% campaign thresholds. Precipitation, infiltration, excess
and percolation arrays match bitwise, and all 88 compared HDF datasets are present. The
whole-file comparator returned L2 for the remaining diagnostics. In the below-rate case,
multiplying the signed deficit by the negative step reciprocal preserves the positive
rounding in surface excess. Percolation can restore deficit while water infiltrates.
The three-hour dry tail contains no evapotranspiration, and the cumulative percolation
values hold steady over it.

These references admit the layer by default (`route::admitted::DEFICIT_CONSTANT_DIFFUSION_WAVE`)
on a HEC-RAS 7.0 plan in that form without a percent-impervious layer. Re-graded on Linux with
the default admission (no opt-in), the base variant is unchanged: L2, 72/88 datasets bitwise,
zero water-surface and flow differences, and bitwise loss series.

**Fixed-step SWE-ELM.** The base inputs on the same plan with the SWE-ELM equation set (one
core, oneMKL, Linux) are L2: maximum water-surface difference 0.00152588 ft, maximum relative
flow difference 2.49e-5, volume gap 3.47e-6% of inflow, no wet/dry disagreement, 58/88 datasets
bitwise. The precipitation, infiltration, excess and percolation series are bitwise. The layer is
admitted by default there as well (`route::admitted::DEFICIT_CONSTANT_SWE_ELM`); the SWE-ELM
gridded rain keeps its own opt-in (`event.2d_rainfall`). Beside a percent-impervious layer,
deficit and constant keeps its opt-in on both equation sets: no native reference of that form
was produced (the public RAS Commander API sets no land-cover percent impervious).

## Green-Ampt

**Rule (fitted to HEC-RAS 7.0.2 output, our own form).** Per cell, with the suction head `psi`
(in), the saturated and initial water contents and the saturated conductivity `K` (in/hr), all
widened from binary32 and converted to feet and ft/s by the deficit-and-constant unit factors,
`S = psi x (theta_s - theta_i)`. A step with rain solves the ponded Green-Ampt form

    F1 - F0 - S ln((S + F1) / (S + F0)) = K dt

from the cumulative infiltration `F0` (Newton from an upper bound, which decreases
monotonically to the root) and infiltrates `min(F1 - F0, P)`, the rest of the step's rain `P`
being excess. Only rain infiltrates: a dry step infiltrates nothing and keeps the state, and
ponded water is not infiltrated (the native cumulative depth stays flat after the rain on cells
13 ft deep). The residual water content and the pore-size index are read and checked
(`theta_r <= theta_i <= theta_s <= 1`, index > 0) but not used. Outputs are the curve-number
pair, `Cell Cumulative Infiltration Depth` and `Cell Cumulative Excess Depth` (inches,
binary32). Note that the compiled layer stores per-cell binary32 values that differ from the
authored ones in the last digits (0.30002266 in/hr for an authored 0.3).

**References.** Chippewa_2D p02 with a Green-Ampt layer on every land-cover class, the same
four-hour plan and 1 in storm as the deficit-and-constant references, 2-minute mapping output,
one core, oneMKL, Linux, `--allow-unqualified-feature geometry.2d_infiltration_green_ampt`:

| Variant | psi (in) | K (in/hr) | theta_i | theta_s | Max WSE diff (ft) | Max rel flow diff | Volume gap (% inflow) | Max loss diff (in) | Bitwise datasets | Level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| loam | 6.0 | 0.30 | 0.20 | 0.46 | 6.10e-5 | 1.07e-7 | 6.04e-9 | 7.2e-7 | 56/87 | L2 |
| clay | 10.5 | 0.03 | 0.28 | 0.43 | 6.10e-5 | 1.08e-7 | 2.76e-9 | 3.6e-7 | 58/87 | L2 |
| sand | 2.5 | 1.80 | 0.10 | 0.41 | 0 | 0 | 2.70e-10 | 0 | 72/87 | L2 |
| loam, SWE-ELM | 6.0 | 0.30 | 0.20 | 0.46 | 6.65e-3 | 6.04e-6 | 3.16e-7 | 7.2e-7 | 43/87 | L2 |
| near saturation | 6.0 | 0.30 | 0.44 | 0.46 | 0.0777 | 2.21e-2 | 1.77e-5 | 1.79e-2 | 41/87 | fails |

**Gap: a soil near saturation.** With a moisture deficit of 0.02, native infiltrates more than
the ponded form from the second wet step on (cell 0: 0.0287318 in against 0.0273471 in, then
about 1.4e-3 to 1.6e-3 in more per step; 0.0179 in more after 15 steps). The first step matches
to the binary32 output. Back-fitting the step to the form gives a suction-deficit product that
grows from 0.120 in to 0.162 in over the storm; a constant `S` and `K` do not fit (residual
3.2e-4 in). The extra infiltration appears only where the Brooks-Corey conductivity of the
initial water content is large (here 0.17 in/hr against under 1e-4 in/hr in the other three
soils), so it is likely a redistribution of the initial soil water that uses the residual
content and the pore-size index; the exact rule is not established. Until it is, Green-Ampt
stays behind `--allow-unqualified-feature geometry.2d_infiltration_green_ampt`, and a run near
saturation is not expected to be within L2.

## Scope guard

The 2D precheck reads each area's infiltration members and `Properties` names and refuses:

| Key | When |
|---|---|
| `geometry.2d_infiltration_deficit_constant` | a deficit-and-constant layer outside its admitted form: the expected cell datasets and no `Properties`, without a percent-impervious layer, on a fixed-step 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall (admitted by default; results include base-output cumulative percolation depth in inches). Beside a native percent-impervious layer on SWE-ELM, `--allow-unqualified-feature geometry.2d_infiltration_deficit_constant` admits it for qualification. |
| `geometry.2d_infiltration_green_ampt` | a Green-Ampt layer. Pass `--allow-unqualified-feature geometry.2d_infiltration_green_ampt` for exactly the eight native members (no `Properties`) without a percent-impervious layer, on a fixed-step 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall. Any other layer or context stays refused. |
| `geometry.2d_percent_impervious` | a percent-impervious layer (area or top level) other than exactly its three native members beside a qualified curve-number layer; with the rounding switch on, the qualified layer under Courant-controlled stepping |
| `geometry.2d_infiltration` | any other layer; a curve-number layer whose members are not exactly the five per-cell datasets plus `Properties`, or whose only property is not `SCS Initial Loss Reset Time`; a curve-number layer on a plan with 1D reaches, another equation set, more than one 2D area, Courant-controlled stepping, or without gridded rainfall. A top-level group with an active area layer also refuses (see below). |

### Courant stepping

The engine never repeats a Courant-controlled step. This is our assumption, checked against
HEC-RAS 7.0.2 results (see [2d-rain-adaptive.md](2d-rain-adaptive.md), "No step is repeated"):
the controller only sets the size of the *next* step from the observed Courant number, and the
observed step stays accepted (`adaptive::NativeStepController::accept`). So the loss state needs no rollback. The adaptive run
routes each step's rain through `LossState::route_trial` once and commits it with `accept_trial`
after the step, exactly as on a fixed step. With `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` the Courant
result tree writes `Cell Cumulative Infiltration Depth` and `Cell Cumulative Excess Depth` at the
base output rows, as the fixed-step tree does.

Admission is held by three switches in `route::admitted`, all `false`:

- `RAIN_COURANT_CURVE_NUMBER`: the curve-number layer under Courant stepping, until a native
  reference with this form is L2 or better. The basis is the disclosed Courant derivations of
  `cn_reset24_m2` (Chippewa_2D p02 with the `702_adapt_rain` Courant controls: maximum 1.5,
  minimum 0.45, 5 steps to double, 2 doublings, 2 halvings; 30-minute mapping interval).
- `RAIN_COURANT_CURVE_NUMBER_RESET`: a run as long as the layer's `SCS Initial Loss Reset Time`
  or longer, where a dry cell can reset its initial loss under a variable step. Such a run stays
  refused with `geometry.2d_infiltration` after `RAIN_COURANT_CURVE_NUMBER` opens. The switch
  opens only on an engine run graded across a reset under Courant stepping against the stock
  BaldEagleCrkMulti2D p06 native; the Chippewa references run 4 hours against a 24-hour reset
  and never reach one.
- `RAIN_COURANT_PERCENT_IMPERVIOUS`: a percent-impervious layer beside the curve-number layer
  under Courant stepping (refused with `geometry.2d_percent_impervious`).

For qualification runs, which need `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` (without it neither gate
waives anything), `--allow-unqualified-feature geometry.2d_infiltration.courant` waives the
curve-number refusal only when Courant stepping is the plan's one infiltration issue (a 2D-only
diffusion-wave plan with one 2D area and gridded rainfall), and
`--allow-unqualified-feature geometry.2d_percent_impervious.courant` waives only the
percent-impervious refusal under Courant stepping. A waived gate is listed in the capability
report and the run receipt, the run is marked unqualified, and it carries no qualified-form
provenance. Neither gate waives another refusal or applies to a plan with 1D reaches.

**Geometry-level layer groups.** The capability report refuses a top-level
`Geometry/Infiltration` or `Geometry/Percent Impervious` group when any 2D area carries
infiltration or impervious parameters. The report uses the corresponding infiltration or
percent-impervious refusal key, even when the per-area layers qualify. The rainfall opt-in
leaves these refusals in place. The reference plan HDFs use per-area datasets. When no area
carries infiltration or impervious parameters, the capability report lists the group as
`geometry.infiltration_layer_unused` without refusing the plan.

## Still to establish

- Deficit and constant with Courant stepping, evapotranspiration, or a percent-impervious
  layer.
- Green-Ampt near saturation (the rule above), with a percent-impervious layer, or under
  Courant stepping.
- A native reference for Courant stepping with curve-number infiltration.
- A curve-number layer in a plan with no meteorology and no precipitation hydrographs
  (BaldEagleCrkMulti2D p03): native never solves it; admission waits for a native comparison.
- 6.6 rule set: the same rules are expected (the 6.6 code is the same); no 6.6 references yet.
