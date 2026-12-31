# 2D infiltration (HEC-RAS 7.0.2)

Stage b of [2d-rain-adaptive.md](2d-rain-adaptive.md). The default infiltration form is an
**SCS curve-number** layer, optionally with its **percent-impervious** layer
([Percent impervious](#percent-impervious)), on a 2D-only diffusion-wave plan with one 2D flow
area, a fixed time step and gridded rainfall. **Deficit and constant** without a
percent-impervious layer is admitted by default in the same form, on diffusion wave and on
fixed-step SWE-ELM ([qualification](#deficit-and-constant-qualification)). **Green-Ampt** without a
percent-impervious layer is admitted by default in that form too, under continuous rain and with
dry spells ([Green-Ampt](#green-ampt)).

Gridded rainfall is admitted by default inside its qualified form (HEC-RAS 7.0 or 6.6 rule set, 2D-only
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
on diffusion wave and fixed-step SWE-ELM, and then Green-Ampt on both.

## Rules

These rules are our own, and their constants are assumptions until HEC-RAS results confirm them.
They are checked against HEC-RAS results (the HEC-RAS 7.0.2 Windows runs below). Per cell and accepted step,
in binary64, with the step's gross rain rate r (ft/s), step dt (s) and depth P = r x dt:

- **Parameters.** The curve number is clamped to [30, 100]. Retention S = (1000 / CN - 10) / 12 ft;
  the initial abstraction is ratio x S; the minimum rate is in/hr / 12 / 3600 ft/s.
- **Loss.** The cumulative rainfall grows by P. While it does not exceed the initial abstraction,
  all of P infiltrates and the rate is P x (1/dt). Above it, the SCS excess of the cumulative
  rainfall is (Pcum - Ia)^2 / ((S + Pcum) - Ia), and the rate is the stored excess plus P less that
  SCS excess, times 1/dt, floored at the minimum rate and capped at P x (1/dt). The infiltrated
  depth grows by rate x dt; the stored excess becomes the cumulative rainfall less the infiltrated
  depth.
- **Reciprocal.** The engine multiplies by the reciprocal of the step instead of dividing, as the Windows
  build of HEC-RAS 7.0.2 does ([its Linux build divides](#windows-and-linux-builds-of-hec-ras-702)). The two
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

### Windows and Linux builds of HEC-RAS 7.0.2

The two builds round the loss rate below the initial abstraction differently: Windows takes `P x (1 / dt)` and
Linux takes `P / dt`. The hydraulic effect of one rounding is nil, but it decides which dry cells keep a
rounding of the rain rate as surface excess. Those cells seed the step's active grid, and above 30 percent of the
mesh HEC-RAS drops that grid for the whole mesh. The two builds can then take a different local re-solve grid.

| Native result, one core | Differing `Cell Cumulative Excess Depth` values, `P x (1 / dt)` | `P / dt` |
|---|---:|---:|
| `cn_reset24_m2`, Windows | **0** | 575 |
| `cn_reset24_m2`, Linux (same input) | 575 | **0** |
| 293k-cell rain plan, Linux, at 90 minutes (of 292,677 cells) | 291,646 | 4,568 |

The two natives of `cn_reset24_m2` differ from each other in the same 575 values and in no water surface.

`--cn-loss-mode linux` (or its environment fallback `FAST_UNSTEADY_CN_LOSS_DIVIDES=1`) takes the
Linux form, for a comparison with a Linux result. `--cn-loss-mode windows` (the default when both
the flag and environment variable are omitted) keeps the Windows form on every platform; an invalid
flag or environment value is refused (exit 2). A run with the Linux form prints a note, and every
solve receipt records `cn_loss_mode` (`"windows"` or `"linux"`), `cn_loss_divides`, and
`engine_report.accuracy_tier_inputs.cn_loss_mode`. On the 293k-cell rain plan (diffusion wave, 3 h)
against the Linux native, the default form leaves two cells above 0.01 ft (0.0121 ft); with
`--cn-loss-mode linux` every reported water surface equals the native's (`0.0000 ft` L2).

Not established: which form each build takes above the initial abstraction (the results held give the same bits
either way), and whether the builds differ for the deficit-and-constant and Green-Ampt methods. The switch
changes neither. The device loss step of `gpu-amg-vram` has only the default form, so with the switch on the
loss runs on the host.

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

**BaldEagleCrkMulti2D p06.** Stock p06 runs by default: gridded rain, the curve-number layer
with its 24-hour reset and the percent-impervious layer under Courant stepping, beside the Sayers
Dam gate inside the one mesh and its land-cover calibration region. Its breach record is not
active (`Breach Loc` ends in `False`), and a native with the breach turned off is identical to
stock on all 246 datasets. Against the one-core HEC-RAS 7.0.2 result of stock p06 (120 h), the
engine with no opt-in and no switch (oneMKL, one thread) is **L2**:

| Plan | Water surface, max | Flow, max rel | Volume gap | Bitwise datasets |
|---|---:|---:|---:|---:|
| stock p06 | 0.00067 ft | 5.2e-6 | 3.8e-7 % | 137/246 |
| p06 without its region, curve-number and impervious layers | 0.00031 ft | 6.7e-5 | 3.6e-8 % | 121/214 |
| p06 on a fixed 20 s step, region removed, with / without the layers | 0.0016 / 6.1e-5 ft | 9.8e-6 / 4.2e-5 | | 98/156, 88/154 |

No cell of any of them is 0.01 ft or more from native, and wet and dry cells agree everywhere.
On stock p06, `Cell Cumulative Infiltration Depth` and `Cell Cumulative Precipitation Depth` are
bitwise and `Cell Cumulative Excess Depth` is within 3.6e-15 in, across the 24-hour reset. Its
percent-impervious layer has exactly the admitted form ([Percent impervious](#percent-impervious)).
The earlier 0.20 ft miss on these plans was a recession of a cell cluster far from the dam: a
perched inflow face that has carried water keeps its drop once it is dry, as native's stored face
stage does (`forcing.rs`).

**Chippewa_2D p02 (derived).** The basis for the curve-number admission. Disclosed derivation,
built only with ras-commander APIs:
- `RasExamples.extract_project`; sediment off; one core; fixed 2-minute step and mapping
  interval; `RasMap.set_project_projection`; a 4-hour run;
- a uniform two-burst gridded storm (1 inch over minutes 31-60, 1 inch over minutes 121-150);
- a curve-number layer copied from the project land cover with RASMapperLib, associated with g01
  and processed by `RasMap.recompute_property_tables`.

Native references: HEC-RAS 7.0.2 (Windows), `RasCmdr.compute_plan(num_cores=1)`. Re-run
with oneMKL, one thread and `--require-intel-libm`: 68/87, 70/87 and 86/87,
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
0 to 100, none negative) beside a curve-number layer with the single 24-hour reset row. Stock p06
now runs by default and is L2 (above); the fixed-step basis is two disclosed derivations of the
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
qualified curve-number plan context, or beside a qualified deficit-and-constant layer in its
admitted context ([below](#beside-percent-impervious)). Refused with
`geometry.2d_percent_impervious`: other members, no infiltration layer, or beside
deficit and constant outside its admitted context. The plan context refuses through the
curve-number key. Under Courant-controlled stepping the qualified layer beside a curve-number
layer runs by default (`route::admitted::RAIN_COURANT_PERCENT_IMPERVIOUS`, see
[Courant stepping](#courant-stepping)).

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
core, oneMKL, Linux) are L2: water surface and flow are bitwise, volume gap 1.5e-11% of inflow,
no wet/dry disagreement, 77/88 datasets bitwise. The precipitation, infiltration, excess and percolation series are bitwise. The layer is
admitted by default there as well (`route::admitted::DEFICIT_CONSTANT_SWE_ELM`); the SWE-ELM
gridded rain keeps its own opt-in (`event.2d_rainfall`).

### Beside percent impervious

The percent-impervious layer applies to deficit and constant as to the curve number: the loss
runs on the gross rain rate where the pervious fraction `f = 1 - PI / 100` is positive, the
surface excess is `max(rain rate - f x infiltration rate, +0)`, and the reported infiltration
**and percolation** depths are `(f x 12) x depth` (the percolation scaling is the one new rule;
unscaled, percolation differed by up to 0.037 in). The references are the base deficit-and-constant
inputs with the percent-impervious values patched into the compiled bundle (the public RAS
Commander API sets no land-cover percent impervious), then run by HEC-RAS 7.0.2 (one core, Linux):

| Variant | Percent impervious | Equation set | Max WSE diff (ft) | Max rel flow diff | Volume gap (% inflow) | Loss series | Bitwise datasets | Level |
|---|---|---|---:|---:|---:|---|---:|---|
| by class | 0, 100 or 40 by land-cover class | DW | 0 | 0 | 2.99e-10 | bitwise | 72/88 | L2 |
| varied | varied per cell | DW | 0 | 0 | 5.13e-10 | bitwise | 71/88 | L2 |
| varied, SWE-ELM | varied per cell | SWE-ELM | 5.49e-4 | 5.5e-6 | 2.22e-6 | bitwise | 55/88 | L2 |

No wet/dry disagreement. The pair is admitted by default on both equation sets
(`route::admitted::DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_DIFFUSION_WAVE` and
`DEFICIT_CONSTANT_PERCENT_IMPERVIOUS_SWE_ELM`), in the deficit-and-constant context; a
percent-impervious layer with other members, or beside deficit and constant elsewhere, stays
refused with `geometry.2d_percent_impervious`.

## Green-Ampt

**Rule (fitted to HEC-RAS 7.0.2 output, our own form).** Per cell, with the suction head `psi`
(in), the saturated and initial water contents and the saturated conductivity `K` (in/hr), all
widened from binary32 and converted to feet and ft/s by the deficit-and-constant unit factors,
`S = psi x (theta_s - theta_i)`. The initial water content drains below the wetting front at
the Brooks-Corey conductivity

    Ki = K x Se^((2 + 3 lambda) / lambda),   Se = (theta_i - theta_r) / (theta_s - theta_r)

with the residual water content `theta_r` and the pore-size index `lambda`. A step with rain
solves the ponded Green-Ampt form

    F1 - F0 - S ln((S + F1) / (S + F0)) = K dt

from the water held above the front, `F0 = F - D`: the cumulative infiltration `F` less the
drained depth `D`, which grows by `Ki dt` on every step since infiltration began, wet or dry
(Newton from an upper bound, which decreases monotonically to the root). The step infiltrates
`min(F1 - F0, P)`, the rest of the step's rain `P` being excess; with nothing held above the
front (`F0 <= 0` once drainage has started) the whole step's rain infiltrates. Only rain
infiltrates: ponded water does not (the native cumulative depth stays flat after the rain on
cells 13 ft deep). The parameters are checked
(`theta_r <= theta_i <= theta_s <= 1`, `lambda > 0`). Outputs are the curve-number pair,
`Cell Cumulative Infiltration Depth` and `Cell Cumulative Excess Depth` (inches, binary32). Note
that the compiled layer stores per-cell binary32 values that differ from the authored ones in
the last digits (0.30002266 in/hr for an authored 0.3).

Far from saturation `Ki` is below 1e-4 in/hr and the drainage term is invisible; it is what
closes the near-saturation gap of the earlier rule (0.0777 ft there). Back-solving `D` from each
native step of a near-saturation storm with `K` = 1 in/hr gives `D / (Ki dt)` = 2.000, 3.000,
..., 14.000 on successive wet steps: the drained depth after `n` wet steps is exactly `n Ki dt`.

**Pauses in the rain.** Once a cell has infiltrated, a step whose rain rate `r` is below `K`
(none included) is a pause. Its rain infiltrates whole, and the water behind the front
redistributes after Ogden and Saghafian (1997). The content `theta` behind the front starts at
`theta_s` on the first step of the pause; with `d = theta - theta_i` and the held water `H`

    d(theta)/dt = (d / H) [ r - Ki - ( K(theta) + K G d / H ) ]
    K(theta) = K Se(theta)^(3 + 2/lambda)
    G = psi (Se(theta)^e - Se(theta_i)^e) / (1 - Se(theta_i)^e),   e = 3 + 1/lambda

One step takes the Euler value and the Heun value of this equation. Where the two differ by no
more than 1e-4 the Heun value stands; otherwise a fourth-order Runge-Kutta increment is added to
the Heun value, with the first slope kept from the start of the step. `H` moves linearly over the
step from its value before the step's rain and drainage to the value after them.

Rain at `K` or above after a pause enters through a second front: the same ponded form, from that
front's own depth `F2` (zero at first), with `S2 = psi (theta_s - theta)`. The first front goes on
redistributing with `r = 0` and takes all of the drainage until it is empty. When
`F2 (theta_s - theta) >= H (theta - theta_i)` the second front has reached the first, and the two
become one saturated front holding `F - D`.

The form was found by running it free against the native increments of twelve references, one
cell after another, with no native value fed back. Held water that moves through the stages (not
its value at the start, the end or the middle of the step) is needed by two of them, and the
merge test by three; its place before or after the step's drainage makes no difference on any.

**References.** Chippewa_2D p02 with a Green-Ampt layer on every land-cover class, the same
four-hour plan and 1 in storm as the deficit-and-constant references, 2-minute mapping output,
one core, oneMKL, Linux, default admission (the SWE-ELM rows take `event.2d_rainfall`). Residual
0.05 and index 0.25 unless the variant sets them:

| Variant | psi (in) | K (in/hr) | theta_i | theta_s | Max WSE diff (ft) | Max rel flow diff | Volume gap (% inflow) | Max loss diff (in) | Bitwise datasets | Level |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| loam | 6.0 | 0.30 | 0.20 | 0.46 | 0 | 0 | 2.69e-11 | 6.0e-8 | 67/87 | L2 |
| clay | 10.5 | 0.03 | 0.28 | 0.43 | 0 | 0 | 3.6e-10 | 6.0e-8 | 67/87 | L2 |
| sand | 2.5 | 1.80 | 0.10 | 0.41 | 0 | 0 | 2.7e-10 | 0 | 72/87 | L2 |
| near saturation | 6.0 | 0.30 | 0.44 | 0.46 | 0 | 0 | 1.91e-10 | 6.0e-8 | 68/87 | L2 |
| near saturation, residual 0.25 | 6.0 | 0.30 | 0.44 | 0.46 | 0 | 0 | 3.91e-10 | 6.0e-8 | 68/87 | L2 |
| near saturation, index 0.5 | 6.0 | 0.30 | 0.44 | 0.46 | 0 | 0 | 7.66e-10 | 6.0e-8 | 68/87 | L2 |
| near saturation, index 1.0 | 6.0 | 0.30 | 0.44 | 0.46 | 0 | 0 | 1.61e-10 | 6.0e-8 | 67/87 | L2 |
| near saturation, K 1.0 | 6.0 | 1.0 | 0.44 | 0.46 | 0 | 0 | 1.77e-10 | 7.5e-9 | 69/87 | L2 |
| near saturation, psi 12 | 12.0 | 0.30 | 0.44 | 0.46 | 0 | 0 | 1.23e-10 | 6.0e-8 | 67/87 | L2 |
| theta_i 0.38 | 6.0 | 0.30 | 0.38 | 0.46 | 0 | 0 | 7.28e-11 | 3.0e-8 | 68/87 | L2 |
| loam, SWE-ELM | 6.0 | 0.30 | 0.20 | 0.46 | 0 | 0 | 6.1e-11 | 6.0e-8 | 69/87 | L2 |
| near saturation, SWE-ELM | 6.0 | 0.30 | 0.44 | 0.46 | 0 | 0 | 1.2e-10 | 6.0e-8 | 70/87 | L2 |

Every loss difference is the binary32 output rounding. The two SWE-ELM rows missed or nearly missed
the 0.01 ft bar before the SWE-ELM row-0 and starting-stage changes; with them, water surface and
flow are bitwise.

**Rain after a dry spell.** The same plan with other storms (the gridded record rewritten), and
three references whose single storm is zeroed for some steps and then resumed (`gap3`). Before the
pause rule, those three missed by 0.197 ft, 0.335 ft and 0.383 ft. The soils are those of the table
above; `mid` is the loam with an initial water content of 0.35. Every loss difference is below
2e-6 in, and no wet/dry state differs:

| Variant | Soils | Storm (rain rate, gaps) | Max WSE diff (ft) | Max rel flow diff | Volume gap (% inflow) | Bitwise datasets | Level |
|---|---|---|---:|---:|---:|---:|---|
| four bursts | loam, near saturation, mid | 3 in/hr; gaps of 36, 36 and 56 min | 0 | 0 | at most 2.3e-10 | 67/87 | L2 |
| four bursts | clay | 2 in/hr, same gaps | 6.1e-5 | 0 | 1.0e-9 | 66/87 | L2 |
| four bursts | sand | 12 in/hr, same gaps | 0 | 0 | 5.9e-10 | 69/87 | L2 |
| nine bursts | loam, near saturation, mid | 6 in/hr; gaps of 4 to 8 min | 0 | 0 | at most 3.2e-10 | 68/87 | L2 |
| nine bursts | clay | 4 in/hr, same gaps | 0 | 1.6e-9 | 3.0e-10 | 66/87 | L2 |
| nine bursts | sand | 24 in/hr, same gaps | 0 | 0 | 4.5e-10 | 68/87 | L2 |
| five bursts | loam | 3 in/hr; gaps of 4 to 40 min | 0 | 0 | 3.9e-10 | 67/87 | L2 |
| five bursts | loam | 8 in/hr; gaps of 4 min | 0 | 0 | 1.8e-10 | 68/87 | L2 |
| two bursts | loam | 3 in/hr; a gap of 16 min | 0 | 0 | 3.5e-11 | 68/87 | L2 |
| rain below `K` in the pause | loam | 3, then 0.1, then 3 in/hr | 0 | 0 | 3.1e-10 | 68/87 | L2 |
| varying rate | loam | 0.5, 2, 0.2, 2 and 0.6 in/hr, two gaps | 0 | 0 | 1.6e-10 | 67/87 | L2 |
| `gap3` | loam; near saturation; near saturation, K 1.0 | one storm, interrupted | 0 | 0 | at most 7.1e-10 | 67/87, 68/87, 68/87 | L2 |
| four bursts, SWE-ELM | loam, near saturation | 3 in/hr; gaps of 36, 36 and 56 min | 0 | 0 | 0 | 62/79, 61/79 | L2 |

The remaining non-bitwise datasets are the residual and iteration diagnostics, face velocities and
volume-error attributes that also differ without a loss layer. The rule was found on twelve of these
references. Six were graded afterwards with nothing adjusted, as its independent check: nine bursts
on sand, clay, mid and near saturation, four bursts on mid, and the varying rate.

The layer is admitted by default on both equation sets
(`route::admitted::GREEN_AMPT_DIFFUSION_WAVE` and `GREEN_AMPT_SWE_ELM`).

## Evapotranspiration

A constant rate in in/hr runs by default beside a qualified deficit-and-constant layer without
percent impervious, on a HEC-RAS 7.0 2D-only diffusion-wave plan with one area, a fixed step,
gridded rain, a computed start without 1D-2D warm-up steps, and no structures or storage areas
(`route::admitted::EVAPOTRANSPIRATION_DEFICIT_CONSTANT`). Every other form is refused under
`event.meteorology`, and no opt-in waives it: another mode or unit, Green-Ampt, curve number, no
loss layer, SWE-ELM, SWE-LIA and Courant stepping. The references are Chippewa_2D p02 with the
deficit-and-constant base inputs and a constant evapotranspiration added through the unsteady
flow file's `Met BC=Evapotranspiration` keys, run on one core on Linux:

- **Input.** `Mode=Constant` with `Constant Value` and `Constant Units` runs. In 7.0.2
  `Mode=Point Gage` stops with "Error processing event conditions" and `Mode=Point` with an
  error loading the meteorological stations, so no time-varying form has a native run.
- **Storage.** The plan HDF gains `Event Conditions/Meteorology/Evapotranspiration` (attributes
  `Mode`, `Constant Value` binary32, `Constant Units`, `Units`, `Data Type` `inst-val`, and a 1 x 1
  raster with sentinel extents; `Values` (1, 1), `Timestamp` `01Jan0001 00:00:00.000`, and per area
  `Cell Info`, `Cell Indexes`, `Cell Weights`, `Face Info`, `Face Indexes`, `Face Weights`), and
  `Event Conditions/Meteorology/Attributes` lists it beside the precipitation. The results gain
  `Cell Cumulative Evapotranspiration Depth` (rows by cells, ghost cells included).
- **Rule (fitted to HEC-RAS 7.0.2 output, our own form).** Per cell and step, with the potential
  depth `E = rate x dt`, standing water gives up `min(E, V / A)`: the cell's water volume at the
  start of the step over its surface area. This holds on steps with rain too, and the water leaves
  the cell as a negative source over the step. On a step without rain the soil gives up the rest
  of `E`: the deficit of the deficit-and-constant layer grows by it, up to the maximum deficit.
  On a step with rain the soil gives up nothing. A step counts as dry when the cell's rain rate
  is below 1e-10 ft/s (`evapotranspiration::DRY_RAIN_RATE`). Two references whose rain steps up
  from 1e-8 to 0.3 in/hr fix that threshold between 9.95e-11 and 1.004e-10 ft/s at both 0.5 and
  0.1 in/hr. The trace of about 1e-11 ft/s that the rain interpolation leaves on the step after
  a burst ends is therefore dry. Counting it as rain was what put two earlier references outside
  L2 (0.143 ft and 0.044 ft).
- **Rate.** The reported cumulative depth is the evaporation of surface water only. A cell that
  stays wet grows by the constant value times the elapsed hours: 0.1 in/hr gives 0.00333 in per
  2-minute row (0.4 in after 4 hours). A cell that stays dry reports zero, and a cell that turns
  wet or dry reports part of the rate on some rows. The water taken from the soil is not in this
  dataset. A value of 4.8 with `Constant Units=mm/day` grows by 0.16 per row, the value per hour,
  so the unit is not applied as labeled (reading it as mm/day would give 0.00667 mm per row).
- **Effect.** ET draws down ponded water (13 ft deep cells fall about 0.011 ft per row at the
  4.8 value against a rising reference) and raises the deficit of the loss layer: over the
  4-hour run, deficit-and-constant infiltration rises by 0.0145 in on average at 0.1 in/hr and
  by 0.227 in at the 4.8 value, with excess lower by the same amount and percolation lower by
  0.0008 in and 0.012 in. Water surfaces differ by up to 0.96 ft and 1.59 ft.

Graded with harness/compare.py against HEC-RAS 7.0.2 (one core, oneMKL, Linux, no opt-in). Rain
times are minutes into the 4-hour run; ET is the constant potential rate:

| Reference | Rain | ET (in/hr) | Max WSE (ft) | Max flow (relative) | Volume gap (% of inflow) | Bitwise | Grade |
|---|---|---:|---:|---:|---:|---:|---|
| stock storm | p02 gridded rain | 0.1 | 0 | 1.7e-9 | 5.3e-10 | 63/89 | L2 |
| three bursts | 1.5 in/hr at 20-40, 80-100, 160-176 | 0.5 | 0 | 1.6e-9 | 1.2e-10 | 64/89 | L2 |
| three light bursts | 0.3 in/hr, same times | 0.1 | 0 | 3.4e-9 | 5.7e-10 | 64/89 | L2 |
| three light bursts | 0.3 in/hr, same times | 0.5 | 0 | 0 | 5.5e-11 | 67/89 | L2 |
| rain staircase | 1e-8 to 0.3 in/hr in 4-minute steps, then 4 in/hr | 0.5 | 0 | 0 | 2.3e-10 | 66/89 | L2 |
| rain staircase | the same | 0.1 | 0 | 3.2e-9 | 3.6e-10 | 65/89 | L2 |
| storm with drizzle | 0.3, 0.02, 2, 0.01 and 2 in/hr | 0.3 | 0 | 2.7e-8 | 1.1e-10 | 62/89 | L2 |
| six bursts, initial deficit 0.4 in, maximum 0.6 in | 3, 1, 0.5, 3, 1 and 3 in/hr | 0.8 | 0 | 5.2e-8 | 3.3e-10 | 63/89 | L2 |

The two staircases fixed the dry threshold. The storm with drizzle and the six bursts were graded
afterwards with nothing adjusted, as its independent check. The remaining non-bitwise datasets
are the residual and iteration diagnostics, face velocities and volume-error attributes that also
differ without evapotranspiration. Three HEC-RAS 7.0.2 runs stay refused: a value labelled
`mm/day`, evapotranspiration beside Green-Ampt, and evapotranspiration without a loss layer.

## Curve number without precipitation

A qualified curve-number layer in a plan with no precipitation input (no `Event Conditions/
Meteorology/Precipitation` group and no precipitation hydrograph) is inert in HEC-RAS 7.0.2: the
loss acts only on rain, and native writes no infiltration or excess datasets for it. The engine
reads it the same way and leaves the layer out of the loss checks, by default
(`route::admitted::CURVE_NUMBER_WITHOUT_PRECIPITATION`), when all of these hold:

- the layer is a qualified curve-number layer (the five per-cell datasets and the single
  `SCS Initial Loss Reset Time` property), with no percent-impervious layer or exactly its three
  native members;
- the plan is 2D-only with one 2D area, under the HEC-RAS 7.0 or 6.6 rule set;
- the equation set is diffusion wave or, under the 7.0 rule set, SWE-ELM;
- fixed or Courant-controlled stepping.

Any other layer, a second area, 1D reaches, SWE-LIA or SWE-ELM under the 6.6 rule set keep the old
refusal (`geometry.2d_infiltration`). BaldEagle p03 compiled by HEC-RAS 6.6 has such layers, and its
6.6 native writes no infiltration dataset either. With precipitation the layer is a loss, as above.

**Evidence.** Derived BaldEagleCrkMulti2D p03 (breach off, calibration region removed, Sayers Dam
same-mesh gate kept, the g09 curve-number and percent-impervious layers kept, no precipitation),
one-core HEC-RAS 7.0.2:

| Pair (native against native) | Stepping | Datasets | Bitwise |
|---|---|---:|---:|
| with the two layers / without them | fixed 20 s | 144 | 144 |
| with the two layers / without them | Courant (stock p06 controls) | 204 | 204 |

The engine's run of the same plan is the run without the layers: the layer adds no dataset and
changes no value. Its grade against native is therefore the grade of the plan's other features
(here the experimental same-mesh gate; see
[same-mesh-connections.md](same-mesh-connections.md#parity)).

## Percent impervious without a loss layer

A percent-impervious layer of exactly its three native members, with no infiltration layer in
the same area, has nothing to act on in a plan with no precipitation input. HEC-RAS 7.0.2 and 6.6
write no result dataset for it and change no value. The engine never reads the layer without rain and leaves
it out of the loss checks, by default
(`route::admitted::IMPERVIOUS_WITHOUT_LOSS_OR_PRECIPITATION`), in the scope of
[Curve number without precipitation](#curve-number-without-precipitation): 2D-only, one 2D area,
the HEC-RAS 7.0 or 6.6 rule set, diffusion wave or, under the 7.0 rule set, SWE-ELM, fixed or
Courant step. Another member list, a loss layer beside it, rain, 1D reaches, a second area, SWE-LIA
or SWE-ELM under the 6.6 rule set keep the refusal (`geometry.2d_percent_impervious`).

**Evidence, 7.0 rule set.** Millstone River at Blackwells Mills p08 (USGS ScienceBase, SWE-ELM 2 s fixed step,
area `nearBlackwells`, no precipitation), the first 0.5 h compiled by one-core HEC-RAS 7.0.2:

| Pair (native against native) | Stepping | Datasets | Bitwise |
|---|---|---:|---:|
| with the layer / without it | fixed 2 s | 164 | 164 |

The published plan stays refused for its same-mesh weir-equation overflow under SWE-ELM
(`geometry.same_mesh_connection`; see [known-gaps.md](known-gaps.md)).

**Evidence, 6.6 rule set.** Chippewa_2D p02 from the HEC-RAS 6.6 example projects (diffusion wave,
354 cells, sediment off, no precipitation, the first 4 h, 2-minute output), one-core HEC-RAS 6.6. The
layer has the classes of `pi_a_m2` [above](#fixture-and-results), and 10 percent in every other class:
126 cells at 0, 4 at 100 and 224 between. HEC-RAS 6.6 computed the property tables of both plans of a
pair, with and without the % Impervious association:

| Pair (native against native) | Stepping | Datasets | Bitwise |
|---|---|---:|---:|
| with the layer / without it | fixed 2 min | 84 | 84 |
| with the layer / without it | Courant (1.5 / 0.45) | 123 | 123 |

Under the 6.6 rule set the engine runs both plans with the layer without an opt-in, and its results are
bitwise those of the plans without the layer. With faer, one thread, on Windows with the Rust math
library, `harness/compare.py` grades them L2 against their own 6.6 natives:

| Stepping | Bitwise datasets | Water surface, max | Flow, relative | Volume gap (% of inflow) | Wet/dry disagreements |
|---|---:|---:|---:|---:|---:|
| fixed 2 min | 60/84 | 6.1e-05 ft | 1.1e-07 | 1.2e-09 | 0 |
| Courant (1.5 / 0.45) | 79/123 | 6.1e-05 ft | 1.1e-07 | 1.8e-09 | 0 |

The plans without the layer have the same grades, so the differences are those of the base plan
([6.6 qualification](rulesets.md#66-qualification-on-2026-12-26)).

## Scope guard

The 2D precheck reads each area's infiltration members and `Properties` names and refuses:

| Key | When |
|---|---|
| `geometry.2d_infiltration_deficit_constant` | a deficit-and-constant layer outside its admitted form: the expected cell datasets and no `Properties`, with or without a native percent-impervious layer, on a fixed-step 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall (admitted by default; results include base-output cumulative percolation depth in inches). |
| `geometry.2d_infiltration_green_ampt` | a Green-Ampt layer outside its admitted form: exactly the eight native members (no `Properties`) without a percent-impervious layer, on a fixed-step 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall (admitted by default). Any other layer or context stays refused. |
| `geometry.2d_percent_impervious` | a percent-impervious layer (area or top level) other than exactly its three native members beside a qualified curve-number layer, or beside a qualified deficit-and-constant layer in its admitted context, or alone outside the inert form ([Percent impervious without a loss layer](#percent-impervious-without-a-loss-layer)) |
| `event.meteorology` | an `Event Conditions/Meteorology/Evapotranspiration` group outside its admitted form: a constant in in/hr beside a qualified deficit-and-constant layer without percent impervious, on a fixed-step 7.0 single-area 2D-only diffusion-wave plan with gridded rain, a computed start and no structures or storage areas ([Evapotranspiration](#evapotranspiration)) |
| `geometry.2d_infiltration` | any other layer; a curve-number layer whose members are not exactly the five per-cell datasets plus `Properties`, or whose only property is not `SCS Initial Loss Reset Time`; a curve-number layer on a plan with 1D reaches or more than one 2D area; a curve-number layer without gridded rainfall outside the inert form ([Curve number without precipitation](#curve-number-without-precipitation)); on SWE-ELM, a fixed step (opt-in `geometry.2d_infiltration.swe_elm`), or Courant-controlled stepping that reaches the reset time or has a percent-impervious layer. A top-level group with an active area layer also refuses (see below). |

### Courant stepping

The engine never repeats a Courant-controlled step. This is our assumption, checked against
HEC-RAS 7.0.2 results (see [2d-rain-adaptive.md](2d-rain-adaptive.md), "No step is repeated"):
the controller only sets the size of the *next* step from the observed Courant number, and the
observed step stays accepted (`adaptive::NativeStepController::accept`). So the loss state needs no rollback. The adaptive run
routes each step's rain through `LossState::route_trial` once and commits it with `accept_trial`
after the step, exactly as on a fixed step. The Courant result tree writes
`Cell Cumulative Infiltration Depth` and `Cell Cumulative Excess Depth` at the base output rows, as
the fixed-step tree does.

On **SWE-ELM** the curve-number layer is admitted by default under Courant stepping
(`route::admitted::SWE_RAIN_COURANT_CURVE_NUMBER`), without a percent-impervious layer and for a
run shorter than the layer's reset time. The Chippewa_2D p02 reference is L2 with bitwise water
surface and flow (`geometry.2d_infiltration` in [known gaps](known-gaps.md#major-gaps)).

On **diffusion wave**, admission is held by three switches in `route::admitted`:

- `RAIN_COURANT_CURVE_NUMBER`, **on**: the qualified curve-number layer under Courant stepping
  runs by default in the qualified form (HEC-RAS 7.0 2D-only plan, one area, gridded rain, no
  structures and no storage areas). Basis: a Chippewa_2D p02 curve-number Courant reference
  (Courant maximum 1.5, minimum 0.45, gridded rain, 4 hours) against its one-core HEC-RAS 7.0.2
  native (Linux engine, one thread, oneMKL):

  | Run | Level | Water surface, max | Flow, max | Loss series | Bitwise datasets |
  |---|---|---:|---:|---|---:|
  | default (no opt-in) | L2 | 0 | 0 | infiltration, excess and precipitation bitwise | 105/126 |
  | `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` | L2 | 0 | 0 | infiltration, excess and precipitation bitwise | 104/126 |

  Every computation row is on the native step clock (no shape differs), and the volume gap is
  1.5e-10 % of the inflow basis. The datasets that differ are `Face Velocity` (up to 2.4e-7
  ft/s), the summary `Maximum Face Courant` envelope (up to 0.14 on a face),
  and residual, correction and iteration diagnostics. The receipt names
  `route::admitted::RAIN_COURANT_CURVE_NUMBER` as the qualified form.
- `RAIN_COURANT_CURVE_NUMBER_RESET`, **on**: a run as long as the layer's `SCS Initial Loss
  Reset Time` or longer, where a dry cell can reset its initial loss under a variable step.
  Basis: stock BaldEagleCrkMulti2D p06 (120 hours, 24-hour reset; L2, the loss series bitwise
  across the reset, see the p06 basis above) and the Chippewa_2D p02 curve-number Courant
  reference with its reset cut to 0.5 h, so that cells reset inside its 4-hour run, with and
  without a percent-impervious layer (each L2 with water surface and flow bitwise against its own
  one-core native; 103 of 126 datasets bitwise with both).
- `RAIN_COURANT_PERCENT_IMPERVIOUS`, **on**: a percent-impervious layer beside the curve-number
  layer under Courant stepping. Basis: stock p06 and the same Chippewa_2D derivations, all L2.

None of the three needs `FAST_UNSTEADY_CN_ROUNDING_NATIVE`. The former qualification opt-ins
`geometry.2d_infiltration.courant` and `geometry.2d_percent_impervious.courant` are still accepted;
with the switches on they have no refusal left to waive.

**Geometry-level layer groups.** The capability report refuses a top-level
`Geometry/Infiltration` or `Geometry/Percent Impervious` group when any 2D area carries
infiltration or impervious parameters. The report uses the corresponding infiltration or
percent-impervious refusal key, even when the per-area layers qualify. One `Geometry/Infiltration`
form is admitted under HEC-RAS 6.6 and 7.0, [base overrides](#base-overrides) alone, and a second one
under 7.0, the complete [override-region layer](#override-regions-hec-ras-70). The rainfall opt-in
leaves these refusals in place. The reference plan HDFs use per-area datasets. When no area
carries infiltration or impervious parameters, the capability report lists the group as
`geometry.infiltration_layer_unused` without refusing the plan.

### Base overrides

Regional models often carry a `Geometry/Infiltration/Base Overrides` table: one row per land-cover
and soil class, with the curve number, abstraction ratio and minimum rate edited in the geometry.
HEC-RAS compiles it into the per-cell datasets of each 2D area, and the solver reads those. The
engine does the same:

- A top-level group whose only member is `Base Overrides` is reported as
  `geometry.infiltration_base_overrides` and changes nothing. Any other member still refuses.
- A minimum rate left empty is written as -9999. It sets no floor. The 7.0 rule set does the same for
  exactly -9999: HEC-RAS 7.0.2 gives bitwise the same results for BaldEagle p06 (246 of 246 datasets)
  with -9999 in every cell as with 0. Any other negative rate is refused under 7.0.

Under the HEC-RAS 7.0 rule set the table alone is admitted when every 2D area holds the three per-cell
curve-number datasets (`Abstraction Ratio`, `Curve Number`, `Minimum Infiltration Rate`). HEC-RAS 7.0.2
does not read the table then: BaldEagle p06 gives bitwise the same results with it and without it
([Override regions](#override-regions-hec-ras-70)). Without those datasets the refusal stays.

Two Texas eBFE models were graded against one-core HEC-RAS 6.6: MIDG02 (507,853 cells, with the
table) and UPGU3 (292,677 cells, without it), both with -9999 as the minimum rate in every cell.
Cumulative precipitation and cumulative infiltration are bitwise in every cell and output row (17 and
25 rows). Neither model is at parity in water surface; the reasons are in
[rulesets.md](rulesets.md#66-qualification-on-2026-12-26).

### Override regions (HEC-RAS 7.0)

A geometry with infiltration override regions holds more than the table: the region names
(`Attributes`), their polygons (`Polygon Info`, `Polygon Parts`, `Polygon Points`) and a `Variables`
group with one row of class values per region. HEC-RAS compiles all of it into the per-cell datasets.
In a layer compiled by HEC-RAS 7.0.2, every cell inside the region holds the region's curve number for
its class.

The HEC-RAS 7.0.2 solver does not read the layer. Variants of stock BaldEagleCrkMulti2D p06 that
differ only in these inputs were solved on one core (Linux build, oneMKL):

| Input changed | `Results` datasets bitwise equal to stock |
|---|---:|
| nothing (repeat run) | 246 of 246 |
| complete layer: curve number 99, one region over half the mesh | 246 of 246 |
| complete layer: curve number 30, one region over the whole mesh | 246 of 246 |
| `Base Overrides` alone, curve number 30 | 246 of 246 |
| the same names holding invalid types, indices and coordinates | 246 of 246 |
| a like layer in `Geometry/Percent Impervious`, 100 percent | 246 of 246 |
| control: per-cell curve numbers raised by up to 10 | 100 of 246 |

Under the 7.0 rule set the layer is reported as `geometry.infiltration_base_overrides` and not read,
when all of these hold:

- the group holds exactly `Attributes`, `Base Overrides`, `Polygon Info`, `Polygon Parts`,
  `Polygon Points` and `Variables`;
- `Variables` holds exactly `Abstraction Ratio`, `Curve Number` and `Minimum Infiltration Rate`;
- every 2D area holds those three per-cell datasets.

Apart from [base overrides](#base-overrides) alone, anything else keeps the
`geometry.2d_infiltration` refusal. So does a `Geometry/Percent Impervious`
group (`geometry.2d_percent_impervious`): the layer tested was synthetic, and no layer written by
HEC-RAS was available to confirm its members.

## Still to establish

- Deficit and constant with Courant stepping.
- Green-Ampt with a percent-impervious layer, under Courant stepping, or with
  evapotranspiration.
- Evapotranspiration outside its admitted form: units other than in/hr (the meaning of
  `Constant Units`), a time-varying record, Green-Ampt or no loss layer, Courant stepping,
  SWE-ELM, and restarts.
- A curve-number reset under Courant stepping on SWE-ELM (no reference).
- 6.6 rule set: only the curve-number layer on diffusion wave has 6.6 references
  ([rulesets.md](rulesets.md#66-qualification-on-2026-12-26)); every other loss method is refused.
