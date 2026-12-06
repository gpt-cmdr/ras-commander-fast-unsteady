# 2D infiltration (HEC-RAS 7.0.2)

Stage b of [2d-rain-adaptive.md](2d-rain-adaptive.md). The engine admits one infiltration form:
an **SCS curve-number** layer on a 2D-only diffusion-wave plan with one 2D flow area, a fixed
time step and gridded rainfall. Every other infiltration or impervious layer is refused before
any output is written (see [Scope guard](#scope-guard)).

Because rainfall itself is still refused by default (`event.2d_rainfall`, L2), a curve-number
plan runs only with `--allow-unqualified-feature event.2d_rainfall`. The infiltration guard adds no
opt-in of its own: inside the qualified form it admits the layer, outside it refuses.

## Methods in public models

HEC-RAS 7.0 offers three 2D infiltration methods on a land-cover-style layer referenced from the
geometry (`Geometry/2D Flow Areas/<area>/Infiltration`), plus an optional percent-impervious layer.
A scan of the public models available to this project:

| Method | Per-cell datasets | Public models |
|---|---|---|
| SCS curve number | Curve Number, Abstraction Ratio, Minimum Infiltration Rate; property `SCS Initial Loss Reset Time` | BaldEagleCrkMulti2D p06 (HEC example; refused here for its breach), FEMA eBFE UPGU4 (2D diffusion wave, 24 h reset) |
| Deficit and constant | Initial Deficit, Maximum Deficit, Potential Percolation Rate | LWI models (Bayou Cocodrie, Macon, Boeuf, Teche, Atchafalaya, Mermentau, Vermilion), all SWE-LIA, SWE-ELM or mixed |
| Green-Ampt | Wetting Front Suction, Saturated Hydraulic Conductivity, soil water contents | none found |

The curve-number method on diffusion wave is the form that public 2D-DW models use, so it is
qualified first. Deficit and constant follows (its public models are shallow-water plans).

## Native rules

Checked against HEC-RAS 7.0.2 Windows runs. Per cell and accepted step, in
binary64, with the step's gross rain rate r (ft/s), step dt (s) and depth P = r x dt:

- **Parameters.** The curve number is clamped to [30, 100]. Retention S = (1000 / CN - 10) / 12 ft;
  the initial abstraction is ratio x S; the minimum rate is in/hr / 12 / 3600 ft/s.
- **Loss.** The cumulative rainfall grows by P. While it does not exceed the initial abstraction,
  all of P infiltrates and the rate is P x (1/dt). Above it, the SCS excess of the cumulative
  rainfall is (Pcum - Ia)^2 / ((S + Pcum) - Ia), and the rate is the stored excess plus P less that
  SCS excess, times 1/dt, floored at the minimum rate and capped at P x (1/dt). The infiltrated
  depth grows by rate x dt; the stored excess becomes the cumulative rainfall less the infiltrated
  depth.
- **Reciprocal.** Native multiplies by the reciprocal of the step instead of dividing. The two
  differ in the last bit, which is visible in the excess series (575 of 42,834 values in the 24 h
  fixture with a division, 14 with the reciprocal).
- **Surface excess.** The excess rate routed to the cell is max(r - infiltration rate, +0). With
  the cap, the difference is one rounding of r either side of zero; native keeps the positive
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
  binary32 of 12 x the binary64 depth in feet. Attributes, in native order: Can Interpolate =
  False, Can Plot, Columns, Coverage = Average, Location, Maximum and Minimum Value of Data Set,
  Name, Orientation, Rows = Time, Units = in.

The reciprocal and the surface-excess floor were identified against the 7.0.2 runs below, which
confirm every rule for the default rule set. The minimum-rate floor and the rain-rate cap are both
required to match 7.0.2 (removing either breaks the infiltration series); the `cn_clamp` fixture
admits the curve-number clamp but cannot exclude every alternative.

## Fixture

Chippewa_2D p02 (HEC example project via `RasExamples.extract_project`), as the rain fixture:
sediment off, one core, 2-minute fixed step and 2-minute mapping interval, project projection set
with `RasMap.set_project_projection`, 4-hour run. Storm: one-minute gridded frames, uniform in
space, 1 inch over minutes 31-60 and 1 inch over minutes 121-150.

The curve-number layer is built from the project's land cover with RASMapperLib
(`LandCoverLayer.CreateCopy` for the SCS curve-number type, then per-class parameters), associated
with g01, and processed by `RasMap.recompute_property_tables`. Native references: HEC-RAS 7.0.2,
`RasCmdr.compute_plan(num_cores=1)`.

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
| `cn_reset24_m2` | 68/87 | bitwise | bitwise | bitwise | 14 values differ, at most 1.95e-17 in |
| `cn_reset05_m2` | 70/87 | bitwise | bitwise | bitwise | 14 values differ, at most 1.95e-17 in |
| `cn_clamp_m2` | 86/87 | bitwise | bitwise | bitwise | 246 values differ, at most 1.95e-17 in |
| `noinfil_m2` (control) | 68/85 | bitwise | — | bitwise | — |

The equivalence level is **L2** (accepted). The first difference is in
`Cell Cumulative Excess Depth` (row 16, the first rain step): 14, 14 and 246 of 42,834 values
differ, by at most 1.95e-17 in (two roundings of the rain rate times the step, 9.76e-18 in each),
and only in cells where native excess is exactly 0 or within those roundings of it; every value
where native exceeds 1e-6 in is bitwise.
These are the reciprocal-cap roundings above; the likely cause of the remaining few is a last-bit
difference in the gridded rain rate itself, which the binary32 rainfall output cannot show. The
other non-bitwise datasets in the reset fixtures (residual and iteration diagnostics, face
velocities near 1e-7 ft/s, and four volume-error attributes) are the same as in the rain-only
control and belong to stage a1.

## Scope guard

The 2D precheck reads each area's infiltration members and `Properties` names and refuses:

| Key | When |
|---|---|
| `geometry.2d_infiltration_deficit_constant` | a deficit-and-constant layer |
| `geometry.2d_infiltration_green_ampt` | a Green-Ampt layer |
| `geometry.2d_percent_impervious` | a percent-impervious layer (area or top level) |
| `geometry.2d_infiltration` | any other layer; a curve-number layer whose members are not exactly the five per-cell datasets plus `Properties`, or whose only property is not `SCS Initial Loss Reset Time`; a curve-number layer on a plan with 1D reaches, another equation set, more than one 2D area, Courant-controlled stepping, or without gridded rainfall |

Courant-controlled stepping with infiltration is refused because the adaptive run does not yet
carry the loss state.

## Still to establish

- The last 14 (reset) and 246 (clamp) excess values (low priority): compare the
  native per-step rain rate (not observable in the output) or find a fixture whose rate has no
  rounding.
- Deficit and constant on diffusion wave, then shallow-water plans; Courant stepping with
  infiltration; percent impervious.
- 6.6 rule set: no 6.6 references yet.
