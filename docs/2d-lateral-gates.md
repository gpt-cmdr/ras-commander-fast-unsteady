# Lateral gates into a diffusion-wave area

A lateral structure between a finite-difference reach and a diffusion-wave area may carry a
sluice-gate group beside its weir. HEC-RAS 7.0.2 routes each gate opening from the reach to the
2D cells behind it and reports the group as its own series. The engine runs this form by
default when the plan has one finite-difference reach and one diffusion-wave 2D area, the
reach is not also attached to the area directly, and the 1D scheme is finite difference. That
is the form graded below. On the other lateral routes (several 2D areas) the gate group runs
only with `--allow-unqualified-feature structure.lateral_gate_to_2d`, and the run then reports
`unqualified`. A [lateral culvert group](2d-lateral-culverts.md) is admitted the same way,
under `structure.lateral_culvert_to_2d`.

## What runs

- One gate group per lateral structure, beside a plain lateral weir, and no culvert group on
  the same structure (`structure.lateral_gate_to_2d` refuses either). The group is a sluice
  gate (method 0) with a broad-crested spillway, no user curves and no momentum option, and its
  head is referenced to the gate invert (head reference 0). A centerline-referenced head, or
  any other gate type, refuses under `structure.lateral_gate_type`. The openings are a
  prescribed time series (`Gate Openings` in the unsteady flow file).
- The gate law is the one used for lateral gates into storage areas. Free flow is
  `Cs W B sqrt(2 g H)`, with H the head over the invert. When the tailwater submergence is
  between 0.67 and 0.8, the sluice and orifice forms are blended. At 0.8 and above, the orifice
  form applies. A head below 1.25 times the opening (the shallow open-gate regime) stops the run
  under `structure.lateral_gate_weir_transition`.
- Each opening has its own headwater: the reach water line at the opening's centerline
  station. The opening's flow and its slope with respect to the reach stage enter the reach at
  the upstream section of the crest piece that holds that station, inside the
  finite-difference solve. The `Flow Lateral` of that cross section carries the flow. HEC-RAS
  books it there too: on Muncie, station 3000 books at RS 4185.719 and station 3600 at
  RS 3690.809.
- Each opening has its own tailwater. Its width `[station - W/2, station + W/2]` is cut at the
  weir's tailwater face-point stations. The tailwater is the width-weighted stage of the cells
  it crosses, held from the start of the step, counting only cells whose stage is above the
  gate invert (all of them when none is). The flow enters the area through the boundary face of
  each cell it crosses, shared by width. The volume accounting books it as internal inflow or
  outflow of the area. On derived Muncie, an 8 ft opening at station 3600 spans the face point
  at 3599.85: 3.85 ft into cell 538 and 4.15 ft into cell 591. At 3603 the split is 0.85 ft and
  7.15 ft, and at 3605 the opening lies in cell 591 alone.
- Output:
  - `Gate Groups/<name>`: per row, the signed total flow, the opening, the headwater and
    tailwater of the last opening, the mean flowing area, and the flow-weighted submergence. A
    closed gate writes `[0, opening, NaN, NaN, 0, NaN]`.
  - `Structure Variables`: the total gate flow column.
  - `HW TW Segments`: each opening's flow added to the flow of the segment that holds its
    station.
  - `Weir Sta for WS HW/TW`: the mean opening station.

  `Weir Flow` stays the weir alone, as HEC-RAS writes it. HEC-RAS writes no gate dataset under
  `Geometric Info`.

The same rule for the cross-section `Flow Lateral` now also applies to a lateral culvert into
2D: before, the culvert flow was missing there.

## Grade (derived Muncie p03, HEC-RAS 7.0.2 Linux, one core)

The base is Muncie p03 ("Unsteady Run with 2D 50ft Grid"): one finite-difference reach and one
diffusion-wave area, `2D Interior Area`, reached by two plain lateral weirs (RS 13214 and
RS 7300). Both breaches are off and Write Detailed is off. The river then stays below the
RS 7300 crest (944.5 ft), so the area receives only what the fixture adds.

- `lat-culvert-2d` adds one 6 ft circular barrel through RS 7300 at station 3000.
- `lat-gate-2d` adds one 8 ft by 6 ft sluice gate, invert 929.5 ft, at station 3000, with
  sluice coefficient 0.65 and orifice coefficient 0.8, and hourly openings of up to 5 ft. The
  run spans free flow and submerged tailwater.
- `lat-gate2-2d` adds a second opening at station 3600, with openings of up to 6 ft, so the
  area fills higher behind the gate.
- `lat-gate3-2d` and `lat-gate4-2d` move the second opening to 3603 and 3605, either side of
  the face point at 3599.85 plus half the width.

They are graded with no opt-in (Linux, oneMKL, one thread), against HEC-RAS 7.0.2 run under
Wine on one core.

| Fixture | Grade | Largest WSE difference (ft) | Largest relative flow difference | Volume gap (% of basis) | Bitwise datasets |
|---|---|---|---|---|---|
| `lat-base-2d` | L2 | 0 | 0 | 0 | 172 of 172 |
| `lat-culvert-2d` | L2 | 0.0066 | 5.8e-5 | 1.0e-4 | 99 of 178 |
| `lat-gate-2d` | L2 | 0.00012 | 3.0e-5 | 1.9e-7 | 104 of 175 |
| `lat-gate2-2d` | L2 | 0.00012 | 1.7e-4 | 7.0e-7 | 99 of 175 |
| `lat-gate3-2d` | L2 | 0.00024 | 1.4e-4 | 2.3e-6 | 102 of 175 |
| `lat-gate4-2d` | L2 | 0.00012 | 1.7e-4 | 1.4e-6 | 102 of 175 |

Every water surface is within 0.01 ft. Every column of the `Gate Groups/Gate #1` series is within 0.13
(cfs, ft or sq ft) on `lat-gate2-2d` and within 0.016 on `lat-gate-2d`, and its NaN rows (closed
gate) match. The largest
relative flow difference of each gate fixture is in the cross-section `Flow Lateral` at the
opening's section.

Before this route, `lat-culvert-2d` failed on the cross-section `Flow Lateral` at RS 4185.719
(0 against -368.6 cfs), and every gate plan refused under `structure.lateral_to_2d`.

## Still refused or opt-in

- Head reference 1 (opening centerline). The derived `lat-gatecl-2d` and `lat-gatecl2-2d`
  natives are retained for it. Other gate methods, spillway shapes, user curves and the
  momentum option also refuse under `structure.lateral_gate_type`. A lateral with active breach
  data refuses under `structure.lateral_to_2d`.
- Several gate groups on one lateral, or a gate group beside a culvert group into 2D.
- Gates and culverts on the multi-area route stay opt-in. The graded base plan there (BaldEagle
  p13d) misses L2 by itself.
