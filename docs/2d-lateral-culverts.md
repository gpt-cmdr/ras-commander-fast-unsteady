# Lateral culverts into a diffusion-wave area

A lateral structure between a finite-difference reach and a diffusion-wave area may carry a
culvert group beside its weir. HEC-RAS 7.0.2 routes the barrels from the reach to one cell of
the area and reports the culvert as its own series. With one finite-difference reach and one
diffusion-wave area, the engine runs this form by default ([below](#default-in-the-one-area-form-derived-muncie-p03)).
On the other lateral routes it runs only with
`--allow-unqualified-feature structure.lateral_culvert_to_2d`, and the run then reports
`unqualified`. Without the opt-in the plan refuses under that key.

## What runs

- One culvert group per lateral structure: straight circular barrels (chart 1 or 2, scale 1),
  equal top and bottom roughness, no blocked depth or bottom roughness depth, exit loss 1, no
  momentum option and no flap gate. All its barrels lie in one headwater segment of the weir,
  at the same station at both ends. Other culvert forms keep their own refusal keys.
- The culvert is solved with the same barrel hydraulics as a lateral culvert into a storage
  area (inlet and outlet control, both directions). The headwater is the reach water line of
  the crest piece that holds the barrel station; the tailwater is the stage of the outlet
  cell, held from the start of the step like the weir tailwater.
- The outlet cell is the tailwater cell of the weir interval that holds the barrel station.
  HEC-RAS writes this cell as `Culvert CL Cell TW`; no bundle geometry dataset records it.
  On BaldEagle p13c the rule gives native's cell 1806.
- The culvert flow and its slope with respect to the reach stage enter the reach at the
  headwater node of that segment, inside the finite-difference solve. The area receives the
  flow through the boundary face of the outlet interval, and the volume accounting books it as
  internal inflow or outflow of the area.
- Output: `Culvert Groups/<name>` (flow, headwater, tailwater, headwater and tailwater
  velocity, starting with HEC-RAS's row `[0, inlet invert, outlet invert, 0, 0]`),
  `Geometric Info/Gates and Culverts/<name>/Culvert CL Cell TW`, `Structure Variables` with the
  total of weir and culvert flow, and the culvert flow added to its segment's `HW TW Segments`
  flow. `Weir Flow` stays the weir alone, as HEC-RAS writes it.

## Grade (derived p13c, HEC-RAS 7.0.2 Linux, one core)

p13c is the multi-area fixture p13d (see [multi-area coupling](2d-coupled-multiple-areas.md))
with one 4 ft circular culvert, 60 ft long, inverts 562 and 561.5 ft, through the RS 23100
lateral into LockHaven at weir station 600. It runs with
`geometry.coupled_2d_multiple_areas` and `structure.lateral_culvert_to_2d` (Linux, oneMKL,
one thread). Before this route it was refused.

| Measure | Result |
|---|---|
| Datasets written / bitwise | 497 of 497 / 144 |
| Outlet cell (`Culvert CL Cell TW`) | 1806, as native |
| Culvert flow, rows 64 to 76 (89 to 269 cfs) | within 0.01 cfs; headwater, tailwater and both velocities within 0.002 ft and 0.01 ft/s |
| Culvert flow, whole run | 6.0 cfs at row 105 (2.2 % of the 270.9 cfs peak) |
| Largest water-surface difference | 0.934 ft (p13d without the culvert: 0.894 ft) |

The culvert departs from native only after the reach and areas of p13d itself depart (from
row 75 on this plan): from rows 100 to 108 its headwater is up to 0.14 ft and its tailwater up
to 0.43 ft from native's, and the culvert flow follows those stages. p13d, which has no culvert, gives the
same result as before this route, dataset for dataset. Because the base plan misses L2, the
culvert stays opt-in on the multi-area route.

## Default in the one-area form (derived Muncie p03)

In the one-reach, one-area diffusion-wave form graded in [lateral gates into
2D](2d-lateral-gates.md), the culvert group runs by default, without the opt-in. HEC-RAS
7.0.2 also books the culvert flow in the `Flow Lateral` of the cross section upstream of the
crest piece that holds the barrel station. The engine now writes it there too; before, that
entry was 0. On derived Muncie `lat-culvert-2d` (one 6 ft barrel through RS 7300 at station
3000, into tailwater cell 120), the run grades L2 against HEC-RAS 7.0.2. Before the change it
failed on that one entry (0 against -368.6 cfs at RS 4185.719). The figures are in the table of
that page. The multi-area route above stays opt-in.

## Still refused

- A culvert group beside a gate group on one lateral into 2D, under
  `structure.lateral_gate_to_2d`. Gate groups alone are described in [lateral gates into
  2D](2d-lateral-gates.md).
- Culvert flap gates, several culvert groups on one lateral, and barrels across segments.
