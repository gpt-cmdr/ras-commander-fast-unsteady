### Same-mesh gates: coupling, gate-face overflow and the submerged band

- Below 1.25 openings of head (weir flow and the transition), a same-mesh gate's flow is now held
  explicitly through each outer iteration, with no tangent on the headwater cell's diagonal. The
  sluice and orifice states keep the tangent. On the derived BaldEagle p03 plan (breach off,
  calibration region removed, one-core HEC-RAS 7.0.2 reference, oneMKL) the weir rows now take
  native's three outer iterations. The outer count matches on 428 of 433 rows, and the plan
  reaches L2: water surface within 0.0088 ft (was 0.405 ft), flows within 0.74 cfs and a volume
  gap of 3.9e-7 %.
- The mesh face that holds a gate keeps its crest flux beside the gate transfer, which now moves
  water between the two cells instead of replacing the face's flux. Weir Flow is the sum over
  every face, and the gate's segment reports the gate flow plus its face's overflow. On a derived
  p03 plan whose gate face overtops, native's Weir Flow is the segment total minus Gate Flow, and
  the engine matches it to 0.013 cfs. The crest stop above the last knot now checks gate faces
  too, and a calibration region books a gate face's overflow on its perimeter.
- `geometry.same_mesh_gate_range` now stops only outside the compared band: submergence of 0.67 or
  more with the tail water higher, or of 0.9 or more. Submerged sluice, orifice and transition
  states with the head water higher run. Derived p03 plans with Manning's n x40 and x80 cover them
  to S 0.88: Gate Flow within 0.45 cfs, cell water surface within 0.0097 ft.
- The diffusion-wave local grid now carries every transfer that moves water between two cells
  beside a face's own flux (the gate and the same-mesh culvert barrel). Before, it left them out.
  The same-mesh culvert results have not been graded again since this change.
- Crest reads above the last knot stay a stop by default. With
  `geometry.same_mesh_crest_above_last_knot`, derived p03 plans that read up to 9.12 ft above the
  knot reach L2 for Manning's n x5 and x40. Two miss:
  - x80, at 0.0115 ft on the connection's headwater samples before the crest overtops;
  - x15, at 0.019 ft on a cell far from the dam.

  Neither miss falls on a read above the knot.
- The same-mesh and two-mesh breaches stay refused. `docs/2d-breach.md` records what
  HEC-RAS 7.0.2 reports for them.
