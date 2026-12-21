### Lateral gates into a 2D area; lateral culverts and gates by default in the one-area form

- A prescribed sluice-gate group through a finite-difference lateral structure into a
  diffusion-wave area now runs. The group is method 0, broad-crested, with its head referenced
  to the gate invert. Each opening discharges between the reach water line at its station and
  the width-weighted held stage of the 2D cells its width crosses. The flow enters the reach
  solve with its slope at the cross section upstream of the crest piece that holds the station,
  and enters the area through each crossed cell's face, shared by width. The run writes
  `Gate Groups/<name>`, the total gate flow in `Structure Variables`, each opening's flow in its
  `HW TW Segments` segment and in the cross-section `Flow Lateral`, and the mean opening station
  as `Weir Sta for WS HW/TW`.
- A lateral culvert into 2D now also books its flow in the cross-section `Flow Lateral`, as
  HEC-RAS 7.0.2 does.
- Lateral culvert and gate groups run by default with one finite-difference reach and one
  diffusion-wave area. On derived Muncie p03 fixtures against HEC-RAS 7.0.2 (Linux, one core),
  one culvert and four gate plans grade L2: within 0.0066 ft, 1.7e-4 relative flow and 1.0e-4 %
  volume. The gate plans cover free flow, submerged tailwater, and a second opening on and
  either side of a tailwater face point. On the multi-area lateral route they stay opt-in under
  `structure.lateral_culvert_to_2d` and the new `structure.lateral_gate_to_2d`. A
  centerline-referenced gate head refuses under `structure.lateral_gate_type`. Several gate
  groups on one lateral, or a gate group beside a culvert group, refuse under
  `structure.lateral_gate_to_2d`. See [lateral gates into 2D](docs/2d-lateral-gates.md).
