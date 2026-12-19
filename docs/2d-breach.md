# Storage-to-2D breach diagnostic

`--allow-unqualified-feature plan.breach` explicitly enables a qualification run for one level-pool connection using the fixed-step 7.0 diffusion-wave or SWE-ELM solver. The boundary sidecar must contain one user-entered piping breach with a water-surface trigger, the default growth ratio and a linear progression table. The record must bind to the connection's hydraulic node and agree with the authored HDF identity when it is available.

The solver carries trigger and pipe-collapse state with the accepted hydraulic step. It adds the transfer to pool outflow and distributes it along intersected 2D perimeter faces. During active breach flow it rebuilds the pool and connection assembly if the elevation correction reaches the configured storage-area tolerance. The experimental iteration requires a 1D theta of 1. The result writes `Breaching Variables` on the three fixed output clocks. After collapse, the weir series includes the open breach's effective head and flow-weighted submergence.

As for every storage-to-2D pool run, breach or not, the plan's `Error Percent` adds positive net pool release to the starting mesh volume and external inflow. The release comes from the reported `SA Starting` and `SA Final` volumes. The acre-foot error uses the system balance. For a run without a breach this rule is an assumption until a HEC-RAS result covers it.

## Forms matched to HEC-RAS 7.0.2

Each form below was fitted on the BaldEagle p19 HEC-RAS 7.0.2 one-core Linux result (`Breaching Variables` and `HW TW Segments/Flow` on the one-minute hydrograph clock), feeding the native stages and opening back in:

- **Piping weir term.** Below the full orifice the pipe flow blends a weir term into the orifice law. The weir coefficient is corrected first (ogee ratio and submergence factor), then scaled by the opening width and the head to the 1.5 power. With this order all 38 piping rows (minutes 1835 to 1872) match the native breach flow bit for bit.
- **Breach face total.** The breach transfer and the other transfers of its receiving face (on p19, two gate openings) are totalled in float32: breach first, then gate openings, then crest spans. That total is the native segment flow; applying the transfers separately in double precision is not.
- **Open breach.** After the pipe collapses, the trapezoid is cut into the level crest span that holds the breach station: each side slope runs from the crest down to the breach bottom and is clipped where it rises out of the water. Every half-face piece adds to one running float32 discharge and one running flow area, in station order. Fed the native stages, this form matches 645 of the 646 fully formed open rows (side slope 0.5) on the native flow area; the former form, with wings taken from the water surface and per-segment totals, matched 150.

The breach cut must lie within one level crest span (station plus or minus the final half-width and the final side slope over the crest height); otherwise the route refuses the breach.

## Remaining difference

While the open breach widens (82 one-minute rows from collapse to full width on p19), the native flow area differs from every tested construction by up to 0.035 ft2 (about 1e-5 relative), the size of one float32 station step times the depth. No ordering of the corner, slope, clip or total arithmetic fitted more than 4 of the 82 rows. The run carries this difference forward, and at 70.5 hours one cell's convergence test takes one more outer iteration than HEC-RAS. That single 10-minute row gives the p19 peak water-surface difference of 0.010437 ft, above the 0.01 ft L2 limit, so the breach stays an opt-in. There are no wet/dry mismatches and the result is otherwise within 6.1e-5 ft until 63 hours.

## SWE-ELM

The SWE-ELM pool route uses the same breach state and laws. One rule differs. The breach tail water is the perimeter face stage of the last accepted hydraulic sweep, not a stage rebuilt from the step's starting cells. With the diffusion-wave rule the open-breach flow was about 3 cfs off in 95,000 and the water surface 0.2234 ft off; with the sweep stage the flow is within about 0.1 cfs.

Graded on derived BaldEagleDamBrk p19 with the SWE-ELM equation set and the stock piping breach, 72 h, against a one-core HEC-RAS 7.0.2 run (one core, oneMKL, Linux):

| Measure | Value |
|---|---|
| Level | fails L2 on water surface |
| Water surface, max difference | 0.0718 ft |
| Flow, max relative difference | 7.2e-6 |
| Volume gap | 1.1e-5 % of basis |
| Wet/dry disagreements | 0 |
| Bitwise datasets | 49 of 139 |

The breach hydrograph is bitwise through minute 1872, the end of piping. The cause of the rest is the widening difference above: its 0.035 ft2 changes the outer iteration count of 326 of 12,961 steps, and those steps show as short spikes at a few cells. 23 cells ever differ by more than 0.01 ft, and 99.9 % of cell values after the breach starts are within 0.0006 ft. About 1,500 float32 forms of the widening edges were fed the native stages; the best matched 210 of 328 edges, no better than chance. `plan.breach` stays an opt-in on both equation sets until that form is known.

The same plan with the breach off is L2 ([swe-elm-parity.md](swe-elm-parity.md#level-pool-connection-submerged-gates)).

## Not covered

Same-mesh and two-mesh breaches, overtopping failures, alternate trigger and progression controls, and dynamic lowering of mesh property tables still require native qualification. The route refuses them under `plan.breach`, and the opt-in covers only the level-pool form above, on either equation set.

## Same-mesh and two-mesh breaches: what HEC-RAS 7.0.2 reports

Two HEC-RAS 7.0.2 one-core results now cover these routes. Neither has been reproduced, so both routes stay refused. Each carries the stock BaldEagle piping record of its dam (the supported form above: water-surface trigger, default growth, linear two-point table):

- **Same mesh.** Derived BaldEagle p03 (Sayers Dam, calibration region and curve-number infiltration removed, breach left active). The breach triggers at 38.38 h.
- **Two mesh.** BaldEagle p18, the Dam connection between the upper and lower areas, with the p19 Dam breach record bound to that connection. The breach triggers at 31.10 h; Breach Flow peaks at 300,239 cfs at 33.10 h.

What both results show on the one-minute clock:

- **Piping.** Breach Flow is a separate transfer: Total Flow is Weir Flow plus Gate Flow plus Breach Flow (p18 at 31.18 h: 17,634 + 2,421 + 1,768 = 21,822 cfs). The pipe flow is booked into the segment that holds the breach station.
- **After collapse.** Total Flow is Weir Flow plus Gate Flow, and Weir Flow includes Breach Flow. Native routes the open breach through the connection's mesh faces over a crest that is lowered as the breach grows. Once the pool falls below the crest, Weir Flow equals Breach Flow (p18 at 34.43 h, 248,953 cfs).
- **Columns.** `Breaching Variables` has the same ten columns as the pool connection. Top Elevation is NaN after collapse, as it is there.
- **Run log.** The same-mesh log warns that the connection "has a weir breach lower than the cells they are connected to".

Reproducing this needs crest face tables that change during the run (the breach trapezoid cut into each face's crest section) and a piping transfer between cell pairs. Neither exists in the diffusion-wave engine, so neither route is attempted. The native results and their inputs are kept with the other qualification fixtures.
