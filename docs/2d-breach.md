# Storage-to-2D breach diagnostic

`--allow-unqualified-feature plan.breach` explicitly enables a qualification run for one level-pool connection using the fixed-step 7.0 diffusion-wave solver. The boundary sidecar must contain one user-entered piping breach with a water-surface trigger, the default growth ratio and a linear progression table. The record must bind to the connection's hydraulic node and agree with the authored HDF identity when it is available.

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

Same-mesh and two-mesh breaches, SWE-ELM, overtopping failures, alternate trigger and progression controls, and dynamic lowering of mesh property tables still require native qualification. No retained HEC-RAS result has a two-mesh breach, so the forms above are not extended to that route.
