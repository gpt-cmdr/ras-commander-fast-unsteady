# Structure breaches

`--allow-unqualified-feature plan.breach` covers two routes: one storage-to-2D connection in a 2D
plan (below) and [1D inline and lateral structures](#1d-inline-and-lateral-structures). Both read
the same executable record of the boundary sidecar and grow the opening by the same rules.

## Storage-to-2D breach diagnostic

`--allow-unqualified-feature plan.breach` explicitly enables a qualification run for one level-pool connection using the fixed-step 7.0 diffusion-wave or SWE-ELM solver. The boundary sidecar must contain one user-entered piping breach with a water-surface trigger, the default growth ratio and a linear progression table. The record must bind to the connection's hydraulic node and agree with the authored HDF identity when it is available.

The solver carries trigger and pipe-collapse state with the accepted hydraulic step. It adds the transfer to pool outflow and distributes it along intersected 2D perimeter faces. During active breach flow it rebuilds the pool and connection assembly if the elevation correction reaches the configured storage-area tolerance. The experimental iteration requires a 1D theta of 1. The result writes `Breaching Variables` on the three fixed output clocks. After collapse, the weir series includes the open breach's effective head and flow-weighted submergence.

As for every storage-to-2D pool run, breach or not, the plan's `Error Percent` adds positive net pool release to the starting mesh volume and external inflow. The release comes from the reported `SA Starting` and `SA Final` volumes. The acre-foot error uses the system balance. For a run without a breach this rule is an assumption until a HEC-RAS result covers it.

## Forms matched to HEC-RAS 7.0.2

Each form below was fitted on the BaldEagle p19 HEC-RAS 7.0.2 one-core Linux result (`Breaching Variables` and `HW TW Segments/Flow` on the one-minute hydrograph clock), feeding the native stages and opening back in:

- **Piping weir term.** Below the full orifice the pipe flow blends a weir term into the orifice law. The weir coefficient is corrected first (ogee ratio and submergence factor), then scaled by the opening width and the head to the 1.5 power. With this order all 38 piping rows (minutes 1835 to 1872) match the native breach flow bit for bit.
- **Breach face total.** The breach transfer and the other transfers of its receiving face (on p19, two gate openings) are totalled in float32: breach first, then gate openings, then crest spans. That total is the native segment flow; applying the transfers separately in double precision is not.
- **Open breach.** After the pipe collapses, the trapezoid is cut into the level crest span that holds the breach station: each side slope runs from the crest down to the breach bottom and is clipped where it rises out of the water. Every half-face piece adds to one running float32 discharge and one running flow area, in station order. Fed the native stages, this form matches 644 of the 646 fully formed open rows (side slope 0.5) on the native flow area. The engine took its wings from the water surface instead (the cut runs from the lower of the crest and the stage), which matches 197; it now cuts from the crest.

The breach cut must lie within one level crest span (station plus or minus the final half-width and the final side slope over the crest height); otherwise the route refuses the breach.

## Remaining difference

While the open breach widens (82 one-minute rows from collapse to full width on p19), the native flow area differs from every tested construction by up to 0.035 ft2 (about 1e-5 relative), the size of one float32 station step times the depth. The geometry columns (bottom width, bottom elevation, side slopes) and the headwater stage match native bit for bit on those rows, so the difference is in the area arithmetic, not its inputs. Tested and rejected on the 82 rows, each fed the native stages and geometry:

- orderings of the corner, slope, clip and total arithmetic: at most 4 rows;
- the crest cut above: 1 row; float64 pieces or stations taken relative to the breach centre: at most 2;
- the geometry of the previous or the next row (a lagged widening clock): 0;
- every combination of up to 2 float32 ulps on the width, the bottom and the side slope: 7 rows, with no offset fitting more than 2, so the stored geometry is not a rounded copy of a finer one.

The run carries this difference forward, and at 70.5 hours one cell's convergence test takes one more outer iteration than HEC-RAS. That single 10-minute row gives the p19 peak water-surface difference of 0.010437 ft, above the 0.01 ft L2 limit, so the breach stays an opt-in. The crest cut does not move it: the run with it gives the same 0.010437 ft at the same row and cell. In the full run the crest cut raises the fully formed rows whose flow area matches native bit for bit from 195 to 636 of 646 (on those rows the run's own headwater and tailwater stages differ from native by up to 6.1e-5 ft); the widening rows match on 1 of 82. There are no wet/dry mismatches and the result is otherwise within 1e-4 ft until 62.5 hours (base row 375).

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

The same plan with the breach off is L2 (the storage-connection gate row in [known gaps](known-gaps.md#major-gaps)).

## Not covered

Same-mesh and two-mesh breaches, overtopping failures, alternate trigger and progression controls, and dynamic lowering of mesh property tables still require native qualification on the 2D routes. The route refuses them under `plan.breach`, and the storage-to-2D opt-in covers only the level-pool form above, on either equation set. The 1D route below is separate.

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

## Growth of the opening

The rules below were replayed on the `Breaching Variables` rows of HEC-RAS 7.0.2 results of
BaldEagleDamBrk. Width, bottom, side slope and top match bit for bit on every row of the 1D plans
p02, p03, p08 and p11 and of 2D p15 (inline structures, piping), except one pipe top of p03 that is
one float32 step off. Width and bottom match on every row of 2D p17 (lateral structure,
overtopping).

- **Start.** The breach starts at the beginning of the first step whose starting headwater is at or
  above the trigger. It never starts in the first step of the run, even when the starting stage is
  at the trigger. In a 1D plan only the accepted stage at the start of the step counts, not a later
  iterate of the same step.
- **Width.** The progression table (2 to 21 points) gives the fraction of the final size, which is
  the larger of the final width and the final height (crest at the breach station minus final
  bottom). The last interval is extended past the formation time and the width is capped at its
  final value. An opening taller than wide therefore reaches its full width early while the bottom
  keeps falling. Two derived plans with a breach 12 ft wide and 65 ft tall show this rule (below);
  no stock BaldEagle breach is taller than wide. The storage-to-2D route uses the same rule without
  a native comparison.
- **Piping.** The pipe grows evenly about its starting elevation until the bottom would pass the
  final bottom. From then on the bottom stays and the top is the final bottom plus the growth. The
  pipe opens when its top reaches the headwater. The bottom and the side slopes then reach their
  final values at a constant rate over the rest of the formation time.
- **Overtopping.** The bottom falls from the crest as fast as the opening grows, and the side
  slopes have their final value from the start.

## 1D inline and lateral structures

A 1D finite-difference plan without 2D areas runs with a breach under
`--allow-unqualified-feature plan.breach`. Each executable record must bind to an inline or a
lateral structure by its hydraulic node, and a record that binds to none refuses the plan.

| Structure | Admitted form | Refused |
|---|---|---|
| Inline | Ogee crest, sluice gates with prescribed openings, piping or overtopping | Rules, navigation, elevation-controlled or observed gates, user gate curves, culverts, a final breach that reaches a gate bay or the end of the crest |
| Lateral | Plain weir with a fixed coefficient into a storage area, overtopping | Gates, culverts, Hager coefficients, a receiver that is not a storage area, piping |

Time triggers, growth ratios other than the default, unequal side slopes and breach repair are
refused for both.

The pipe flow is the orifice law with the headwater energy, blended into a weir below 1.25 pipe
heights, as on the storage-to-2D route. An open breach is cut into the crest and replaces that part
of it: the weir law of the structure integrates over the cut crest with the breach weir
coefficient. The flow of an open breach is part of `Weir Flow`; the flow of a pipe is part of the
total only.

In the matrix a flowing pipe has analytic slopes. At full orifice flow the headwater slope is half the
discharge over the head, and the tailwater takes the opposite value even when the pipe discharges
freely. In the weir blend the headwater slope covers both parts, but only the orifice part acts on
the tailwater. Both rules were read from the steps of BaldEagleDamBrk p02 that HEC-RAS 7.0.2 solves
without iteration, in a derived run that writes every 20-second step. An open breach follows the
rule of the crest it is cut into.

The result writes `Breaching Variables` for each breached structure on the three output clocks, with
the start-time attributes: seven columns for an inline piping breach, six for an inline overtopping
breach (no pipe top) and nine for a lateral breach. Until water reaches the opening, flow and
velocity of an inline breach are empty (NaN) if the rest of the weir runs, and zero if it does not.

The submergence of an inline weir, breach or gate uses the velocity head of the section below the
structure. With the velocity head of the section above it, the pool of BaldEagleDamBrk p03 stands
0.07 ft too high for hours after the breach. This rule applies to every inline structure.

### 1D results

Compared with HEC-RAS 7.0.2, with `geometry.pool_network` and the inline structure opt-ins on. Flow is
the largest difference relative to the peak of its own dataset.

Derived plans. Each is BaldEagleDamBrk p05 with one added breach, an earlier end time and 20-second
output:

| Breach | Run | Grade | Bitwise datasets | Max WSE (ft) | Max flow (relative) | Volume gap (acre-ft) |
|---|---|---|---|---|---|---|
| Inline RS 81454, piping | 36 h | L2 | 249 of 370 | 0.00012 | 0.00039 | 0.0054 |
| Inline RS 81454, overtopping | 36 h | L2 | 249 of 370 | 0.00012 | 0.00027 | 0.012 |
| Lateral RS 21200, overtopping | 40 h | L2 | 243 of 370 | 0.000061 | 0.000015 | 0.00094 |

Whole plans. The last three are stock plans with the breach changed or added:

| BaldEagleDamBrk plan | Breach | Grade | Max WSE (ft) | Max flow (relative) | Volume gap (acre-ft) |
|---|---|---|---|---|---|
| p02 | Inline, piping | Below L2 | 0.0020 | 0.088 | 0.17 |
| p03 | Inline, piping | Below L2 | 0.0137 | 0.0074 | 0.087 |
| p07 | Inline, piping | Below L2 | 0.0018 | 0.0060 | 0.012 |
| p08 | Inline, piping | Below L2 | 0.00098 | 0.0013 | 1.15 |
| p09 | Inline, piping | Below L2 | 0.00012 | 0.0028 | 0.061 |
| p10 | Inline, piping | Below L2 | 0.0016 | 0.0018 | 0.49 |
| p11 | Inline, piping | Below L2 | 0.0173 | 0.0147 | 2.24 |
| p08 changed | Inline, overtopping | Below L2 | 0.00092 | 0.0015 | 0.90 |
| p11 changed | Inline, overtopping | Below L2 | 0.0099 | 0.0179 | 0.36 |
| p04 changed | Lateral RS 21200 | Below L2 | 0.0197 | 0.0170 | 0.019 |

All but p03, p11 and the changed p04 are within the 0.01 ft water-surface limit. Every plan fails on flows
of submerged lateral weirs or of storage areas, for the reason given in
[storage areas in a 1D network](1d-pool-network.md#results). No whole plan is at L2, so the breaches stay an
opt-in.

The three stock 2D plans that carry 1D breaches (BaldEagleCrkMulti2D p13, p15 and p17) are still
refused under `plan.breach`: the 1D breach route runs only in plans without 2D areas.
