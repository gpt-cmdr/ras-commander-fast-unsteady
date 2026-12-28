# Linux x86_64: 2D diffusion-wave qualification

On Linux x86_64 a 2D-only diffusion-wave solve reports `engine_report.accuracy_tier` `L2`, with
`--solver mkl` and with `--solver faer`, when the plan uses only the features of the counted rows
below. Every other Linux solve reports `unqualified`: rain on grid, a plan with reference lines, an
SI Units plan, SWE-ELM, the 1D and coupled routes, and the AMG and GPU solvers.

## Method

- **Reference.** The HEC-RAS 7.0.2 Linux solver on one core, started by RAS Commander
  (`RasCmdr.compute_plan_linux`).
- **Engine.** One release build with default options, on two threads, with the Rust math library
  (the Intel math library of HEC-RAS is Windows-only). The default binary and the oneMKL-only
  binary of that build contain no fused multiply-add instruction.
- **Grade.** `harness/compare.py`. L2 needs every water surface within 0.01 ft, every flow within
  0.1% of the largest flow, the volume gap within 0.1% of the native basis, and no water-surface
  or flow dataset missing.
- **Unchanged US Customary results.** The build solves the US Customary rows, and BaldEagle p03,
  p18 and p19, to the same bytes as the build before SI support, with both solvers.

## Rows

"Cells" are the physical cells of the 2D areas: a cell is over the bound when its water surface
differs by more than 0.01 ft at any output time. The percentile is taken over every cell at every
output time.

| Plan | Solver | Verdict | Largest water-surface difference (ft) | Cells over 0.01 ft | Cells within 0.01 ft | p99.99 of the cell-time differences (ft) | Largest flow difference (relative) | Volume gap (%) | Engine (s) | HEC-RAS (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| BaldEagle p18: two 2D areas, fixed 20 s step, 4,425 cells | oneMKL | L2 | 6.1e-05 | 0 of 4,425 | 100% | 6.1e-05 | 2e-06 | 1.6e-08 | 56 | 74 |
| BaldEagle p18: two 2D areas, fixed 20 s step, 4,425 cells | faer | L2 | 6.1e-05 | 0 of 4,425 | 100% | 6.1e-05 | 9.1e-07 | 6.4e-09 | 21 | 74 |
| Chippewa_2D p02: fixed step, 354 cells | oneMKL | L2 | 0 | 0 of 354 | 100% | 0 | 2.9e-08 | 2.5e-11 | 7 | 11 |
| Chippewa_2D p02: fixed step, 354 cells | faer | L2 | 0 | 0 of 354 | 100% | 0 | 2.9e-08 | 3.6e-12 | 3 | 11 |
| Chippewa_2D p02 with Courant stepping (1.5 / 0.45) | oneMKL | L2 | 0 | 0 of 354 | 100% | 0 | 3.7e-09 | 4.5e-13 | 27 | 36 |
| Chippewa_2D p02 with Courant stepping (1.5 / 0.45) | faer | L2 | 0 | 0 of 354 | 100% | 0 | 9.2e-10 | 1.6e-11 | 10 | 36 |
| Weise (an SI project) written in US Customary units, 2,702 cells | oneMKL | L2 | 1.19e-07 | 0 of 2,702 | 100% | 0 | 0 | 3.2e-11 | 7 | 8 |
| Weise (an SI project) written in US Customary units, 2,702 cells | faer | L2 | 1.19e-07 | 0 of 2,702 | 100% | 0 | 0 | 1.3e-11 | 3 | 8 |
| Chippewa_2D p02 relabelled SI and written back in US Customary units | oneMKL | L2 | 0 | 0 of 354 | 100% | 0 | 5.8e-08 | 6.2e-12 | 6 | 8 |
| Chippewa_2D p02 relabelled SI and written back in US Customary units | faer | L2 | 0 | 0 of 354 | 100% | 0 | 5.8e-08 | 2.6e-12 | 3 | 8 |
| Watershed with 17 flow hydrographs and 17 normal-depth lines, 77,753 cells, 77 h (an SI plan written in US Customary units) | oneMKL | L2 | 6.1e-05 | 0 of 77,753 | 100% | 0 | 5.4e-08 | 8.5e-09 | 652 | 961 |
| Watershed with 17 flow hydrographs and 17 normal-depth lines, 77,753 cells, 77 h (an SI plan written in US Customary units) | faer | L2 | 6.1e-05 | 0 of 77,753 | 100% | 0 | 1.2e-08 | 9.2e-08 | 402 | 961 |
| BaldEagle p06: gridded rain, Courant stepping, gated same-mesh connection, 18,066 cells | oneMKL | L2 | 0.000305 | 0 of 18,066 | 100% | 6.1e-05 | 5.2e-06 | 1.2e-07 | 460 | 615 |
| BaldEagle p06: gridded rain, Courant stepping, gated same-mesh connection, 18,066 cells | faer | L2 | 0.000305 | 0 of 18,066 | 100% | 6.1e-05 | 5.2e-06 | 1.5e-07 | 252 | 615 |
| Rain-on-grid watershed, 87,096 cells: gridded rain 5.59 in, curve number, normal depth, 30 s step, 96 h | oneMKL | not at parity | 0.891 | 95 of 87,096 | 99.8909% | 0.0017 | 2.9e-07 | 8.8e-07 | 1723 | 2333 |
| Rain-on-grid watershed, 87,096 cells: gridded rain 5.59 in, curve number, normal depth, 30 s step, 96 h | faer | not at parity | 0.748 | 102 of 87,096 | 99.8829% | 0.00085 | 2e-07 | 5.9e-07 | 1368 | 2333 |
| Rain-on-grid watershed, second event, 87,097 cells, 73 h (an SI plan written in US Customary units) | oneMKL | not at parity | 0.0822 | 32 of 87,097 | 99.9633% | 0.00031 | 1.1e-07 | 1.5e-06 | 1183 | 1761 |
| Rain-on-grid watershed, second event, 87,097 cells, 73 h (an SI plan written in US Customary units) | faer | not at parity | 0.0829 | 28 of 87,097 | 99.9679% | 0.00024 | 6.4e-08 | 1.8e-06 | 858 | 1761 |

The six plans above BaldEagle p06 are the counted rows of both entries. In
`crates/fast-unsteady-cli/src/accuracy_tier_rows_linux.json` each row carries the capability keys
of its solve, and the tests of `accuracy_tier.rs` recompute the tier, the feature list and the
exclusions of the entries from that file.

## What reports L2

A solve whose supported features are all in this list, the union of the counted rows:

`bc.flow_hydrographs`, `bc.normal_depths`, `bc.stage_hydrographs`, `engine.2d_diffusion_wave`,
`geometry.2d_flow_areas`, `geometry.2d_mesh_authoring`, `geometry.auto_update_parameters`,
`geometry.bc_lines`, `geometry.no_cross_sections`, `geometry.structures`, `ic.computed`,
`plan.1d_finite_difference`, `plan.2d_adaptive_time_step`, `plan.2d_only`, `plan.breach_ignored`,
`ruleset.hecras_7_0`, `units.us_customary`

That covers fixed and Courant time steps; flow hydrographs, stage hydrographs and normal-depth
lines; and one 2D area, or two joined by an SA/2D connection as in BaldEagle p18. A plan with any
other feature reports `unqualified`, and `engine_report.accuracy_tier_cap` names the first one:

```json
"accuracy_tier": "unqualified",
"accuracy_tier_cap": {"tier": "unqualified", "feature": "geometry.storage_areas",
  "reason": "no qualification row at the tier of this route, solver and platform uses this feature"}
```

Three keys are excluded with a reason of their own, because a graded row used them and is below
L2: `event.2d_rainfall` and `event.gridded_precipitation` ([Rain on grid](#rain-on-grid)), and
`geometry.2d_reference_output` ([Reference lines](#reference-lines)).
A plan with more than one excluded key reports the first of them in its capability list: the
watershed plans below, with rain on grid and reference lines, report `geometry.2d_reference_output`.

## Thread count

The rows ran on two threads. BaldEagle p18, BaldEagle p06 and Chippewa_2D p02 (fixed step and
Courant stepping) give the same result file, byte for byte, on one, two and four threads with both
solvers, so their verdicts hold at each of those counts. The watershed plans ran on two threads
only.

## Rain on grid

Rain on grid is excluded from both entries, so a rain-on-grid solve reports `unqualified` on Linux
and the report gives the reason.

BaldEagle p06 is L2 with both solvers. Two events on an 87k-cell watershed mesh (gridded rain with
a curve-number layer, one normal-depth line, a fixed 30 s step) are not: 0.03% to 0.12% of the
cells leave the 0.01 ft bound at some output time, while flow and volume stay within L2 (rows
above).

The 96 h event, against the one-core run of HEC-RAS, with HEC-RAS's own runs of the same plan for
comparison. Two peaks are compared: the highest of a cell's written water surfaces, and the summary
dataset `Maximum Water Surface`, which holds the highest water surface of any computation step.

| Result | Cells over 0.01 ft | Largest difference (ft) | Cells whose highest written water surface is over (largest) | Cells whose `Maximum Water Surface` is over (largest) | Cells over at the last output time | Median depth at a cell's largest difference (ft) |
|---|---|---|---|---|---|---|
| fast-unsteady, Linux, oneMKL, two threads | 95 | 0.891 | 0 (0.0047 ft) | 0 (0.0087 ft) | 0 | 0.76 |
| fast-unsteady, Linux, faer, two threads | 102 | 0.748 | 0 (0.0017 ft) | 0 (0.0045 ft) | 0 | 0.77 |
| fast-unsteady, Windows, oneMKL, Intel math library, four threads | 90 | 0.837 | 0 (0.0009 ft) | 0 (0.0067 ft) | 0 | 0.80 |
| HEC-RAS 7.0.2 Linux on two cores | 61 | 0.748 | 0 (0.0010 ft) | 0 (0.0007 ft) | 0 | 0.64 |
| HEC-RAS 7.0.2 Linux on one core, rain moved by one unit in the last place | 121 | 1.917 | 9 (0.4531 ft) | 4 (0.0221 ft) | 0 | 0.82 |

- **HEC-RAS does not meet the bound against itself.** On two cores it leaves the bound of its own
  one-core run in 61 cells, by up to 0.748 ft. On one core, with the rain depths moved by one unit
  in the last place in half of the non-zero values (4.5e-8 of the total depth), it leaves it in
  121 cells, by up to 1.917 ft; 9 of the highest written water surfaces move by up to 0.45 ft,
  and `Maximum Water Surface` moves by more than the bound in 4 cells.
- **They are the same cells.** 97 of the 102 cells of the faer result are among the 121 of that
  run, and 57 of the 61 cells of the two-core run are among the 102. The five results together touch
  129 cells of 87,096.
- **The engine's differences are transient.** No cell differs at the last output time in any
  result. No peak of an engine result is over the bound: the highest written water surface differs
  by at most 0.0047 ft and `Maximum Water Surface` by at most 0.0087 ft.

On the 73 h event the Linux results leave the bound in 32 cells (oneMKL) and 28 cells (faer), by up
to 0.083 ft, and the Windows result in 21. Neither peak differs by more than 0.0002 ft, and no cell
differs at the last output time.

The L2 rule compares with one HEC-RAS run, and these results are not within it. The entry
therefore does not count them, and a rain-on-grid solve on Linux stays `unqualified` until a rule
for plans of this kind exists.

## Reference lines

A plan with reference lines or points is excluded from both entries. HEC-RAS writes water-surface
and flow series for them. The engine does not write them by default, and `harness/compare.py`
counts a missing water-surface or flow dataset against L2: 6 water-surface and 2 flow datasets on
each of the watershed plans.

With `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=1` the engine writes the flow and the water surface of
each line. On the one line of each watershed event (faer, two threads):

| Event | Flow, largest difference | Water surface, largest difference |
|---|---|---|
| 96 h event, US Customary | 0.0044 cfs of 7,224 (6.1e-07) | 6.1e-05 ft in 96 of 97 rows; 10.09 ft in one row |
| 73 h event, SI Units | 0.00104 m^3/s of 62.05 (1.7e-05) | 9.2e-05 m |

The one row is the output time at which the line first carries flow (928.81 ft in HEC-RAS,
938.90 ft in the engine, at a flow of 5.8e-9 cfs). The other reference-line datasets of HEC-RAS
(velocity, depth, area, top width, friction slope, cumulative volume, and the maximum and minimum
water surface) are not written ([omitted outputs](omitted-outputs.md#2d-reference-locations)), so
a solve with the switch on is not L2 either.

## Not qualified on Linux

- **Rain on grid** and **reference lines**, for the reasons above.
- **SI Units plans**, on every platform ([SI Units plans](si-units.md)).
- **SWE-ELM.** The entry stays `unqualified`. Chippewa_2D p02 on SWE-ELM was not at parity on
  Linux oneMKL in the accelerator qualification. In this matrix it is L2 with both solvers, with
  every water surface and flow equal to the Linux solver's, and so are the US Customary views of
  Chippewa_2D relabelled SI. Three of the four US Customary views of Weise on SWE-ELM are not:
  the flow per boundary face differs by 0.5% to 20% of the largest ([SI Units plans](si-units.md)).
- **1D, coupled 1D-2D and river-crossing routes.** Not graded here.
- **`--solver amg`, `--solver gpu-amg` and the GPU routes.** Not graded here.
