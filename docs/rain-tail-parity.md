# Rain at the start and end of a record

## What changed

[Rain timing](2d-rain-adaptive.md#rain-at-the-record-edges) depends on how the storm is
stored. Gridded period depths contribute in proportion to overlap at the record edges.
A regular area hydrograph supplies one rate for the whole step, selected at its end.
The final period can be wet without adding rain during the rest of the simulation.

## Native reference and scope

The public Chippewa_2D p02 plan supplied the mesh and sidecars for 37 synthetic
US customary cases. Each case used the same compiled inputs for the native and
candidate runs. HEC-RAS 7.0.2 ran on Linux with one core. The Windows oneMKL and faer
solves used one thread and the HEC-RAS Intel math library. The Linux GPU runs used
one host thread and a GTX 1660 Ti. The GPU solver and area hydrograph still require
the corresponding opt-ins. Five additional GPU runs evaluated gridded rain on the host.

The comparison used `harness/compare.py --require L2`. All 354 physical cells
were within 0.01 ft at every output time. Each metric column gives the worst
individual comparison in its group. Volume is the absolute gap as a percentage of
the comparison basis. L2 covers the hydraulic metrics. A separate check compared
cumulative rain, infiltration and excess in every physical cell at every saved time. All 52 GPU depth arrays, including the host-rain repeats,
matched the corresponding oneMKL arrays bit for bit.

| Solver | Group | Passed L2 | Max WSE (ft) | Max relative flow | Max volume gap (%) | Worst p99.99 WSE (ft) | Cells over 0.01 ft | Wet/dry disagreements |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| oneMKL | A | 7/7 | 0 | 4.9069e-08 | 3.2591e-10 | 0 | 0 | 0 |
| oneMKL | B | 13/13 | 6.1035e-05 | 1.0668e-07 | 2.7314e-09 | 0 | 0 | 0 |
| oneMKL | C | 13/13 | 6.1035e-05 | 1.0732e-07 | 9.2703e-09 | 6.1035e-05 | 0 | 0 |
| oneMKL | D | 4/4 | 6.1035e-05 | 6.1345e-09 | 8.8221e-10 | 0 | 0 | 0 |
| faer | A | 7/7 | 0 | 4.9069e-08 | 3.4116e-10 | 0 | 0 | 0 |
| faer | B | 13/13 | 6.1035e-05 | 1.0668e-07 | 2.6091e-09 | 0 | 0 | 0 |
| faer | C | 13/13 | 6.1035e-05 | 1.0732e-07 | 9.1077e-09 | 6.1035e-05 | 0 | 0 |
| faer | D | 4/4 | 6.1035e-05 | 6.1345e-09 | 2.5646e-10 | 0 | 0 | 0 |
| GPU VRAM | A | 7/7 | 0.0023804 | 1.067e-07 | 7.4842e-08 | 0 | 0 | 0 |
| GPU VRAM | B | 13/13 | 0.0023804 | 1.0695e-07 | 5.0615e-08 | 6.1035e-05 | 0 | 0 |
| GPU VRAM | C | 13/13 | 0.0023804 | 1.099e-07 | 5.2711e-08 | 6.1035e-05 | 0 | 0 |
| GPU VRAM | D | 4/4 | 0.0023804 | 9.8152e-08 | 3.3653e-08 | 0 | 0 | 0 |
| GPU with host rain | A | 3/3 | 0.0023804 | 1.067e-07 | 7.4842e-08 | 0 | 0 | 0 |
| GPU with host rain | C | 1/1 | 0.0023804 | 1.0613e-07 | 2.159e-09 | 0 | 0 | 0 |
| GPU with host rain | D | 1/1 | 0.0023804 | 5.3998e-08 | 2.2876e-08 | 0 | 0 | 0 |

### Probe definitions

* **A, gridded.** Twelve 5-minute grids in a 3-hour run. The depths in inches
  were 0.125, 0.0625, 0.0625, 0.125, 0.0625, 0.0625, 0.125, 0.0625, 0.0625,
  0.125, 0.0625 and 0.5. The first timestamp was minute 5.
* **B, area.** The same pairs of elapsed time and depth in the compiled area
  table. `B0` prepends a zero at minute 0. `even` uses the last ten depths at
  6-minute intervals. `inst` changes only the compiled label to `INST-VAL`.
  `window` sets the record end attribute to minute 60.
* **C, timing.** Shift the storm by 30 minutes. `grid_exact` uses 6-minute grids.
  `area2` changes just the first depth to 0.375 inch. `area_dry` prepends zero
  at minute 30, while `area_zero` zeroes both starting ordinates. `start` shifts
  only the date attributes and `start_offset` also shifts the ordinates.
  `future` puts the whole record four hours later. With the wet second ordinate
  the area rate then applies throughout the simulation. The future grids contribute zero.
* **D, losses.** The gridded and area inputs with a curve-number layer. Gross and excess
  depths remained constant after the last period. In the two long loss runs the
  infiltration series retained its value through hour 48. The first saved reset
  to zero was at hour 48 plus 10 minutes, as in HEC-RAS, with no additional excess.

The default is diffusion wave with a 2-minute fixed step. `adapt` uses Courant control,
`swe` uses SWE-ELM and `cross` shifts the final timestamp from minute 60 to 61.
The `24` variants use a 24-hour storm with a 0.5-inch final period and 10-minute output.
Starting with index zero, every third depth is 0.015625 inch, the rest zero, with
the first set to zero and the last overridden. The gridded variants have 240 six-minute
periods in 120 and 168 hours. The area variants have 288 five-minute rows in 60 and
72 hours. The 6.6 check used the matching 6.6 plan on one Linux core.
Saved precipitation depths agreed bit for bit with 7.0.2 on A, B, both fixed
crossings, the two basic delayed cases and the compiled `INST-VAL` label.
This checks compiled HDF input. DSS translation is outside the comparison.

Two short public p06 derivatives with a gated connection also passed L2 on both
CPU solvers. Two 0.5-inch grid periods ended at minutes 4 and 7 of a 10-minute run.
The 40-second fixed step crossed both edges. Courant control used a 20-second base.
In all four runs, all 18,066 cells were within 0.01 ft, maximum and p99.99 WSE
differences were zero, relative flow differences were at most 1.96e-11 and the
volume gap was at most 2.34e-12%. The interior rate-change gate remains in place.

## Elapsed seconds

Native times include the call to the computation API. Candidate times are `total_s`
from the solver receipts. The machines and startup costs differed. These timings
identify the runs and are unsuitable for comparing performance.

| Case | Native 7.0.2 | oneMKL | faer | GPU VRAM | GPU with host rain |
|---|---:|---:|---:|---:|---:|
| `A` | 14.0247 | 0.3742 | 0.0856 | 0.5209 | 0.5230 |
| `A_24` | 2.2221 | 3.0268 | 0.7572 | 5.5491 | - |
| `A_adapt` | 0.5511 | 0.7325 | 0.2743 | 1.0508 | 1.0414 |
| `A_adapt_cross` | 0.7134 | 1.0438 | 0.2104 | 1.0537 | - |
| `A_adapt_swe` | 3.8038 | 1.1222 | 0.3335 | 1.0812 | - |
| `A_cross` | 0.3289 | 0.4105 | 0.0714 | 0.5235 | 0.5257 |
| `A_swe` | 0.4873 | 0.7277 | 0.2388 | 0.9764 | - |
| `B` | 0.3706 | 0.2900 | 0.0904 | 0.5273 | - |
| `B0` | 0.2824 | 0.3279 | 0.0764 | 0.5242 | - |
| `B0_adapt` | 0.5540 | 0.6026 | 0.1752 | 1.0485 | - |
| `B_24_adapt` | 4.6946 | 6.8336 | 1.8345 | 12.5379 | - |
| `B_adapt` | 0.5374 | 0.7138 | 0.1781 | 1.0658 | - |
| `B_adapt_cross` | 0.4821 | 0.7154 | 0.1368 | 1.0500 | - |
| `B_adapt_swe` | 0.7368 | 0.9011 | 0.3438 | 1.1233 | - |
| `B_cross` | 0.2865 | 0.3948 | 0.0525 | 0.5205 | - |
| `B_even` | 0.3694 | 0.4083 | 0.0566 | 0.5196 | - |
| `B_even_adapt` | 0.4582 | 0.5802 | 0.1755 | 1.0428 | - |
| `B_inst` | 0.3657 | 0.3444 | 0.0772 | 0.5288 | - |
| `B_swe` | 0.4623 | 0.7116 | 0.2560 | 0.9793 | - |
| `B_window` | 0.5620 | 0.4014 | 0.0831 | 0.5265 | - |
| `C_area` | 0.3148 | 0.3341 | 0.0678 | 0.5528 | - |
| `C_area2` | 0.3526 | 0.4282 | 0.0666 | 0.5500 | - |
| `C_area_adapt` | 0.5095 | 0.6144 | 0.1326 | 1.0618 | - |
| `C_area_dry` | 0.3305 | 0.4094 | 0.0514 | 0.5436 | - |
| `C_area_future` | 0.3091 | 0.3306 | 0.0631 | 0.5505 | - |
| `C_area_start` | 0.2622 | 0.3676 | 0.0639 | 0.5282 | - |
| `C_area_start_offset` | 0.3654 | 0.3917 | 0.0637 | 0.5500 | - |
| `C_area_zero` | 0.2594 | 0.3887 | 0.0596 | 0.5192 | - |
| `C_area_zero_adapt` | 0.4798 | 0.6418 | 0.1553 | 1.0431 | - |
| `C_grid` | 0.3114 | 0.2738 | 0.0581 | 0.5192 | 0.5183 |
| `C_grid_adapt` | 0.4575 | 0.6562 | 0.1506 | 1.0520 | - |
| `C_grid_exact` | 0.3602 | 0.2987 | 0.0777 | 0.5205 | - |
| `C_grid_future` | 0.2596 | 0.3384 | 0.0446 | 0.4250 | - |
| `D` | 0.3491 | 0.3734 | 0.0634 | 0.5267 | 0.5211 |
| `D_24` | 2.5234 | 3.3230 | 0.9786 | 6.1503 | - |
| `D_area` | 0.3257 | 0.3466 | 0.0613 | 0.5363 | - |
| `D_area_24` | 1.2430 | 1.6682 | 0.5977 | 3.1239 | - |
| `edge_adapt` | 7.5092 | 2.6186 | 0.9234 | - | - |
| `edge_fixed` | 1.6644 | 2.5522 | 1.2572 | - | - |
