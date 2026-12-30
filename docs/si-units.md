# SI Units plans

A plan whose root attribute `Units System` is `SI Units` solves on the standalone 2D
diffusion-wave and SWE-ELM routes, with gridded precipitation in millimetres and curve-number
infiltration. The result is written in SI units, as HEC-RAS 7.0 writes it. Such a solve reports
`engine_report.accuracy_tier` `unqualified` and gives the reason in
`engine_report.accuracy_tier_cap` ([Accuracy](#accuracy)).

Everything below was found by experiment on HEC-RAS 7.0.2 (Linux solver on one core, run through
RAS Commander) and holds for that version.

## How HEC-RAS computes an SI plan

HEC-RAS computes an SI plan in US Customary units. Only the stored inputs and the written results
are metric.

- **Sidecars are in feet.** The interface writes the tolerances and the initial stage of the
  boundary sidecar (`.bNN`) in feet: `DZ Tolerance = .0656` for an authored 0.02 m.
- **The solver takes the unit system from the geometry sidecar**, not from the plan HDF: the fourth
  logical flag on line 7 of the `.xGG` file (`T` for SI). A plan HDF relabelled `US Customary`
  beside an SI sidecar still runs as an SI plan: its tables are converted a second time and its
  volume accounting is reported in `1000 m^3`.
- **Plan HDF tables are metric and are converted as they are read.** A length is multiplied by
  3.28084 in binary64, an area by its square and a volume by its cube. Precipitation is in
  millimetres (`Units = mm`).
- **Tolerances of the plan HDF are metres.** With `2D Water Surface Tolerance` and
  `2D Volume Tolerance` read as metres, the engine takes native's iteration count on every one of
  the 24,481 steps of Chippewa_2D relabelled SI.
- **`Gravity` stays 32.174** in the plan HDF of an SI plan. The diffusion-wave equations do not
  use it. The SWE-ELM equations use it wrongly ([native defect ND-3](#swe-elm-gravity-nd-3)).
- **Results are converted as they are written**: a binary32 value in feet times binary32 0.3048
  (cubed for a flow). A cell that never gets wet reports its minimum elevation as its water
  surface, and that value is `binary32(binary32(binary64(z) x 3.28084) x binary32(0.3048))` of the
  stored elevation `z` in all 87,097 cells of a rain-on-grid plan. About 45% of those cells
  therefore report an elevation one unit in the last place above the stored one. A cumulative
  rain depth is written as binary32 feet times binary32 304.8.

### Precision of the converted tables

Native keeps each converted table value in binary64. It does not narrow it to the binary32 type
the table is stored in. Two experiments on Chippewa_2D relabelled SI show it (native runs only,
in one job on one node; a repeat of the unchanged plan is identical in all 44 result datasets):

- One elevation of one cell's volume table (682.1959 m, row 10 of 12) was moved up by one to six
  binary32 steps. The seven runs give seven different results, including the two whose elevations
  convert to the same binary32 value in feet (2238.1768).
- Table elevations were moved by one binary32 step wherever the move makes two neighbours convert
  to the same binary32 value in feet (1,796 to 1,859 values, under three candidate conversion
  rules). Every such run differs from the unchanged plan (up to 1.8e-4 m).

A table value of an SI plan therefore reaches native's solver with about 29 more significant
bits than a US Customary plan can store.

## How fast-unsteady solves an SI plan

The engines compute in US Customary units and are unchanged.

1. **The reader presents the plan in US Customary units.** `fast_unsteady_bundle::units` names the
   quantity of every float dataset, compound member and attribute the 2D engines read. The reader
   converts each value in binary64 with native's factors and narrows it to the stored type. A float
   dataset the module does not name is an error when it is read: nothing is converted by guess.
2. **The engine solves** as it solves a US Customary plan. A US Customary plan never enters the
   conversion, so its result does not change by a bit.
3. **The result is converted** by one strict pass over the finished tree
   (`fast_unsteady_results::si`): every float dataset and attribute is multiplied by the binary32
   factor of the unit its writer attached, and unit strings and unit-bearing attribute names are
   rewritten to the ones HEC-RAS writes (`m`, `m/s`, `m^3/s`, `mm`, `mm/hr`, `1000 m^3`). Rows
   streamed during the solve take the same factor. A float value without a known unit is an error.

Because step 1 narrows to binary32, the engine computes what HEC-RAS computes for the same plan
written in US Customary units. `harness/si_us_view.py` writes that plan, the US Customary view,
so HEC-RAS can run it.

| Converted input | Factor |
|---|---|
| Coordinates, perimeters, minimum elevations, face lengths, profile and table elevations, wetted perimeters, stage hydrographs, line stations | 3.28084 |
| Cell surface areas, face flow areas | 3.28084^2 |
| Cell volumes, flow hydrographs, `1D-2D Minimum Flow Tolerance` | 3.28084^3 |
| Gridded precipitation depths, minimum infiltration rate | 1 / 25.4 (mm to in) |
| Water-surface and volume tolerances of `Plan Data/Plan Parameters` | 3.28084 |
| Manning's n, curve number, abstraction ratio, percent impervious, slopes, weights, times, `Gravity` | unchanged |

Manning's equation needs no SI form: the engine's factor on a stored n already is the US Customary
one, and it computes in feet.

### Scope

An SI plan is admitted with the features that were graded in SI and no others:

- one or more 2D flow areas in a 2D-only plan, diffusion wave or SWE-ELM, fixed time step;
- flow hydrographs, stage hydrographs and normal-depth lines;
- gridded precipitation in millimetres, with or without curve-number infiltration, on the
  diffusion wave;
- compiled reference lines and points, written by default on supported HEC-RAS 7.0 routes
  ([reference output](omitted-outputs.md#2d-reference-locations)).

Use the default `--output-profile full` for SI plans in v0.6.0. `fim-slim`,
`fim-slim-full-geom`, `envelope-only` and `--campaign-pack` are refused before solving
with exit code 2. Compact output processing assumes US Customary units.

Refused:

- `units.si`: an SI plan with 1D reaches, on a coupled route, or with any feature outside the list
  above (the feature is named by `route.unqualified_feature`). No opt-in waives it. Courant
  stepping, structures, storage areas and infiltration methods other than curve number are in this
  group.
- `units.other`: a unit system other than `US Customary` and `SI Units`.

## Accuracy

`harness/compare.py` grades an SI result in metres: water surface within 0.003 m, flow within 0.1%
of the largest flow, volume gap within 0.1% of the native basis.

### Against HEC-RAS on the US Customary view

This is the computation the engine reproduces. Water surface of every cell at every output time,
`harness/si_us_result_compare.py`:

| Plan | Engine | Cell-times equal to the bit | Largest difference | Cells ever over 0.003 m |
|---|---|---|---|---|
| Chippewa_2D relabelled SI, diffusion wave | Windows, oneMKL, Intel libm | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM (view with native's gravity) | Windows, oneMKL, Intel libm | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM with `--correct-si-swe-gravity` (view with the plan's gravity) | Windows, oneMKL, Intel libm | 578,082 of 578,082 | 0 | 0 of 354 |
| Weise, diffusion wave | Windows, oneMKL, Intel libm | 326,912 of 326,942 (99.9908%) | 3e-08 m | 0 of 2,702 |
| Rain-on-grid watershed, 87,097 cells | Windows, oneMKL, Intel libm | 6,441,347 of 6,445,178 (99.9406%) | 0.017 m | 22 of 87,097 |
| Chippewa_2D relabelled SI, diffusion wave | Linux, oneMKL | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, diffusion wave | Linux, faer | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM (view with native's gravity) | Linux, oneMKL | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM (view with native's gravity) | Linux, faer | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM with `--correct-si-swe-gravity` (view with the plan's gravity) | Linux, oneMKL | 578,082 of 578,082 | 0 | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM with `--correct-si-swe-gravity` (view with the plan's gravity) | Linux, faer | 578,082 of 578,082 | 0 | 0 of 354 |
| Weise, diffusion wave | Linux, oneMKL | 326,916 of 326,942 (99.9920%) | 3e-08 m | 0 of 2,702 |
| Weise, diffusion wave | Linux, faer | 326,920 of 326,942 (99.9933%) | 3e-08 m | 0 of 2,702 |
| Watershed with 17 inflow lines, 77,753 cells | Linux, oneMKL | 6,064,726 of 6,064,734 (99.9999%) | 3.1e-05 m | 0 of 77,753 |
| Watershed with 17 inflow lines, 77,753 cells | Linux, faer | 6,064,705 of 6,064,734 (99.9995%) | 3.1e-05 m | 0 of 77,753 |
| Rain-on-grid watershed, 87,097 cells | Linux, oneMKL | 6,440,075 of 6,445,178 (99.9208%) | 0.025 m | 32 of 87,097 |
| Rain-on-grid watershed, 87,097 cells | Linux, faer | 6,440,690 of 6,445,178 (99.9304%) | 0.025 m | 28 of 87,097 |

The Linux rows ran on two threads with the Rust math library.

### HEC-RAS against itself

The SI run of HEC-RAS and its run of the US Customary view of the same plan, both on one core:

| Plan | Cell-times equal to the bit | Largest difference | Cells ever over 0.003 m |
|---|---|---|---|
| Weise, diffusion wave | 13.8% | 6.0e-8 m | 0 of 2,702 |
| Chippewa_2D relabelled SI, diffusion wave | 92.3% | 0.0013 m | 0 of 354 |
| Chippewa_2D relabelled SI, SWE-ELM (view with native's gravity) | 90.9% | 0.040 m | 3 of 354 |
| Watershed with 17 inflow lines, 77,753 cells | 98.3% | 0.212 m | 4 of 77,753 |
| Rain-on-grid watershed, 87,097 cells | 79.3% | 0.292 m | 560 of 87,097 |

The two runs differ only in the precision of the converted tables. On the rain-on-grid plan that
moves 560 cells, 0.6% of the mesh, by more than the tolerance.

### Against the SI run of HEC-RAS

`harness/compare.py`, Linux x86_64, engine on two threads, HEC-RAS on one core:

| Plan | Equations | Solver | Verdict | Largest water-surface difference (m) | Cells over 0.003 m | Cells within 0.003 m | p99.99 of the cell-time differences (m) | Largest flow difference (relative) | Volume gap (%) |
|---|---|---|---|---|---|---|---|---|---|
| Weise | diffusion wave | oneMKL | L2 | 5.96e-08 | 0 of 2,702 | 100% | 6e-08 | 2.3e-07 | 1.3e-06 |
| Weise | diffusion wave | faer | L2 | 5.96e-08 | 0 of 2,702 | 100% | 6e-08 | 2.3e-07 | 1.3e-06 |
| Chippewa_2D relabelled SI | diffusion wave | oneMKL | not at parity | 0.0134 | 0 of 354 | 100% | 0.00055 | 0.00035 | 5.9e-08 |
| Chippewa_2D relabelled SI | diffusion wave | faer | not at parity | 0.0134 | 0 of 354 | 100% | 0.00055 | 0.00035 | 5.9e-08 |
| Watershed with 17 inflow lines, 77,753 cells | diffusion wave | oneMKL | not at parity | 0.212 | 4 of 77,753 | 99.9949% | 0.00012 | 0.0023 | 6.2e-06 |
| Watershed with 17 inflow lines, 77,753 cells | diffusion wave | faer | not at parity | 0.212 | 4 of 77,753 | 99.9949% | 0.00012 | 0.0023 | 6.1e-06 |
| Rain-on-grid watershed, 87,097 cells (gridded rain 72.6 mm, curve number) | diffusion wave | oneMKL | not at parity | 0.292 | 549 of 87,097 | 99.3697% | 0.01 | 1.5e-05 | 0.00014 |
| Rain-on-grid watershed, 87,097 cells (gridded rain 72.6 mm, curve number) | diffusion wave | faer | not at parity | 0.292 | 552 of 87,097 | 99.3662% | 0.01 | 1.5e-05 | 0.00014 |
| Chippewa_2D relabelled SI | SWE-ELM | oneMKL | not at parity | 0.0405 | 3 of 354 | 99.1525% | 0.0012 | 0.00035 | 2.8e-09 |
| Chippewa_2D relabelled SI | SWE-ELM | faer | not at parity | 0.0405 | 3 of 354 | 99.1525% | 0.0012 | 0.00035 | 2.8e-09 |
| Weise, inflow 0.015 m^3/s | SWE-ELM | oneMKL | not at parity | 1.79e-05 | 0 of 2,702 | 100% | 1.6e-05 | 0.2 | 1.8e-06 |
| Weise, inflow 0.015 m^3/s | SWE-ELM | faer | not at parity | 1.8e-05 | 0 of 2,702 | 100% | 1.6e-05 | 0.2 | 1.8e-06 |
| Weise, inflow 0.15 m^3/s | SWE-ELM | oneMKL | not at parity | 0.000376 | 0 of 2,702 | 100% | 0.00035 | 0.031 | 1.3e-06 |
| Weise, inflow 0.15 m^3/s | SWE-ELM | faer | not at parity | 7.75e-05 | 0 of 2,702 | 100% | 6.7e-05 | 0.029 | 1.3e-06 |
| Weise, inflow 0.5 m^3/s | SWE-ELM | oneMKL | not at parity | 0.000554 | 0 of 2,702 | 100% | 0.00047 | 0.021 | 5.7e-06 |
| Weise, inflow 0.5 m^3/s | SWE-ELM | faer | not at parity | 0.000555 | 0 of 2,702 | 100% | 0.00047 | 0.021 | 5.7e-06 |

One of the eight plans is L2: Weise on the diffusion wave. The watershed and Chippewa plans differ
as HEC-RAS differs from itself:

- **Rain-on-grid watershed.** Of the 552 cells in which the faer result leaves the tolerance, 545
  are among the 560 in which HEC-RAS's own US Customary run does; of the 547 cells of the Windows
  result, 544 are. The differences are transient: the median depth at a cell's largest difference
  is 0.10 m, and no cell differs at the last output time. The peak water surface of the event
  differs by more than 0.003 m in 10 cells, by up to 0.073 m, for the engine and for HEC-RAS's US
  Customary run alike.
- **Watershed with 17 inflow lines.** 4 cells, up to 0.212 m, as in HEC-RAS's own pair of runs. No
  peak water surface differs by more than 0.0014 m in that pair.
- **Chippewa_2D relabelled SI, diffusion wave.** Every cell is within 0.0013 m. The verdict comes
  from `Stage per Face` of a boundary line (0.0134 m).
- **SWE-ELM on Chippewa_2D.** 3 cells, up to 0.040 m, as in HEC-RAS's own pair of runs.
- **SWE-ELM on Weise.** Every water surface is within 0.0006 m. The flow per boundary face is not
  within 0.1%. The downstream current shifts between faces and the line total can differ too
  ([updated comparison](#weise-boundary-flow)). At the smallest inflow a rounding difference
  at the first output time grows about a million times over the run. At an inflow
  of 0.15 m^3/s the Linux and Windows solvers of HEC-RAS differ from each other by 3.3% of the
  largest face flow. Of the US Customary views of these plans, the one with an inflow of
  0.15 m^3/s and the plan's gravity is L2. The three others (the smaller inflow, and both inflows
  with native's gravity) miss the flow bound by 0.5% to 20%, so this difference belongs to the
  SWE-ELM engine on this flume and not to the unit conversion.

### Weise boundary flow

For the 0.15 m³/s SWE-ELM variant of p01, the engine now multiplies the stored 0.03 h duration
by the 0.5 ramp fraction in double precision, then rounds each boundary weight once. The first
upstream row agrees with the SI reference. The maximum upstream difference over the hour is
1.86e-9 m³/s. The downstream difference is already 2.05e-5 m³/s at time zero and peaks at
4.70e-4 m³/s on row 87, face index 1. Before the ramp change the same Windows run with
faer missed the downstream flow by 2.93%. The new 4.09% miss is larger. Both runs fail L2.

The one-core HEC-RAS SI run compared with its own one-core US Customary view gives the same
4.09% peak at the same face and time after converting the outputs back to SI. That view keeps
the effective [ND-3 gravity](#swe-elm-gravity-nd-3) and stores the converted inputs in binary32.
Changing just the native SI core count from one to two or four gives face differences
of 3.30% or 3.22% of the one-core peak. Both comparisons fail the flow limit. All 2,702
cells remain within 0.003 m. The two-core and four-core maxima are 0.000170 and 0.000153 m,
the 99.99th percentiles are 0.000152 and 0.000144 m, and the volume gaps are 2.93e-12%
and 4.89e-13%. The native probes took 21, 11 and 7 seconds on one, two and four cores.
The SI grade still uses the original one-core reference and the 0.1% flow limit.

The following runs use `harness/compare.py`, HEC-RAS 7.0.2 on one core and the Windows engine
on one thread with Intel libm. Current direct solvers used `--follow-ras-exactly`. The default
Jacobi-PCG run allowed step halving. All runs reported zero unconverged steps and zero retries. Times are seconds on shared hardware. The SI limit is 0.003 m
and the US limit is 0.01 ft.

| Input | Solver | Strict L2 | Max WSE | Cells over / total | Within | p99.99 WSE | Max relative flow | Volume gap (%) | Engine / native s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| SI, before ramp change | faer | Fail | 0.000100 m | 0 / 2,702 | 100% | 0.0000807 m | 2.93e-2 | 1.25e-6 | 34.9 / 20 |
| SI | Jacobi-PCG | Fail | 0.000420 m | 0 / 2,702 | 100% | 0.000380 m | 4.09e-2 | 1.25e-6 | 84.2 / 20 |
| SI | faer | Fail | 0.000420 m | 0 / 2,702 | 100% | 0.000380 m | 4.09e-2 | 1.25e-6 | 26.6 / 20 |
| SI | oneMKL | Fail | 0.000420 m | 0 / 2,702 | 100% | 0.000380 m | 4.09e-2 | 1.25e-6 | 59.6 / 20 |
| US view | faer | Pass | 0.0000498 ft | 0 / 2,702 | 100% | 0.0000452 ft | 8.21e-4 | 1.61e-12 | 125.1 / 21 |
| US view | oneMKL | Fail | 0.000110 ft | 0 / 2,702 | 100% | 0.000102 ft | 2.41e-3 | 1.01e-12 | 82.4 / 21 |

### Why the tier is unqualified

A tier needs every graded plan within the L2 bounds of native's own run of that plan. Seven of the
eight SI plans are not, so `units.si` reports `unqualified` on every route, solver and platform,
and the solve report says so:

```json
"accuracy_tier": "unqualified",
"accuracy_tier_cap": {"tier": "unqualified", "feature": "units.si", "reason": "..."}
```

The gap is the binary32 narrowing of step 1. Closing it means carrying each converted table value
in binary64 through the engines: the cell and face tables, minimum elevations, surface areas, face
lengths and boundary series, which the engines hold in binary32 today because a US Customary plan
stores no more. Every place where the engines round such a value to binary32 then has to follow
native's rounding of a binary64 value, which only native runs on SI plans can show. That work is
not done.

## SWE-ELM gravity (ND-3)

HEC-RAS 7.0.2 solves the SWE-ELM equations of an SI plan with the plan's `Gravity` converted from
metres to feet a second time: 32.174 x 3.28084 = 105.558 ft/s^2, which is 32.174 m/s^2. Its SI run
of Chippewa_2D SWE-ELM equals its own run of the US Customary view with that gravity in 90.9% of
cell-times (3 of 354 cells over 0.003 m), and differs from its run of the view with the plan's
gravity in all 354 cells, by up to 0.334 m. Weise gives the same picture: 4.2e-4 m against the
view with the converted gravity, 0.037 m against the view with the plan's (2,660 of 2,702 cells
over 0.003 m).

The engine reproduces this by default, as it reproduces every [native defect](native-defects.md).
`--correct-si-swe-gravity` solves with the plan's gravity. Both forms equal HEC-RAS on the matching
US Customary view to the bit (table above). The diffusion wave does not use gravity.

## Known differences in the written result

- Cumulative rain depths are converted from the binary32 depth in inches, so about 2% of cells
  differ from native's value by one unit in the last place (native converts the depth in feet).
- `Cell Velocity` outputs are not written for an SI plan.

## Tools

- `harness/si_us_view.py SI_PLAN.tmp.hdf US_PLAN.tmp.hdf` writes the US Customary view of a plan.
  For the native run of the view, set the fourth logical flag on line 7 of the `.xGG` sidecar to
  `F` and the unit line of the `.prj` file to `English Units`.
- `harness/si_us_result_compare.py SI_RESULT.hdf US_RESULT.hdf` compares an SI result with a US
  Customary result of the same plan, converting as HEC-RAS writes.
