# Independent 2D flow areas

A US customary HEC-RAS 7.0 plan can run multiple independent diffusion-wave meshes on
one fixed clock. Each mesh solves its own flow equations. No water moves between the meshes.
The plan uses the standard 2D route and needs no feature opt-in.

## Scope

Use a 2D-only plan with no storage areas, structures, reach coupling, infiltration or
global precipitation. The initial state must be computed, with no authored levels,
ramp or warm-up. Use theta 1 and start imposed flows at zero. Stage boundaries can
supply their initial stage. Boundary line names must be unique across the plan because
HEC-RAS also lists them together under `Boundary Conditions`.

Each mesh can have zero or one precipitation hydrograph. The reader matches the
`2D Flow Area` attribute, dataset name and one-based `Node Index` against the compiled
geometry. HDF member order does not determine which mesh receives the water.
Use regular `PER-CUM` interval depths in inches at elapsed-day ordinates. A record
applies to the physical cells of its own area. An absent record leaves zero rain on that
area. Duplicate targets, unknown names and inconsistent node numbers stop the solve.

The existing routes for connected areas and single-area plans keep their own restrictions.
Disconnected SWE-ELM, mixed coupling with area precipitation, and disconnected Courant
plans remain outside this qualification.

## Native output

The Base Output and DSS hydrograph time series contain a group per mesh.
The shared boundary list links back to the same line, face stage and face flow datasets.
The DSS hydrograph summary links to Base Output's summary, and the computation block
links its ordered area names to Geometry Info. A single plan clock drives all areas.
Iteration counts, error estimates and cell pointers remain solver diagnostics and can
differ even when the hydraulic outputs pass L2.

The plan adds external fluxes and precipitation volumes across meshes. Its mean rainfall
depth divides the total precipitation volume by the combined physical area, including
meshes without a record. In 7.0.2 a mesh with no record has no cumulative precipitation
series and zero precipitation volume. Its volume-accounting inches field retains the
preceding value, starting with the plan mean. The writer preserves that native convention.
Use the acre-feet field to check the actual contribution of a mesh without rain.

## Local comparison

The public Chippewa_2D p02 derivative uses independent copies of the same 354-cell g01
mesh. The copies share terrain and map coordinates and have distinct mesh nodes, boundary
names and hydraulic states. Each two-hour plan starts on 2 April 2019 at midnight.
HEC-RAS 7.0.2 ran on one core. The fixed step is 20 seconds with output every two minutes.
Each inlet rises from zero to 400 cfs. The split outlets use a stage starting at 679 ft
and a normal-depth slope of 0.00022. The mixed cases use a single downstream line per
mesh, with stage on AreaB and normal depth on AreaA.

The three 15-minute period-depth records total 2.125 inches on AreaA, 0.875 on AreaB and
0.45 on AreaC. AreaB ends at minute 45 with a **nonzero** final interval of 0.125 inches.
Native cumulative depth stays at 0.875 inches through minute 120. The engine also stops
rain after the last bin. Subset runs cover both a dry first mesh and dry trailing meshes.

The table gives wall seconds for the native run, then solver seconds for one-thread
MKL and faer with `--follow-ras-exactly`. Native wall time includes project launch and
verification. The engine times exclude HDF input and output. The runs shared a busy host
and are intended for correctness checks. For each case, `harness/compare.py --require L2`
also checked default stepping with each solver and a run with both defaults. Error columns
show the worst value across those five runs. The flow column is relative and the volume
gap is a percentage of the native accounting basis.

| Chippewa_2D p02 | Native s | MKL s | faer s | Max WSE ft | Physical p99.99 ft | Cells over 0.01 ft | Flow | Volume gap % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two areas, split outlets | 102.782 | 2.4531 | 0.4561 | 6.10352e-05 | 0 | 0/708 | 0.00048977 | 7.94083e-08 |
| Three areas, split outlets | 96.065 | 1.8024 | 0.4559 | 6.10352e-05 | 0 | 0/1062 | 0.00048977 | 8.79822e-09 |
| Two areas, rain on B only | 36.548 | 1.4354 | 0.7198 | 6.10352e-05 | 0 | 0/708 | 8.79401e-06 | 1.38593e-07 |
| Three areas, rain on A only | 127.795 | 1.8313 | 0.5347 | 6.10352e-05 | 0 | 0/1062 | 0.00048977 | 1.00099e-07 |
| Two areas, mixed outlets | 57.106 | 1.1347 | 0.4102 | 6.10352e-05 | 6.10352e-05 | 0/708 | 1.5217e-05 | 2.22967e-07 |
| Two areas, mixed outlets, dry | 84.979 | 0.8848 | 0.2312 | 0 | 0 | 0/708 | 6.3734e-07 | 1.02463e-07 |

All 30 fixed-step comparisons passed strict L2 with 100% of physical cells within
0.01 ft. The maximum physical-cell error across the matrix was 0.0000610352 ft.
An additional HDF check compared the per-area and overall volume attributes,
the boundary groups and the time axes. The FIM slim profile retained both meshes'
water surfaces and the boundary links on the two-area split-outlet case.
These case results do not change the platform-wide Windows faer tier.

## Why Courant stepping stays refused

In a development build, the three-area split-outlet case with Courant steps failed
the strict 0.001 relative flow bound on an internal face. HEC-RAS 7.0.2 took 43.110 s
on one core. With Intel math and `--follow-ras-exactly`, one-thread MKL and faer
took 2.524 and 6.113 solver seconds and produced relative flow differences of
0.00374742 and 0.00133337. Both had a raw and physical maximum WSE difference of
0.0000610352 ft and physical p99.99 of 0 ft. All 1,062 cells were within 0.01 ft
(0 over). The larger volume gap was 9.938613e-08% of basis. The refusal keeps this
case outside the default route without changing comparison tolerances.
