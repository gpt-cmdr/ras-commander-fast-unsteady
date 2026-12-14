# Native `Results` layout (1D finite difference, HEC-RAS 7.0.2)

**Source:** our own native run of JunctionHydraulics p04, at 1 core:
- path on worker04: `C:\RAS_Agent_Scratch\fast-unsteady\baselines\JH_p04\c1a\JunctionHydraulics.p04.hdf`;
- 12 cross sections, 3 reaches;
- a 72 h window;
- a 5 min computation interval and a 1 h output interval.

The layout was inventoried with h5py and contains no code. Shapes use *n* for cross sections, *t* for output steps (73) and *c* for computation steps (865).

The **P0** column shows what the placeholder writer emits:
- ✓: written in the native layout. Calendar and identity data are bitwise equal to native on JH p04; hydraulic values are NaN, and integers are −1.
- –: not written yet.

| Object | Type / shape | Attributes | P0 |
|---|---|---|---|
| `Results/Unsteady` (group) | | Plan Title, Program Name, Program Version, Project File Name, Project Title, Short ID, Simulation Time Window (`02Sep1998 2400 to 05Sep1998 2400`), Type of Run | ✓ plus `Fast Unsteady Placeholder` and `Fast Unsteady Producer` |
| `…/Geometry Info/Cross Section Attributes` | compound {River S16, Reach S16, Station S8, Name S16} (n,), contiguous | | ✓ bitwise |
| `…/Geometry Info/Cross Section Only` | S42 (n,): river and reach padded to 16, each followed by a space, then RS | | ✓ bitwise |
| `…/Geometry Info/Node Info` | S132 (n,): `River Reach RS XS` | | ✓ bitwise |
| `…/Base Output` (group) | | Output Block Name S32[1] | ✓ |
| `…/Base Output/Unsteady Time Series/Time` | f64 (t,) days | Number of actual Time Steps i32[1], Time=`days` | ✓ bitwise |
| `…/Time Date Stamp`, `…/Time Date Stamp (ms)` | S19 / S22 (t,) `03SEP1998 01:00:00[:000]`; the end is `06SEP1998 00:00:00`, not 2400 | | ✓ bitwise |
| `…/Time Step` | f32 (t,) seconds | Time Step=`Seconds` | ✓ bitwise (fixed step) |
| `…/Unsteady Time Series/Cross Sections` (group) | | Node Pointers i32[n] | ✓ |
| `…/Cross Sections/Water Surface`, `Flow` | f32 (t,n), chunked, gzip, max (None,n) | Maximum/Minimum Value of Data Set, Variable S32[2], Variable Name, Variable Units | ✓ NaN |
| `…/Cross Sections/Flow Lateral`, `Velocity Channel`, `Velocity Total` | f32 (t,n) | units text | ✓ NaN |
| `…/Cross Sections/Flow Volume Cumulative` | f64 (t,n) | `Feet^3` | ✓ NaN |
| `…/Summary Output/Cross Sections/Maximum|Minimum Water Surface`, `…Flow` | f32 (3,n) | Variable_Unit S32[3,2] (value, companion, time) | ✓ NaN |
| `…/Summary Output/Cross Sections/Maximum|Minimum Channel Velocity` | f32 (4,n) | Variable_Unit S32[4,2] | ✓ NaN |
| `…/Summary Output/Cross Sections/Maximum|Minimum Velocity Flow Distribution` | f32 (n,19) | Variable_Unit S32[1,2] | ✓ NaN |
| `…/Summary Output/Cross Sections/Starting Differences WSE|Q` | f32 (3,n) | Row0–Row2, Units | ✓ NaN |
| `…/Summary Output/Cross Sections/Maximum Iteration`, `Last Iteration` | i32 (n,) | Cross Section | ✓ −1 |
| `…/Computation Block/Global/Time`, `Time Date Stamp (ms)` | f64 / S22 (c,) | | ✓ bitwise |
| `…/Computation Block/Global/1D Iteration Error` | f32 (c,2) | Variables S32[2] | ✓ NaN |
| `…/Computation Block/Global/1D Iterations` | i32 (c,2) | Variables S32[2] | ✓ −1 |
| `…/DSS Hydrograph Output/…`, `…/DSS Profile Output/…` | as Base Output, on the plan's DSS output locations and intervals | | – (P1; depends on plan DSS output settings) |
| `Results/Unsteady/Summary` (group) | | Computation Time DSS/Total, Maximum WSEL Error, Maximum number of cores, Run Time Window, Solution, Time Solution Went Unstable, Time Stamp Solution Went Unstable | ✓ (Solution = placeholder text) |
| `…/Summary/Volume Accounting` and `…/Volume Accounting 1D` | f32 scalars plus text units | | ✓ NaN |
| `Results/Summary/Compute Messages (text)` | S (1,) | | ✓ placeholder text |
| `Results/Summary/Compute Messages (rtf)`, `Compute Processes` | | | – (written by the Ras.exe host process, not the solver; revisit in P1) |
| `Results/Post Process/Steady/…` | | | – (written by the post-processor, not the unsteady solver) |

## Observed time-axis rule

The native elapsed-day values equal a running sum of the computation step in hours, divided by 24. The output-interval axis samples that series every *output / computation* steps. Computing *k × step / 86400* differs in the last bits (≤ 3e-14 days) for 70 of 73 values. The writer uses the running sum and refuses output intervals that are not whole multiples of the computation interval.

## Finite-volume cell stages

The Windows 7.0.2 one-core variants of JunctionHydraulics p04 and 3ReachUnsteady p02 each add a float32 `Cross Sections/Cells` dataset to the Base Output, DSS Hydrograph Output and DSS Profile Output time-series groups. The last dimension is 13 and 21 respectively. Rows contain real cell stages followed by external ghost cell stages in feet. The datasets have an unlimited first dimension, a single gzip level 1 chunk and no attributes. `computed_fv1d` samples a supplied computation-step stage history for each output block. [P3 output evidence](../specs/P3-03-face-momentum-and-output.md)

Both native files hard-link `Computation Block/Global/Cross Section Only` to the geometry dataset and `DSS Hydrograph Output/Summary Output` to the base summary group. The FV writer emits the same links. The round-trip gate checks all 64 paths to the 51 unique datasets, including the three cell series. [P3 output gate](../specs/P3-03-face-momentum-and-output.md)

## Not yet inventoried

These layouts are for later phases and need their own native baselines:
- 2D flow areas, storage areas and structures (P2, P4);
- coupled 1D/2D (P4b);
- sediment.
