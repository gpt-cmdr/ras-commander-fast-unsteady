# Native `Results` layout (1D finite difference, HEC-RAS 7.0.2)

**Source:** our own native run of JunctionHydraulics p04, at 1 core:
- retained baseline `JH_p04\c1a\JunctionHydraulics.p04.hdf`;
- 12 cross sections, 3 reaches;
- a 72 h window;
- a 5 min computation interval and a 1 h output interval.

The layout was inventoried with h5py and contains no code. Shapes use *n* for cross sections, *t* for output steps (73) and *c* for computation steps (865).

The **P0** column shows what the placeholder writer emits:
- ✓: written in the native layout. Calendar and identity data are bitwise equal to native on JH p04; hydraulic values are NaN, and integers are −1.
- –: not written yet.

| Object | Type / shape | Attributes | P0 |
|---|---|---|---|
| `Results/Unsteady` (group) | | Plan Title, Program Name, Program Version, Project File Name, Project Title, Short ID, Simulation Time Window (`02Sep1998 2400 to 05Sep1998 2400`), Type of Run | ✓ plus `Fast Unsteady Placeholder`, `Fast Unsteady Producer` and the permanent provenance attributes below |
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
| `Results/Summary/Compute Messages (text)` | S (1,) | | ✓ placeholder text; the engine's own text on a computed run ([repeated runs](#repeated-runs)) |
| `Results/Summary/Compute Messages (rtf)` | S (1,) | | ✓ minimal RTF wrapping the same text (the HEC-RAS GUI runtime-messages viewer reads only this twin) |
| `Results/Summary/Compute Processes` | compound (1,) native schema | | ✓ one `ras-commander-fast-unsteady` row with zero times (RAS Commander `get_runtime_data` reads the table; a real duration would break repeated-run identity) |
| `Results/Post Process/Steady/…` | | | – (written by the post-processor, not the unsteady solver) |

## Observed time-axis rule

The native elapsed-day values equal a running sum of the computation step in hours, divided by 24. The output-interval axis samples that series every *output / computation* steps. Computing *k × step / 86400* differs in the last bits (≤ 3e-14 days) for 70 of 73 values. The writer uses the running sum and refuses output intervals that are not whole multiples of the computation interval.

## Marks of a run

Every computed run carries four permanent text attributes on `Results/Unsteady`, whatever the
route (1D, finite-volume 1D, 2D diffusion wave or SWE, coupled; staged or in-memory). They are
RASMapper-safe extra attributes beside the native ones; the root attributes and
`Fast Unsteady Producer` / `Fast Unsteady Corrections` are unchanged.

| Attribute | Value |
|---|---|
| `Fast Unsteady Solver` | The solver that ran, as the solve report names it (`faer`, `mkl`, `gpu-amg-vram`, `jacobi-pcg`, …; `placeholder` for a placeholder). |
| `Fast Unsteady Execution Target` | `host` or `cuda-resident`. |
| `Fast Unsteady Accuracy Tier` | `L1`, `L2` or `unqualified`: the same tier the receipt's `engine_report.accuracy_tier` reports, from the evidence table — never inferred from the solver name. A corrected or truncated run is `unqualified`, and so is a run that took steps again in smaller pieces (the conditional `Fast Unsteady Redone Steps` below). |
| `Fast Unsteady Provenance` | Compact key-sorted JSON with `accuracy_tier`, `assumption_switches`, `corrections`, `execution_target`, `linear_solver`, `physics`, `producer`, `rain_scale` and `unqualified_features_used`. |

The compute messages open with a matching banner, so *View → Computation Log* in HEC-RAS shows
it first:

```
[ras-commander-fast-unsteady <version> | solver=<solver> | target=<target> | physics=<physics> | tier=<tier>]
*** EXPERIMENTAL / UNQUALIFIED RUN *** (unqualified=[...], corrections=[...])
```

Line 1 is the standard one-line tag for a run (the same tag RAS Commander can write into a
plan description; this CLI never writes `.p##` text files, and no HDF plan-description field
exists to mirror). On an unqualified, experimental or corrected run the tag's tier gains
` (EXPERIMENTAL)` inside the brackets and line 2 follows.

The second line appears only when the tier is `unqualified` or the run used an unqualified
feature or a correction. The same text is wrapped as minimal RTF in
`Results/Summary/Compute Messages (rtf)` for the GUI viewer, and
`Results/Summary/Compute Processes` holds a one-row native-schema table with zero times.
Every route also records the standard identity attributes on `Results/Unsteady` (`Plan Title`,
`Program Name`, `Program Version`, `Project File Name`, `Project Title`, `Short ID`,
`Simulation Time Window`, `Type of Run`); standalone 2D trees no longer carry the prototype
writer's `Fast Unsteady Not Computed` mark. The attributes and banner hold no times, durations or generated ids,
so the repeated-run rule below is unchanged; `harness/compare.py` and `harness/tree_compare.py`
ignore `Fast Unsteady *` attributes (and tree_compare also strips the banner), because native
HEC-RAS writes none of them.

`Results/Unsteady/Summary` carries these text attributes, each only when it has something to say. A
default run has none of them, so a plain run leaves no experimental mark there.

| Attribute | Value |
|---|---|
| `Fast Unsteady Unqualified Features Used` | Every opt-in feature and assumption switch the run used, separated by `; `. |
| `Fast Unsteady Assumption Switches` | The assumption switches among them. |
| `Fast Unsteady Rain Scale` | The factor on the 2D rain (`--rain-scale`, `--rain-scales` or a storm's `rain_scale`), when it was not 1. |
| `Fast Unsteady Physics` | The physics, when it was not `hecras-702`. No build writes it yet. |

The solve receipt and each entry of a batch summary (`per_storm`, `per_solve`) hold the same record
as `provenance`: `physics`, `linear_solver`, `execution_target` (`host` or `cuda-resident`), `solver`, `accuracy_tier`,
`granted` (the opt-in keys given, used or not), `unqualified_features_used`, `assumption_switches`
and `rain_scale` (1 when none was given). The two lists stand beside it as well: in the receipt when
they have entries, in a batch entry always. A batch entry also gives the solve's `exit_code`; its
`provenance` and lists are `null` when the solve was refused or stopped before it had results.

Beside the four permanent attributes, `Results/Unsteady` carries the conditional `Fast Unsteady Redone Steps` only when the run took steps that did not converge again in smaller
pieces ([steps that do not converge](converged-steps.md)). A run whose steps all converged does not have it. Such a redone run's `Fast Unsteady Accuracy Tier` and provenance JSON report `unqualified` (as its receipt does), so its compute-messages banner carries `(EXPERIMENTAL)` in both the text and RTF datasets.

## Finite-volume cell stages

The Windows 7.0.2 one-core variants of JunctionHydraulics p04 and 3ReachUnsteady p02 each add a float32 `Cross Sections/Cells` dataset to the Base Output, DSS Hydrograph Output and DSS Profile Output time-series groups. The last dimension is 13 and 21 respectively. Rows contain real cell stages followed by external ghost cell stages in feet. The datasets have an unlimited first dimension, a single gzip level 1 chunk and no attributes. `computed_fv1d` samples a supplied computation-step stage history for each output block.

Both native files hard-link `Computation Block/Global/Cross Section Only` to the geometry dataset and `DSS Hydrograph Output/Summary Output` to the base summary group. The FV writer emits the same links. The round-trip gate checks all 64 paths to the 51 unique datasets, including the three cell series.

## Repeated runs

Two solves of one plan with the same build, settings and host write the same file, byte for byte, with one exception. On a plan with a finite-difference 1D reach, alone or coupled to 2D areas, the compute messages — and their RTF twin, which repeats the same line — hold the line `Engine wall time (s): …`. It is the measured run time, so it differs from run to run.

The text is one compressed fixed-length string. Other digits change the size of its compressed chunk by a few bytes, and a time with one digit more also makes the string longer. The addresses stored after it move with it. That is why such files differ in size and in more bytes than the line itself, although every other dataset and attribute is the same.

This line is the whole list of allowed differences between two runs of the engine. `harness/tree_compare.py` masks it and compares everything else bitwise; a new item needs an entry here and there. `crates/fast-unsteady-cli/tests/solve_repeat.rs` solves a plan several times and checks the rule. Finite-volume 1D and 2D-only plans have no such line, so a whole-file hash can be compared directly. For the other plans use `tree_compare.py`, not the file hash. The rule was measured with faer and the native skyline solver on Windows; it has not been measured with oneMKL or with the GPU solvers.

## Not yet inventoried

These layouts are for later phases and need their own native baselines:
- 2D flow areas, storage areas and structures (P2, P4);
- coupled 1D/2D (P4b);
- sediment.
