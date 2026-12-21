# Omitted outputs

A plan can request outputs that fast-unsteady does not produce. The engine reads the pre-solve plan
HDF and the `.b##` and `.x##` sidecars and writes the results HDF. It has no writer for the DSS
output file, detailed output, computation-level output or the additional 2D result variables a
plan names, and its restart writer covers only the
qualified 1D finite-difference form ([restart output](restart-write.md)): a restart the writer
writes is not listed here, a restart it refuses or withholds is. A plan that requests one of
these is **not refused**: the run completes and the results HDF is written. The CLI reports each
omission in four places, so a run with omitted outputs never looks like a plain success.

| Where | What |
|---|---|
| Exit code | **4** instead of 0 when the record has any entry, whatever its family; a run whose only entry is `dss_output` exits 4 too, so the exit code does not depend on whether the plan text sat beside the plan HDF. The other codes keep their meaning: 1 I/O or runtime error, 2 invalid input (a usage error or an invalid bundle), 3 refused. |
| Record | `<RESULT_HDF>.omitted_outputs.json`, written beside `--out` (schema below). Absent when nothing is omitted. |
| stderr | One `fast-unsteady: warning: omitted output <family>/<output> (<key> = <value>)` line per omitted output, plus a `note:` line for each family that could not be checked. |
| Reports | The `omitted_outputs` object is part of the `capabilities` report, of the `inspect` report and of the `solve` receipt (`omitted_outputs`, `omitted_outputs_file`, `exit_code`). |

`capabilities` also exits 4 for a plan that is supported and has an omitted output. A refusal (exit 3)
takes precedence over the warning.

## 2D reference locations

Set `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=1` for experimental output on supported 2D-only
7.0 plans in US Customary units, with fixed or Courant steps on either equation set. The
writer uses the compiled face and cell assignments in the input bundle. A line
without face assignments is rejected when this switch is on.

Line flow sums oriented face discharges. Water surface uses absolute discharge as the
weight and the lowest face stage at zero flow. A point reports its cell's water surface, speed
and direction (0 to 360 degrees, counter-clockwise from the x axis). The row at time zero is the
state before warm-up: every cell at the authored initial elevation or its own minimum, whichever
is higher, with no flow. A point reports its cell there, and a line its lowest face stage.
The writer emits the base and DSS hydrographs, including adaptive DSS rows where requested.
Adaptive rows follow the boundary hydrograph's sampling, interpolation and filtering.
The solve receipt removes fulfilled omissions and records `output.2d_reference`.
The external DSS file remains a separate omission.

Graded against HEC-RAS 7.0.2 on Linux, with Chippewa_2D p02:

- **Fixed steps, one added single-face line, 7 rows:** the 8 Flow and Water Surface datasets
  were bitwise.
- **Courant steps, the three stored reference lines:** the plan ran over a two-day window with
  10-minute output. All three blocks had bitwise time axes: 97 base rows, 289 DSS rows and
  481 adaptive DSS rows. Water Surface
  was bitwise in all 6 datasets. Flow differed in 685 of 2,601 values, by at most 0.0039 cfs
  (relative to peak, 1.9e-7, about 2 binary32 ulps).
- **Courant steps, SWE-ELM, two lines and three points, 121 base and 25 adaptive DSS rows:** with
  gridded rain and a curve-number layer, line and point water surface and point velocity were
  bitwise, line flow was within 0.0039 cfs (2.1e-7 relative) and direction within 3.1e-5 degrees,
  one binary32 step. Without rain the two lines were within 0.000061 ft and 0.37 cfs (3.2e-5), the
  warm-up difference of that run.
- **Courant steps, diffusion wave, the same lines and points, no rain:** water surface and point
  velocity were bitwise, line flow was within 0.0020 cfs (1.1e-7) and direction within 3.1e-5
  degrees.
- **Prior water surface and restart starts** have not been graded with reference locations.
- **Name:** the values match native, but native stores them space-padded at the longest name's
  width. The writer stores them NUL-terminated, one byte wider.
- **Not written:** native's other line and point series, such as Area, Velocity, Top Width and
  the Max/Min columns.

For fixed-step SWE-ELM use a separate `--allow-unqualified-feature` for each applicable
experimental feature. The reference switch alone never enables these features.

| Key | Feature |
|---|---|
| `event.2d_rainfall` | Gridded precipitation |
| `bc.2d_precipitation_hydrograph` | Area precipitation hydrograph without warm-up |
| `geometry.2d_infiltration.swe_elm` | Curve-number loss using the shared loss reader and accumulator |
| `geometry.calibration_region_output.2d_swe_elm` | Standalone calibration-region series |
| `bc.2d_normal_depth.swe_elm` | Standalone normal-depth boundary |

Deficit-and-constant and Green-Ampt loss without a percent-impervious layer and a prior
water-surface start need no opt-in of their own; the rainfall of a fixed-step plan still needs
`event.2d_rainfall`.

The shared curve-number reader retains its `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1` switch
for native rounding and no-data handling. SWE-ELM still requires a single unit-theta area
and standard convergence. These opt-ins do not enable Courant stepping for SWE-ELM; its own
default form, with rain, curve-number loss and reference locations, is under
`plan.2d_adaptive_time_step` in [known gaps](known-gaps.md#major-gaps).

## Parity scope

Parity claims for a run with omitted outputs cover **the results HDF only**. The record carries
`"parity_scope": "results_hdf_only"`. The results bytes are the same with or without the record: the
detection reads files and adds nothing to the results HDF.

## What is detected

The plan HDF holds the request for only one family, `hdf_additional_output`. Its `Plan Parameters`
(69 attribute names in the retained oracle set) and `Plan Information` (15) attributes otherwise
carry solver and identity settings and no key for restart writing, DSS output, detailed output or
computation-level output. Those requests are visible in two other files:

| Family | Output | Key and value that request it | File |
|---|---|---|---|
| `restart_write` | `restart_file_at_time` | `Write Restart File = T ?` (first flag); `Time to write IC` is recorded with it | `.b##` Job Control |
| | `restart_file_at_sim_end` | `Write Restart File = ? T` (second flag) | `.b##` Job Control |
| | `restart_file_at_time` | `Write IC File` not 0 (`IC Time` recorded) | plan text `.p##` |
| | `restart_file_at_sim_end` | `Write IC File at Sim End` not 0 | plan text |
| | `restart_file_at_fixed_datetime` | `Write IC File at Fixed DateTime` not 0 (`IC Time` and `Write IC File Reoccurance` recorded) | plan text |
| `dss_output` | `dss_file` | `Write DSS File = T` | `.b##` Job Control |
| `write_detailed` | `detailed_output` | `Write Detailed` not 0 | plan text |
| `computation_level_output` | `computation_level_output` | any `Computation Level Output *` key that is `True` | plan text |
| `hdf_additional_output` | `additional_output_variables` | `HDF Additional Output Variables` names at least one variable (BaldEagle p06 names five) | plan HDF `Plan Parameters` |
| `connection_output` | `structure_variables` | a same-mesh SA/2D connection (`Type` `Connection`, both sides the same 2D flow area) that no `Gate Groups/Attributes` row names and that has no centerline profile (`Table Info` `Centerline Profile (Count)` 0 or absent); the request is `Connection = <name>` | plan HDF `Geometry/Structures/Attributes`, `Gate Groups/Attributes` and `Table Info` |
| `encroachment_output` | `unsteady_encroachment_results` | the plan HDF has a `Plan Data/Encroachments` group; the request is `Plan Data/Encroachments = present` | plan HDF |

Rules:

- The `.b##` sidecar is part of the bundle and is always read. The plan text `<stem>.p##` is not part
  of the bundle. It is read only when it sits beside the plan HDF (same directory, extension matched
  without regard to case).
- `DSS File=` in plan text names a file and is present in nearly every plan. It is **not** a DSS
  output request and is never read. The request is the solver's own job-control flag,
  `Write DSS File`.
- `Write IC File Reoccurance` alone is not a request. It appears with a value (720 or 24) in plans
  whose write switches are all 0 and whose `.b##` reads `Write Restart File = F F`. It is recorded as a
  qualifier of a fixed-date-time request.
- A request that both files make for the same output (for example `Write Restart File = F T` and
  `Write IC File at Sim End=-1`) is one entry with two `requests`.
- The first occurrence of a key in a file wins.
- `connection_output` is not a plan request. HEC-RAS 7.0.2 always writes `Structure Variables`
  for a connection. For a same-mesh connection without gates its four columns report the stages
  of the cells either side of the low point of the centerline profile. Without a profile there is
  no such point, so the engine leaves the dataset and its station attributes out of both
  `2D Hyd Conn/<name>` and `SA 2D Area Conn/<area> <name>` rather than writing NaN or guessed
  values. It writes no gate datasets either, as native does not. Each such connection is one
  entry, named in its request. The rest of the results HDF is written as usual.
- `encroachment_output` is not a plan request either. For a plan with encroachment inputs
  HEC-RAS 7.0.2 writes `Results/Unsteady/Unsteady Encroachment` (`Base Input`, `Conv Max Water
  Surface`, `Results`) and `Results/Unsteady/Unsteady Encroachment Trials` (`Debug Results`,
  `EG Difference`, `Energy Grade`, `K Rise WS`, `Sta L`, `Sta R`, `WSE Difference`, `Water
  Surface`) beside the encroached run (UnsteadyEncroachment p03). The 1D finite-difference
  route solves the encroached run from the preprocessed property tables and writes its usual
  results, but none of these eleven datasets.
  The test is the writer's own: no `Geometry/Structures/Gate Groups/Attributes` row carries the
  connection's `Structure ID`. The `Gate Groups` column (`Gate Groups: 0`), or its absence, is
  reported as detail, so a table without that column still gives an entry and exit code 4.
- The plan HDF is read for one attribute, `HDF Additional Output Variables`: text or a list of
  text, with blank names ignored. An absent attribute requests nothing. One request lists every
  name in `value`, joined by `, `. A value of another type is listed in `unchecked`. The
  attribute is the only plan HDF content the record reads, and the record never changes the
  results HDF.
  The read does not depend on the route: a diffusion-wave and a SWE-ELM plan are reported alike.
- This family is the one whose output lives inside the results HDF. `capabilities` lists every
  requested name, because it runs before the solve. After the solve, `solve` removes each name
  whose datasets are in the results tree for every 2D area:
  - `Face Flow`, `Face Water Surface` and `Face Shear Stress` (the time series of that name).
  - `Face Eddy Viscosity` (that series plus `Cell Eddy Viscosity - Eddy Viscosity X` and `- Y`).
  - `Cell Velocity` (`- Velocity X` and `- Velocity Y`).

  When every name is written, the entry goes, and so does its share of exit code 4. A name
  left over (one without a writer, or one this plan's route does not write) stays in the entry's
  `value`. The datasets the file does hold are unaffected, and the warning line says so. See
  [known gaps](known-gaps.md#additional-2d-outputs) for which routes write which names.
- A key whose value cannot be understood is listed in `unchecked`, not guessed.
- `HDF Write Warmup` and `HDF Face Node Velocities` are not omissions. With no warm-up steps,
  HEC-RAS 7.0.2 writes nothing extra for `HDF Write Warmup = True` (every `Results` dataset
  bitwise equal to the flag-off result on six Chippewa_2D derivations), so the standard result
  set is complete and no entry is made. With warm-up steps the warm-up rows would be missing
  from Base Output, so the plan refuses under `plan.hdf_output_flag` rather than solve with an
  omission. HEC-RAS 7.0.2 neither stores nor honours `HDF Face Node Velocities`. See
  [known gaps](known-gaps.md#major-gaps).

### Evidence for the key names

Read-only census of the shared oracle mirror (2026-12-09). Counts are files.

- Plan HDFs: 2,695 `*.pNN.hdf` and `*.pNN.tmp.hdf` files under `baselines`, `corpus-sciencebase`,
  `icwork`, `integration-3`, `integration-4`, `p1bcperf`, `p1work`, `p2b`, `p2c`, `p2net`, `p3`
  and `p4b`. None has a `Plan Parameters` (69 attribute names) or `Plan Information` (15) attribute
  for restart writing, DSS output, detailed output or computation-level output. The only
  restart-related attribute is `2D Implicit Solver Restart Number` (a solver setting, not a file).
- `.b##` sidecars, whole oracle mirror: 1,633. `Write DSS File = T` in all 1,633. `Write Restart
  File`: `F F` 1,617, `F T` 4, `T T` 12. `Time to write IC` appears in exactly the 12 `T T` files.
- `.b##` sidecars with the plan text beside them: 1,275. Every `F T` plan (4) has `Write IC File at
  Sim End=-1` and `Write IC File=0`. Every `T T` plan (12) has `Write IC File=1` and `Write IC File at
  Sim End=-1`. Every `F F` plan has `Write IC File=0` and no sim-end switch, including 45 plans whose
  `Write IC File Reoccurance` is 720 or 24.
- `Write Detailed=1` in 814 of the 3,214 plan texts that carry the key (counted over the probed
  subtrees; run folders repeat a plan). The six `Computation Level Output ... =True` keys appear
  together in 1 plan text.

`HDF Additional Output Variables` appears in four of the 863 units of the I6g capability sweep, all
BaldEagleDamBrk p06: the `BE06_met` pre-solve bundle and two fast-unsteady experiment bundles of the
same plan name five variables, and the completed `BE06_met_2h` result HDF names eight. All four are
refused by other keys on main and on
the head. None of the 80 solve rows of the R-0 gate carries the attribute.

`Write DSS File = T` is the value in every sidecar of the mirror, so every run of a bundle like
these reports a `dss_file` omission, and the run exits 4. The flag is the solver's own job-control input.
This work did not re-measure which DSS records native HEC-RAS 7.0.2 writes for it: the stock example
DSS files already carry output-style pathnames (`FLOW-CUM`, `LOCATION-*`), so their presence in a run
folder does not show what that run wrote. The entry states what the plan requested and that the
engine does not write the file; it makes no claim about the native file's contents.

### Reference lines and points (`reference_output`)

A 2D plan whose geometry holds reference lines or points runs, and each group is listed as
`reference_output/reference_lines` or `reference_output/reference_points`, with its row count,
from the plan HDF `Geometry/Reference * /Attributes`. With the default settings, the run exits
4. The experimental writer can fulfill these requests on supported plans. A reference line whose
name contains `centerline` stays refused
(`geometry.2d_reference_output`).

## Record schema

Version `fast-unsteady-omitted-outputs/v1`. A change to a field name or meaning bumps the version.

```json
{
  "schema": "fast-unsteady-omitted-outputs/v1",
  "parity_scope": "results_hdf_only",
  "warning_exit_code": 4,
  "entries": [
    {
      "family": "restart_write",
      "output": "restart_file_at_time",
      "requests": [
        {"source": "boundary_sidecar", "file": "Proj.b05", "plan_key": "Write Restart File", "value": "T T"},
        {"source": "boundary_sidecar", "file": "Proj.b05", "plan_key": "Time to write IC", "value": "42. 0"}
      ],
      "detail": ["Time to write IC: 42. 0"],
      "reason": "fast-unsteady did not write the restart or initial-conditions file this plan requests ..."
    }
  ],
  "unchecked": [
    {"family": "write_detailed", "reason": "no plan text beside the plan HDF: the key is not in the bundle"}
  ],
  "inspected": {"boundary_sidecar": "Proj.b05", "plan_text": null}
}
```

| Field | Meaning |
|---|---|
| `entries[]` | One entry per omitted output. Empty when nothing is omitted. |
| `entries[].family` | `restart_write`, `dss_output`, `write_detailed`, `computation_level_output`, `hdf_additional_output`, `connection_output`, `encroachment_output` or `reference_output`. |
| `entries[].output` | The output within the family (table above). |
| `entries[].requests[]` | Every key that requests this output. `source` is `boundary_sidecar`, `plan_text` or `plan_hdf`; `file` is the file name without a directory; `plan_key` and `value` are the key and its value as the file holds them (whitespace squashed). The first request is the primary one. |
| `entries[].detail[]` | Qualifying values as `name: value` text. Omitted when empty. |
| `entries[].reason` | Why the output is not produced. |
| `unchecked[]` | A family the engine could not check, with the reason. Its absence from `entries` proves nothing. Not counted as an omission and does not change the exit code. |
| `inspected` | The file names read. `plan_text` is `null` when no plan text sits beside the plan HDF. `plan_hdf` names the file when it contains an additional output request, a same-mesh connection without gates, encroachment inputs, or locations for omitted reference series. Every request's `source` has its file named here. |
| `warning_exit_code` | The exit code of a run with at least one entry, whatever its family (always 4). |

The record is in `capabilities.omitted_outputs` for a `capabilities` run and in `omitted_outputs` of
the solve receipt, and is written to `<RESULT_HDF>.omitted_outputs.json` only when `entries` is
non-empty. The sidecar is not an HDF and does not take part in the results comparison. A solve that
would overwrite an existing record file fails with exit 1 before writing anything, as it does for an
existing results file.

## For hosts

A host that calls `fast-unsteady solve` should treat exit 0 and exit 4 as "results written", and
exit 4 as a warning. Exit 0 means no omitted output was found, not that none exists: when the plan
text does not sit beside the plan HDF, `write_detailed` and `computation_level_output` are listed
under `unchecked`, so stage the plan text beside the plan HDF and read `unchecked` on every run.
On exit 4 read `omitted_outputs_file` from the receipt (or the sidecar beside `--out`),
show each entry's `family`, `output` and `reason`, and tell the user which outputs the engine did
not produce. A plan whose later plans start from a restart file the engine did not write will not
find it. Exit 3 and exit 2 are failures with no results.

## Not covered

- Producing most of these outputs. The 1D finite-difference restart writer is the exception (see
  [restart output](restart-write.md)); a DSS writer, other restart routes (2D diffusion wave,
  SWE) and detailed or computation-level output are separate work items.
- Plan text that is not beside the plan HDF. The two plan-text families and the fixed-date-time and
  recurring restart requests are then listed in `unchecked`.
- Additional output variables other than the five in
  [known gaps](known-gaps.md#additional-2d-outputs), and those five on a SWE-ELM area coupled
  laterally to a 1D river.
- Other plan keys that are silently ignored (`Run RASMapper`, `Stage Flow Hydrograph`, HDF flags and
  others). Auditing those is a separate item.
