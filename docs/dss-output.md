# Project DSS file

A plan with `Write DSS File = T` in its `.b##` gets the HEC-DSS 7 file HEC-RAS writes for it. The
values come from the `DSS Hydrograph Output` series of the solve in memory; the results HDF is
written first and does not change. The writer is `ras-commander-fast-dss-core`, a Rust crate, so no
HEC library is needed. It is in builds with the cargo feature `dss`, which `release` includes.

When every requested record is written, the plan has no `dss_output` [omission](omitted-outputs.md),
and a run with no other omission exits 0. `capabilities` gives the same answer before the solve.

## Where the file goes

The `.b##` names the file on the line after `Write DSS File`. HEC-RAS resolves the name in the plan
folder; the engine resolves it in the folder of `--out`.

- **No file there:** a new one is made.
- **A DSS 7 file there:** the plan's own records are replaced and every other record is kept, because
  the file can hold the project's input. Whole blocks are replaced, so no value of an older, longer
  run of the plan is left in them. A block of an older run outside the new time window stays.
- **Anything else there** (a DSS 6 file, a file that is not DSS, a read-only file): it is left as it
  is, and the omission says why.

The records go to a temporary file in the same folder, which then takes the name of the DSS file. A
failed write leaves the old file. Two runs with the same Plan ShortID and one output folder write the
same pathnames, as in HEC-RAS, and the later one stays. Give each run its own folder.

`--no-dss` leaves the file unwritten. The omission stays then and the run exits 4.

## Records

`/<A>/<B>/<C>/<start of the block>/<interval>/<Plan ShortID>/`, `INST-VAL`, float32. The interval is
the plan's Hydrograph Interval. A window that is not a whole number of intervals ends at the last
whole one. A value that does not exist (a breach that has not started) is stored as missing.

| A | B | C |
|---|---|---|
| `BCLINE` | `<2D area>: <line>` | `FLOW`, `STAGE` |
| `STORAGE AREA` | `<area>` | `NET INFLOW`, `STAGE` |
| `SA CONNECTION` | `<connection>` | `FLOW-TOTAL`, `FLOW-WEIR`, `STAGE-HW`, `STAGE-TW`, and `Breach ...` for a breach |
| `SA CONNECTION` | `<connection> <gate group>` | `FLOW-GATE`, `Gate Opening`, `Stage HW`, `Stage TW` |
| `SA CONNECTION` | `<connection> GATE TOTAL` | `FLOW-GATE` |
| `SA CONNECTION` | `<connection> <culvert group>`, `<connection> CULVERT TOTAL` | `FLOW-CULVERT` |
| `REFERENCE LINES` | `<2D area>: <line>` | `FLOW`, `STAGE`, `VEL` |
| `REFERENCE POINTS` | `<2D area>: <point>` | `STAGE` |

A boundary line has records only when HEC-RAS applies its condition. A line of the geometry without a
condition, or one left out for its `Node Index` ([native defect ND-5](native-defects.md)), has none, as
in HEC-RAS 7.0.2 (Muncie with one line changed each way).

### The stage of a boundary line

The `STAGE` of a `BCLINE` record is **not** the `Stage` column of the line in the results HDF. HEC-RAS
7.0.2 stores:

- for a flow hydrograph, the mean of the stages of the line's cells, weighted by the size of their
  flow (the lowest of them when there is no flow);
- for every other line, the stage at the face with the lowest minimum elevation.

On BaldEagle p19 the two differ by up to 0.033 ft. The other records are columns of the results HDF.

## What is not written

Each of these stays in the omission record, with exit 4, under `detail` as `not written: ...`. The
rest of the file is written.

- 1D cross sections and profiles, inline and lateral structures, bridges, pump stations, pipe
  networks, and boundary lines inside a 2D area.
- Headwater, tailwater and velocity of the culverts of a connection with a 2D area.
- Roughness-factor and calibration records.
- A series the results HDF leaves out ([omitted outputs](omitted-outputs.md)).

No file is written for:

- an SI Units plan, because the unit labels HEC-RAS stores are not verified;
- the storms of `solve-ensemble`, which share an output folder and one DSS file name;
- a Hydrograph Interval that HEC-DSS has no regular interval for.

## Receipt

`dss_output` in the solve receipt is `null` when the plan asks for no file. Otherwise:

| Field | Meaning |
|---|---|
| `verdict` | `written`, `partial` (some requested records have no writer) or `not_written`. |
| `missing` | What was not written. |
| `file`, `bytes` | The DSS file and its size. |
| `records`, `rows` | Series written, and values in each. HEC-DSS stores one record per series and day or month, so its catalog shows more. |
| `updated_existing_file` | Whether the file existed before. |
| `seconds` | Time the write took. |

## Comparison with HEC-RAS 7.0.2

The boundary-line stage rule was also checked on the 28 lines of EastGalvBay p08 (97 rows at 30 min).

The first check takes the results HDF of a native run, applies the rules above, and compares with the
DSS file of the same run. It tests the rules without the solver.

| Native run | Series | Result |
|---|---|---|
| Muncie (13 rows at 5 min) | 6 | identical |
| BaldEagle p19 (4,321 rows at 1 min; pool, connection, gate) | 15 | identical |
| BaldEagle p03 (361 rows at 1 min; connection, gate, breach, reference line) | 28 | identical |
| BaldEagle p17 (7,201 rows at 1 min; 1D river, two storage areas, one 2D area) | 6 of 104 | identical; the other 98 are cross sections and lateral structures, which are not written |

The second compares the file of an engine run with the native file, both read with the HEC library
through the `hecdss` Python package. Catalog, times, units and data types are the same in all three.

| Plan | Records (catalog) | Largest difference in stage | Largest difference in flow | DSS write |
|---|---|---|---|---|
| Muncie | 12 of 12 | 0 | 0.0024 cfs | 13 to 22 ms |
| BaldEagle p19 | 60 of 60 | 0 | 0.0078 cfs | 28 to 31 ms |
| BaldEagle p03 | 28 of 28 | 0.31 ft | 0.60 cfs | 14 to 26 ms |

The differences are those of the two results HDFs: the DSS file adds none. On p03 they are at the
dam, in the tailwater stage of the connection.

`crates/fast-unsteady-cli/tests/dss_output.rs` has both checks. Name the native runs in
`FAST_UNSTEADY_DSS_NATIVE_CASES` and `FAST_UNSTEADY_DSS_READ_ONLY_CASES`.
