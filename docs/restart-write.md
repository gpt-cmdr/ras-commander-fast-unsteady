# Restart (`.rst`) output

The 1D finite-difference engine writes the HEC-RAS 7.0.2 restart ("Initial Conditions") file that
a plan requests, in the native Windows form. A restart written at time T starts a later run from T
(see `ic.restart_file` in [known-gaps.md](known-gaps.md)), which makes late-simulation behaviour of a
large model reproducible without repeating the earlier part of the run.

## Experimental 2D restart output

Set `FAST_UNSTEADY_2D_RESTART_TEMPLATE` to a retained native checkpoint for the same mesh and
release. The fixed-step diffusion-wave writer uses the template's layout fields and writes the
clock, cell elevations and face velocities from the accepted computation step. The supported
form is one standalone US Customary area starting from computed initial conditions.

The plan requests timed and end writes through its compiled boundary file. The writer checks
each time against the run window and computation interval and writes beside the result HDF.
For replay, stage the checkpoint beside the continuation bundle, align the continuation start
with the checkpoint, and pass `--allow-unqualified-feature ic.2d_startup_mode`.

## Request

The compiled boundary file (`.b##`) carries the request:

```
  Write Restart File    =        T       F
  Time to write IC      =      48.       0
```

The first flag is a write at a fixed time, the second a write at the end of the simulation.
`Time to write IC` holds the hours after the simulation start and a second number that is assumed
to be the recurrence interval; a nonzero value is refused. The plan keys that produce these
records are `Write IC File`, `Write IC File at Fixed DateTime`, `IC Time`,
`Write IC File Reoccurance` and `Write IC File at Sim End`
(`RasPlan.set_restart_output_settings`).

The file is named `<Project>.p<NN>.<DDMMMYYYY> <HHMM>.rst` for the write time and is written
beside the `--out` HDF. Times that fall on a whole second that is not a minute are refused because
no native name has been observed for them. A write at midnight is refused too, unless
`--allow-unqualified-feature restart.write_time_name` is given: the file is then named with the
previous date and `2400`. Held HEC-RAS 6.3.1 and 6.5 restart files name midnight writes that way;
no 7.0.2 file written at midnight has been held (assumption), and the solve receipt warns.

## Qualified form

A write is produced only for a single river reach, US Customary, HEC-RAS 7.0.2, with a flow
hydrograph upstream and a stage hydrograph downstream, no bridges, inline structures, storage
areas, pumps, lateral structures, mesh laterals or operation rules, no computed-start warm-up, a
write time on the computation grid, and no restart start. Anything else keeps solving and
reports a typed refusal in the `restart_write` block of the solve receipt:

| Key | Reason |
|---|---|
| `restart.write_request` | the `Write Restart File` record is not understood |
| `restart.write_recurrence` | recurring writes |
| `restart.write_version` | a release other than 7.0.2 |
| `restart.write_units` | not US Customary |
| `restart.write_after_restart` | the run itself started from a restart file |
| `restart.write_network` | more than one reach or a 2D connection |
| `restart.write_structures` | crossings, storage, pumps or lateral structures |
| `restart.write_boundary` | boundary types other than inflow upstream and stage downstream |
| `restart.write_warmup` | a computed-start warm-up |
| `restart.write_time`, `restart.write_time_unaligned`, `restart.write_time_range` | the computation interval is unreadable, or the write time is not a computation step inside the window |
| `restart.write_time_name` | a time with no observed native file name |
| `restart.write_time_slicing` | critical-boundary time slicing split a step before the write |
| `restart.write_lateral_volume` | the lateral-inflow volume depends on float32 operation order |
| `restart.write_layout`, `restart.write_identity`, `restart.write_state` | the section tables or state cannot be represented |

## Omitted-output record and `capabilities`

A restart the writer wrote is not an omitted output. The omitted-output record
([omitted outputs](omitted-outputs.md)) keeps an entry only for a requested restart that was not
written, so:

| Plan | `restart_write` entries | Exit code from the restart |
|---|---|---|
| the writer writes the file(s) the plan requests | none | 0 |
| the writer refuses the request (any key above) | kept | 4 |
| one of two requested files is written and the other withheld | the unwritten one | 4 |
| a recurring write (`Write IC File Reoccurance` set) | kept (a single file does not satisfy it) | 4 |
| `--placeholder`, or a route other than FD 1D | kept | 4 |

The timed file (`Write Restart File = T ?`) satisfies `restart_file_at_time` and
`restart_file_at_fixed_datetime`; the end file (`? T`) satisfies `restart_file_at_sim_end`. The
`restart_write` block of the solve receipt lists the files written.

`capabilities` and `inspect` apply the same request and refusal logic to a plan on the FD 1D route
whose record lists a restart, and report it as a `restart_write` object beside the capability
report (`request`, `steps`, `refusal`, `planned_outputs`; absent when the plan requests no
restart). A refused request therefore appears in `capabilities` with the key the solve reports, and
the restart entries leave the record only when the writer will write the file. Two refusals depend
on the run and cannot be known before it: `restart.write_time_slicing` and
`restart.write_lateral_volume`. `capabilities` reports the file as planned; the solve withholds it,
reports the key in `restart_write.refusal`, and the omission returns to the record with exit code 4.

## Layout

Little endian. Offsets are from the start of the file.

| Bytes | Content | Source |
|---|---|---|
| 0..64 | release text, space padded | `Bundle` file version |
| 64..73 | marker `21May2021` | constant |
| 73..281 | 52 `u32` table | counts below |
| 281..285 | elapsed hours, `f32` | engine clock |
| 285..293 | clock hour, `f64` | engine clock, wraps at 24 |
| 293..305 | start date, 3 `i32` | window start, midnight is hour 24 of the day before |
| 305..313 | elapsed hours, `f64` | repeated addition of the step in hours |
| 313..321 | following elapsed hours, `f64` | elapsed plus one step |
| 321..361 | 5 `f64` volume accumulators (acre-ft) | below |
| 361..365 | section count, `u32` | geometry |
| 365..369 | zero | constant |
| 369.. | 70 bytes per section | below |
| then | 101-byte trailer | constant for a plan without crossings |

Table entries for a single reach without structures, with N sections:

| Index | Value |
|---|---|
| 0 | N |
| 1, 3 | N + 10 |
| 2 | 1 |
| 4 | station-elevation points of all sections + 200 |
| 5 | Manning segments of all sections + their count / 10 (integer division) + 20 |
| 6..=12, 14..=18, 20, 22..=32, 34, 36, 44, 45 | 1 |
| 49 | plan theta as `f32` bits |
| 50 | `1.0f32` bits |
| others | 0 |

Volume accumulators (all `f64`, acre-ft, accumulated at the written step):

| Slot | Content |
|---|---|
| 0 | zero |
| 1 | upstream boundary inflow, the float32 step term `(Q dt) / 43560` summed in double |
| 2 | lateral inflow, the float32 step increment summed in double (see below) |
| 3 | zero |
| 4 | downstream boundary outflow, as slot 1 |

Section record (70 bytes): `f64` stage (the engine's accepted double-precision stage), `f32` flow,
`f32` stage at the start of the written step, `f32` flow at the start of the written step, then
the station, river and reach text fields.

### Lateral-inflow volume

The native increment is a float32 value in the hours form, not the seconds form of the boundary
volumes. On TN01 (three flat hydrographs, 724 cfs, 15 s) it is 0.24931131 acre-feet per step;
the seconds form `(Q dt) / 43560` is one float32 spacing lower, and the native total
2513.0580353736877 acre-feet is reproduced bitwise only by summing the hours-form value. Several
operation orders (flow summed before or after the products, `dt` as `f32(dt/3600)` or
`f32(dt) / 3600`, the order of the three multiplications and the division) give the same bits
for flat integer hydrographs and different bits for most other flows, for example 0.5, 50 or
100.1 cfs. The writer evaluates all of them every step and refuses the file when they differ,
until a native run on a hydrograph that separates them selects one.

## Qualification state

See the slot receipt `agent_tasks/engine-coordination/receipts/fun-r1/RECEIPT.md` for the
measured comparison with the native file, the hashes and the open items.
