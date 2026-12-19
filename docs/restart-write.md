# Restart (`.rst`) output

The 1D finite-difference engine writes the HEC-RAS 7.0.2 restart ("Initial Conditions") file that
a plan requests, in the native Windows form. A restart written at time T starts a later run from T
(see `ic.restart_file` in [known-gaps.md](known-gaps.md)), which makes late-simulation behaviour of a
large model reproducible without repeating the earlier part of the run.

## 2D diffusion-wave restart output

The standalone diffusion-wave engine writes the restart a 2D plan requests, in the native Windows
HEC-RAS 7.0.2 form, without a template. The qualified form is one US Customary area under the 7.0
rule set, theta 1, starting from computed initial conditions, with fixed or Courant stepping and
with or without precipitation. The plan requests timed and end writes through its compiled
boundary file (see Request below). Each file is written beside the result HDF and is never
overwritten: an existing file of the same name stops the solve before anything is written.

| Key | Reason |
|---|---|
| `restart.write_2d_version` | a release other than `HEC-RAS 7.0.2 October 2026`, other units, or the 6.6 rule set |
| `restart.write_2d_scope` | more than one area, a storage pool, a mesh link, a same-mesh connection, a bridge, a run started from a restart, theta other than 1, an infiltration layer other than a curve-number layer without percent impervious on a fixed step, additional output variables, or multirate screening |
| `restart.write_time_unaligned` | a fixed-step write time off the computation grid, or a Courant write time that is not a whole multiple of the ladder's largest step (the window's end is always written) |
| `restart.write_time_range`, `restart.write_recurrence`, `restart.write_time_name` | as for the 1D writer |
| `restart.write_2d_missing_step` | the run did not reach a planned write (the prototype Courant driver, a shortened benchmark window) |
| `restart.write_2d_state` | non-finite saved state |

A fixed-step plan with a curve-number layer (without percent impervious) writes the loss
trailer from engine state (see [Curve-number loss trailer](#curve-number-loss-trailer)); other
loss methods, percent impervious, and Courant stepping with a loss layer are refused.

The VRAM-resident backend (`--solver gpu-amg-vram`) writes the same files: at each planned save
its fixed-step and Courant drivers read the state back from the device, rebuild the boundary
forcing of the step just taken, and capture the checkpoint with the host function and the host
clock words. Its checkpoints carry no loss trailer, so with an infiltration layer it stops before
stepping (`restart.write_2d_scope`); write such a restart with a host solver.
`capabilities` plans the write on the model it routed and reports it as for the 1D route.

### Layout of a single-area DW restart

| Bytes | Content |
|---|---|
| 0..64 | release text, space padded |
| 64..73 | marker `21May2021` |
| 73..281 | 52 `u32` table of the placeholder reach (constant) |
| 281..321 | clock record, as for the 1D form; below |
| 321..361 | five zero volumes |
| 361..369 | section count 2 and four zero bytes |
| 369..509 | two placeholder sections (`Fake River`/`Fake Reach`, stations `100` and `0`) |
| 537, 541, 557, 577, 581 | `u32` 1944, 848, 1504, 1, 200 |
| 1385..1389 | the area's `Initial Storage Elev` (`f32`), or 3.1E+38 when the plan sets none |
| 1401, 1405 | -9999 (`f32`) |
| 1421..1429 | the starting step, hours (`f64`): the base interval of a fixed-step plan, the ladder's starting step `(sync / 3600) / k` of a Courant plan |
| 1461..1465 | delimiter `ff ff ff ff` |
| 1465.. | cell, face-point and face counts (`u32`); stage per cell, ghost cells included (`f64`); four zero bytes; velocity per face (`f64`) |
| then | 16 zero bytes and `0x44`, or the curve-number loss trailer |

Every other byte of the prefix is zero. The prefix was identical in every retained 7.0.2 DW file:
fixed and Courant stepping, with and without rain or a curve-number layer, meshes of 433 and
295,111 cells.

Clock record:

- elapsed hours: the running sum of the accepted steps in hours (`f64`), and the same as `f32`;
- clock hour: 24 at a midnight start (else the start's hour of day), plus each accepted step,
  less 24 once it reaches 24;
- start date: the window's start, a midnight start being hour 24 of the day before;
- following hours: elapsed hours plus the base interval in a fixed-step file, the end of the next
  ladder step in a Courant file, and equal to elapsed hours in a Courant file at the window's end.

### Curve-number loss trailer

After the velocities: 20 zero bytes, `ff ff ff ff`, `0x03`, the physical cell count `n` (`u32`),
then a first record of five `f64` per cell, `ff ff ff ff` and `n` again, a second record of ten
`f64` per cell, and `00 00 00 00 44`. Per cell:

| Record, value | Content |
|---|---|
| first 0 | infiltration rate of the last step (ft/s) |
| first 1 | cumulative infiltration (ft) since the last initial-loss reset |
| first 2 | cumulative excess (ft) since that reset |
| first 3 | cumulative rainfall (ft) since that reset |
| first 4 | dry seconds counted toward the initial-loss reset |
| second 3 | water volume over surface area (ft) at the stage at the **start** of the last step |
| second 7 | surface excess rate of the last step (ft/s) |
| second 8 | running excess total (ft), never reset: bitwise the reported cumulative excess depth |
| second 9 | second 7 times the cell's surface area (ft³/s) |
| second 0-2, 4-6 | zero in every native file held |

Values 3 and 9 of the second record were the two that were not identified. They are now: value 9
equals the excess rate times the cell's surface area bitwise in all 354 cells of every
native file, and value 3 equals the elevation-volume table's volume at the step-start stage over
the surface area to binary32 rounding of the table (at most 3e-5 ft, zeros at the same cells). On
read, the engine restores the loss state from the first record and the excess rate and total from
the second; values 3 and 9 are derived, so the engine recomputes them when it writes.

Engine-written trailers against HEC-RAS 7.0.2 files of the same time (Chippewa_2D p02, curve
number with a 1 h reset, 2-minute steps, a 1 in storm; one core, oneMKL, Linux):

| File | Stage, max diff (ft) | Loss fields, max diff | Second 3, max diff (ft) | Layout |
|---|---:|---:|---:|---|
| 00:46 | 5.6e-11 | 5.9e-17 ft, 1.8e-19 ft/s | 1.1e-11 | identical length and zero fields |
| 00:50 | 6.4e-11 | 7.6e-17 ft, 2.3e-19 ft/s | 3.3e-11 | identical length and zero fields |
| 04:00 | 1.5e-11 | 8.3e-17 ft, rates bitwise | 2.1e-11 | identical length and zero fields |

Cumulative rainfall and the dry-seconds clock are bitwise in every file; the remaining
differences are the engine's own last-bit difference from native at that time.

### Measured against HEC-RAS 7.0.2

Chippewa_2D p02 derivations: fixed 2 min steps; a gridded-rain plan with Courant stepping (20 s
base, 30 min mapping, three doublings); the same rain plan with fixed 20 s steps.

- The writer's files have the native bytes everywhere outside the mesh state:
  - the 1465-byte prefix, the clock words and the starting step are bitwise;
  - the separator and the footer match;
  - files compared: chip 00:20 and 01:00; rain Courant 00:45 and 02:00; rain fixed 00:45 and 02:00.
- The mesh state differs only by the engine's own difference from native at that time:
  - stage at most 2.6E-11 ft (chip), 5.5E-12 ft (rain Courant), 7.6E-4 ft (rain fixed);
  - face velocity at most 1.1E-7 ft/s (chip, rain Courant), 2.5E-3 ft/s (rain fixed).
- Decoding and re-encoding 26 retained native DW restarts returns every byte (an ignored test,
  `retained_native_dw_restarts_reencode_byte_for_byte`). The files are 22 Chippewa files (fixed,
  Courant, rain) and four curve-number files of a 295k-cell plan.
- HEC-RAS 7.0.2 started from a written file, compared with HEC-RAS 7.0.2 started from its own
  file at the same time:

| Plan, start | Hydraulic datasets bitwise | Largest difference |
|---|---|---|
| fixed 2 min, 00:20 | 26/26 | none; only solver diagnostics differ |
| rain, Courant, 00:45 | 27/27 | none; only solver diagnostics differ |
| rain, fixed 20 s, 00:45 | 21/27 | water surface 7.9E-4 ft, flow 1.1E-6 of peak (L2) |

  The rain fixed-step file carries the engine's own difference from HEC-RAS on that plan
  (7.6E-4 ft at 00:45). HEC-RAS carries it forward without amplifying it.

### Starting a 2D plan from a restart file

Stage the file beside the bundle, set the plan's start to the file's time, and pass
`--allow-unqualified-feature ic.2d_startup_mode`. A Courant-stepped restart starts its ladder at
the starting step, as HEC-RAS 7.0.2 does; the step the file records after its save is decoded but
not used. Started from a file that records a following step of 20.45 s, HEC-RAS takes 10.23 s
steps for the whole window. A Courant restart window must be a whole number of base output
intervals.

A HEC-RAS 7.0.2 restart is not the continuous run:

- The restart's first output row reports zero boundary flows.
- Hydrographs without a fixed start time run from the restarted plan's own start. Pin them with
  `Use Fixed Start Time` to keep the boundary series of the continuous run.
- With them pinned, the HEC-RAS restart still differs from the continuous HEC-RAS run:
  - fixed stepping: 3.5E-5 of peak flow;
  - Courant stepping: up to 4.8E-3 ft and 0.85 % of peak flow, because the ladder starts over.

The engine reproduces the HEC-RAS restart, not the continuous run. Here the engine is started from a
HEC-RAS file and compared with HEC-RAS started from the same file:

| Plan, start | Hydraulic datasets bitwise | Largest hydraulic difference | Level |
|---|---|---|---|
| fixed 2 min, 00:20 | 14/14 | none | L2 (diagnostics within 1.2E-10) |
| rain, Courant, 01:00 | 14/15 | face velocity 1.5E-11 ft/s | L2 |
| rain, fixed 20 s, 00:45 | 12/15 | face velocity 3.0E-8 ft/s, flow 1.1E-7 of peak | L2 |
| rain, fixed 20 s, 01:00 | 14/15 | face velocity 1.5E-11 ft/s | L2 |

No grade has a wet/dry flip, and the remaining differences are solver diagnostics within 1.2E-7.
Compared with the continuous HEC-RAS run, the Courant restart repeats HEC-RAS's own restart
difference to the bit, up to 4.76E-3 ft. Starting the ladder from the saved following step
instead moves the result away from HEC-RAS. Reading a file is still behind the opt-in above.
A fixed-step curve-number plan (without percent impervious) restores its soil state from the
file: the first loss record, and the excess rate and running excess total of the second. Other
loss methods, percent impervious, and Courant stepping with a loss layer are refused on read
(`ic.restart_file`).

**Curve-number round trips.** Chippewa_2D p02 with the curve-number layer (1 h reset, fixed
2-minute steps, a 1 in storm from 00:30 to 01:00), the restart written at 00:50 in mid-storm,
the restarted run from 00:50 to 04:00 with its hydrographs pinned to the continuous run's start.
One core, oneMKL, Linux, `harness/compare.py`:

| Grade | Baseline | Candidate | Max WSE diff (ft) | Max rel flow diff | Loss series | Bitwise datasets | Level |
|---|---|---|---:|---:|---|---:|---|
| Rust to native | HEC-RAS from its own 00:50 file | HEC-RAS from the engine's 00:50 file | 0 | 0 | bitwise | 68/85 | L2 |
| Native to Rust | HEC-RAS from its own 00:50 file | engine from the HEC-RAS 00:50 file | 6.1e-5 | 1.7e-9 | within 1.2e-7 in | 61/85 | L2 |
| Rust to Rust | HEC-RAS from the engine's 00:50 file | engine from the engine's 00:50 file | 6.1e-5 | 1.7e-9 | within 1.2e-7 in | 61/85 | L2 |

No grade has a wet/dry disagreement. The 6.1e-5 ft is one binary32 step at these stages and the
loss differences are the binary32 output rounding. The continuous runs that wrote the files are
themselves L2 (zero WSE and flow differences, loss series bitwise). A run started from a restart
still refuses to write one (`restart.write_2d_scope`).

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
