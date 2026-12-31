# Water balance of a 2D run

HEC-RAS's volume accounting compares the start and the end of a run, and it leaves out the water
that a flow-hydrograph line withdraws ([ND-2](native-defects.md)). Its convergence test skips the
cells that end an iteration dry. Two environment variables show or change that for this engine.
Both are off by default, and a run without them gives the same bits as before.

A diffusion-wave run whose balance is off by 0.1 % or more of its starting storage and inflow warns about
it, on standard error and in the report's `warnings`. `--correct-drying-cell-mass` closes the balance of
every cell in every step ([ND-4](native-defects.md#nd-4-water-made-by-draining-cells)); unlike the strict test
below it needs no extra iterations and does not stop a run whose drained cells cannot pass.

## `FAST_UNSTEADY_VOLUME_BALANCE`: report the balance of every step

After each accepted step the engine sums the storage of every cell, dry ones included, and
compares its change with the water that crossed the boundary of the area in that step,
withdrawals included. Nothing is masked and no tolerance is applied. It never changes the result.

| Value | Effect |
|---|---|
| `1` | one line per 2D area on standard error at the end of the run |
| a file name | the same line, and one CSV row per step appended to that file |
| unset or `0` | off; no work is done |

```text
[volume-balance] "BaldEagleCr": 8640 steps, storage 1.583755148e3 -> 2.165491896e5 acre-ft,
net inflow 2.149654342e5 acre-ft; cumulative error 2.8218e-4 acre-ft (1.303e-7 %), sum of step
errors 1.3935e-2 acre-ft, worst step 2.0587e-4 acre-ft ending at 15510 s
```

The CSV columns are `area`, `step`, `end_s`, `storage_ft3`, `net_in_ft3`, `step_error_ft3` and
`cumulative_error_ft3`. The cumulative error lets errors of opposite sign cancel; the sum of step
errors does not.

It works for diffusion-wave and SWE areas of a 2D-only plan on the CPU and on the VRAM-resident GPU
engines, on a fixed step or the Courant clock, and also in a library call without summary output.
Two requests are refused before anything is written (`output.volume_balance`, exit 3):

- a plan that couples a 2D area to a 1D reach, because those time loops do not book every term;
- a file name when `solve-ensemble` or `solve-dag` solves several plans at once, because their rows
  would run into each other. Solve them in turn, or use `1`. Only the number of solves counts: a
  batch of nothing but 1D plans is refused too, although none of them would write a row.

Runs one after another append to the same file, under one header. A plan without a 2D area ignores
the variable when it is solved alone or in turn.

On `gpu-amg-vram` the diffusion-wave cells are summed on the device after every accepted step, and
only one small record comes back. The device also balances the step against the discharges of its own
boundary faces, a check that does not use the booked volumes, and the line then ends with

```text
; from the device's face flows: cumulative error 1.7597e-7 acre-ft, worst step 9.1391e-8 acre-ft
```

On the 1,512k-cell storm below, a run took 50.6 s with the balance and 50.7 s without on a Quadro
P2200, and 36.7 s against 36.5 s on a GTX 1660 Ti (one pair of runs each, same result file). SWE-ELM
returns its stages to the host after every step anyway, so they are summed there.

| Run | Steps | Cumulative error | Worst step |
|---|---:|---:|---:|
| BaldEagle p03 derivative with its breach switched off, 72 h, `faer` | 8,640 | 2.8e-4 acre-ft (1.3e-7 %) | 2.1e-4 acre-ft |
| the same, `gpu-amg` | 8,640 | 1.3e-4 acre-ft (6.1e-8 %) | 2.1e-4 acre-ft |
| BaldEagle p03 derivative whose dam breaches to the bed, 72 h, `faer` | 8,640 | 1.1e2 acre-ft (1.2e-1 %) | 6.6e1 acre-ft |
| Cummins2D, 1,512k cells, 20 minutes of peak rain, diffusion wave, `gpu-amg-vram` | 70 | 1.8e-7 acre-ft (2.4e-10 %) | 9.1e-8 acre-ft |
| the same mesh, the first 3 h of the plan's own storm, SWE-ELM, `faer` | 360 | 1.1e-1 acre-ft (6.4e-2 %) | 4.3e-3 acre-ft |

The third row is HEC-RAS's own error, reproduced: native 7.0.2 reports a volume error of 112.0861
acre-ft for that run and the engine 112.0855. Most of it arises in one 30 s step (66 acre-ft,
ending at 140,610 s), as the breach flow jumps from 274,000 to 327,000 cfs.

### Known limits

Two uses are not refused and give a balance file that must not be trusted. Neither changes the
solution.

- **After a slab restart the balance is wrong.** A run that continues from a saved state
  (`FAST_UNSTEADY_STATE_IN` with `FAST_UNSTEADY_SLAB_START_HOURS`, an experimental setting) starts
  its books with the water of the plan's start, not with that of the state. Its first row then shows
  the difference as an error, the cumulative error keeps it, and there is no line at the end. On a
  small test channel that was 198,194 ft³, where the step was in balance. The run still ends with
  exit 0. Balance a run that starts at the beginning.
- **Two library calls at once can damage one file.** Only `solve-ensemble` and `solve-dag` look for
  other solves. Calls from several threads of one process write to the file the variable names
  without waiting for each other: in two trials 265 and 247 of 480 rows came out whole. Make the
  calls one after another, or in processes of their own with a file each.

## `FAST_UNSTEADY_STRICT_VOLUME=1`: test the dry cells too

A diffusion-wave step normally ends when the volume residual is within the volume tolerance in
every cell whose water stands above its bed. That is HEC-RAS's rule. With this switch the cells
that are dry must pass too, and the post-solve residual after the first solve is always checked
(rather than keeping HEC-RAS's pre-solve pass-0 acceptance), so a step may take more iterations and
**the result changes**. It still accepts per-cell post-solve volume residuals up to
`volume_tolerance * max(A_i, 0.1 * surface_area)` per step (where `A_i` is the cell's local wetted
storage area); use `--correct-drying-cell-mass` when exact cell-by-cell step closure is required.
It also keeps the experimental Fenchel outer gate closed so outer polish passes are not skipped.
It is not HEC-RAS parity: use it to see whether dry cells matter in a plan, not to compare with a
native result.

- **On the command line it takes two things:** the variable, and the opt-in
  `--allow-unqualified-feature solver.strict_volume`. The variable alone is refused before anything
  is written (exit 3), and the opt-in alone changes nothing.
- **In the library the switch is itself the request.** A solve with `Switches { strict_volume: true, .. }`
  tests the dry cells whether the variable is `1`, `0` or not set. Without the switch, the variable
  is refused there too.
- **The report names it.** `unqualified_features_used` (in the library, `Solved::unqualified_used`)
  lists `solver.strict_volume`, and `engine_report.volume_test` is `all_cells`. Every other
  diffusion-wave run reports `wet_cells`.
- **It runs on 2D-only diffusion-wave plans,** with the CPU solvers and `gpu-amg`. `gpu-amg-vram`,
  SWE-ELM, SWE-LIA, coupled and 1D plans refuse it.

On the two BaldEagle plans above, with `faer`, the volume errors stay the same to four digits with it,
and so do the largest differences from HEC-RAS 7.0.2.

## `FAST_UNSTEADY_HTAB_AUDIT`: check the hydraulic tables

With `1`, the volume table of every 2D cell is checked when the model is read, in exact arithmetic on
the stored values: finite, elevations rising, volume zero at the first point and never falling, and a
surface area that does not shrink with depth or pass the area of the cell. One summary line per area
goes to standard error. The solve and its results do not change.

`FAST_UNSTEADY_HTAB_STRICT=1` stops the run instead when a table fails. It needs
`FAST_UNSTEADY_STRICT_VOLUME=1`, and an area whose first slope is zero also fails. Tables that pass
the audit can still differ from HEC-RAS's: it tests consistency, not parity.
