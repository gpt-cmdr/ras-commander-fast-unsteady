# Steps that do not converge

HEC-RAS solves each computation step of a 2D area by iteration. When a step reaches the plan's
iteration limit with its correction still over the tolerance, HEC-RAS 7.0.2 accepts the last iterate
and goes on from there. The error stays in the solution, and the cells around it can flip up and
down for the rest of the run.

By default fast-unsteady does not accept such a step. It throws the step away and takes its interval
again in halves. If one of them does not converge either, the rest of the interval is taken in
halves of those, down to 1/16 of the step.

- **A step that converges is not touched.** A plan whose steps all converge gives the same bits with
  and without `--follow-ras-exactly`, and compares with HEC-RAS as it always has.
- **A step that was redone departs from HEC-RAS on purpose.** From then on the results can differ
  from the HEC-RAS file, most of all at the cells that did not settle there.
- **A diffusion-wave step that runs out of solves counts as one that did not converge.** The volumes of its cells
  still do not balance after `2D Maximum Iterations` solves. v0.7.0 stops the run there, as `--follow-ras-exactly`
  still does.
- **If the smallest piece does not converge either**, it is accepted as it is, as in HEC-RAS, and the run
  warns with the hour. Don't rely on the results near the cells that move at that time.

## Follow HEC-RAS exactly

`--follow-ras-exactly` accepts every step as HEC-RAS does. Use it to compare a run with a HEC-RAS file whose steps
did not all converge, unstable cells included. `FAST_UNSTEADY_FOLLOW_RAS_EXACTLY=1` does the
same for programs that call the engine.

To check parity, look at `Outer Max Water Surface Correction` in the Computation Block of the HEC-RAS file first. If a
step is over the plan's `2D Water Surface Tolerance`, use the switch, or rerun both with a shorter computation step
([settled-cell parity](settled-parity.md)).

## What a run reports

| Where | What |
|---|---|
| Solve report, `engine_report.converged_steps` | `follow_ras_exactly`, `steps_redone`, `pieces`, `shortest_piece_s`, `steps_not_converged` and `first_not_converged_h` (the first 20 end times, hours) |
| Warning | How many steps were redone, and how many still did not converge |
| `Results/Unsteady`, attribute `Fast Unsteady Redone Steps` | The same in one line, only when a step was redone |
| Accuracy tier | `unqualified` when a step was redone, with the reason `steps.redone` unless an opt-in already set that tier: the comparisons behind the other tiers were made without redone steps |

The interval of a redone step stays one step in the results file: one row in the Computation Block (that of its
worst piece), one adaptive step under Courant stepping. The `Max` and `Min` summaries, the volume accounting and the
reference lines take every piece. The time step of an output row is that of the last piece.

## Where it applies

Diffusion wave and SWE-ELM, fixed and Courant steps, on the CPU and on the GPU (`gpu-amg-vram`; the CUDA plugin must be of the
same release). These steps are always taken as HEC-RAS takes them:

- the warm-up steps before the start of the run;
- the steps of a plan that couples a 2D area to a 1D reach.

## What it changes

Runs of 2026-12-29. "Over" counts the computation steps accepted over the plan's water-surface tolerance. The GPU is a
GTX 1660 Ti with `gpu-amg-vram`; the CPU runs use `faer` on 4 cores.

**18 plans of the benchmark set** (diffusion wave and full momentum, 433 to 1.5 million cells). With `--follow-ras-exactly`, all
18 give the same bits as the release before. By default 15 do; the other three have steps over the tolerance:

| Full-momentum plan, GPU | Over, HEC-RAS | Over, default | Steps redone (pieces) | Largest difference from HEC-RAS, saved rows | Run time, exact / default |
|---|---|---|---|---|---|
| MIDG02, 508k cells, 2 s, 36 min | 36 of 1,080 | 0 | 37 (103) | 0.0073 ft | 80 / 89 s |
| Cummins, 1.5M cells, 2 s, 10 min | 12 of 300 | 0 | 15 (30) | 0.0066 ft (0.0051 ft with the switch) | 89 / 98 s |
| Tuolumne, 25k cells, 0.2 s, 1 h | 2 of 18,000 | 0 | 4 (8) | 0.00015 ft | 57 / 57 s |

**Plans with a step that is too long.** Many steps fail here. Redoing them can cost little, because a step that settles
often lets the next one settle too, or double the run time.

| Full-momentum plan, GPU | Over, exact | Over, default | Steps redone (pieces) | Run time, exact / default |
|---|---|---|---|---|
| GalIs, 534k cells, 2 s, 6 min | 143 of 180 | 0 | 84 (168) | 59 / 52 s |
| Kalamazoo, 48k cells, 5 s, 1 h | 142 of 720 | 0 | 161 (322) | 186 / 193 s |
| MIDG02, 508k cells, 5 s, 48 min | 218 of 576 | 0 | 189 (682) | 125 / 261 s |
| East Galveston Bay, 1.1M cells, 5 s, 15 min | stops with an error at step 82; HEC-RAS goes unstable at step 71 | 19 of 180 | 68 (913) | – / 521 s |

**eBFE Spring, diffusion wave, 1 min step, 3 h, output every minute, CPU.** The full step is too long for this model as well.
The yardstick is a run with a 2 s step, all of whose steps converge.

| Run at the 1 min step | Over | Cells that flip-flop | Peaks over 0.1 ft off | Last row over 0.1 ft off | Mean difference, all rows | Volume error, acre-ft | Run time |
|---|---|---|---|---|---|---|---|
| HEC-RAS 7.0.2 | 128 of 180 | 12,700 | 2,848 | 3,034 | 0.0062 ft | 65.9 | |
| `--follow-ras-exactly` | 99 | 12,707 | 2,852 | 3,041 | 0.0062 ft | 60.0 | 171 s |
| Default | 0 | 6,379 | 861 | 866 | 0.0042 ft | 11.5 | 254 s |

The cells that still flip-flop do so in steps that converge: the step is too long for them, and only a shorter
computation interval helps. HEC-RAS with a 10 s step has 429 such cells and 29 peaks over 0.1 ft off.

With `--follow-ras-exactly`, a diffusion-wave step may still take more solves than HEC-RAS allows and converge where HEC-RAS
stops, and one that runs out of solves stops the run. `--allow-unqualified-feature native_iteration_cap` limits the solves as HEC-RAS does. On Spring at 1 min both together
come closest to it: 125 steps over the tolerance, and 421 cells ever over 0.01 ft from the HEC-RAS file instead of 513.

**A Spring plan prepared and run with HEC-RAS 6.6: 3 h, 1 min step, output every 15 min.** A step at 1 h 8 min runs out of solves, and
v0.7.0 stops there on `gpu-amg-vram`, `gpu-amg` and `faer`. The yardstick is a run with a 5 s step, all of whose steps converge.

| Run at the 1 min step | Over | Steps redone (pieces) | Peaks over 0.1 ft off | Last row over 0.1 ft off | Mean difference, all rows |
|---|---|---|---|---|---|
| HEC-RAS 6.6 | 150 of 180 | – | 4,529 | 1,316 | 0.0094 ft |
| `--follow-ras-exactly`, `gpu-amg-vram` | 91 | – | 4,531 | 1,322 | 0.0094 ft |
| `--follow-ras-exactly`, `faer` | 85 | – | 4,533 | 1,315 | 0.0094 ft |
| Default, `gpu-amg-vram` | 0 | 48 (286) | 1,288 | 424 | 0.0076 ft |
| Default, `faer` | 0 | 47 (262) | 1,335 | 672 | 0.0076 ft |

**Run time.** Every try ends at the plan's iteration limit, and an interval is given up after 16 pieces. A plan on which no
piece converged would take up to about 20 times as long as with the switch. None of the plans above comes near that.
