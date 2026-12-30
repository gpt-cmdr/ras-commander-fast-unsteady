# Settled-cell parity (L2-settled)

Some 2D cells never settle in HEC-RAS: their water surface flips up and down from step to step.
Two correct runs differ there by the size of the flip, so such a cell says nothing about parity.
`L2-settled` grades the other cells, and only when HEC-RAS converged. L1 and L2 stay strict and are
tried first. The grade applies when a plan misses L2 only on 2D water levels, wet/dry extent
or flows at cells that don't settle.

## The rules

1. **Converged runs only.** HEC-RAS must accept every step within the plan's
   `2D Water Surface Tolerance` (`Outer Max Water Surface Correction` in the Computation Block).
   Otherwise the verdict is `not graded`. Rerun both engines with a shorter computation step. By default the engine
   redoes the steps that HEC-RAS accepts over its tolerance, so compare such a plan with
   [`--follow-ras-exactly`](converged-steps.md).
2. **Settled cells decide.** Every settled cell must be within `--wse-tol` (0.01 ft) at every saved
   time. Output must be saved at least every minute.
3. **Cells that don't settle are listed, not graded.** A flip-flop cell turns around at least 3 times,
   by more than the plan's tolerance both ways, on consecutive saved rows of the HEC-RAS file. Cells
   within 2 faces of one are not graded either. The differences between the engines are never used to
   sort cells.
4. **Our own instability fails.** The candidate fails if it accepts a step over the tolerance, or if a
   cell flip-flops in the candidate and never turns around in HEC-RAS.
5. **Limit.** If more than 5% of the cells are ungraded, the verdict is `not graded`: the plan is not a
   parity case.

A 2D flow series that is over the L2 flow tolerance only at faces of ungraded cells is listed with its
largest difference, not graded. It fails if it is over the tolerance at any other face, or if its values
can't be traced to faces (such as the total flow through a boundary, or the flow column of a
boundary line's table). The volume check and the 1D checks
are the same as for L2.

With an unconverged HEC-RAS run, or over the 5% limit, the verdict is `not graded` only if every L2
failure is a 2D water level, wet/dry extent or a flow inside a 2D area. A volume or 1D failure still
reads `not at parity`.

If the files can't show which cells settle (output less often than every minute, or no convergence
record), the strict result stands and the report says why.

Boundary stages follow the cell inside their face. Stages along a connection inside a 2D area follow the
headwater or tailwater cells of their crest segments. The `Computations/Min` and `Max Water Surface` rows
follow the cell either engine selected.

## Report

- `verdict` is `L2-settled`, `not graded` or `not at parity` when L1 and L2 fail. `at_parity` is true for
  `L1`, `L2` and `L2-settled`. Always write `L2-settled` in a parity claim, not `L2`.
- `settled_2d` in `report.json` and "Settled 2D cells" in `report.md` give the counts, the largest
  difference in each group, the overlap of flip-flop cells between the engines, and the 20 ungraded cells
  with the largest differences.
- `--require L2-settled` exits 0 for `L1`, `L2` or `L2-settled`, 3 for `not graded` and 1 otherwise.
  `--require L2` still needs strict L2.

## Results so far

HEC-RAS 7.0.2 on one core converged on every step of all five runs. The engine is `main` at `c829726` with `--solver faer`, one
thread; p19 was run again with the corrected [breach tail water](2d-breach.md#tail-water-of-a-partly-dry-side). The Bald Eagle plans are derived dam or levee breach plans that need opt-in features.

| Run | Output | Cells not graded | Settled cells over 0.01 ft | Largest at settled cells | Verdict |
|---|---|---|---|---|---|
| eBFE Spring, 10 s step | 1 min | 1.1% | 0 | 0.0086 ft | L2-settled |
| Bald Eagle p03 | 30 s | 2.8% | 0 | 0.0007 ft | L2-settled |
| Bald Eagle p04 | 20 s | 1.9% | 0 | 0.0087 ft | L2-settled |
| Bald Eagle p18 | 20 s | 3.8% | 0 | 0.0090 ft | L2-settled |
| Bald Eagle p19 | 20 s | 9.5% | 0 | 0.0001 ft | L2 (largest difference at any cell 0.0004 ft) |

In all five runs the flip-flop cells of the engine are exactly those of HEC-RAS. Before the correction p19 had 35 settled cells
over 0.01 ft, up to 0.0738 ft. They were an error of the engine, not unstable cells. With more than 5% of its cells left out,
p19 could not be `L2-settled`; it does not need to be, because it passes L2 at every cell.

Two flow series are over the flow tolerance, only at faces of ungraded cells, so they are listed: `BC Line 15` in
Spring by up to 53.6 cfs (peak 162.7 cfs), and the `Upper Levee` segments in p04 by up to 15.1 cfs (peak 1,608 cfs).

Three plans show rule 1 at work, all graded again with a shorter step:

- At the 1 min step it was delivered with, Spring is `not graded`: HEC-RAS accepted 128 of 180 steps over its tolerance.
- Bald Eagle p19 with the full momentum equations (SWE-ELM) is `not graded` at its stock 20 s step, 0.4313 ft apart:
  HEC-RAS accepted 645 of 12,960 steps over its tolerance. At a 2 s step HEC-RAS converges on every step and the
  engine is at L2, 0.0052 ft ([runs](2d-breach.md#swe-elm)).
- Bald Eagle p02 is `not graded` at its 10 s step: HEC-RAS accepted 371 of 21,600 steps over its tolerance. At a 2 s
  step it converges on every step, and the first 24 hours are at L2, 0.0052 ft ([runs](2d-breach.md#p02-with-a-shorter-step)).
