# Certified Jacobi-PCG for CPU SWE-ELM

Standalone CPU SWE-ELM uses certified Jacobi-PCG by default. Omitting `--solver` or selecting
`--solver auto` enables it. Use `--solver mkl` or `--solver faer` for a specific direct solver,
or `--solver direct` or `--linear-solver direct` for the direct backend available in the build.
Diffusion wave keeps its direct default.

The solve receipt identifies `jacobi-pcg` in `engine_report.solver` and `linear_solver`.
`engine_report.cpu_jacobi` includes the certificate, iteration counts and direct fallbacks.
The default settings have an L2 entry for the features covered on each platform in
`accuracy_tier_rows_pcg.json`. The strict comparisons against HEC-RAS 7.0.2 covered the
Chippewa p02 short SWE rain tail on Windows and MIDG02 2-10-5 and 2-36-4 on Linux. Independent
feature grants, including the MIDG02 normal-depth and infiltration opt-ins, still make the
overall run unqualified. Nondefault iteration, tolerance, audit or kernel settings and other
PCG routes also remain unqualified (`solver.cpu_swe_jacobi`).

## How it works

- **Storage.** Pattern analysis sizes the solution work vectors, row bounds, sliver lifts,
  off-diagonal index, optional value copy and fixed-order reduction slots. Each solve enters
  the worker pool once. The iteration loop allocates no vectors.
- **Stopping rule.** The recursive residual is a screen. For a candidate solution the solver
  recomputes the residual against the stored matrix and bounds rounding errors in the row
  sums and dot products. The stage budget is the larger of the absolute tolerance and the
  relative tolerance times the initial maximum absolute diagonally scaled residual.
- **Strict Schur–Collatz check.** For nonpositive off-diagonals, the solver constructs a
  positive vector `v` such that `A v > |rhs - A x|` and `max(v) <= budget`. These inequalities
  imply inverse positivity and a componentwise bound on the error in this linear correction.
  An independent set of weak rows receives an extra radius (the lift). Each adjacent regular
  row pays for its neighbors' lifts in its residual bound. An uneliminated row with no provably
  positive margin fails even if its residual is zero. The scale for selecting weak rows is
  the assembled diagonal, since the linear solver does not receive cell surface areas.
  This bound applies to one stored linear system. It cannot certify a nonlinear step or a storm.
- **Audit.** An optional second check evaluates both sides of a stage enclosure with outward
  rounding after each operation. Every row must satisfy `A hi > rhs` and `A lo < rhs`, with
  both endpoints strictly within the budget. An inconclusive check prevents PCG acceptance.
- **Fallback.** A solve that has not converged after 96 iterations, or that breaks down, is done by
  the selected direct backend. The fallback is reported separately and carries no PCG certificate.
- **Same bits at any thread count.** Sums are formed over fixed blocks of 4,096 rows and added in
  block order.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `FAST_UNSTEADY_CPU_SWE_JACOBI` | standalone CPU SWE-ELM | 0 disables PCG, 1 includes SWE-LIA. `dw`: standalone diffusion wave too, for studies only |
| `FAST_UNSTEADY_CPU_JACOBI_TOL` | `1e-12` | relative tolerance |
| `FAST_UNSTEADY_CPU_JACOBI_ABS_TOL` | `1e-13` | absolute tolerance, ft |
| `FAST_UNSTEADY_CPU_JACOBI_POLISH` | `0` | optional extra iterations followed by recertification |
| `FAST_UNSTEADY_CPU_JACOBI_AUDIT` | `0` | `1` requires the two-sided enclosure as well |
| `FAST_UNSTEADY_CPU_JACOBI_MAX_ITERS` | `96` | iterations before the fallback |
| `FAST_UNSTEADY_CPU_JACOBI_KERNEL` | `csr` | `gather`: no copy of the values. `upper`: serial product with no value copy |

A value that cannot be used stops the run.

## Measurements with the certificate (2026-12-26)

Two threads on one shared cluster node whose other cores were in use, so the times carry the noise
of the neighbours; the iteration and fallback counts do not. HEC-RAS 7.0.2 is the reference.
"Before" is the residual-based solver below.

| Plan | Faer, s | Before, s (iterations) | Certified, s (iterations) | Cells over 0.01 ft | Largest stage difference from HEC-RAS |
|---|---:|---|---|---:|---:|
| Coastal bay plan | 222 | 148 (9.1) | 152 (9.6) | 0 | 0.0006 ft |
| Rain-on-grid plan, 508k cells | 714 | 613 (8.8) | 634 (9.1) | 0 | 0.00003 ft |
| Cummins | 1,008 | 769 (8.1) | 715 (8.0) | 0 | 0.0051 ft |
| Kalamazoo | 1,021 | 827 (30.6) | 974 (41.9) | 0 | 0.0013 ft |

- All four pass L2 against HEC-RAS, and no solve falls back.
- **The bound costs iterations where the matrix is nearly singular.** On Kalamazoo it takes a third
  more of them, half as much solve time again (306 s against 204 s) and 18 % more run time. The
  largest solve needs 72 iterations. With the former cap of 64, 3,873 of 29,656 solves went to
  faer after their iterations were spent; a cap of 160 gives the same results as 96.
- On the other three plans the certificate adds at most 5 % to the iterations, and the run times
  differ by less than the noise of the node.

## Earlier residual-based solver (2026-12-25)

These measurements predate the certificate. On a 508k-cell plan, two cells have outer sweeps that
alternate between two states, and differences of 1e-9 ft in the pressure solution decide how many
sweeps a step takes. Ten settings were run on it:

| Iterations per solve | Settings | Largest cell stage difference from faer |
|---|---|---|
| 4.5 to 7.8 | 5 | 0.0001 to 0.005 ft; one setting (1e-9, no polish) was 6.8 ft from HEC-RAS in a boundary stage output |
| 8.1 to 9.8 | 5 | at most 0.00003 ft, with the same number of outer sweeps |

A tighter tolerance alone is not safer: 1e-9 without polish was worse than 1e-8.

### Historical measurements

One storm alone on a node (4 cores of an i5-11500, 22 GiB), full output, HEC-RAS 7.0.2 as the
reference. Wall seconds, faer against Jacobi:

| Plan | Mean rows per solve | 1 core | 2 cores | Peak memory, 2 cores | Iterations per solve (max) |
|---|---:|---|---|---|---|
| Kalamazoo | 29k | 823 / 812 (1.01x) | 664 / 530 (1.25x) | 2,034 / 260 MiB | 30.6 (54) |
| Coastal bay plan | 334k | 286 / 185 (1.54x) | 182 / 123 (1.48x) | 3,248 / 2,014 MiB | 9.1 (11) |
| Rain-on-grid plan, 508k cells | 198k | 808 / 537 (1.50x) | 470 / 366 (1.28x) | 4,943 / 2,724 MiB | 8.8 (19) |
| Cummins | 937k | 1,288 / 620 (2.08x) | 717 / 426 (1.68x) | 11,582 / 8,710 MiB | 8.1 (12) |

- No solve fell back and faer was never made. The stages of all cells and output times equal the
  faer run's in the stored single precision, except on Kalamazoo (at most 0.0006 ft).
- L2 against HEC-RAS is the same as with faer: pass on all but the 508k-cell plan, which
  fails with either solver, because eight reference-line datasets are not written.
- **Several storms on one node gain less**, probably because the storms
  share the memory bandwidth. Two storms on that node: 1.18x (Kalamazoo, 508k-cell plan)
  and 1.36x (coastal bay plan).
- **Diffusion wave is slower with it.** On the Cummins diffusion-wave plan at its peak, 101 of 334
  solves fell back and the run took 183 s against 138 s. Do not use `dw` for production.
- `gather` (two plans, 2 cores) and `upper` (one plan, 1 core) are within 2 % of `csr` in run
  time and save 1 to 3 % of the peak memory.
