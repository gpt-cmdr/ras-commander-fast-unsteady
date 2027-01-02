# VRAM-resident SWE-ELM and SWE-LIA (experimental)

`--solver gpu-amg-vram` steps a 2D SWE-ELM or SWE-LIA plan with the resident CUDA engine in
`crates/fast-unsteady-gpu-dw-cuda/cuda/swe_vram_engine.cu`. It is experimental and unqualified,
and nothing selects it by default. It runs only with the opt-in:

```
--solver gpu-amg-vram --allow-unqualified-feature solver.gpu_swe
```

`FAST_UNSTEADY_GPU_SWE=1` is the same opt-in. Without either, the solver value is refused on a
SWE plan (`solver.gpu_swe`, exit 3, nothing written). A qualifying run records `solver.gpu_swe`
in `unqualified_features_used`, reports tier `unqualified` and `linear_solver`
`gpu-amg-swe-vram`, and reports the device counters under `engine_report.gpu_amg.vram_swe`
(steps, sweeps, pressure solves, Krylov iterations, device solve/refresh/step seconds, readback
seconds, device memory, device name).

## Theta below one

The existing GPU opt-in also admits a single SWE-ELM area without structures at
`0.5 <= theta < 1`. SWE-LIA and coupled runs still require unit theta. Rebuild the
CUDA plugin for the new `fu_gpu_swe_set_theta` export. A host with an older plugin
can run unit theta and refuses a request for a different value.

The pressure solve uses the old stage gradient and the old carried flux explicitly.
The new gradient and transport each contribute one factor of theta to the matrix.
The terminal velocity fit uses the full new gradient, including at stage lines.
After the fit a stage line reports the mean velocity used in continuity and carries
its discharge divided by its section into the next step. See the
[stage-line trace](swe-elm-parity.md#theta-below-one) and
[limits on native comparisons](known-gaps.md#fixed-step-swe-elm-qualification-notes).

## Fixed-step comparisons on 28 December 2026

The unchanged `harness/compare.py --require L2` graded each candidate against
HEC-RAS 7.0.2 on Linux. Times are wall seconds, including invocation overhead.
The Quadro P2200 used two host threads. The CPU comparisons used four.
The first four GPU cases use theta 0.6. MIDG02 uses theta 1. Both rain cases
use native curve-number rounding and the Courant ladder edges. Cell counts
cover every output time. The raw maximum includes boundary outputs. Volume
gaps use the harness basis.

| Case | Native cores / s | Solver s | Verdict | Raw WSE max (ft) | Cells over 0.01 ft / total | Within (%) | p99.99 (ft) | Cell max (ft) | Relative flow metric | Volume gap (%) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Chippewa_2D p02 | 2 / 2.223 | 8.425 | L2 | 6.103516e-05 | 0 / 354 | 100.00000 | 6.103516e-05 | 6.103516e-05 | 2.892129e-06 | 1.392802e-09 |
| Kalamazoo p52 controlled | 2 / 6.621 | 5.22 | L2 | 0 | 0 / 48,124 | 100.00000 | 0 | 0 | 0 | 1.07897e-07 |
| EastGalvBay p08 | 8 / 466.64 | 91.556 | L2 | 3.814697e-06 | 0 / 1,133,288 | 100.00000 | 5.960464e-08 | 3.814697e-06 | 7.952153e-08 | 5.400931e-09 |
| Kalamazoo p52 original start | 2 / 3.652 | 3.557 | not graded | 66.99493 | 92 / 48,124 | 99.80883 | 12.46184 | 66.99493 | 1.871621 | 0.0008728793 |
| MIDG02 p01 | 8 / 363.15 | 101.159 | L2 | 0.006011963 | 0 / 507,853 | 100.00000 | 0 | 0.006011963 | 1.645424e-05 | 3.042944e-07 |
| MIDG02 p01 tuned | 8 / 363.15 | 74.555 | not graded | 6.809006 | 0 / 507,853 | 100.00000 | 3.051758e-05 | 0.007873535 | 0.02606855 | 2.505954e-07 |
| Chippewa_2D p02 CPU | 2 / 2.223 | 1.714 | L2 | 6.103516e-05 | 0 / 354 | 100.00000 | 6.103516e-05 | 6.103516e-05 | 2.892129e-06 | 1.396584e-09 |
| Kalamazoo p52 controlled CPU | 2 / 6.621 | 1.813 | L2 | 0 | 0 / 48,124 | 100.00000 | 0 | 0 | 0 | 0 |
| EastGalvBay p08 CPU | 8 / 466.64 | 195.535 | L2 | 2.384186e-07 | 0 / 1,133,288 | 100.00000 | 0 | 2.384186e-07 | 3.353572e-08 | 0 |

| GPU versus CPU | CPU s | Verdict | Raw WSE max (ft) | Relative flow metric | Volume gap (%) |
|---|---:|---|---:|---:|---:|
| Chippewa_2D p02 | 1.714 | L2 | 0 | 0 | 3.782136e-12 |
| Kalamazoo p52 controlled | 1.813 | L2 | 0 | 0 | 1.07897e-07 |
| EastGalvBay p08 | 195.535 | L2 | 3.814697e-06 | 7.952153e-08 | 5.400931e-09 |

Chippewa_2D ran four hours with a one-hour initialization ramp and a 2 s
computation interval. Both theta settings were 0.6. EastGalvBay ran ten
minutes with 1 s steps. Its original CPU relative flow error was 0.006859.
The [one-second trace](swe-elm-parity.md#theta-below-one) identified the stage-line
error shared by the two solvers.

Kalamazoo p52 used a 1 s step for ten minutes, a 616 ft downstream stage and
an inflow rising linearly from zero to 2,000 cfs over the first hour. The
original-start diagnostic retains 2,000 cfs, 627.8 ft and 2 s steps. Only the
first minute finished in that comparison. Native terminated in the ten-minute
window. Neither case changes the six-hour initialization used to test the
separate unit-theta fork.

MIDG02 ran 36 minutes at 2 s. The tuned setting used point Jacobi with
Schur-Collatz certification, tightening factor 1 and fused CG. At the first
four-minute sample the tuned run took two extra outer iterations. On dry
normal-depth face 1107459 the reported value changed from its invert
(193.33675 ft) to the mean of the invert and the cell bed (179.71875 ft).
The result was 186.52774 ft with zero flow in all three runs. The harness
classifies `overflow_27 - Stage per Face` under flow because the line name
contains “flow”. The actual maximum relative face-flow difference was
0.000600898. The raw grade still fails. No tolerance or output filter changed.

## Compact section readback in 0.6.0

On a compact last sweep, an interior face outside the active list may still carry an old area.
Before reading a section the engine now refreshes those areas from the last sweep's input
stages. Steps without section readback do no extra work.

The default compact GPU solver on a GTX 1660 Ti passed strict L2 on both MIDG02 p01 windows.
The comparison used HEC-RAS 7.0.2, one host thread for the solver, native curve-number
rounding and the Courant ladder edges. Each row had all 507,853 cells within 0.01 ft on every
row and p99.99 of 0 ft. The overall water-surface maximum includes section outputs.

| Window | Native cores / seconds | GPU wall seconds | Max WSE difference (ft) | Max relative flow difference | Volume gap (% of basis) | Velocity Max difference (ft/s) |
|---|---:|---:|---:|---:|---:|---:|
| 2-10-5 | 1 / 643 | 20.66 | 0.00442505 | 0.000412861 | 9.49948e-6 | 0.00717552 |
| 2-36-4 | 8 / 669 | 79.38 | 0.00601196 | 0.0000164542 | 2.86395e-7 | 3.11206 |

Before the fix, relative flow errors were 0.00259878 and 0.00335418. Both windows passed with
compaction disabled and tight Jacobi solves. The velocity maximum remains a diagnostic outside
the L2 criteria. Its discrepancy on the longer window also occurs with compaction disabled.
These comparisons do not qualify GPU SWE for automatic selection.

## What runs on the device

One timestep of the host engine (`swe_elm::step::SweElm::advance`) per call, in binary64:

- the outer sweeps:
  - normal-depth boundary refresh;
  - the SWE-ELM node velocity fit;
  - face sections from the face tables;
  - the momentum start (SWE-LIA: the carried face velocity; SWE-ELM: the characteristic
    departure sampled from the accepted terminal fields);
  - Manning friction;
  - continuity targets, with frozen transport outside a partial grid;
  - boundary-line and rain terms;
- the inner Newton loop on the embedded AGMG: residual depth test, Galerkin refresh on a sweep's
  first solve, diagonal refresh after it, Krylov solve, correction of the active rows;
- face velocities, the terminal velocity fit, the stage-change test, the partial-grid
  reselection (5 halo layers, 30 % cap) and the acceptance.

The engine reproduces the host's order of operations:
- the product order of the hydraulic matrix;
- the order the diagonal terms are added in;
- the first-largest scans.

It is compiled without multiply-add contraction, so a step follows the host engine's arithmetic.
The two are still not bitwise identical, for two reasons:
- the AGMG Krylov solve stops [close to round-off](#stop-of-the-pressure-solves), where oneMKL factors directly;
- the device `pow` may differ from the host's in the last bit.

What the host still does:

- samples the boundary hydrographs and the rain;
- uploads the step's prescribed faces;
- writes the output rows, which leave the card beside the solver, and reads the summaries once at
  the end of the run.

Runs whose structures or clock need the state on the host still read it back once per step: stage,
normal velocity, carried velocity and the sweep's reference stage.
[Output transfers](gpu-output-transfers.md) lists them, and describes
`--output-profile envelope-only`.

## Stop of the pressure solves

The inner Newton loop solves one pressure system per iteration. HEC-RAS factors these systems. With
multigrid a solve ends at a relative residual of 1e-12 and nothing else, close to round-off.

| Variable | Default | Effect |
|---|---|---|
| `FAST_UNSTEADY_GPU_AMG_TOL` | `1e-12` with multigrid, `1e-9` with Jacobi or `CERT_STOP=1` | relative residual. A value set here wins. Diffusion wave keeps its own default |
| `FAST_UNSTEADY_GPU_SWE_CERT_STOP` | `0` with multigrid, `1` with Jacobi | `1` turns on the two looser rules below |
| `FAST_UNSTEADY_GPU_SWE_INEXACT` | as `CERT_STOP` | `0` turns the first rule off |
| `FAST_UNSTEADY_GPU_SWE_CERT_TOL` | `1e-6` | first limit of the stage error, ft |
| `FAST_UNSTEADY_GPU_SWE_CERT_VTOL` | `1e-5` | velocity change that sets the last limit, ft/s |
| `FAST_UNSTEADY_GPU_SWE_CERT_MODE` | `schur-collatz` for Jacobi, `legacy-floor` for multigrid | opt-in `enclosure` checks the solution. See [the pressure bounds](gpu-dw-vram.md). `legacy-floor` can underestimate the error on dry and sliver rows |

`FAST_UNSTEADY_DW_DIAG=1` prints the tolerance and the counts at session end (`[gpu-swe-diag]`).

### Why 1e-12

An outer sweep can amplify what a solve leaves. In the MIDG02 window of 36 minutes at 2-second steps,
cells 428387 and 428531 don't settle between steps 43 and 132, and HEC-RAS reaches its limit of 20
iterations in most steps from 60 to 103. A small error there grows until a step takes another
number of iterations than in HEC-RAS. If that step comes before an output row, every dry normal-depth
face reports another stage.

The table compares the iterations of all 1,081 steps with HEC-RAS 7.0.2 (GTX 1660 Ti). "Dry stages"
counts boundary-face stages more than 0.01 ft off.

| Stop of the multigrid solve | Steps with other iterations | Dry stages | Largest cell difference, ft |
|---|---:|---:|---:|
| default before 0.7.0 (`CERT_STOP=1`) | 52 | 914 | 0.0044 |
| `CERT_STOP=1`, `CERT_TOL=1e-10` | 24 | 0 | 0.0029 |
| `CERT_STOP=1`, `CERT_MODE=schur-collatz`, `CERT_TOL=1e-8` | 25 | 914 | 0.0051 |
| relative residual 1e-9 | 21 | 0 | 0.0051 |
| relative residual 1e-10 | 19 | 0 | 0.0016 |
| relative residual 1e-11 | 0 | 0 | 0.00012 |
| **relative residual 1e-12 (default)** | **0** | **0** | **0.00003** |
| relative residual 1e-13 | 0 | 0 | 0.00003 |

The solver built with fused multiply-add, which rounds differently, gives 0 and 0 at 1e-11 and 1e-12
too. The number of dry stages alone doesn't show whether a stop is tight enough: it depends on which
steps differ.

What it costs, one run each on the same card:

| Window | Wall, `CERT_STOP=1` / default, s | Largest difference from HEC-RAS, `CERT_STOP=1` / default, ft |
|---|---:|---:|
| Muncie, 1 s, 60 min | 7 / 9 | 0.00323 / 0.00317 |
| 25k-cell plan, 0.2 s, 60 min | 45 / 55 | 0.00001 / 0 |
| GalIs, 1 s, 6 min | 19 / 25 | 0.00056 / 0.00056 |
| Kalamazoo, 2 s, 30 min | 96 / 148 | 0.00061 / 0.00055 |
| 138k-cell plan, 2 s, 10 min | 9 / 11 | 0.00075 / 0.00007 |
| UPGU3, 2 s, 3 h | 104 / 116 | 0.00037 / 0 |
| MIDG02, 2 s, 36 min | 57 / 73 | 16.6 (dry stages) / 0.00003 |

All seven pass L2 at the default.

### The two looser rules (`FAST_UNSTEADY_GPU_SWE_CERT_STOP=1`)

- **Inexact Newton.** The solve stops at a relative residual of 1e-9 times the ratio of the volume
  residual to the volume tolerance, between 1 and 1000. A solve that starts far above the volume
  tolerance is followed by another one, so it need not be exact. At the tolerance the full 1e-9 is
  back. The volume test itself does not change.
- **Stage-error stop.** A solve also ends when an estimate of its largest stage error reaches the
  smallest of 1e-6 ft, a thousandth of the volume tolerance, and the stage error that moves a face
  velocity by 1e-5 ft/s at the step's `dt` and the shortest cell distance of the mesh
  (`1e-5 dn / (2 g dt)`). On a fine mesh with a long step the last one rules: 2.4e-8 ft at
  `dt` = 60 s and `dn` = 9.1 ft.

Either rule or the 1e-9 residual ends a solve. The runs below compare them with 1e-9 alone.

One run per entry on a Quadro P2200, with the same number of steps in each pair:

| Plan | Cells | Krylov iterations, before / after | Wall, before / after | Largest water-surface change |
|---|---|---|---|---|
| Chippewa SWE-ELM, Courant, rain | 433 | 9,410 / 7,416 | 1.34 / 1.15 s | 6.1e-5 ft |
| BaldEagle p19 SWE-ELM, breach disabled, 72 h | 4,026 | 474,259 / 400,008 | 88.8 / 80.0 s | 4.0e-3 ft |
| 534k-cell SWE-ELM plan | 534,000 | 12,015 / 9,188 | 52.2 / 42.9 s | 9.5e-5 ft |
| 413k-cell SWE-ELM plan with rain, 1 h | 413,000 | 49,748 / 37,719 | 139.2 / 110.3 s | see below |

- Most of the gain is the first rule. The stage-error stop alone saves 8 % of the iterations of the
  534k-cell plan, and a ten times larger tolerance saves no more on the 413k-cell one.
- BaldEagle p19 (0.0066 ft) and the four Chippewa SWE-ELM fixtures keep their grades against HEC-RAS
  7.0.2. The BaldEagle row was run with `FAST_UNSTEADY_SWE_SUBMERGED_CREST=0`, which the engine
  needed at the time. The default now runs too and gives the same bytes, because the plan's crest
  stays above its tail water (see "Storage-area connections").
- The 413k-cell plan reaches its iteration limit in every step, so its result follows the rounding
  of the solver. The new stop changes the water surface by up to 1.90 ft. The earlier build changes
  it by up to 1.99 ft when only its multigrid cycle is changed. The plan is not qualified, and it
  cannot show whether a solver change is accurate.

## Point-Jacobi preconditioner (opt-in)

`FAST_UNSTEADY_GPU_PRECOND=jacobi` solves the pressure systems with conjugate gradients
preconditioned by the diagonal of the matrix in place of the multigrid cycle. The coarse levels are
then neither built nor allocated, and a matrix refresh copies the values and inverts the diagonal.

With the Schur-Collatz stop, Jacobi uses the step tolerance directly. Every row outside the
independent set needs positive margin, including rows with zero residual. The assembled solver
can still stop on the relative residual. The earlier `legacy-floor` setting retains its empirical
factor of 0.01. To reproduce the earlier Jacobi settings, explicitly select `legacy-floor` and
`FAST_UNSTEADY_GPU_JACOBI_TIGHTEN=0.01`.

A solve that has not converged after 64 iterations is solved again with multigrid, at the usual
tolerance. The session then keeps multigrid for 60 matrix refreshes, twice as many after each
further fallback, and returns to Jacobi. Where the device memory does not hold the hierarchy, Jacobi
goes on to `FAST_UNSTEADY_GPU_AMG_MAX_ITERS`.

| Variable | Default | Effect |
|---|---|---|
| `FAST_UNSTEADY_GPU_PRECOND` | `amg` | `jacobi`, or `auto`, which means the same for now; diffusion wave does not read it |
| `FAST_UNSTEADY_GPU_JACOBI_TIGHTEN` | `1` with Schur-Collatz, otherwise `0.01` | factor on the tolerances of a Jacobi solve, above 0 and at most 1 |
| `FAST_UNSTEADY_GPU_JACOBI_MAX_ITERS` | `64` | iterations before the fallback |

`FAST_UNSTEADY_DW_DIAG=1` prints its counts at session end (`[gpu-swe-jacobi]`).

At factor 1 the stage tolerance is 1e-6 ft, too loose for cells that don't settle ("Why 1e-12" above).
With `FAST_UNSTEADY_GPU_JACOBI_TIGHTEN=0.0001` the MIDG02 window takes the iterations of HEC-RAS in every
step. The mixed-precision solver (`FAST_UNSTEADY_GPU_SWE_FP32_IR=1`) does not, even with that factor: 24
steps differ, and 914 dry stages.

Measured on one Lambda A10 at $1.29/h, 2026-12-25. The multigrid batches ran on another A10 a day
earlier at commit `40105d21`, without mesh sharing; no multigrid batch was repeated beside the Jacobi
ones, so the gain is not split between sharing, Jacobi and the larger batch.

| Plan | Storms at once | Storms/h | $ per 100 storms | Device MiB per storm | Largest stage change, ft | Cells newly over 0.01 ft from HEC-RAS |
|---|---:|---:|---:|---:|---:|---:|
| Cummins | 6 → 16 | 106.6 → 169.4 | 1.21 → 0.76 | 3,181 → 1,140 | 6.1e-5 | 0 |
| MIDG02 | 19 → 19 | 145.8 → 197.6 | 0.89 → 0.65 | 1,133 → 418 | 0.0048 | 0 |
| GalIs | 16 → 16 | 453.4 → 694.1 | 0.28 → 0.19 | 1,102 → 458 | 1.9e-6 | 0 |
| kz-2-30-10 | 32 → 32 | 96.8 → not finished | 1.33 → not finished | 114 → 50 | 0.0012 (one storm) | 0 (one storm) |

The kz-2-30-10 batch was stopped by a time limit after 871 s; multigrid took 1,190 s. Alone on the card a
kz-2-30-10 storm takes 60.5 s instead of 92.1 s, at 23 iterations per solve instead of 7, and its largest
error against HEC-RAS is 0.0013 ft instead of 0.0006 ft. No run fell back to multigrid unless forced to; the most
iterations a solve took was 42.

In that earlier MIDG02 run with the legacy floor at factor 1, cells 428387 and 428531 went 0.018 and
0.023 ft from HEC-RAS. At 0.1, 0.01 and 0.001 none passes 0.0065 ft. The historical factor 0.01 was chosen on
these four plans, so check a new plan against multigrid before relying on it.

## Compact sweeps and matrix-free Jacobi

A partial selection below one quarter of the physical cells uses stable cell and face lists,
including on the opening sweep. `FAST_UNSTEADY_GPU_SWE_COMPACT=0` uses full grids for comparison. The row
kernel sums interior faces in ring order, boundary terms in line order and rain last. It gathers
reflected contributions in the same order as the full grid. The node velocity fit runs once at
acceptance using each participating node's last wet/dry partition.

On a full opening sweep the ELM path can skip the momentum kernel for a stationary interior
face whose higher time-averaged stage is at or below a zero-area first table entry. The trace's
initial velocity test must also pass. Prescribed, structure, cut, forced and moving faces keep
the full calculation. All faces still participate in the velocity and tangent fits. A probe
every 64 steps lets a dense run return to sparse processing. A full sweep with rain still
assembles every physical row, including disconnected rows with nonzero sources.

Matrix-free Jacobi can omit blocks of disconnected zero corrections. An omitted row must
have zero hydraulic diagonal, zero right-hand side and either a positive finite certificate
weight or an isolated sliver certificate. Nonnegative face weights make its incident
couplings zero. Such a row starts at the exact solution and contributes zeros to both norms.
Its original reduction slot stays in place. The first product also evaluates the two-step
bound in neighbour order and rejects an unsafe solve before updating the correction.

Fixed-step standalone plans with asynchronous output keep the state resident
between output rows by default, including plans with reference lines and points.
Set `FAST_UNSTEADY_GPU_SWE_LINE_WATCH=off` to request full readback for either kind
of reference output. Both paths write the same reference series.

The step watch collects accepted and sweep-start stages for distinct watched
cells, plus accepted normal velocities and areas for distinct watched faces.
For points it includes each point cell and its ring faces, and also gathers
carried velocities. Point sampling follows mesh order. The host calculates
discharges in the original order, including prescribed boundaries. Line volume
integrates every accepted step. Base and hydrograph rows use their own clocks.
A compact last sweep reconstructs missing areas only for watched faces.

For C cells and F faces, including boundary watches, a line watch transfers
`8 × (2C + 2F + 2)` bytes per step. Points add `8 × F` bytes for carried velocities.
Initialization and result rows still use full synchronization. Plugins missing
the required watch exports use full readback, as do additional face outputs,
coupled structures, linked solves, volume balance and synchronous I/O. The
Courant controller is unchanged.

`FAST_UNSTEADY_GPU_SWE_SPARSE=0` disables opening compaction, stationary face filtering and
zero-row packing. It keeps later partial lists and the fused two-step check. The repository includes batching measurements in
[the shared geometry design](https://github.com/gpt-cmdr/ras-commander-fast-unsteady/blob/main/docs/SHARED_GEOM_BATCH_DESIGN.md).

For Monte Carlo runs, `solve-ensemble --bundles` and `--manifest` accept different
Manning’s n values, land cover, infiltration inputs (including curve number) and
per-area percent impervious. Every elevation, area and wetted perimeter in the face
tables must match bit for bit. The rest of the geometry must match apart from compile
times. Storms share the mesh, cell volume tables, gradient stencils and the three
geometry columns of the device face tables. Each storm uploads its own roughness
column and keeps its own loss parameters and warm-up state.
The existing admission checks still apply to each plan.

`FAST_UNSTEADY_GPU_SWE_FUSED=1` selects experimental matrix-free Chronopoulos-Gear CG with
`FAST_UNSTEADY_GPU_PRECOND=jacobi` and the Schur-Collatz stop. The two vector kernels share
a deterministic reduction over global cell IDs. CG freezes the first candidate that meets its
recursive estimate. Every four iterations the host checks progress. Before accepting, the
device checks an outward-rounded residual enclosure of the physical correction. This bounds
one linear solve in feet. It gives no bound on the nonlinear trajectory or on a capped sweep.

A two-step walk above 0.965, numerical breakdown, failed verification or an iteration cap sends
the unchanged right side to multigrid. After 20 multigrid solves the walk must be at most 0.945
to resume CG. The multigrid fallback needs extra memory. `FAST_UNSTEADY_DW_DIAG=1` prints
the compact sweep, CG attempt, certified solve and fallback counts under `[gpu-swe-compact]`.

### FP32 inner CG with FP64 refinement

For a qualification run set `FAST_UNSTEADY_GPU_PRECOND=jacobi` and
`FAST_UNSTEADY_GPU_SWE_FP32_IR=1`. This experiment defaults off. It implies
`FAST_UNSTEADY_GPU_SWE_FUSED=1` and requires Schur-Collatz with a positive tolerance.
An explicit conflict or an older plugin without IR support is refused. For an FP64
control keep fused CG on and set only the IR switch to zero. Keep the same tolerance,
tightening factor and sweep controls in both runs.

After the walk test, one or two FP32 bursts operate on symmetrically scaled edges.
Each burst uses at most 48 iterations within the shared Jacobi cap. The scalar
reductions, physical correction and defect use FP64. The recurrence can end a burst.
Only the outward-rounded FP64 residual and Schur-Collatz enclosure can accept the
stored correction. A failed trial restarts FP64 CG from zero on the original system,
with its usual AMG fallback. The receipt records attempts, certified corrections
and fallbacks under `vram_swe.fp32_ir`. `FAST_UNSTEADY_DW_DIAG=1` also reports
trial time, rechecks and rejection reasons. Different accepted corrections can change
wetting histories. Grade complete output files before using this mode in production.

## Forking a GPU warm-up

Use `solve-ensemble --warmup-fork` with one plan, `--solver gpu-amg-vram`,
`--allow-unqualified-feature solver.gpu_swe` and the Jacobi preconditioner. The storms may
scale rainfall after time zero. The fork covers a standalone fixed-step area warm-up on one
device. Different plan paths, prior profiles, calibration regions, connections and bridges are
outside this path. The prefix belongs to one invocation and is released with it.

One storm advances to the penultimate accepted warm-up state. Each other session restores the
cell and reference stages, normal and carried velocities, midpoint and node vectors and boundary
stage history. Each storm takes the last warm-up step to form its own first output row. Assembled
Jacobi retains the pressure correction and iteration hints across the fork. Matrix-free CG
starts from zero. Each step rebuilds its masks. The snapshot interface
refuses a source with multigrid history, a different mesh or solver configuration, or a target
that has already stepped. The source and target must also agree on theta.

With `FAST_UNSTEADY_GPU_SWE_FUSED=1`, a matrix-free solve that cannot certify a
warm-up correction hands the unchanged system to assembled Jacobi before any
multigrid hierarchy is built. Subsequent solves keep that path and a follower
restores both its selection and its Jacobi history. If multigrid history really
is needed, the lead storm keeps the prefix it computed and each follower runs
its own warm-up. A CUDA failure or an incompatible import still stops the solve.

### Kalamazoo fork on 28 December 2026

The original fused lead storm stopped at snapshot export after 10,798
accepted steps with 1,388 multigrid fallbacks. On the Quadro P2200 the
fixed solver took the assembled path at the first rejected correction.
Each of the 32-storm runs exported the six-hour initialization prefix once
and restored it 31 times. The six-hour output windows used 2 s steps and
different inflows. CLI wall times were 1,890.58 s with fusion requested and
1,890.45 s with fusion off. All 32 fim-slim HDF files had matching SHA-256
digests. Only the compressed `Campaign/Storms/Wall Seconds` chunk differed
in the packs. All other bytes matched.

## A10 validation on 26 December 2026

These runs used the same 24 GB A10, the full HDF output profile and the Jacobi preconditioner.
The baseline is `9ad9c275` with its original settings. The candidate used Schur-Collatz at
factor 1, matrix-free CG on Cummins, MIDG02 and Galveston, and assembled Jacobi on Kalamazoo.
The table reports one storm with eight host threads. Step time sums the device step calls.
Wall time includes input and output.

| Plan | Step s, old to new | Wall s, old to new | Capped steps, old to new | Compact sweeps | L2, old to new |
|---|---:|---:|---:|---:|---|
| cum-2-10-5 | 18.86 to 17.34 | 38.09 to 37.25 | 12 to 12 | 406 | pass to pass |
| mid-2-10-5 | 4.87 to 2.72 | 11.79 to 9.98 | 30 to 38 | 1,099 | fail to fail |
| gal-2-10-5 | 23.36 to 7.91 | 29.13 to 13.50 | 229 to 235 | 4,377 | fail to pass |
| kz-1-10-5 | 59.29 to 48.60 | 75.55 to 64.09 | 30 to 30 | 12,635 | pass to pass |

`harness/compare.py` compared against HEC-RAS 7.0.2. Each candidate row below had 100% of
physical cells within 0.01 ft at every saved time. The volume column is the gap as a percent
of the reference basis. See `equivalence/evidence.json` for the Native core counts and times.

| Plan | Over / cells | p99.99 ft | Maximum ft | Volume gap % |
|---|---:|---:|---:|---:|
| cum-2-10-5 | 0 / 1,511,766 | 0.000732422 | 0.00506592 | 0.000448853 |
| mid-2-10-5 | 0 / 507,853 | 0 | 0.00103760 | 0.0000527116 |
| gal-2-10-5 | 0 / 533,639 | 0.000188307 | 0.00935602 | 0.0000185046 |
| kz-1-10-5 | 0 / 48,124 | 0.0000610352 | 0.000244141 | 0.000000377836 |

Both MIDG02 runs lacked comparable outputs for six water-surface and two flow datasets.
The strict L2 gate still fails. On Galveston, Native itself reached at least 20 iterations
on 238 of 300 steps. The 2-second grid is a test of capped steps. Assembled Jacobi at factor
1 retained both earlier outliers on that grid and raised the maximum to 0.0225356 ft.
The matrix-free result above uses a separate convergence path.

The choice of solver matters on capped steps. The matrix-free run changed 10 reported
limit rows on MIDG02 and 36 on Galveston relative to the original solver. Cummins kept
the same 12 limit rows. With the solver held fixed, dense and compact launches produced
byte-identical files on all four grids. With `legacy-floor` and factor 0.01 the compact
runs reproduced the original files on all four grids. Changing the solver or the stopping
criterion can change which steps reach the nonlinear iteration limit.

With one host thread per storm, the original Cummins build completed 20 storms at a
sampled peak of 22,327 MiB and reported insufficient VRAM at 21 and 24 storms.
The matrix-free build completed all 24 simultaneous storms in 465.50 s
at a sampled peak of 21,527 MiB. All 24 files matched the single-storm hash. At 16 storms,
peak memory fell from 18,251 to 14,983 MiB and wall time changed from 322.32 to 320.87 s.
On `kz-1-10-5` the prefix contained 21,598 accepted steps. The 32-storm fork completed in
83.30 s. The same 32 storms without the fork took 1,036.76 s at the same tolerance,
giving a 12.45x speedup. All 64 files were byte-identical to the single-storm output.

## Several storms on one card

With `solve-ensemble` the device pool shares byte-identical static arrays.
Each face-table knot uses three shared floats for elevation, area and wetted perimeter
and one session-local float for Manning's n. For storms with different n, this
reduces the additional device table from 16 to 4 bytes per knot. The pool retains
one host copy of the geometry and no copy of n. Identical storms also pay for their
own n column. Warm-up snapshots include n in the mesh identity. Admission rules for
ensemble plans still apply. A legacy plugin receives the four-column table.

## Admitted form

- One 2D area.
- 7.0 rules.
- SWE-ELM or SWE-LIA.
- Flow, stage and normal-depth boundary lines.
- Fixed or Courant stepping.
- Uniform or gridded rain.
- Storage-area discharges including host-evaluated breaches, and fixed interior overflow crests.
- Coriolis, uniform wind and effective bridge roughness through the optional momentum export.
- Reference lines, calibration regions, additional face output and shear stress through optional
  area and friction readback. Shear uses the same host output calculation as the CPU engine.

A [same-mesh breach](solver-coverage.md#breaches-and-gpu-limits) can change the crest
tables when the plugin exports `fu_gpu_swe_set_cut_faces`. The host uploads the new tables
before the step uses them. Interior outlets use the same ordered faces.
The resident engine refuses 6.6, two-mesh connections and boundary faces shared by two lines.
For host-supported features missing on the device or for FD lateral exchange,
select `--solver gpu-amg --allow-unqualified-feature solver.gpu_swe`. The hybrid
solver assembles the pressure system on the host and uses the configured GPU size threshold.
All GPU SWE paths remain experimental. Admission alone conveys no accuracy grade.

## Storage-area connections

On a plan with a storage-area connection (for example BaldEagle p19 with its breach disabled),
the host evaluates the structure from the stage read back after each step, exactly as on the CPU
path. It then prescribes the structure flows on the connection faces and names the structure's
perimeter faces for the next step. On the device:

- a connection face takes its prescribed discharge in continuity, the section of its higher
  time-averaged side, and a zero accepted velocity;
- a structure perimeter face is a wet wall that keeps its momentum and friction;
- the coupled step opens on the selection of the accepted wet cells and the ghosts of the
  prescribed and structure faces (`PartialGrid::from_previous_stage`).

The connection velocities the host records after the step go back to the device before the next
one.

A crest under tail water is computed by default, as on the CPU (`docs/2d-breach.md`). The crest law
runs on the host. It reads the water surface at the crest's tail-water face points from the face
sections of the last accepted sweep. The host forms those stages from the state it already reads
back: the cell stages before the step, and the ones the accepted sweep started from. The stage rule
is the CPU sweep's own (a unit test compares the two bit for bit), so this stage
calculation needs no further readback. The host updates a storage breach before prescribing flow.

Measured on a GTX 1660 Ti against the oneMKL run of the same binary:

- BaldEagle p19 with its breach disabled, 72 h, default settings: L2 against HEC-RAS 7.0.2
  (0.00659 ft), and the same bytes as with `FAST_UNSTEADY_SWE_SUBMERGED_CREST=0`. Its crest never
  submerges.
- The same plan with the 657 ft crest lowered to 640 ft, 26 h: the tail water stands above the
  crest on 40 output rows, with up to 33,741 cfs over the weir. On those rows the weir flow, the
  segment flows and the tail-water stages are the CPU's. Two detailed-output rows of a barely wet
  tail-water face differ by up to 1.7 ft, with no flow through it. HEC-RAS has not run this
  derivative, so it shows agreement with the CPU engine only.

## Parity against HEC-RAS 7.0.2

Measured with `harness/compare.py` on Linux with a GTX 1660 Ti, using the release CLI with the
plugin built for sm_61 and sm_75. "Host" is the same binary on one-core oneMKL.

| Fixture | Grade | Max WSE (ft) | Max rel. flow | Volume gap (%) | Wet/dry | Bitwise | Host |
|---|---|---|---|---|---|---|---|
| Chippewa SWE-LIA, fixed 20 s | L2 | 0.00518799 | 1.87e-4 | 3.3e-7 | 0 | 43/84 | same |
| Chippewa SWE-LIA, fixed 1 min | L2 | 0 | 0 | 2.0e-11 | 0 | 71/84 | same |
| Chippewa SWE-LIA, Courant 1.5-4 | L2 | 0.000183105 | 8.26e-5 | 9.2e-8 | 0 | 75/123 | same |
| Chippewa SWE-LIA, Courant 0.45-1 | L2 | 0.000183105 | 8.26e-5 | 5.0e-8 | 0 | 83/123 | same |
| Chippewa SWE-LIA, rain, fixed 20 s | L2 | 0.00518799 | 1.85e-4 | 1.4e-7 | 0 | 43/85 | same |
| Chippewa SWE-LIA, rain, Courant | L2 | 0.000183105 | 8.15e-5 | 9.1e-8 | 0 | 76/124 | same |
| Chippewa SWE-ELM, Courant, dry start | L2 | 0.000427246 | 3.19e-5 | 1.5e-9 | 0 | 80/123 | same |
| Chippewa SWE-ELM, Courant, tight | L2 | 0.000427246 | 3.20e-5 | 1.2e-9 | 0 | 87/123 | same |
| Chippewa SWE-ELM, Courant, rain | L2 | 0.000427246 | 3.14e-5 | 1.5e-9 | 0 | 80/124 | same |
| Chippewa SWE-ELM, fixed, dry start | **not at parity** | 0.0101929 | 1.30e-3 | 4.4e-7 | 1 | 41/84 | same miss |
| BaldEagle p19, breach disabled, 72 h | L2 | 0.0065918 | 2.98e-7 | 2.8e-8 | 0 | 79/136 | L2, 0.00653076 ft |

The device run grades exactly as the host does on every Chippewa fixture, and within 6.1e-5 ft
of the host on BaldEagle p19. The fixed-step dry-start miss is the host engine's own gap, not a
device difference.

## Wall time against the 8-core CPU

Median of three runs on one node: an i9-11900K with 8 cores, against a GTX 1660 Ti. The CPU
side is `--solver mkl --threads 8`; the GPU side is
`--solver gpu-amg-vram --allow-unqualified-feature solver.gpu_swe`. Both use the same binary and
input.

| Plan | Cells | 8-core CPU (s) | GPU (s) | GPU speedup |
|---|---|---|---|---|
| Chippewa SWE-LIA, fixed 20 s | 433 | 0.41 | 1.22 | 0.34x |
| Chippewa SWE-ELM, Courant, tight | 433 | 0.62 | 1.68 | 0.37x |
| BaldEagle p19, breach disabled, 72 h | 4,026 | 81.70 | 75.97 | 1.08x |
| OB-Ref SWE-ELM with rain, first 0.5 h | 252,000 | 129.28 | 21.64 | 5.97x |

On the released build, the OB-Ref plan takes 122.30 s on the 8-core CPU and 20.86 s on the
device (5.86x, median of three on the same node).

Small meshes are faster on the CPU, because the device pays a fixed launch and synchronization
cost per sweep. The device pulls ahead as the mesh grows.

The 252k-cell OB-Ref plan has no native run, so its device result is not graded. Against the
8-core CPU output, the water surface at the 0.5 h row differs by up to 0.0206 ft. The Maximum
Water Surface envelope differs by up to 0.0022 ft, and the outer iteration counts differ: on
that mesh, the Krylov tolerance of the device solve moves the stage-change test. Treat
large-mesh results as unverified until a native comparison exists.

## Sparse sweep measurements

Single-storm Linux timings on an NVIDIA A10, including process launch and full output, with four host threads. Each pair uses the same input, executable and pressure settings. Only the CUDA plugin changes. For repeated pairs the table uses separate before and after medians. Other entries are single observations. The ratio is before divided by after. Runs with an outer iteration limit are included.

The reference is HEC-RAS 7.0.2 SWE-ELM. The strict L2 column uses `harness/compare.py` with the 0.01 ft water-surface limit, relative flow limit of 0.001, volume limit of 0.1% of basis and the other standard checks. Physical-cell counts, p99.99, volume, iteration limits and native result hashes are in the equivalence registries. The storm rows use dry-start gridded precipitation with unchanged spatial weights. The 36-minute windows use the same fixed step as the stock rain window.

| Plan and window | Pressure | Reference cores / s | GPU before / after, s | Ratio | Max WSE, ft | Relative flow | Volume gap, % | Strict L2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| MIDG02 p01, stock rain, 36 min, 2 s | matrix-free Jacobi × 1 (control) | 8 / 363.15 | 40.59 / 41.55 | 0.977× | 6.8090057 | 0.02606855 | 2.505954e-07 | fail |
| MIDG02 p01, stock rain, 36 min, 2 s | matrix-free Jacobi × 0.0001 | 8 / 363.15 | 40.76 / 39.46 | 1.033× | 0.00015258789 | 9.4104893e-08 | 1.0739803e-07 | pass |
| MIDG02 p01, Atlas 14 10-year, first 36 min, 2 s | matrix-free Jacobi × 0.0001 | 8 / 168.18 | 28.34 / 27.79 | 1.020× | 0 | 6.0913652e-08 | 6.0497058e-09 | pass |
| MIDG02 p01, SST 024, first 36 min, 2 s | matrix-free Jacobi × 0.0001 | 8 / 218.87 | 28.48 / 26.29 | 1.083× | 0 | 6.0513698e-08 | 0 | pass |
| Cummins2D p01, 10 min, 2 s | matrix-free Jacobi | 8 / 555.61 | 32.49 / 31.84 | 1.021× | 0.005065918 | 3.6491257e-10 | 0.00044885285 | pass |
| kalamazoo_trowbridg p52, 30 min, 2 s | assembled Jacobi | 8 / 369.11 | 43.30 / 43.35 | 0.999× | 0.0010986328 | 6.0870194e-07 | 1.3484588e-06 | pass |
| GalIsWGalBay p01, 6 min, 1 s | matrix-free Jacobi | 8 / 157.96 | 8.13 / 8.13 | 1.000× | 0.00056123734 | 4.0159149e-07 | 1.6643458e-08 | pass |
| Chippewa_2D p02, 4 h, Courant | assembled Jacobi | 1 / 8.00 | 1.67 / 1.57 | 1.065× | 6.1035156e-05 | 6.011666e-08 | 3.0218393e-08 | pass |
| BaldEagleDamBrk p19, 72 h, no breach, 20 s | assembled Jacobi | 1 / 139.00 | 57.52 / 57.92 | 0.993× | 0.66894531 | 3.2231563e-06 | 3.8380099e-06 | fail |
| BaldEagleDamBrk p19, 72 h, no breach, 20 s | AMG | 1 / 139.00 | 76.32 / 76.63 | 0.996× | 0.0065917969 | 2.3859608e-07 | 5.3041597e-08 | pass |

For the matrix-free rows set `FAST_UNSTEADY_GPU_SWE_FUSED=1`, `FAST_UNSTEADY_GPU_PRECOND=jacobi` and `FAST_UNSTEADY_GPU_SWE_CERT_MODE=schur-collatz`. The primary MIDG02 rows also use `FAST_UNSTEADY_GPU_JACOBI_TIGHTEN=0.0001` on both builds. With factor 1 the matched stock MIDG02 controls on both builds failed strict L2 at 6.8090057 ft in boundary output (40.59 s before, 41.55 s after, relative flow 0.02606855). All 507,853 physical cells were within 0.01 ft, with p99.99 of 0.00003052 ft, a physical maximum of 0.00787354 ft and a volume gap of 2.505954e-07% of basis. Both the assembled Jacobi and default AMG BaldEagle cases are shown because their convergence histories differ. None of these measurements changes feature qualification.

## Resident reference-line measurements

These are separate switch-off and switch-on runs of the final build on the same A10.
They use MIDG02 p01 g01 with 36 minutes of rain at 2-second steps, full output,
four host threads and the matrix-free Jacobi settings above with a factor of 0.0001.
Each row gives the single observation or the median for each setting. The reference
is HEC-RAS 7.0.2 SWE-ELM on eight cores. Every complete HDF matched across the two
settings, including ten records per line for all eleven lines in both output series.
Strict L2 passed for each case. Whole-state reads fell from 1,080 to three.
The output ring and the watched values still cross the device boundary.

| Rain | Runs per setting | Reference s | Off s | On s | Ratio | Max WSE, ft | Relative flow | Volume gap, % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock rain | 3 | 363.15 | 39.06 | 28.88 | 1.352× | 0.000152587891 | 9.41048931e-08 | 1.0739803e-07 |
| Atlas 14 10-year | 1 | 168.18 | 25.62 | 16.90 | 1.516× | 0 | 6.09136524e-08 | 6.04970576e-09 |
| SST 024 | 1 | 218.87 | 25.83 | 17.31 | 1.492× | 0 | 6.05136984e-08 | 0 |
