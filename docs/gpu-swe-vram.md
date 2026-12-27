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
- the AGMG Krylov solve stops at its tolerance, where oneMKL factors directly;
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

The inner Newton loop solves one pressure system per iteration. The assembled path uses two stopping rules.

- **Inexact Newton.** The solve stops at a relative residual of 1e-9 times the ratio of the volume
  residual to the volume tolerance, between 1 and 1000. A solve that starts far above the volume
  tolerance is followed by another one, so it need not be exact. At the tolerance the full 1e-9 is
  back. The volume test itself does not change.
- **Stage-error stop.** A solve also ends when an estimate of its largest stage error reaches the
  smallest of 1e-6 ft, a thousandth of the volume tolerance, and the stage error that moves a face
  velocity by 1e-5 ft/s at the step's `dt` and the shortest cell distance of the mesh
  (`1e-5 dn / (2 g dt)`). On a fine mesh with a long step the last one rules: 2.4e-8 ft at
  `dt` = 60 s and `dn` = 9.1 ft.

| Variable | Default | Effect |
|---|---|---|
| `FAST_UNSTEADY_GPU_SWE_CERT_STOP` | `1` | `0` turns both rules off: the earlier fixed 1e-9 stop, bit for bit |
| `FAST_UNSTEADY_GPU_SWE_INEXACT` | `1` | `0` turns the first rule off |
| `FAST_UNSTEADY_GPU_SWE_CERT_TOL` | `1e-6` | first limit of the stage error, ft |
| `FAST_UNSTEADY_GPU_SWE_CERT_VTOL` | `1e-5` | velocity change that sets the last limit, ft/s |
| `FAST_UNSTEADY_GPU_SWE_CERT_MODE` | `schur-collatz` for Jacobi | opt-in `enclosure` checks the solution. See [the pressure bounds](gpu-dw-vram.md). Multigrid keeps its own default. The historical `legacy-floor` estimate can underestimate error on dry and sliver rows |

`FAST_UNSTEADY_DW_DIAG=1` prints the counts at session end (`[gpu-swe-diag]`).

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

Starting with sweep two, a partial selection below one quarter of the physical cells uses stable
cell and face lists. `FAST_UNSTEADY_GPU_SWE_COMPACT=0` uses full grids for comparison. The row
kernel sums interior faces in ring order, boundary terms in line order and rain last. It gathers
reflected contributions in the same order as the full grid. The node velocity fit runs once at
acceptance using each participating node's last wet/dry partition.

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
that has already stepped.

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

With `solve-ensemble` the sessions of one mesh hold one copy of its static arrays on the device (mesh,
tables, stencils, matrix pattern), as the diffusion-wave engine does. The results are the same bit
for bit. `--threads N` runs the rain, loss, summary and state copies of a step on N threads, also
without changing a bit; it helps a storm that has the card to itself.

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

The resident engine refuses 6.6, changing mesh crests, prescribed interior outlets,
two-mesh connections and boundary faces shared by two lines. A plugin must provide the
exports for the requested features. For CPU-admitted plans with these features or FD lateral
exchange, select `--solver gpu-amg --allow-unqualified-feature solver.gpu_swe`. The hybrid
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
