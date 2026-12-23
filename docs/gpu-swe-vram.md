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
- reads the accepted state back once per step: stage, normal velocity, carried velocity and the
  sweep's reference stage, which feed the outputs, the volume tally and the next step's boundary
  sampling.

That readback is host traffic per step. The state itself stays resident between steps.

## Stop of the pressure solves

The inner Newton loop solves one pressure system per iteration. Two rules decide how far:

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
| `FAST_UNSTEADY_GPU_SWE_CERT_MODE` | `legacy-floor` | estimate of the stage error, with the meanings in `gpu-dw-vram.md`. The default is **not a proven bound** at sliver and dry rows; `schur-collatz` is |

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

## Admitted form

- One 2D area.
- 7.0 rules.
- SWE-ELM or SWE-LIA.
- Flow, stage and normal-depth boundary lines.
- Fixed or Courant stepping.
- Uniform or gridded rain.
- A storage-area connection without a breach (fixed step), with a free or submerged crest,
  described below.

It refuses, naming the form, everything else:

- Coriolis or wind;
- the HEC-RAS 6.6 SWE rules;
- a breaching structure;
- same-mesh or mesh-to-mesh connections;
- reference lines, calibration regions and the additional face outputs (their face section
  tracking stays on the host);
- a face shared by two boundary lines.

A plugin without the `fu_gpu_swe_*` exports refuses the run.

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
is the CPU sweep's own (a unit test compares the two bit for bit), so nothing more crosses the
bus and the plugin is unchanged. No CPU-only state is left in this path; a breach still is, and
is refused.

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
