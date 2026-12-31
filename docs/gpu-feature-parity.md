# GPU feature parity with the CPU engine

What each GPU solver runs, before and after the change that opened the remaining routes, and how the
runs compare. All GPU solvers are experimental. Hybrid diffusion wave needs no solver key. "Runs" is not an accuracy
claim: the measured tables below say what was compared.

- **Hybrid** (`--solver gpu-amg`): the host computes the physics and the GPU solves the 2D pressure
  systems. Systems below `FAST_UNSTEADY_GPU_AMG_MIN_N` (4,096 unknowns) stay on the CPU AMG solver.
- **Resident** (`--solver gpu-amg-vram`): the GPU also computes the 2D step. Where the table says
  *host loop*, the host keeps the forcing, connections and accounting and reads the state back at
  every step.

Same-mesh breaches, gates, culverts and weir equations on the resident diffusion-wave engine, on a
fixed step and on the Courant clock, came with separate changes and are not in this table ([gpu-dw-vram.md](gpu-dw-vram.md#breaches-gates-culverts-and-weir-equations)).

## Before and after

| Feature | Hybrid before | Hybrid after | Resident before | Resident after |
|---|---|---|---|---|
| **Diffusion wave** | | | | |
| Flow, stage, normal depth, rain, losses, prior water surface | runs | runs | runs | runs |
| Internal flow lines | runs | runs | refused | runs (host loop) |
| Evapotranspiration, additional outputs, reference lines and points | runs | runs | refused | runs (host loop) |
| Restart with a loss state, loss checkpoints | runs | runs | refused | runs (host loop) |
| Several areas, pools, two-mesh links and their breaches | runs | runs | fixed step, no rain | fixed or Courant step, rain (host loop) |
| Mode-32 bridges | runs | runs | refused | runs (host loop) |
| Face Courant correction, ordered rain sums | runs | runs | refused | runs (host loop) |
| 6.6 rules | runs | runs | refused | runs |
| Strict volume check, local-grid seeds, rain applied last | runs | runs | refused | refused, named |
| **SWE-ELM and SWE-LIA** | | | | |
| Flow, stage, normal depth, rain, losses | refused | runs | runs | runs |
| Coriolis, uniform wind, bridge drag | refused | runs | refused | runs |
| Reference lines, calibration regions, face flow, shear, face stage | refused | runs | refused | runs |
| Storage-area gate or weir | refused | runs | runs | runs |
| Storage-area breach | refused | runs | refused | runs |
| Same-mesh crest that does not change | refused | runs | refused | runs |
| Same-mesh breach, interior outlets | refused | runs where the CPU does | refused | [ordered cut faces](solver-coverage.md#breaches-and-gpu-limits) with the plugin extension |
| A face shared by two boundary lines | refused | runs where the CPU does | refused | refused, named |
| 6.6 rules | refused | runs where the CPU does | refused | refused, named |
| **1D and 2D coupled** | | | | |
| FD reach with lateral diffusion wave | runs | runs | refused | refused, named |
| FD reach with lateral SWE-ELM | refused | runs | refused | refused, named |
| FV reach with lateral diffusion wave | refused | runs | refused | refused, named |
| FD reach attached directly to a 2D area | refused | runs | refused | refused, named |
| 1D only | no 2D system | no 2D system | no 2D system | no 2D system |

The default iteration limit of the GPU solvers is now 1,000 (was 100).
`FAST_UNSTEADY_GPU_AMG_MAX_ITERS` still sets it. A solve that ends below both limits is unchanged.

## Measured

Quadro RTX 6000, 2026-12-24. Every run went through `harness/compare.py`, against HEC-RAS 7.0.2
(native, one core) and against `--solver faer`. The figure is the largest water-surface difference of
any graded dataset; "at L2" also needs the flow, volume and dataset checks. The hybrid runs used
`FAST_UNSTEADY_GPU_AMG_MIN_N=1`, so that even the 354-cell plans were solved on the GPU.
On 39 of the 45 fixtures every GPU run is at L2 against the CPU; the other six are explained below.

### SWE-ELM and SWE-LIA, small area (Chippewa)

| Plan | Fixtures | CPU vs native | Resident vs native | Resident vs CPU | Hybrid vs native | Hybrid vs CPU |
|---|---|---|---|---|---|---|
| Additional face outputs | 1 | 0.0102 ft, misses | 0.0102 ft, misses | 0 ft | 0.0102 ft, misses | 0 ft |
| with Courant steps | 1 | 0 ft | 0 ft | 0 ft | 0 ft | 0 ft |
| Coriolis 30° | 1 | 0.0102 ft, misses | 0.0102 ft, misses | 0 ft | 0.0102 ft, misses | 0 ft |
| Coriolis 45° | 1 | 0.0102 ft, misses | 0.0102 ft, misses | 0 ft | 0.0102 ft, misses | 0 ft |
| Coriolis 30°, Courant | 1 | 0.000183 ft | 0.000244 ft | 6.1e-5 ft | 0.000183 ft | 0 ft |
| Wind and Coriolis (four drag forms) | 4 | 0.0223 ft, 2 of 4 at L2 | 0.0223 ft, 2 of 4 at L2 | 0.000122 ft | 0.0223 ft, 2 of 4 at L2 | 6.1e-5 ft |
| SWE-LIA | 1 | 0.00519 ft | 0.00519 ft | 0 ft | 0.00519 ft | 0 ft |
| Rain and curve number, Courant | 1 | 0 ft | 0 ft | 0 ft | 0 ft | 0 ft |
| with reference lines, points | 3 | 0 ft, 0 of 3 at L2 | 0 ft, 0 of 3 at L2 | 0 ft | 0 ft, 0 of 3 at L2 | 0 ft |
| Fixed step, dry start and rain | 2 | 0 ft | 6.1e-5 ft | 6.1e-5 ft | 0 ft | 0 ft |
| Deficit-Constant, Green-Ampt, prior water surface | 3 | 0 ft | 6.1e-5 ft | 6.1e-5 ft | 0 ft | 0 ft |
| Two same-mesh weirs, 2 min step | 2 | 0.000427 ft, 0 of 2 at L2 | 0.000427 ft, 0 of 2 at L2 | 0 ft | 0.000427 ft, 0 of 2 at L2 | 0 ft |
| Two same-mesh weirs, 20 s step | 2 | 0.01 ft, 0 of 2 at L2 | 0.01 ft, 0 of 2 at L2 | 0 ft | 0.01 ft, 0 of 2 at L2 | 0 ft |

### Diffusion wave, small area (Chippewa)

| Plan | Fixtures | CPU vs native | Resident vs native | Resident vs CPU | Hybrid vs native | Hybrid vs CPU |
|---|---|---|---|---|---|---|
| Additional face outputs | 2 | 0.00446 ft, 0 of 2 at L2 | 0.00446 ft, 0 of 2 at L2 | 0 ft | 0.00446 ft, 0 of 2 at L2 | 0 ft |
| Reference points | 1 | 0 ft, misses | 0 ft, misses | 0 ft | 0 ft, misses | 0 ft |
| Evapotranspiration | 2 | 0 ft | 0.664 ft, 1 of 2 at L2 | 0.664 ft, 1 of 2 at L2 | 0.22 ft, 1 of 2 at L2 | 0.22 ft, 1 of 2 at L2 |
| Restart with a loss state | 1 | 0 ft | 6.1e-5 ft | 6.1e-5 ft | 0 ft | 0 ft |

### Larger plans

| Plan | Fixtures | CPU vs native | Resident vs native | Resident vs CPU | Hybrid vs native | Hybrid vs CPU |
|---|---|---|---|---|---|---|
| Two-mesh Dam, breached (BaldEagle p18, DW) | 2 | 0.00311 ft | 0.00311 ft | 0.000671 ft | – | – |
| Seven bridges, DW (BaldEagle p05) | 1 | 0.000549 ft | 0.000549 ft | 0.000427 ft | 0.00116 ft | 0.00116 ft |
| Seven bridges, SWE-ELM (BaldEagle p05) | 1 | 1.76 ft, misses | 1.76 ft, misses | 0.00574 ft | 1.76 ft, misses | 0.00653 ft |
| 14 internal flow lines (Silver Creek p10, DW) | 1 | 0.00122 ft, misses | 0.0117 ft, misses | 0.0116 ft, misses | 0.00565 ft, misses | 0.00674 ft |
| Kalamazoo p44, DW | 1 | 6.1e-5 ft | 0.000122 ft | 0.000122 ft | refused | refused |
| Kalamazoo p52, SWE-ELM | 1 | 0.0325 ft, misses | 0.0325 ft, misses | 0.0325 ft, misses | 0.0123 ft, misses | 0.0325 ft, misses |
| Storage-area gate, SWE-ELM (BaldEagle p19) | 4 | 0.00659 ft | 0.537 ft, 3 of 4 at L2 | 0.537 ft, 3 of 4 at L2 | 0.00659 ft | 0.00415 ft |
| Storage-area breach, SWE-ELM (BaldEagle p19) | 1 | 0.24 ft, misses | 0.224 ft, misses | 0.0948 ft, misses | 0.072 ft, misses | 0.234 ft, misses |
| 1D reach and SWE-ELM area (Muncie p03) | 1 | 0.0369 ft, misses | – | – | 0.0369 ft, misses | 0.000732 ft |
| 1D reach attached to an area (BaldEagle p15) | 2 | 0.0068 ft | – | – | 0.0038 ft | 0.0059 ft |

Where the CPU and the GPU miss L2 together, the cause is in the CPU engine and is listed in
[Known gaps](known-gaps.md): a reported face or connection flow (additional outputs, the time-zero row
of the two weirs), reference datasets that are not written, or a few cells.

The GPU misses that the CPU does not share:

- **Silver Creek p10, resident: 3 of 27,125 cells above 0.01 ft (0.0117 ft).** CPU and GPU agree to
  1e-11 ft until step 35 of the warm-up. There the CPU's last pass still moves a cell by 0.0003 ft and
  the GPU's moves none, and the area keeps 134 ft³ of difference from then on. Tighter solver tolerances do not remove
  it (0.0108 to 0.0117 ft). The hybrid run is within 0.0068 ft of the CPU.
- **BaldEagle p19 gate at n = 20, resident, and one evapotranspiration plan, both solvers**: every water
  surface agrees. The miss is in `Computations/Min Water Surface` or `Max Water Surface`, which name the
  extreme cell and jump when a cell rests on its bed ([rule](argmin-threshold-rule.md)). The
  p19 miss is the same before this change.
- **Kalamazoo p44, hybrid: refused.** The pressure solve stops at 1.0e-7 after 1,000 iterations and
  at 1.7e-9 after 5,000, above the 1e-9 it needs. The resident solver runs the plan at L2.
- **Kalamazoo p52, SWE-ELM: 3 of 48,124 cells above 0.01 ft** on the CPU and both GPU solvers. The CPU
  and the GPU can put such a cell on different sides (0.0325 ft apart).
- **BaldEagle p06, hybrid: refused at hour 46.** The pressure solve stalls at 1.7e-9, above the 1.2e-9 it
  needs. When this table was measured the resident solver refused the plan's additional outputs beside
  a same-mesh connection. It now runs the plan; no run on a card has been graded yet
  ([gpu-dw-vram.md](gpu-dw-vram.md#checked-without-a-gpu-baldeagle-p06)).
- **The storage-area breach (SWE-ELM p19)** differs between any two solvers by up to 0.23 ft after the
  breach opens, as the CPU does from HEC-RAS.

### Not run

- FV reach with a lateral area (Muncie p03) and the levee breach of BaldEagle p02: the fixtures were not
  readable. Unit tests cover the FV route.
- The three-area plan of BaldEagle p13, the 6.6 plans and the same-mesh SWE-ELM breach on Chippewa.
- Several resident areas with rain or on the Courant clock: admitted, no fixture.
- BaldEagle p01 after hour 12. Over the first 12 hours of the SWE-ELM plan with three levees the
  resident run is within 0.0055 ft of the CPU and the hybrid run within 0.0015 ft, both at L2; the
  same plan with its breaches, which had not opened by then, is within 0.0015 ft on the hybrid. The whole 72 h is not at L2 on the
  CPU either.

### The 138 evidence entries of the CPU engine

| Entries | GPU status |
|---|---|
| 67 | 1D only: no 2D system for the GPU to solve |
| 10 | The CPU engine refuses the stock plan too |
| 33 | Form measured in this campaign: the tables above, and the same-mesh plans p03, p04 and p06 with the same-mesh change |
| 1 | GalIs: output byte-identical to the previous version |
| 27 | Not measured in this campaign |

The 27: 13 diffusion-wave rain, loss and stepping variants on Chippewa; four no-breach or
6.6 plans of BaldEagle p18 and p19, and the 6.6 Chippewa plan; the two dry Muncie lateral plans and its FV
plan; BaldEagle p13 and p02; the Chippewa SWE-ELM base plan and its same-mesh breach; San Gabriel; and
the moving GalIs boundary.

### No change to earlier runs

Resident results are byte-identical to the previous version on Cummins2D (1.51 million cells), GalIs,
UPGU1 (diffusion wave, and SWE-ELM for 15 minutes) and DMF_1.

`Percent Active Cells` is always written as 100 by the resident diffusion-wave engine; it is not graded.
