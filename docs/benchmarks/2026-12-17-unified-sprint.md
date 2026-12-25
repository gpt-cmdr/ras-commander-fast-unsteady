# Unified sprint — apples-to-apples qualification (2026-12-17)

One release binary (`--features release,gpu-amg`, dual-arch `sm_61`+`sm_75` CUDA plugin) from
the unified sprint development line. The final commit's binary reproduced the earlier matrix binary bit for
bit on every configuration checked (174/174 datasets, CPU and GPU), because only an option default
differs between them.

CPU runs are on the exclusive 8-core node (44 GiB allocation) that also ran the native HEC-RAS
7.0.2 1/2/4/8-core baselines. Each run used the same verified pre-solve inputs and the same
`--threads 8` / `FAST_UNSTEADY_FAER_THREADS=8` settings. GPU runs use
`--solver gpu-amg-vram`, its defaults and one host thread. Parity is graded against the native
one-core run of the same window. "Envelope" is the largest per-cell difference of the Summary
Output `Maximum Water Surface`.

## 980k-cell diffusion-wave plan, 3 h (628 steps)

| configuration | wall s | × native 1c | × native 8c | peak RSS GiB | cell WSE ft | rel flow | vol % | wet/dry | envelope ft |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native 1c / 8c | 4422.4 / 1056.1 | 1.00 / 4.19 | 0.24 / 1.00 | ~9.0 | — | — | — | — | — |
| mkl 8c | 1683.9 | 2.63 | 0.63 | 7.14 | 3.487 | 4.3e-7 | 0.0 | 0 | 0.012 |
| mkl 8c + flush (`FAST_UNSTEADY_MKL_FLUSH_SUBNORMALS=1`) | 1261.9 | 3.50 | 0.84 | 6.96 | 3.487 | 4.3e-7 | 0.0 | 0 | 0.012 |
| faer 8c (default) | 646.6 | 6.84 | 1.63 | 6.22 | 2.998 | 4.3e-7 | 0.0 | 0 | 0.014 |
| faer 8c + `FAST_UNSTEADY_FAER_ZERO_PRUNE=1` | 675.3 | 6.55 | 1.56 | 6.28 | 2.998 | 4.3e-7 | 0.0 | 0 | 0.014 |
| faer 8c + multirate screening M=8 (opt-in), before the stability limit (see the end) | 241.7 | 18.3 | 4.37 | 4.74 | 8.275 | 0.41 | 2.57 | 269 | 28.2 |
| gpu-amg-vram, GTX 1660 Ti | 330.5 | 13.4 | 3.20 | 4.20 (1888 MiB VRAM) | 0.954 | 4.3e-7 | 0.0 | 0 | 1.80 |
| gpu-amg-vram, Quadro P2200 | 516.3 | 8.57 | 2.05 | 4.12 | 0.954 | 4.3e-7 | 0.0 | 0 | 1.80 |

The flushed oneMKL run is bitwise the unflushed one (135/135 datasets) and 25 % faster. The faer
runs with and without zero pruning, and with the threaded top solve, are bitwise one another
(135/135). Both GPU runs are bitwise the earlier GPU frontier results. The cell WSE worst cases are
a few isolated cells: the native 2/4/8-core runs differ from the native one-core run by 1.86 ft.
The GPU's Summary `Maximum Water Surface` differs more than its rows do (p99 0.24 ft; 0.135 ft
over the output rows), which the CPU solvers do not show (known gap).

## 292k-cell diffusion-wave plan, 6 h (480 steps)

| configuration | wall s | × native 1c | × native 8c | peak RSS GiB | cell WSE ft | rel flow | vol % | wet/dry | envelope ft |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native 1c / 8c | 248.0 / 86.0 | 1.00 / 2.88 | 0.35 / 1.00 | ~3.3 | — | — | — | — | — |
| mkl 8c + flush | 116.3 | 2.13 | 0.74 | 4.21 | 0.003052 | 8.4e-5 | 4e-6 | 0 | 0.0007 |
| faer 8c (default) | 71.4 | 3.47 | 1.20 | 3.26 | 0.003052 | 8.4e-5 | 4e-6 | 0 | 0.0007 |
| faer 8c + zero pruning | 61.9 | 4.01 | 1.39 | 3.24 | 0.003052 | 8.4e-5 | 4e-6 | 0 | 0.0007 |
| faer 8c + multirate screening M=8 (opt-in), before the stability limit (see the end) | 25.7 | 9.65 | 3.35 | 1.94 | 1.952 | 1.13 | 0.0022 | 588 | 1.95 |
| gpu-amg-vram, GTX 1660 Ti | 58.9 | 4.21 | 1.46 | 2.20 (890 MiB VRAM) | 0.003052 | 8.4e-5 | 4e-6 | 0 | 0.137 |
| gpu-amg-vram, Quadro P2200 | 83.4 | 2.97 | 1.03 | 2.12 | 0.003052 | 8.4e-5 | 4e-6 | 0 | 0.137 |

## Same-mesh plans on faer 8c (same node)

| plan | window | wall s | peak RSS GiB | cell WSE ft | rel flow | vol % | wet/dry | envelope ft | worst structure dQ/peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 138k cells, 2 connections | 88 h (10,561 steps) | 848.9 | 2.52 | 0.038 (1.55 at the outflow stage boundary) | 0.0032 | 1.6e-5 | 0 | 0.0003 | 6.3e-6 |
| 300k cells, 17 connections | 6 h (121 steps) | 68.4 | 1.44 | 4.93 | 0.64 | 4.9e-4 | 102 | 3.69 (over rows) | 0.16 |

The native reference of the 88 h plan records 50 min 13 s of computation (on a different machine).
The 6 h plan's grades equal the parity-closure branch's final result to every printed digit; its
remaining gap is the one `docs/known-gaps.md` records for same-mesh connections.

## Defaults decided by this matrix

- Exact zero pruning (`FAST_UNSTEADY_FAER_ZERO_PRUNE`) stays opt-in. The factor is bitwise the
  unpruned one, but the pruned solve differs from the serial solve in the last bits (up to 3e-13
  relative in the subtree test). On the 300k- and 138k-cell plans it changes Summary maxima, and
  it is 4 % slower on the 980k-cell plan.
- The threaded top-supernode solve (`FAST_UNSTEADY_FAER_PAR_TOP_SOLVE`) stays opt-in: it is not
  bitwise the serial solve and gives no measurable gain at 8 threads.
- The oneMKL subnormal flush stays opt-in, although it is bitwise and 25 % faster on the 980k-cell
  plan. The 292k-cell plan is unchanged by it.
- Multirate screening stays behind `--allow-unqualified-feature solver.multirate_screening`. Its two
  rows are a record of that day's engine. It had no stability limit at the edge of the fast cells
  and did not check the balance of every cell ([known gaps](../known-gaps.md)). Later builds step
  differently, so neither the times nor the differences hold for them. The rows have not been rerun.
