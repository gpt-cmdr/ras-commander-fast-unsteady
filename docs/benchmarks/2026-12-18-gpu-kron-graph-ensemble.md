# GPU frontier: Bounded-Kron-32, CUDA-graph ablation, multi-storm ensemble

2026-12-18, on top of `v0.2.0-exp`. All runs use the
VRAM-resident diffusion-wave route (`--solver gpu-amg-vram`), the default certified Krylov
stop, `FAST_UNSTEADY_STOP_AFTER_HOURS` 6 h (292k) / 3 h (980k). GPUs: GTX 1660 Ti 6 GiB
and Quadro P2200 5 GiB. Anchors from `v0.2.0-exp`: 980k 3 h **197.6 s**, 292k
6 h **41.2 s** on the 1660 Ti; 296.0 s / 51.5 s on the P2200.

Everything added here is opt-in. No default changed.

## Track 5A-1: Bounded-Kron-32 sliver condensation — kill-test: **NO-GO**

`examples/kron_sliver_bench` takes a captured system, eliminates the cells with
`Fo_i = T_ii / D_i > tau` and at most `dmax` neighbours by an exact Schur complement (greedy
clusters capped at 32 cells, remaining adjacent candidates kept as separators), solves the
condensed system with the GPU AGMG plugin (tol 1e-9), back-substitutes and checks the true
full-system residual. "warm" is the median of three solves on the same handle with the
right-hand side negated (the per-Newton-iteration cost); "per-iter" adds the condensation and
back-substitution (single-thread host here: 80-110 ms).

| system (GPU) | n | cells Fo>1e3 | full: iters / warm ms | best Kron: tau, dmax | Kron iters / warm ms | solve-only | per-iter | full relres |
|---|---:|---:|---|---|---|---:|---:|---|
| 980k (P2200) | 980,635 | 43 (0.004 %) | 12 / 65.95 | 1e1, 6 (0.62 % cells) | 7 / 42.26 | 1.56x | 0.46x | 3.5e-11 |
| 980k (1660 Ti) | 980,635 | 43 | 12 / 44.48 | 1e1, 6 | 7 / 29.54 | 1.51x | <0.5x | 3.5e-11 |
| 980k, sliver tau (P2200) | | | 12 / 65.95 | 1e3, 4 (29 cells) | 11 / 61.51 | 1.07x | 0.40x | 4.0e-11 |
| 292k (P2200) | 292,677 | 0 | 10 / 13.59 | 1e1, 6 (12 cells) | 8 / 11.42 | 1.19x | 0.36x | 1.7e-10 |
| dw_500k torture (P2200) | 500,000 | 41,093 (8.2 %) | 119 / 272.7 | 1e4, 4 (5.6 % cells) | 115 / 270.1 | 1.01x | 0.77x | 1.2e-10 |
| dw_500k torture (P2200) | | | 119 / 272.7 | 1e3, 4 | 128 / 713.4 | 0.38x | 0.34x | 6.6e-11 |
| dw_500k torture (P2200) | | | 119 / 272.7 | 1e1, 4 | 145 / 327.6 | 0.83x | 0.64x | 2.0e-10 |

Findings:

* The captured production systems have almost no slivers (43 of 980,635 cells with
  `Fo > 1e3`; none in the 292k system). At the dossier's `tau ~ 1e3` the condensed solve is
  1.07x faster at best.
* Only an aggressive `tau = 10` (0.6 % of cells, no longer slivers) reaches 1.5x on the solve
  alone. The 980k 3 h run spends 139.6 s of its 194.0 s engine time in the linear solve on the
  1660 Ti (refresh 35.2 s). An ideal bound (condensation free, sparsity pattern frozen, the
  bench's 1.51x on every solve) is 54.4 + 139.6 / 1.51 = ~147 s; at the sliver threshold
  `tau = 1e3` (1.07x) it is ~185 s. Neither ideal condition holds: the measured per-iteration
  effect including the condensation is 0.40-0.46x, and the candidate set moves with wetting,
  which changes the sparsity pattern and voids the frozen-P O(N) Galerkin refresh (one
  re-analysis costs 650-700 ms).
* On the `dw_500k` torture system the high-Fo cells form large connected regions (980 clusters
  hit the 32-cell cap), not isolated slivers. Condensation never improves convergence there
  (115-161 iterations vs 119) and at `tau = 1e3` triggers the K-cycle escalation (0.38x).
* Every condensed solution matches the full solve to `|dx|_inf <= 1.8e-6` (dw_500k) and
  `<= 1e-12` (980k, 292k); the method is exact, it is just not faster.

Verdict: Bounded-Kron-32 stays a research bench; it is not integrated into the engine.

## Track 5A-2: CUDA graph capture of the preconditioner — ablation

Graph capture of the V/K-cycle was already on by default (`use_cuda_graph = 1`). The new
`FAST_UNSTEADY_GPU_DW_GRAPH=0` switch (VRAM session; other values refused) turns it off.

| case | GPU | graph on (s) | graph off (s) | gain |
|---|---|---:|---:|---:|
| 292k 6 h | P2200 | 50.5 / 50.9 / 51.1 | 52.4 | ~3 % |
| 980k 3 h | P2200 | 296.5 | 296.9 | 0.1 % |
| 292k 6 h | 1660 Ti | 40.5 / 40.6 / 40.8 | 40.6 | 0 % |
| 980k 3 h | 1660 Ti | 197.3 | 197.5 | 0.1 % |

Bench level (repeated solves): 980k 65.95 vs 66.03 ms (P2200), 44.48 vs 44.59 ms (1660 Ti);
identical iterations and residuals. Results are bitwise identical with and without the graph
(see Track 5B parity, where concurrent storms run without it). Launch overhead is no longer a
lever: the default stays as is.

## Track 5B: end-to-end multi-storm ensemble (H5b)

`fast-unsteady solve-ensemble <plan> --rain-scales X1,...,XB --out-dir D [--ensemble-mode
concurrent|sequential] [solve flags]` runs one complete `solve` per storm (`--rain-scale Xk`
multiplies every rain depth and rate the plan reads; full physics, forcing, infiltration and
output). `concurrent` advances all storms at once in one process: one thread, one VRAM-resident
session and one CUDA stream per storm on the shared device. `sequential` runs the same storms
one after another in fresh sessions (the solo baseline). Wall time is to the last storm (the
slowest lane counts). Storms per hour = B x 3600 / wall.

| case | GPU | B | storms (rain scale) | sequential (s) | concurrent (s) | storms/hr seq -> conc | speedup | peak VRAM conc | peak host RSS conc | parity |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---|
| 292k 6 h | P2200 | 4 | 0.5, 0.75, 1, 1.25 | 161.1 | 115.8 | 89.4 -> 124.4 | **1.39x** | 3.13 GiB | 7.6 GiB | 4/4 bitwise |
| 980k 3 h | P2200 | 2 | 1, 1.5 | 659.6 | 587.1 | 10.9 -> 12.3 | **1.12x** | 3.61 GiB | 7.9 GiB | 2/2 bitwise |
| 292k 6 h | P2200 | 4 | 0.9, 1, 1.1, 1.2 | 226.0 | 152.3 | 63.7 -> 94.6 | **1.48x** | 3.30 GiB | 8.2 GiB | 4/4 bitwise |
| 292k 6 h | 1660 Ti | 4 | 0.5, 0.75, 1, 1.25 | 126.4 | 86.2 | 113.9 -> 167.1 | **1.47x** | 3.12 GiB | 8.2 GiB | 4/4 bitwise |
| 292k 6 h | 1660 Ti | 4 | 0.9, 1, 1.1, 1.2 | 175.7 | 111.1 | 82.0 -> 129.6 | **1.58x** | 3.30 GiB | 8.3 GiB | 4/4 bitwise |
| 980k 3 h | 1660 Ti | 2 | 1, 1.5 | 437.3 | 373.1 | 16.5 -> 19.3 | **1.17x** | 3.66 GiB | 8.0 GiB | 2/2 bitwise |
| 292k 6 h | both | 8 | 0.5 ... 1.5 | 301.8 (1660 Ti), 393.4 (P2200) | killed | - | - | - | > 12 GiB (job limit) | - |

Per-storm wall times on the 1660 Ti (sequential -> concurrent): 292k wide set 9.6 / 18.3 /
39.8 / 58.6 s -> 21.0 / 37.3 / 67.0 / 86.0 s; near-equal set 36.1 / 39.7 / 46.6 / 53.1 s ->
80.0 / 92.7 / 103.5 / 111.0 s; 980k 197.2 / 239.9 s -> 334.6 / 373.0 s.

Parity: every storm of the concurrent run is bitwise identical to the same storm run alone, on
every dataset of the Results tree (174 datasets at 292k, 135 at 980k; maximum water-surface
difference 0). The scale-1 storm is bitwise identical to a plain `solve` without
`--rain-scale`, so the hook leaves the default path untouched. The storms are genuinely
distinct (292k: scale 0.5 vs 1 differs by up to 4.30 ft in water surface; per-storm solo wall
times 11.1 / 22.8 / 49.8 / 77.3 s).

Limits found:

* **Slowest lane.** Heterogeneous storms bound the gain: the 292k x1.25 storm alone takes
  58.6 s on the 1660 Ti (77.3 s on the P2200), so no schedule can beat 2.16x (2.08x) for that
  set; concurrency reached 1.47x (1.39x). Near-equal storms overlap better (1.58x / 1.48x).
* **Device saturation.** The GPU is already busy with one 292k or 980k storm: concurrent storms
  each run 1.5-2.2x slower than alone, so the gain comes from filling host phases, readback
  syncs and small coarse-level kernels, not from idle SMs. It shrinks with mesh size (980k:
  1.12-1.17x).
* **Memory.** Each storm owns its mesh, HTABs and AGMG hierarchy: about 0.9 GiB VRAM and
  2.3 GB host RSS at 292k, 1.9 GiB / 4.4 GB at 980k. Under the 12 GiB job memory and 5-6 GiB
  devices, 292k fits B=4 and 980k only B=2. B=8 at 292k exceeded the 12 GiB job limit during
  model load (killed after ~5 s, host RSS 11.6 GB) on both GPU nodes; it would need ~19 GB
  host and ~6.8 GiB device memory, or a shared read-only mesh/HTAB copy across sessions (not
  built).
* **Graph capture.** A capturing blocking stream forbids the legacy-stream copies another
  session makes during a hierarchy rebuild ("operation would make the legacy stream depend on a
  capturing blocking stream"). The first concurrent run failed on it. `set_concurrent_sessions`
  (off by default; `solve-ensemble` turns it on for B > 1) makes the sessions replay the cycle
  without capture; the ablation above shows this costs nothing measurable.
* **Lockstep `fu_gpu_ens` batching is not wired end to end.** The batched solver
  (2.58-3.32x on the solve phase at B=8 in its own bench) needs one shared hierarchy, host-side value
  and right-hand-side arrays and one solve per lane per round. These ensembles step with
  per-storm Courant time steps and per-step Newton counts, and storms differ in length by 7x, so
  a lockstep rendezvous would idle most lanes most of the time. The solve phase is about half
  of a 292k solo run (16.5 s of 38.4 s on the 1660 Ti, refresh 14.1 s; 23.9 of 47.4 s on the
  P2200); batching only the solves of
  storms that happen to be solving together cannot lift the slowest-lane bound above. The
  concurrent-session driver is the end-to-end form that is exact (bitwise) today.

## Gates

* `cargo fmt --all -- --check`; `cargo clippy -D warnings` (workspace all-targets, GPU crate
  all-features, 2d+cli `gpu-amg`, 2d+cli `release,gpu-amg`); `cargo test` workspace and 2d+cli
  `gpu-amg`: 1411 passed, 0 failed.
* Canary on the device, both GPUs (1660 Ti and P2200): `test_c_abi` with `dw_500k` ALL
  PASSED, `test_dw_vram` ALL PASSED, GPU crate tests 17/17, Chippewa 816 h on the default VRAM
  route L2 pass with bitwise Maximum Water Surface envelope.
* Default runs on the new binary: 292k 6 h 40.5-40.8 s and 980k 3 h 197.3 s on the 1660 Ti
  (v0.2.0-exp: 41.2 / 197.6 s); 50.5 s and 296.5 s on the P2200 (51.5 / 296.0 s).
