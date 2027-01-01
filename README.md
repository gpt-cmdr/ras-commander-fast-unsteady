# ras-commander-fast-unsteady

<p align="center"><img src="docs/images/logo/ras-commander-fast-unsteady_logo.svg" alt="RAS Commander Fast-Unsteady: Experimental Rust Unsteady-Flow Engine (Opt-In)" width="450"></p>

![status: experimental](https://img.shields.io/badge/status-experimental-orange)
![mode: opt-in only](https://img.shields.io/badge/mode-opt--in%20only-blue)
![version: 0.7.1](https://img.shields.io/badge/version-0.7.1-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

An **experimental, opt-in** Rust unsteady-flow engine for RAS Commander. Native HEC-RAS remains the
default solver; `fast-unsteady` runs only when you explicitly opt in. It reads a HEC-RAS 7.0.2
pre-solve plan bundle and writes a `Results/Unsteady` tree in the HEC-RAS plan HDF layout, so RAS
Commander's `Hdf*` readers open its output like a native run.

> **Experimental · Opt-In Only · Not for Regulatory Use.** This engine is not HEC-RAS. It is not
> produced, reviewed or endorsed by the U.S. Army Corps of Engineers Hydrologic Engineering Center.
> It is not recognized for regulatory use, including FEMA flood studies, permitting or certification,
> or any submittal that requires HEC-RAS. Use the official HEC-RAS programs for that work.
>
> Parity on the published test models does not prove parity on your model. Use the built-in
> comparison harness (`harness/compare.py` or RAS Commander's
> [`RasValidate.compare_engines()`](https://rascommander.info/ras/user-guide/plan-execution/#compare-a-plan-with-the-rust-unsteady-engine))
> to run native HEC-RAS and `fast-unsteady` side by side and grade the result (**L1**, **L2**,
> **L3**, or **not at parity / refused**) so engineers can decide whether the outputs are useful
> for their **research and non-regulatory** work. Which solver to use for any purpose is the
> responsible professional engineer's decision.

## What it runs

The L1 levels in this README were measured with Windows builds against HEC-RAS 7.0.2 at one core.
They do not carry over to a Linux build; see [Linear solvers](#linear-solvers).

| Engine | Status in 0.7.1 |
|---|---|
| 1D finite difference | Qualified plan classes, whole-file bitwise (L1) on the published examples |
| 1D finite volume | Qualified plan classes, L1 or L2 (see [equivalence](equivalence/README.md)) |
| 2D diffusion wave | Qualified plans, including one-area meshes and two areas joined by the qualified SA/2D Dam connection |
| 2D SWE-ELM | Qualified structure-free and level-pool plans |
| 2D SWE-LIA | Qualified one-area, structure-free plans with flow and stage boundaries (L2, measured on Linux) |
| 1D finite difference coupled to 2D diffusion wave | Lateral weirs to one 2D area; one sluice-gate group or one circular culvert group beside a lateral weir (one reach, one area) |

A run with a feature awaiting comparison carries a warning and an unqualified tier.
Use `--qualified-only` to require qualification. Unsupported combinations stop before
output with a named reason. See [known gaps](docs/known-gaps.md).

For standalone 2D diffusion wave, faer is the default when available. A 2D step that
fails to converge is retried in smaller pieces. See [converged steps](docs/converged-steps.md)
for the cost, the resulting tier and when to use `--follow-ras-exactly`.

## Research paper and scaling architecture

The GPU solver architecture and scaling behavior are detailed in the FloodProofs working preprint:

> **[Semi-Implicit 2D Subgrid Diffusion-Wave Hydrodynamics on GPUs: Unscaled Aggregation AMG, Two-Tier Casulli Matrix Reuse, and Formally Checked Exact-Arithmetic Model Properties](https://floodproofs.com/papers/gpu-semi-implicit-2d-diffusion-wave)**
> — William M. Katzenmeyer, P.E., C.F.M. (CLB Engineering Corporation, 2026-12-12, working preprint; not journal peer-reviewed and not for regulatory use).

Explicit finite-volume GPU solvers scale linearly with mesh size (O(N)), but require a global
explicit CFL timestep and solve a different discrete formulation from HEC-RAS. Traditional
semi-implicit Casulli subgrid solvers take large timesteps on irregular meshes, but rely on sparse
direct factorization whose fill-in and solve cost grow superlinearly on 200k–1M+ cell meshes. By
pairing **unscaled double-pairwise aggregation algebraic multigrid (AMG)** with **two-tier Casulli
matrix reuse** and **VRAM-resident 2D diffusion-wave kernels**, `fast-unsteady` avoids repeated
sparse direct refactorization — **scaling linearly with mesh size like explicit GPU methods while
maintaining computational continuity with the semi-implicit solver solutions from the HEC-RAS
6.x/7.x solver series** (targeting L2 stage parity ≤ 0.01 ft on qualifying 2D
diffusion-wave plans, with exact-arithmetic mathematical model properties checked by 207 Lean 4
theorems).

## Parity levels and comparison harness

Use `harness/compare.py` directly or RAS Commander's
[`RasValidate.compare_engines()`](https://rascommander.info/ras/user-guide/plan-execution/#compare-a-plan-with-the-rust-unsteady-engine)
to run a native HEC-RAS solve and a `fast-unsteady` solve on independent copies of your project
and grade the output on the parity ladder:

| Level | Meaning |
|---|---|
| L1 (exact) | Every compared result dataset and nonvolatile summary attribute is bitwise identical to HEC-RAS 7.0.2 at one core. |
| L2 (within 0.01 ft) | Maximum water-surface difference ≤ 0.01 ft, plus flow and volume checks and the same boundary lines in both files. A 2D `Min`/`Max Water Surface` row whose selected cell changes only because a cell sits at its wet threshold is graded by membership ([argmin-threshold rule](docs/argmin-threshold-rule.md)). |
| L2-settled | For a 2D plan that misses L2 only on water levels, wet/dry extent or flows at cells that don't settle: HEC-RAS converged on every step, and every cell that settles in HEC-RAS is within 0.01 ft. Cells that don't settle, and flows at their faces, are listed, not graded. An unconverged HEC-RAS run is `not graded` ([rules](docs/settled-parity.md); `harness/compare.py` only). |
| L3 (statistical) | The distribution of differences is within the documented statistical bounds against a same-core native repeat (opt-in via `check_l3=True` / `--swe-native-8`, or `--dw-native-8` for a diffusion-wave plan). |
| Other (`not_at_parity` / `refused`) | Either the differences exceed the L1/L2/L3 bounds (reported per dataset with worst deltas and timings) or the scope guard refused an unsupported feature before writing output. |

The harness retains both project copies, the raw comparison JSON, and a Markdown report so
engineers can review the exact grade and per-dataset deltas before deciding whether the outputs
are useful for their **research and non-regulatory** work. The per-plan qualification record is
[equivalence/evidence.json](equivalence/evidence.json).

## Install

Download the archive for your platform from the GitHub Release. Each archive holds the
`fast-unsteady` executable, the oneMKL runtime it needs, `LICENSE`, `THIRD_PARTY_NOTICES.md` and
the Intel license texts. Keep the files together in one folder.

From the release after 0.7.1, `fast-unsteady.exe` is signed. Windows names the publisher **CLB Engineering Corporation**, and
can still warn about a new version until enough people have used it.

Release archives are large (several hundred MB unpacked) because they include the oneMKL runtime.

The L1 qualification evidence comes from the Windows build. The Linux archives are experimental and
are not qualified to the same levels: validate each plan against HEC-RAS before you rely on a Linux
result.

Each platform has two archives:

- `fast-unsteady-<version>-<target>`: the standard build, with oneMKL 2026.1. Use it for HEC-RAS 7.0
  plans and for 6.6 diffusion-wave plans.
- `fast-unsteady-<version>-hecras66-<target>`: the HEC-RAS 6.6 build, with the oneMKL 2021.3 runtime
  HEC-RAS 6.6 ships. 6.6 SWE-ELM parity depends on that PARDISO build, so 6.6 SWE-ELM plans are
  qualified only here. It refuses 7.0 SWE-ELM plans unless `--allow-unqualified-ruleset` is given.
  See [docs/rulesets.md](docs/rulesets.md).

The solve report records the loaded runtime in `mkl_runtime`.

## Use

```powershell
fast-unsteady describe                                          # version, solvers, opt-in keys and exit codes of this build, as JSON
fast-unsteady early-check path\Project.p04                      # before HEC-RAS prepares a 2D plan: exit 3 if no solver runs it
fast-unsteady capabilities path\Project.p04.tmp.hdf            # exit 3 if any feature is refused, 4 if outputs would be omitted
fast-unsteady solve path\Project.p04.tmp.hdf --out out\Project.p04.hdf
fast-unsteady solve path\Project.p04.tmp.hdf --out out\Project.p04.hdf --solver faer
```

A plan with a feature that was never compared with HEC-RAS runs, with a warning that names it. A feature known to
differ from HEC-RAS stops the plan. `--qualified-only` stops both
([which is which](docs/known-gaps.md#run-with-a-warning-stop-or-a-choice)). If you compare such a plan with
HEC-RAS, please [share the result](CONTRIBUTING.md#share-a-comparison-with-hec-ras).

From RAS Commander, run official HEC-RAS by default and opt in to the Rust engine per call. The
RAS Commander integration and the validation workflow (`RasValidate.compare_engines`) are documented
at [rascommander.info](https://rascommander.info/).

### Output and ensemble controls in 0.6.0

See [Output profiles and storm ensembles](docs/output-and-ensembles.md) for compact mapping
files, shared geometry, campaign packs, staging, cache validation, worker limits and JSON events.
Use **full** for SI inputs and in-place updates. Run **fast-unsteady solve --help** or
**fast-unsteady solve-ensemble --help** for the flags of one command.

### Linear solvers

See [Solver coverage](docs/solver-coverage.md) for the five Desktop choices, plan types,
required opt-ins, accuracy evidence and size thresholds.

| `--solver` | Library | Notes |
|---|---|---|
| omitted | Certified Jacobi-PCG for standalone CPU SWE-ELM | The direct solver handles uncertified corrections. Standalone diffusion wave defaults to faer when available. |
| `auto` | CPU faer on small 2D-only plans | With faer built in, fewer than 8,000 physical cells summed across all areas selects direct faer. Otherwise the usual defaults apply. Explicit GPU selections keep their own routes. |
| `direct` | Build default direct solver | faer on the standalone 2D diffusion wave; oneMKL elsewhere when linked, otherwise faer. |
| `mkl` | Intel oneMKL PARDISO 2026.1 | The parity backend: every L1 claim that uses PARDISO is made with it, on Windows. |
| `faer` | faer-fast 0.24.401 (pure Rust; faer 0.24.4 with a pre-permuted numeric plan) | Faster at the linear solve. Its parity level depends on the plan; see the table below. |

`engine_report.solver` in the `solve` output names the solver used and
`engine_report.solver_choice` says whether it was the default or requested.

faer levels against Windows HEC-RAS 7.0.2 at one core, from the qualification matrix:

| Plan | Engine | `mkl` | `faer` |
|---|---|---|---|
| Chippewa p02 | 2D diffusion wave | L1 | L2 (water surfaces bitwise) |
| BaldEagle p19 (no breach), BaldEagle p18 (two areas) | 2D diffusion wave | L1 | L2 |
| Muncie p03 active and iterative variants | 1D FD + 2D diffusion wave | L1 | L2 |
| Muncie p03 dry, p04 dry | 1D FD + 2D diffusion wave | L1 | L1 |
| BaldEagle p19 (no breach) | 2D SWE-ELM | L1 | L2 |
| Chippewa p02 | 2D SWE-ELM | L1 | **not qualified** (0.145 ft) |
| 3ReachUnsteady p02, HagerLatWeir p06 | 1D FV | L1 | L1 |
| MixedFlow p02 | 1D FV | L1 | unqualified (requires `solver.faer_fv_stage`) |
| 3ReachUnsteady p01, JunctionHydraulics p01 and p02 (river crossings) | 1D FV | L1 | **not qualified** (beyond 0.01 ft) |

The table is a Windows result. On Linux x86_64 the 2D-only diffusion wave is qualified at L2 with
oneMKL and with faer against the HEC-RAS 7.0.2 Linux solver, for plans without rain on grid or
reference lines ([Linux qualification](docs/linux-qualification.md)). Covered standalone CPU SWE-ELM configurations can also report L2 with
[certified PCG](docs/cpu-swe-jacobi.md). Other Linux combinations remain unqualified; see [known gaps](docs/known-gaps.md#solvers-and-platforms).

Validate a plan before relying on faer. The per-plan record is
[equivalence/evidence.json](equivalence/evidence.json).

### Performance

The [PERF-1 diffusion wave measurements](docs/perf1-qualification.md) cover four-thread faer,
small-plan routing, Quadro P2200 runs, Courant output hashes and strict L2 results.

The [thread-scaling and memory benchmark](docs/benchmarks/2026-12-04-thread-scaling.md) compares
0.1.1-exp with HEC-RAS 7.0.2 on the nine qualified parity cases (up to 5,391 cells). Against the
unsteady computation time HEC-RAS records, at its default and at its best measured core count, 1D
plans solve 2–15× faster; 2D plans run at 0.6–3.4× HEC-RAS speed with the oneMKL solver and
1.3–11.6× with faer, which later became the default on the standalone diffusion wave. Peak memory is below the HEC-RAS process tree's on every case. The recommended
setting for these small plans is one thread.

**Large diffusion-wave meshes (0.2.0-exp).** Benchmarks on anonymous watersheds, graded against
one-core HEC-RAS 7.0.2 of the same window ([CPU matrix](docs/benchmarks/2026-12-17-unified-sprint.md),
[GPU envelope](docs/benchmarks/2026-12-17-gpu-full-equiv.md),
[GPU stop](docs/benchmarks/2026-12-17-gpu-wave5.md)):

| Plan | Configuration | Wall s | × HEC-RAS 1c / 8c | Envelope ft |
|---|---|---:|---:|---:|
| 980k cells, 3 h | `--solver faer --threads 8` | 646.6 | 6.84 / 1.63 | 0.014 |
| 980k cells, 3 h | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | 195.9 | 22.6 / 5.39 | 0.041 |
| 292k cells, 6 h | `--solver faer --threads 8` | 71.4 | 3.47 / 1.20 | 0.0007 |
| 292k cells, 6 h | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | 40.4 | 6.14 / 2.13 | 0.0020 |
| 138k cells, 2 same-mesh connections, 88 h | `--solver faer --threads 8` | 848.9 | — | 0.0003 |
| Chippewa_2D (public), 816 h | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | 25.2 | — | 0.0 (bitwise) |

The GPU rows use the release defaults, including the certified-inexact Krylov stop at 1e-6 ft. On a
Quadro P2200 the same runs take 294.8 s, 50.7 s and 33.0 s, with byte-identical results. "Envelope"
is the largest `Maximum Water Surface` difference from HEC-RAS. With the stop off
(`FAST_UNSTEADY_GPU_DW_CERT_TOL=off`) the GPU envelope is 0.0142 ft on the 980k-cell plan and
0.00073 ft on the 292k-cell plan, at a higher wall time.

**0.3.0-exp production benchmarks** on the same plans, windows and machines (one or two runs per
entry; native HEC-RAS 7.0.2 baselines: 4,422.4 s 1c / 1,056.1 s 8c on 980k; 248.0 s 1c / 86.0 s 8c
on 292k):

| Plan | Configuration | 0.3.0-exp wall s | × HEC-RAS 1c / 8c | 0.2.0-exp wall s | WSE vs. HEC-RAS |
|---|---|---:|---:|---:|---|
| 980k cells, 3 h | `--solver faer --threads 8` | **372.8** | **11.9 / 2.83** | 646.6 | 0.014 ft env (not L2) |
| 980k cells, 3 h | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | **185.3** | **23.9 / 5.70** | 195.9 | 0.015 ft env / 0.590 ft max series (0.029 ft vs. CPU; not L2) |
| 292k cells, 6 h | `--solver faer --threads 8` | **45.8** | **5.41 / 1.88** | 71.4 | 0.0007 ft env |
| 292k cells, 6 h | `--solver gpu-amg-vram`, GTX 1660 Ti (opt-in) | **34.8** | **7.13 / 2.47** | 40.4 | 0.0006 ft env / 0.0012 ft max series |

- **VRAM-resident GPU SWE-ELM / SWE-LIA (0.3.0-exp, opt-in `solver.gpu_swe`):** on a single node
  (8-core i9-11900K `--solver mkl --threads 8` vs. GTX 1660 Ti, median of 3 runs), a 252k-cell
  SWE-ELM plan with rain (first 0.5 h) solves in **20.86 s** on GPU vs. **122.30 s** on 8-core CPU
  (**5.86×**, ungraded against native; 0.0022 ft max WSE envelope vs. CPU), and BaldEagle p19
  (4,026 cells, 72 h, L2 0.0066 ft) solves in **75.97 s** vs. **81.70 s** (**1.08×**). The
  measured 433-cell Chippewa plans (fixed 20 s SWE-LIA and tight Courant SWE-ELM) stay faster on
  the 8-core CPU (0.41–0.62 s vs. 1.22–1.68 s on GPU). See [docs/gpu-swe-vram.md](docs/gpu-swe-vram.md).
- **Batched multi-GPU / concurrent ensembles (`solve-ensemble`, 0.3.0-exp):** with one shared host
  plan copy and reference-counted static GPU arrays on a single GTX 1660 Ti (6 GB), throughput
  reaches **103.5 storms/h** (1 storm, 34.8 s) → **156.1 storms/h** (4 concurrent storms, 92.3 s,
  2,050 MiB VRAM, 3,147 MiB host RSS) on 292k cells (6 h), and **19.4 → 21.5 storms/h** on 980k
  cells (3 h), with every single-card concurrent storm bitwise identical to running alone.
  Multi-card spreading (`--gpu-devices auto`) is implemented and scheduler-tested with simulated
  devices, and has not yet been tested or timed on real multi-card hardware. See
  [docs/gpu-dw-vram.md](docs/gpu-dw-vram.md).

The experimental VRAM-resident engines admit supported same-mesh connections,
including breach faces. See [DW scope](docs/gpu-dw-vram.md) and
[SWE limitations](docs/gpu-swe-vram.md) for the opt-ins and evidence. Validate each
plan against HEC-RAS.

### Performance options

These options do not change results; each is checked bitwise against the default run.

| Option | Default | Effect |
|---|---|---|
| `--spd-cache-mb N` | 2048 | Per-thread byte budget of the symmetric-solver pattern cache, which reuses the analysis of a repeated sparsity pattern and skips a refactorization when the matrix values are unchanged. It is a ceiling: memory is used only for patterns a run meets. `0` turns the cache off. |
| `--threads N` | 1 | Threads for the SWE-ELM face loops and the standalone 2D diffusion-wave face, cell and row loops. Other engines run one worker. On the qualified SWE-ELM plans every thread count above 1 was slower ([benchmark](docs/benchmarks/2026-12-04-thread-scaling.md)); diffusion wave uses them on meshes of at least 2,048 cells, and at most 4 of them below 10,000 cells. With `--solver mkl` on Linux the count, up to the CPUs the process may use, also applies to oneMKL's factorizations: on the diffusion wave, and from 50,000 cells on SWE-ELM and SWE-LIA (`FAST_UNSTEADY_2D_SWE_MKL_THREADS=0` keeps them on one thread, `=1` lifts the mesh limit). |
| `--faer-threads N` | 1, or `--threads` when no `--solver` is given | Threads for the faer symmetric solver on large systems. `FAST_UNSTEADY_FAER_THREADS` sets the same. |
| `FAST_UNSTEADY_IO_THREADS=N` | every CPU the process may use | Threads that inflate the plan HDF's large datasets on read and compress the results on write. They are separate from the solver's threads, so `RAYON_NUM_THREADS=1` no longer makes reading and writing single-threaded. The files read and written are byte-identical for any count. |
| `--rust-mode strict` | strict | The only mode in this release. |

### Streaming full output

For full output on 2D plans of at least 50,000 cells, the writer copies the plan's stored chunks to a
temporary file beside the output while the solve runs. The diffusion-wave engines (CPU and
`gpu-amg-vram`) also hand over each finished row of the large time series, which is compressed and
written at once and then dropped from memory, so the memory these series take no longer grows with
the number of output rows. Small series, summaries and linked inflows are written at the end, and
the output file appears under its name only when it is complete. The layout and the values are
those of a file written at the end. What is streamed, and what is not yet (SWE-ELM), is described in
[docs/streaming-output.md](docs/streaming-output.md).

The solve report's `hdf_staging` fields measure the work done during the solve: `template_s` includes
the wait for a copy slot, `compress_s` the wait for the compression threads, and `drain_s` is what was
still pending when the solve ended. `phases_s.encode_write` includes that rest and the final writes,
and `writer_handoff` is the time from the finished results to the start of the final write.
`streamed_series` and `streamed_rows` count the series streamed and their rows. These
intervals overlap. Concurrent ensembles share one compression pool and finish at most two files at
once; with the CPU worker options below, each worker compresses and writes its files on its own cores.

### CPU ensembles

To run four independent storms on four eight-core L3 cache domains with a
`release` build, use a fresh output directory and the usual solve flags.

```sh
fast-unsteady solve-ensemble plan.p01.tmp.hdf --solver faer \
  --rain-scales 1,0.9,1.1,1.2 --out-dir storms \
  --cpu-workers 4 --cpu-threads-per-worker 8 --cpu-pin ccd \
  --output-profile envelope-only
```

Use `--output-profile full` for time series. The compact profile supports 2D
diffusion wave, SWE-ELM and SWE-LIA. Storms of a fixed-step SWE-ELM plan that
differ only after model start can share its warm-up with the opt-in
[`--warmup-fork`](docs/warmup-fork.md). Storm IDs and filenames follow input order. For the
equivalent solo faer run, use `solve --threads 8 --faer-threads 8` and the
corresponding `--rain-scale`, with the same build, settings and CPU budget.

- Any CPU option enables bounded execution. Without one, the existing ensemble
  modes are unchanged. Workers default to one per storm in concurrent mode and
  one in sequential mode. With more storms than workers, worker `i` runs storms
  `i`, `i + W`, and so on, with fresh solver state for each storm.
- Threads per worker default to `--threads` or one. Parallel faer uses this
  count unless `--faer-threads` specifies a smaller one. The driver uses its
  own Rayon pool for HDF compression and decompression. The experimental CPU
  AMG solver keeps its separate `FAST_UNSTEADY_AMG_THREADS` setting (default
  one). Keep solver thread overrides within the per-worker budget.
- On Linux, `auto` (default) intersects the calling thread's allowed CPUs with
  L3 cache membership and picks one hardware thread per physical core. It
  spreads workers over caches first, then uses spare disjoint groups in each
  cache. If the topology or capacity is insufficient, it warns and runs
  unpinned. `ccd` requires placement and `none` leaves affinity alone. This
  controls thread placement only. It does not set a NUMA memory policy.
- Inspect `solve_ensemble.cpu_packing.masks` in the final JSON. Empty lists
  mean unpinned. The plan pool shares immutable geometry and tables. Workers
  can reuse the first faer ordering on an identical matrix pattern, while
  factors, hydraulic state and output buffers are private.
- CPU options exclude GPU solvers and `--gpu-devices`. Ensemble solves are
  experimental. For SIMD comparisons use `FAST_UNSTEADY_SUPERNODE_SIMD=base`
  for faer or `FAST_UNSTEADY_AMG_SIMD=base` for CPU AMG products and
  residuals. `avx2` caps either path at AVX2. By default each picks the host
  width at run time, including AVX-512F on supported x86-64 builds.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | I/O or runtime error, for example an output that already exists (nothing is overwritten), a file that cannot be read or written, or an Intel libm that cannot be loaded |
| 2 | Invalid input: a command-line usage error, a value an environment switch does not accept, or an invalid or incomplete bundle |
| 3 | Refused; nothing was written |
| 4 | Completed with omitted outputs: the results HDF is written, but the plan requested outputs the engine does not produce (a restart or initial-conditions file, a DSS record without a writer, Write Detailed, Computation Level Output, additional HDF output variables). The record is `<RESULT_HDF>.omitted_outputs.json`; see [omitted outputs](docs/omitted-outputs.md). `capabilities` also exits 4 for a supported plan with omissions. |

## Build from source

Rust 1.89 or later. The pure Rust build needs no external library.
Without oneMKL, build with `--features faer` as shown below or the CLI will refuse 2D plans.

```sh
cargo build --release -p ras-commander-fast-unsteady-cli --features faer
```

The shipped configuration (`--features release`) also links oneMKL. Stage the pinned oneMKL
2026.1.0 runtime and import library first, then point the linker at it:

```sh
python -I scripts/fetch-onemkl.py build/onemkl
# Windows: set LIB to build\onemkl\lib;  Linux: set RUSTFLAGS to -L build/onemkl/lib
cargo build --release -p ras-commander-fast-unsteady-cli --features release
```

For the HEC-RAS 6.6 build, stage oneMKL 2021.3.0 instead
(`python -I scripts/fetch-onemkl.py build/onemkl-2021 --version 2021.3.0`), link against it, and
build into a separate target directory.

At run time the oneMKL files in `build/onemkl/runtime` must sit next to the executable or on the
library search path.

## Repository layout

| Crate | Purpose |
|---|---|
| `ras-commander-fast-unsteady-cli` | The `fast-unsteady` binary: `inspect`, `capabilities`, `early-check`, `solve`, `solve-ensemble`, `solve-dag`, `advise`, `time`, `strip-results`, `describe`. |
| `ras-commander-fast-unsteady-bundle` | Pre-solve bundle reader, validation and the refusal framework. |
| `ras-commander-fast-unsteady-fd1d` | 1D finite-difference engine. |
| `ras-commander-fast-unsteady-fv1d` | 1D finite-volume engine. |
| `ras-commander-fast-unsteady-2d` | 2D diffusion-wave, SWE-ELM and SWE-LIA engines. |
| `ras-commander-fast-unsteady-linalg` | Linear-solver backends (skyline, oneMKL PARDISO, faer). |
| `ras-commander-fast-unsteady-results` | Results writer in the HEC-RAS plan HDF layout. |
| `ras-commander-fast-unsteady-h5` | Pure-Rust HDF5 image reading and writing. |
| `ras-commander-fast-unsteady-accel-abi` | Accelerator plugin ABI, device probe and memory-budget guard. |
| `ras-commander-fast-unsteady-gpu-dw-cuda` | Opt-in CUDA AGMG solver plugin loader and VRAM-resident diffusion-wave driver (`--solver gpu-amg`, `gpu-amg-vram`). |

## Project files

[Documentation site](https://rascommander.info/fastunsteady/) · [CHANGELOG](CHANGELOG.md) · [Known gaps](docs/known-gaps.md) · [Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## License and citation

MIT, Copyright (c) 2026 William M. Katzenmeyer. Release archives also contain Intel oneMKL,
under Intel's license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you publish results produced with this engine, say so, name the solver and the validation result
against HEC-RAS for the models used, and consider citing RAS Commander
([citation guide](https://rascommander.info/ras/cite/)).
