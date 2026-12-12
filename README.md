# ras-commander-fast-unsteady

![status: experimental](https://img.shields.io/badge/status-experimental-orange)
![version: 0.1.1-exp](https://img.shields.io/badge/version-0.1.1--exp-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

An experimental Rust unsteady-flow engine for RAS Commander, called **fun** (Fast UNsteady) for
short. It reads a HEC-RAS 7.0.2 pre-solve plan bundle and writes a `Results/Unsteady` tree in the
HEC-RAS plan HDF layout, so RAS Commander's `Hdf*` readers open its output like a native run.

> *Why "fun"?* By our naming pattern (fp = fast-preprocess, fpc = fast-precompute), this engine
> would have been "fu". A hydraulic solver shouldn't sound annoyed with its users, so we added an
> "n". Unsteady-flow modelling has rarely been described as fun. Now it is.

The repository, crates, binary (`fast-unsteady`), CLI options and JSON field names keep their
existing names; "fun" is only the short name in prose.

> **Not for regulatory use.** This engine is not HEC-RAS. It is not produced, reviewed or endorsed by
> the U.S. Army Corps of Engineers Hydrologic Engineering Center. It is not recognized for
> regulatory use, including FEMA flood studies, permitting or certification, or any submittal that
> requires HEC-RAS. Use the official HEC-RAS programs for that work.
>
> Parity on the published test models does not prove parity on your model. Validate each model
> against official HEC-RAS before relying on the results. Which solver to use for a purpose is the
> responsible professional engineer's decision.

## What it runs

| Engine | Status in 0.1.1-exp |
|---|---|
| 1D finite difference | Qualified plan classes, whole-file bitwise (L1) on the published examples |
| 1D finite volume | Qualified plan classes, L1 or L2 (see [equivalence](equivalence/README.md)) |
| 2D diffusion wave | Qualified plans, including one-area meshes and two areas joined by the qualified SA/2D Dam connection |
| 2D SWE-ELM | Qualified structure-free and level-pool plans |
| 1D finite difference coupled to 2D diffusion wave | Lateral weirs to one 2D area |

Everything else is **refused before any output is written**, with a named reason such as
`plan.breach` or `event.meteorology`. The engine never approximates an unsupported feature. See
[docs/known-gaps.md](docs/known-gaps.md).

## Parity levels

| Level | Meaning |
|---|---|
| L1 (exact) | Every compared result dataset and nonvolatile summary attribute is bitwise identical to HEC-RAS 7.0.2 at one core. |
| L2 (within 0.01 ft) | Maximum water-surface difference ≤ 0.01 ft, plus flow and volume checks. |
| L3 (statistical) | The distribution of differences is within the documented statistical bounds. |

The per-plan record is [equivalence/evidence.json](equivalence/evidence.json).

## How the rules were found

Some rules were identified by inspecting HEC-RAS program files and its behavior while running, then checked against HEC-RAS results.

Which plans were compared with HEC-RAS results, and what each comparison showed, is recorded in the [equivalence/](equivalence/) folder. [evidence.json](equivalence/evidence.json) is the main record; other files there, such as [cpu-amg.json](equivalence/cpu-amg.json), hold further comparisons.

## Install

Download the archive for your platform from the GitHub Release. Each archive holds the
`fast-unsteady` executable, the oneMKL runtime it needs, `LICENSE`, `THIRD_PARTY_NOTICES.md` and
the Intel license texts. Keep the files together in one folder.

Release archives are large (several hundred MB unpacked) because they include the oneMKL runtime.

## Use

```powershell
fast-unsteady capabilities path\Project.p04.tmp.hdf            # exit 3 if any feature is refused
fast-unsteady solve path\Project.p04.tmp.hdf --out out\Project.p04.hdf
fast-unsteady solve path\Project.p04.tmp.hdf --out out\Project.p04.hdf --solver faer
```

From RAS Commander, run official HEC-RAS by default and opt in to the Rust engine per call. The
RAS Commander integration and the validation workflow (`RasValidate.compare_engines`) are documented
at [rascommander.info](https://rascommander.info/).

### Linear solvers

| `--solver` | Library | Notes |
|---|---|---|
| `mkl` (default) | Intel oneMKL PARDISO 2026.1 | The parity backend: every L1 claim that uses PARDISO is made with it. |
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
| MixedFlow p02 | 1D FV | L1 | refused (downstream stage hydrographs need oneMKL) |
| 3ReachUnsteady p01, JunctionHydraulics p01 and p02 (river crossings) | 1D FV | L1 | **not qualified** (beyond 0.01 ft) |

Validate a plan before relying on faer. The per-plan record is
[equivalence/evidence.json](equivalence/evidence.json).

### Performance

The [thread-scaling and memory benchmark](docs/benchmarks/2026-12-04-thread-scaling.md) compares
0.1.1-exp with HEC-RAS 7.0.2 on the nine qualified parity cases (up to 5,391 cells). Against the
unsteady computation time HEC-RAS records, at its default and at its best measured core count, 1D
plans solve 2–15× faster; 2D plans run at 0.6–3.4× HEC-RAS speed with the default oneMKL solver and
1.3–11.6× with faer. Peak memory is below the HEC-RAS process tree's on every case. The recommended
setting is one thread.

### Opt-in CPU AMG

Select CPU AMG with `--solver amg` for diffusion-wave pressure systems. The shipped default
is oneMKL.

> **Not qualified on the 2D SWE-ELM route.** In the 2026-12-08 equivalence sweep,
> AMG failed L2 on Chippewa p02 SWE-ELM (sediment off). The maximum WSE difference was
> 0.371 ft and the maximum relative flow difference was 0.44 %. The default solver matches
> HEC-RAS 7.0.2 bitwise on that plan. AMG passed on one SWE-ELM plan (BaldEagle p19, no breach).
> `--solver amg` on SWE-ELM exits with code 3 and `solver.amg_route_unqualified` before writing
> results. Use the default solver for SWE-ELM plans. See [`route_qualification`](equivalence/cpu-amg.json).

In the earlier qualification, 7 of 9 plans exercised AMG, all at L2; 2 Muncie plans make no
pressure solves and serve as controls.
The [CPU AMG records](equivalence/cpu-amg.json) report results against HEC-RAS 7.0.2 and faer.
For the no-breach BaldEagle p19 SWE-ELM case, the maximum WSE difference against faer
rose from 0.00384521484375 ft to 0.0048828125 ft. The case remains L2.

Multithreaded AMG (`FAST_UNSTEADY_AMG_THREADS`) uses the parallel colored smoother only for
pressure systems of at least 65,536 rows. That path has been shown bitwise deterministic
only on synthetic systems. Its L2 parity on a hydraulic model is unproven. All seven plans
that exercise AMG are below that size and use the sequential smoother.

In the one-thread synthetic benchmark, AMG's full refresh plus solve was 2.5x and 5.3x
faster than faer AMD at 100k and 500k rows, respectively. It was 1.7x and 3.0x faster
than faer nested dissection at those sizes. Across the seven plans that exercise AMG,
end-to-end elapsed time was 1.1–3.8x the default oneMKL time, with lower peak working
set on every plan. The two Muncie control plans make no pressure solves, so AMG doesn't
affect their run time. The recorded timings predate the convergence fixes.

### Performance options

These options do not change results; each is checked bitwise against the default run.

| Option | Default | Effect |
|---|---|---|
| `--spd-cache-mb N` | 1024 | Per-thread byte budget of the symmetric-solver pattern cache, which reuses the analysis of a repeated sparsity pattern and skips a refactorization when the matrix values are unchanged. `0` turns the cache off. |
| `--threads N` | 1 | Worker threads for the SWE-ELM face loops. Other engines run one worker. Keep the default: on the qualified SWE-ELM plans every thread count above 1 was slower ([benchmark](docs/benchmarks/2026-12-04-thread-scaling.md)). |
| `--rust-mode strict` | strict | The only mode in this release. |

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Usage or I/O error |
| 2 | Invalid bundle |
| 3 | Refused; nothing was written |

## Build from source

Rust 1.88 or later. The default build is pure Rust and needs no external library:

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

At run time the oneMKL files in `build/onemkl/runtime` must sit next to the executable or on the
library search path.

## Repository layout

| Crate | Purpose |
|---|---|
| `ras-commander-fast-unsteady-cli` | The `fast-unsteady` binary: `inspect`, `capabilities`, `solve`, `time`, `strip-results`. |
| `ras-commander-fast-unsteady-bundle` | Pre-solve bundle reader, validation and the refusal framework. |
| `ras-commander-fast-unsteady-fd1d` | 1D finite-difference engine. |
| `ras-commander-fast-unsteady-fv1d` | 1D finite-volume engine. |
| `ras-commander-fast-unsteady-2d` | 2D diffusion-wave and SWE-ELM engines. |
| `ras-commander-fast-unsteady-linalg` | Linear-solver backends (skyline, oneMKL PARDISO, faer). |
| `ras-commander-fast-unsteady-results` | Results writer in the HEC-RAS plan HDF layout. |
| `ras-commander-fast-unsteady-h5` | Pure-Rust HDF5 image reading and writing. |

## Project files

[CHANGELOG](CHANGELOG.md) · [Known gaps](docs/known-gaps.md) · [Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## License and citation

MIT, Copyright (c) 2026 William M. Katzenmeyer. Release archives also contain Intel oneMKL,
under Intel's license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you publish results produced with this engine, say so, name the solver and the validation result
against HEC-RAS for the models used, and consider citing RAS Commander
([citation guide](https://rascommander.info/ras/cite/)).
