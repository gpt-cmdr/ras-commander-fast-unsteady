# ras-commander-fast-unsteady

![status: experimental](https://img.shields.io/badge/status-experimental-orange)
![version: 0.1.1-exp](https://img.shields.io/badge/version-0.1.1--exp-blue)
![license: MIT](https://img.shields.io/badge/license-MIT-green)

An experimental Rust unsteady-flow engine for RAS Commander. It reads a HEC-RAS 7.0.2 pre-solve plan
bundle and writes a `Results/Unsteady` tree in the HEC-RAS plan HDF layout, so RAS Commander's
`Hdf*` readers open its output like a native run.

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
| L2 (within 0.01 ft) | Maximum water-surface difference ≤ 0.01 ft, plus flow and volume checks. A 2D `Min`/`Max Water Surface` row whose selected cell changes only because a cell sits at its wet threshold is graded by membership ([argmin-threshold rule](docs/argmin-threshold-rule.md)). |
| L3 (statistical) | The distribution of differences is within the documented statistical bounds. |

The per-plan record is [equivalence/evidence.json](equivalence/evidence.json).

## Install

Download the archive for your platform from the GitHub Release. Each archive holds the
`fast-unsteady` executable, the oneMKL runtime it needs, `LICENSE`, `THIRD_PARTY_NOTICES.md` and
the Intel license texts. Keep the files together in one folder.

Release archives are large (several hundred MB unpacked) because they include the oneMKL runtime.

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
fast-unsteady capabilities path\Project.p04.tmp.hdf            # exit 3 if any feature is refused, 4 if outputs would be omitted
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

The table is a Windows result. A Linux build gives L2 on the same Chippewa p02 diffusion-wave plan
(one thread, oneMKL, Rust math library; the no-rain fixed-step control has 69 of 84 datasets
bitwise). Linux builds are experimental; see [known gaps](docs/known-gaps.md#solvers-and-platforms).

Validate a plan before relying on faer. The per-plan record is
[equivalence/evidence.json](equivalence/evidence.json).

### Performance

The [thread-scaling and memory benchmark](docs/benchmarks/2026-12-04-thread-scaling.md) compares
0.1.1-exp with HEC-RAS 7.0.2 on the nine qualified parity cases (up to 5,391 cells). Against the
unsteady computation time HEC-RAS records, at its default and at its best measured core count, 1D
plans solve 2–15× faster; 2D plans run at 0.6–3.4× HEC-RAS speed with the default oneMKL solver and
1.3–11.6× with faer. Peak memory is below the HEC-RAS process tree's on every case. The recommended
setting is one thread.

### Performance options

These options do not change results; each is checked bitwise against the default run.

| Option | Default | Effect |
|---|---|---|
| `--spd-cache-mb N` | 256 | Per-thread byte budget of the symmetric-solver pattern cache, which reuses the analysis of a repeated sparsity pattern and skips a refactorization when the matrix values are unchanged. `0` turns the cache off. |
| `--threads N` | 1 | Worker threads for the SWE-ELM face loops. Other engines run one worker. Keep the default: on the qualified SWE-ELM plans every thread count above 1 was slower ([benchmark](docs/benchmarks/2026-12-04-thread-scaling.md)). |
| `--rust-mode strict` | strict | The only mode in this release. |

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | I/O or runtime error, for example an output that already exists (nothing is overwritten), a file that cannot be read or written, or an Intel libm that cannot be loaded |
| 2 | Invalid input: a command-line usage error, a value an environment switch does not accept, or an invalid or incomplete bundle |
| 3 | Refused; nothing was written |
| 4 | Completed with omitted outputs: the results HDF is written, but the plan requested outputs the engine does not produce (a restart or initial-conditions file, a DSS output file, Write Detailed, Computation Level Output, additional HDF output variables). The record is `<RESULT_HDF>.omitted_outputs.json`; see [omitted outputs](docs/omitted-outputs.md). `capabilities` also exits 4 for a supported plan with omissions. |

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

For the HEC-RAS 6.6 build, stage oneMKL 2021.3.0 instead
(`python -I scripts/fetch-onemkl.py build/onemkl-2021 --version 2021.3.0`), link against it, and
build into a separate target directory.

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
