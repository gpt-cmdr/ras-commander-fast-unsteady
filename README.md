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
| L2 (within 0.01 ft) | Maximum water-surface difference ≤ 0.01 ft, plus flow and volume checks. |
| L3 (statistical) | The distribution of differences is within the documented statistical bounds. |

The per-plan record is [equivalence/evidence.json](equivalence/evidence.json).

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

Two benchmarks measure fast-unsteady against the unsteady computation time HEC-RAS 7.0.2 records.
Each result applies to the models and sizes it covers.

- **Small qualified cases.** The [thread-scaling and memory benchmark](docs/benchmarks/2026-12-04-thread-scaling.md)
  covers 0.1.1-exp on the nine qualified parity cases (up to 5,391 cells). It compares against HEC-RAS
  at its default and at its best measured core count.
  - 1D plans solve 2–15× faster.
  - The small 2D plans (354–5,391 cells) run at 0.6–3.4× HEC-RAS speed with the default oneMKL solver
    and 1.3–11.6× with faer.
  - Peak memory is below the HEC-RAS process tree's on every case.
- **One large 2D model.** The [UPGU3 benchmark](docs/benchmarks/2026-12-06-upgu3-scale.md) covers a
  development build after 0.1.1-exp. The model is a 292,677-cell diffusion-wave model from a FEMA eBFE
  study, derived without rain, run at one thread.
  - Against HEC-RAS at one core over 0–24 h, faer is 1.84× faster and oneMKL 1.08×; over 0–48 h oneMKL
    is 1.39× faster.
  - Against HEC-RAS at its default core setting (0–24 h), faer is level (0.99×) and oneMKL is slower
    (0.58×).
  - HEC-RAS's plan pre-compute (about 3,900 s on this model) is still needed to build the pre-solve
    bundle, so the saving is in the unsteady phase only.
  - **The stock release refuses UPGU3** (`geometry.calibration_region_output`): the model has a
    land-cover calibration region, and that output is not written yet. The measured build added one
    line that accepts calibration regions on the 2D-only diffusion-wave path. The page describes this,
    and gives an indicative adjustment for the region accounting fast-unsteady skips.

The recommended setting is one thread.
- **For speed:** choose `--solver faer`, after validating the plan with it. On UPGU3, faer reproduced
  HEC-RAS's water surface within one float32 unit in the last place, with the same number of
  iterations at every step.
- **For the closest match:** keep `--solver mkl`, the default. On UPGU3 over 0–24 h, mkl's water
  surface, flow values, wet/dry extent and per-step solver records were bitwise identical to HEC-RAS.
  The output differences that remain are listed on the benchmark page.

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
