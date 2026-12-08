# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
`-exp` marks an experimental release.

## Unreleased

### Diagnostics (observe-only, off by default)

Neither changes a result, a solver decision or an output file; each prints to stderr.

- `FAST_UNSTEADY_VOLUME_AUDIT=1`: one line per accepted CPU/hybrid diffusion-wave step with the
  volume defect `ΔV - Δt·BC`, the residual sum it must equal, `Σ|r|` split into wet and dry cells,
  and a flag when a dry cell would fail the wet-cell volume test. The acceptance test skips dry
  cells, so an accepted step can create water; a two-cell test reproduces 1,027 ft³ created out of
  15,000 ft³. This has not been compared with HEC-RAS's own volume accounting. Not collected on the
  VRAM-resident GPU path.
- `FAST_UNSTEADY_AMG_QUALITY_LOG=1` (CPU `--solver amg`): after each solve, the distribution of the
  storage-independent bound `max(t_i, t_j) / w_ij` over the frozen first-pass pairs, beside the
  iteration count. It does not drive rebuilds.

### Tests

- The serial and parallel symmetric pressure products are compared bit for bit on rows long enough
  to run the group-of-four loop, which the rectangular-grid determinism test never reached.

### Scope guard

- Plans with land-cover calibration regions (`LCMann Region` in the geometry) are refused with
  `geometry.calibration_region_output` on the 2D-only diffusion-wave and SWE-ELM paths, which do
  not write the `Calibration Regions` group of unsteady time series HEC-RAS writes for them
  (volume, water-surface statistics, perimeter and internal flows, roughness factor). Before, such
  plans were accepted and their results lacked those datasets; the regional Manning's n reaches the
  solver through the preprocessed values, so hydraulics were unaffected. The coupled 1D + 2D
  diffusion-wave path, which writes the group for a dry mesh, still accepts them.
  `fast_unsteady_2d::route::solve` applies the same rule to callers that skip the capability
  report. No previously qualified plan is refused.

## 0.1.1-exp (2026-12-04)

Performance release. Not for regulatory use (see the README). Every change below keeps the results
of 0.1.0-exp bit for bit with the default options; the qualification matrix is re-run on the release
build before tagging.

### Linear solvers

- faer comes from `faer-fast` 0.24.401 on crates.io, a fork of faer 0.24.4. Its pre-permuted
  numeric plan gathers each refactorization's values into the structure built at analysis instead
  of permuting the matrix again; the factors are bitwise those of faer 0.24.4.
  `FAST_UNSTEADY_FAER_DIRECT=0` restores the 0.24.4 call path.
- The symmetric-solver pattern cache and the equal-value factor skip are on by default for both
  solvers: a repeated sparsity pattern reuses its analysis, and an unchanged matrix is not factored
  again. The cache is bounded per thread by bytes (default 256 MiB, `--spd-cache-mb N`, `0` turns
  it off) and by entries. `engine_report.spd_reuse` reports its counters.
- A non-positive Cholesky pivot is reported as the same zero-based row on faer's simplicial and
  supernodal factorizations and on both analysis paths.
- `engine_report.solver_choice` says whether the solver was the default or requested, on every
  route. `engine_report.faer` records the faer options and how many analyses were simplicial or
  supernodal.

### 2D engines

- Exact memos and indexes in the diffusion-wave and SWE-ELM inner loops: a per-face section memo,
  precomputed trace edge vectors, flat SWE-ELM terminal fields, and reuse of the diffusion-wave
  active domain while the wet set and boundary cells are unchanged. `FAST_UNSTEADY_2D_OFF` turns
  them off for checking.
- `--threads N` gives the SWE-ELM face loops N workers (default 1). The result is bitwise the
  one-thread result. On the qualified SWE-ELM plans (354 and 3,439 cells) every thread count above 1
  was slower, so keep the default
  ([benchmark](docs/benchmarks/2026-12-04-thread-scaling.md)).

### Command line

- `--rust-mode strict` is accepted and is the only mode in this release.
- `--backend` and `--fv-backend` remain deprecated aliases of `--solver`.

### Packaging

- The crates depend only on crates.io packages, so they can be published there.

## 0.1.0-exp (internal prerelease, not published)

First experimental release. Not for regulatory use (see the README).

### Engines

- 1D finite difference, 1D finite volume, 2D diffusion wave, 2D SWE-ELM, and 1D finite difference
  coupled to 2D diffusion wave through lateral weirs, for the qualified plan classes listed in
  [equivalence/evidence.json](equivalence/evidence.json).
- 2D diffusion wave with two 2D flow areas joined by the qualified SA/2D Dam connection (BaldEagle
  p18 form). Other multi-area plans are refused with `geometry.2d_multiple_areas` or
  `route.model_rejected`.
- Unsupported features are refused before any output is written, including dam and levee breach,
  gridded meteorology, SWE-LIA, and the other keys in [docs/known-gaps.md](docs/known-gaps.md).

### Linear solvers

- Every release binary contains both oneMKL PARDISO and faer, selected at run time with
  `--solver mkl|faer`. `--backend` and `--fv-backend` remain as aliases.
- **oneMKL is the default** for 1D finite volume, 2D, and 1D finite-difference plans that select the
  PARDISO solver. It is the parity backend.
- faer is opt-in. It is faster at the linear solve but **not bitwise** against HEC-RAS on SWE-ELM
  and some 1D finite-volume plans, and it is within 0.01 ft (L2) on the 2D diffusion-wave test plans.
- The per-plan backend selection that would use faer for diffusion-wave plans where it reaches L2 or
  better is not in this release; oneMKL stays the default everywhere.
- `solve` reports the solver in `engine_report.solver`.

### Threads

- SWE-ELM runs one worker thread. The multi-threaded SWE-ELM face loops (`--threads`) are not in this
  release: on the Windows timing host they were slower than one thread.
- oneMKL runs with its **sequential threading layer** (`mkl_sequential`), selected at start-up. At
  one thread it gives the same results as the OpenMP layer the qualification used and is no slower,
  and it needs no OpenMP runtime, so none is shipped.

### Packaging

- Crates renamed to `ras-commander-fast-unsteady-*`. The library names (`fast_unsteady_*`) and the
  `fast-unsteady` executable name are unchanged.
- Release archives for Windows and Linux x86-64 include the oneMKL 2026.1.0 runtime (sequential
  layer, from the pinned PyPI wheels, verified by SHA-256) and the Intel Simplified Software License
  text. **The archives are much larger than a pure-Rust build**, several hundred MB unpacked.
- The experimental 1D bundle-preparation crate is not part of this release.
- Linux builds are experimental: the Linux parity qualification covers the 1D finite-difference
  engine with the pure-Rust math only.
- crates.io publishing is prepared but disabled.
- MIT license (Copyright (c) 2026 William M. Katzenmeyer); third-party notices in
  `THIRD_PARTY_NOTICES.md`.
