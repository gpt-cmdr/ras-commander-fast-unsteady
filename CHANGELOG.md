# Changelog

All notable changes are listed here. Versions follow [Semantic Versioning](https://semver.org/);
`-exp` marks an experimental release.

## Unreleased

### Correctness guards and observer-only telemetry

Intended to be parity-neutral; no numerical path changes on any finite or best-iterate-rescued
solve. The full 31-plan HEC-RAS parity sweep has not yet been re-run on this branch.

- fd1d refuses a step that is accepted with a non-finite solution, with
  `engine.nonfinite_solution` (exit 3), instead of accepting it. The convergence maxima are built
  with `>`, which a `NaN` never wins, so a zero leading pivot could pass the convergence test with
  every increment `NaN`. The check runs at acceptance, after the native best-iterate rule has
  chosen the step's state: a non-finite last iteration that an earlier finite iteration replaces
  is unchanged. A step is refused when it is accepted as converged with any non-finite
  increment, or when the accepted stage change, flow change or storage-area change is non-finite.
  A zero diagonal met in back substitution (the specified arithmetic writes zero) is counted, not
  refused.
- The unwired fd1d table-extension veto (`AssemblyFlags.extension`) is unchanged and still never
  set; stages above a cross-section table are now counted (`telemetry.above_table_assemblies`,
  `above_table_nodes` in the fd1d `engine_report.summary`). Whether native blocks convergence
  there awaits a native 7.0.2 case.
- New observer-only counters for steps accepted without converging, in `engine_report`: fd1d
  best-iterate restores (`telemetry.best_iterate_restores`); for coupled 1D/2D runs
  `nonconvergence.coupling_sweeps` (discarded sweeps, steps at the retry cap, and steps whose
  flow error was still above tolerance there) and `nonconvergence.coupled_river`; for SWE-ELM
  `nonconvergence.swe_elm_sweeps.sweep_cap_hits`. The counters tally solver sweeps, including
  discarded coupling sweeps and warm-up.
- `solve` and `capabilities` check that the plan HDF can be copied into the results file (no
  references, variable-length types, external storage, null dataspaces, unsupported filters, or a
  header field too small for an attribute or name) before the engine runs, and refuse with
  `input.plan_hdf_not_copyable` and exit 3. This reads the plan HDF and decodes metadata only
  (without decoding dataset payloads), so each `solve` and `capabilities` now reads the plan HDF
  one more time; a failure decoding a dataset's values is still found after the solve. In
  `solve` the time is reported as `phases_s.preflight` and is recorded outside `total_s`, so
  process wall time rises by that amount while `total_s` does not. The HDF writer now refuses,
  instead of truncating, an attribute message over 65535 bytes (or an attribute name or datatype
  that does not fit its field), a link name over 255 bytes, and the other narrow header fields
  (`writer::validate`); a dataset with a wide element and no explicit fill value is not refused.
- Structure regime exits name the structure, regime, simulation time, head and margin to the
  qualified range: storage connections (`coupling.rs`), mesh connections
  (`mesh_connection.rs`), and fd1d `engine.structure_flow`. The exits themselves are unchanged.
  The two `ogee_ratio` tables are pinned by tests: storage connections still refuse above the
  design head, mesh connections continue to 1.6.

### Documentation

- The README gains "How the rules were found": some rules were identified by inspecting HEC-RAS
  program files and its behavior while running, then checked against HEC-RAS results.

### faer solver (opt-in `--solver faer`)

- `FAST_UNSTEADY_FAER_ORDERING` gains `auto` (now the default) and `auto:N`: AMD for patterns of
  at most 30,000 rows, Nested Dissection above. Every pattern of 30,000 rows or fewer is
  ordered and factored exactly as before, so every qualified plan (all at most 5,391 cells)
  keeps its bits. Solvers that re-analyse per wet set or local grid (DW active domain, DW
  partial grid, SWE-ELM partial pressure) keep AMD under `auto`, because Nested Dissection's
  analysis costs 4-8x AMD's. `amd` restores the previous behaviour at every size.
- `FaerSpdSolver::factor` skips its O(nnz) pattern comparison when the caller passes the same
  pattern buffers that last passed it (debug builds still compare in full). Bitwise unchanged.
- New benchmark `examples/faer_sprint1_bench.rs` (min / median / max over repeats, solution-bit
  dumps for cross-build SHA-256 parity).
- `FAST_UNSTEADY_FAER_PRECISION` defaults to `auto` (`PrecisionMode::AutoMixed`). Fixed-pattern
  u32 direct solves with at least 400,000 rows try diagonally equilibrated f32 Cholesky with up
  to six f64 PCG iterations. A mixed solution is accepted when its recomputed relative residual
  is at most `1e-12` in both the original and equilibrated norms. Failures fall back to f64
  Cholesky. After two consecutive failures, the pattern uses f64 until the next analysis.
  Below 400,000 rows and on variable patterns, `auto` keeps the f64 results bit for bit.
  `auto:N` sets a custom cutoff, `f32-pcg` removes the cutoff, and `f64` or an unrecognized setting
  selects direct f64 at every size. The public API includes `PrecisionMode`,
  `FaerSpdSolver::with_precision_mode`, `AUTO_MIXED_MIN_ROWS`, and `MixedStats`. Solver stats
  reports include `faer.mixed_solve` and `faer.mixed_fallback`.

### Documentation

- The engine's short name is now **fun** (Fast UNsteady), introduced in the README. Only the prose
  name changes: the repository, crates, the `fast-unsteady` binary, CLI options, JSON field names
  and recorded benchmark data keep their existing names.

### Opt-in CPU AMG qualification

- CPU AMG (`--solver amg`) is marked not qualified on the 2D SWE-ELM route. The 2026-12-08
  equivalence sweep against HEC-RAS 7.0.2 found an L2 failure on Chippewa p02 SWE-ELM (sediment
  off): the maximum WSE difference was 0.371 ft and the maximum relative flow difference was
  0.44 %, with no fail-closed counter events. The default solver matches HEC-RAS bitwise on that
  plan. The README, `docs/known-gaps.md` and `equivalence/cpu-amg.json` (`route_qualification`,
  `equivalence_sweeps`) record the result. The default solver is unchanged.

### Scope guard

- Refuse CPU AMG (`--solver amg`) on the 2D SWE-ELM route with
  `solver.amg_route_unqualified` and exit code 3 before writing results. Use the default
  solver for SWE-ELM plans. Diffusion-wave routes still accept AMG.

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
