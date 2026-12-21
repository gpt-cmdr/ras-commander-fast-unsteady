### SWE-ELM and SWE-LIA: threaded non-solver sweeps

- The step's face evaluation (area, known transport, weights, face stage and friction), its
  prior-target and iterate-storage rows, and its node, terminal and face velocity refreshes now
  run as deterministic element maps on the worker pool. Each element writes only its own slots.
  The first error reported is still the one at the lowest index.
- The residual and correction maxima are joined in index order from fixed chunks, so the value
  and cell picked match the serial scan at any thread count. Results are bitwise unchanged.
- The per-step scratch vectors and a spare state are kept between steps instead of reallocated.
  SWE-LIA skips the node-sector refresh it never reads.

### Diffusion wave: opt-in Fenchel dual gate and multirate alias (both off by default)

- `FAST_UNSTEADY_2D_FENCHEL_GATE=1` (with `FAST_UNSTEADY_2D_FENCHEL_KAPPA`) computes the
  M-matrix bound `|d|_inf <= max_i |r_i| / A_i` on plain steps. These are steps with no interior
  cells, held cells, moving gates, ASPIN block or native iteration cap.
- When the bound is below kappa times the stage tolerance, the gate skips the unconditional
  first solve or a further outer iteration. A `[fenchel-gate]` line reports the steps, checks,
  skips and solves.
- The gate is not bitwise, so it stays off by default.
- `FAST_UNSTEADY_2D_FLUXREG_IMR=1` is an alias of `FAST_UNSTEADY_SCREENING_MULTIRATE=1`. Either
  still needs `--allow-unqualified-feature solver.multirate_screening`.
- With both switches off, diffusion-wave output is unchanged.
