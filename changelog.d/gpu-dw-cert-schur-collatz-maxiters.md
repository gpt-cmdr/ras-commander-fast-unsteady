### VRAM-resident backend: iteration cap no longer steers the solver, hierarchy rebuild guards, opt-in strict stop

- `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` is a cap only. The adaptive V-PCG probe is
  `min(max_iters, 160)` iterations (was 160 clamped to `max(16, max_iters / 2)`, so cap 100
  escalated at 50; `FAST_UNSTEADY_GPU_AMG_SWITCH_ITERS` overrides it), K-top2 latches
  after two escalations in a row under every cap, and a latched solver re-probes V-PCG after 20
  K-solves or one fast K-solve (`FAST_UNSTEADY_GPU_AMG_K_REPROBE`). Solves that end below both caps
  give bitwise-identical results under caps 100 and 1000.
- The frozen AGMG hierarchy is also rebuilt on a wetting front (more than 2 % of the level-0
  off-diagonals that were zero at the build now nonzero, `FAST_UNSTEADY_GPU_AMG_REBUILD_WET_FRAC`),
  on a time-step drift beyond a factor 4 (`FAST_UNSTEADY_GPU_AMG_REBUILD_DT_RATIO`), and at tighter
  iteration-growth thresholds (`FAST_UNSTEADY_GPU_AMG_LEGACY_DEGRADE=1` restores the old ones).
- `FAST_UNSTEADY_GPU_AMG_CERT_STRICT=1` (default `0`) makes the early stop of the linear solve use
  a proven bound on its stage error, the 1-ring Schur-Collatz barrier, and forms the Q0.16 smoother
  weights with a round-down division. It is slower. The default keeps the faster
  `max |r_i| / max(surf_i, 0.1 |Omega_i|)` estimate, which is not a bound at sliver and dry cells
  (`docs/known-gaps.md`). `FAST_UNSTEADY_GPU_DW_CERT_MODE` (`legacy-floor`, `row-sum`,
  `schur-collatz`) selects the stop by itself.
- `engine_report.gpu_amg.vram_dw` adds `cert_mode`, the counts of how solves ended
  `cert_accept.{norm_only, cert_only, both, none}`, `cert_sliver_cells` and the hierarchy rebuild
  reasons `rebuilds.{wet, dt, iters}`, carried by a new optional plugin export
  `fu_gpu_dw_solver_stats`. New CUDA unit test `cuda/test_cert_rtz.cu` (built by
  `build_plugin.sh`) for the strict path, and a cap-invariance test in `test_c_abi`.
