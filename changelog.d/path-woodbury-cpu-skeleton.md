### Path refactorization (on by default) and refined Path-Woodbury Newton solves (opt-in), CPU faer

Two ways to avoid a full factorization when a repeated Newton solve changes only some entries of
the last factored matrix:

- Path refactorization, now on by default (`FAST_UNSTEADY_FAER_PATH_REFACTOR=0` turns it off),
  refactors only the supernodes that hold a changed entry
  and their elimination-tree ancestors, and keeps the other blocks of the factor. The factor is
  bitwise that of a full factorization, at any number of changed entries. Results were bitwise
  equal to the default at the same thread count on a 36 h window of a 292k-cell plan and a 3 h
  window of a 980k-cell plan (4 and 8 threads), and on a 3 h window of a 1M-cell plan (4
  threads). At 8 threads the first takes 2,083 s instead of 2,375 s and the second 479 s instead
  of 573 s. A 6 h window of the 292k-cell plan is unchanged at 8 threads and 5% faster at one.
- `FAST_UNSTEADY_FAER_WOODBURY=1` (or a rank limit such as `128`) keeps the factor and applies a
  low-rank update along the elimination-tree paths of the changed diagonals. Each solution is now
  refined in FP64 on the residual of the new matrix, for at most two steps
  (`FAST_UNSTEADY_FAER_WOODBURY_REFINE`, `_REFINE_TOL`). The solver refactors when the
  componentwise backward error stays above `FAST_UNSTEADY_FAER_WOODBURY_TOL` (now `1e-14`; it
  was `1e-8` of the right-hand side's norm) or when the small solve magnifies rounding by more
  than `FAST_UNSTEADY_FAER_WOODBURY_AMP`. It is bitwise equal on the 3 h windows, but not on the
  36 h one: 6 of 13 water-surface datasets differ, by up to 2.4 ft, with the same envelope
  against HEC-RAS. The refined solutions there are more accurate than those of the default
  factorization, which is not refined, so they do not have its last bits, and the model
  amplifies the difference. The default itself differs by up to 4.3 ft between 1 and 4 threads on
  that window. It stays off by default.

`FAST_UNSTEADY_DW_NEWTON_DIAG=1` now also counts the changed diagonal entries of each repeated
solve by its position in the step.

### Parallel residual scan and summary extrema

The diffusion-wave residual scan and the per-step summary extrema (stage, error and face
velocity) run on the worker pool, with results bitwise equal to the serial loops. On the
980k-cell plan they take 11.8 s instead of 25.1 s at 8 threads.
