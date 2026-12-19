### Path-Woodbury Newton solve (opt-in, CPU faer)

`FAST_UNSTEADY_FAER_WOODBURY=1` (or a rank limit such as `128`) solves a repeated Newton solve
whose matrix differs from the last factored one only in a few diagonal entries by a low-rank
update of that factor, instead of a new factorization. The update follows only the
elimination-tree paths of the changed columns, and each solution is checked against the
residual of the new matrix (`FAST_UNSTEADY_FAER_WOODBURY_TOL`, default 1e-8; a failed check
refactors). On a 980k-cell plan (3 h) it replaces 1,059 of 2,297 global factorizations and
cuts wall time by 23% at 4 threads and 32% at 8, with a water surface bitwise equal to the
factored run. It stays off by default: over a 36 h window of a 292k-cell plan it is 32% faster
with the same envelope against HEC-RAS (0.672 ft), but rounding-level solution differences
grow through wetting and drying to local water-surface differences (4.3 ft at one cell).
`FAST_UNSTEADY_DW_NEWTON_DIAG=1` now also counts the changed diagonal entries of each repeated
solve by its position in the step.

### Parallel residual scan and summary extrema

The diffusion-wave residual scan and the per-step summary extrema (stage, error and face
velocity) run on the worker pool, with results bitwise equal to the serial loops. On the
980k-cell plan they take 11.8 s instead of 25.1 s at 8 threads.
