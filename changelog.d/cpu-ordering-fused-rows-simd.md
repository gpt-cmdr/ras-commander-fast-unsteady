### CPU faer: better nested dissection ordering by default, wider supernode solves

- The faer direct path orders systems of 20,000 rows or more with a refined nested dissection:
  several separators are tried at each step and the smallest is kept. Factorization work falls
  from 2.99 to 1.86 Gflop on a 292k-row system and from 13.09 to 7.02 Gflop on a 980k-row one.
  A new ordering is a new factorization, so last bits differ from earlier releases. The ordering
  does not depend on the thread count. `FAST_UNSTEADY_FAER_ORDERING=nd1` restores the earlier
  one, `nd2` names the new one, and `amd` selects faer's AMD. Path refactorization works with
  either order and stays bitwise the full factorization.
- The supernode triangular solves pick AVX2 or AVX-512 loops at run time, without fused
  multiply-add. Results are bitwise those of the baseline loops.
  `FAST_UNSTEADY_SUPERNODE_SIMD` (`base`, `avx2`, `avx512`) caps the width.

### 2D engines: parallel non-solver loops

- Diffusion wave: with several threads, the right-hand side, diagonal and residual scan of a
  Newton iteration run in one parallel pass over the rows; the Courant sweep and infiltration
  routing also run on the worker pool. Results are bitwise unchanged.
  `FAST_UNSTEADY_2D_OFF=fused_rows` restores the separate loops.
- Together with the new ordering, `--solver faer --threads 8` takes 372.8 s instead of 491.8 s on a
  980k-cell plan (3 h window) and 45.8 s instead of 55.2 s on a 292k-cell plan (6 h window). One
  thread takes 112.6 s instead of 127.0 s on the second. Both builds were timed on one machine
  (Xeon W-1370P).
- SWE-ELM: the node fit, continuity targets, storage rows and terminal velocities of a sweep run
  on the worker pool. Results do not depend on it.
