### Diffusion wave: `strict_volume` post-solve check and Fenchel gate conservation fixes

- `FAST_UNSTEADY_STRICT_VOLUME=1` no longer retains HEC-RAS's pre-solve pass-0 acceptance in the
  full-mesh (`dw.rs`) or local partial-grid (`dw_partial.rs`) diffusion-wave loops, so pass-0
  overshoots across dry-bed subgrid troughs that exceed `volume_tolerance` are re-tested and
  iterated post-solve across all cells. It also keeps the experimental Fenchel outer gate closed so
  outer polish passes are not skipped under strict volume checking. Default HEC-RAS parity is
  unchanged.
- `FAST_UNSTEADY_2D_FENCHEL_GATE=1` no longer applies the G1 first-solve skip on steps with a
  nonzero residual (which discarded gentle inflows across steps), and G2 now requires
  `limits.is_empty()` so volume-limited withdrawals are always re-evaluated on outer iteration 2.
  Zero-residual steps still exit without a solve, and G2 outer-iteration skipping on plain steps
  remains intact.
