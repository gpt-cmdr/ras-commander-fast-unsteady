### FD 1D: cross section minor loss (default rule)

- The FD 1D route applies a non-zero cross section `Minor Loss` instead of refusing the plan
  under `geometry.xs_minor_loss`, which now reports the key as supported on that route. The
  steady initial profile adds `K` times the section's velocity head over the reach to the next
  section downstream (the coefficients are read from the execution sidecar's minor loss section);
  the unsteady momentum equation adds `K V|V|/(2 g dx)`, with the section's velocity, to the
  friction slope of the segment that ends at the section, beside the contraction/expansion loss.
  Graded against HEC-RAS 7.0.2 (Linux Wine build): bitwise on three derived 3ReachUnsteady
  fixtures; ContExp p04 at 0.0026 ft and 1.9e-4 relative flow. Other routes keep the refusal.

### 2D: WS max/RMS/stalling tolerances with advanced convergence off

- `plan.2d_ws_convergence_tolerance` is raised only while `2D Advanced Convergence` is on: with
  the test off, HEC-RAS 7.0.2 writes a result bitwise identical to the stock plan's whatever the
  three tolerances hold (derived Chippewa_2D fixture), and the solve grades as the stock plan.
- New opt-in `--allow-unqualified-feature plan.2d_advanced_convergence` (2D-only diffusion wave)
  solves a plan with the test on using the standard water-surface test, reported unqualified.

### FD 1D: broad-crested sluice gate regimes (opt-in)

- New opt-in `--allow-unqualified-feature structure.inline_gate_regimes` evaluates the closed,
  sill, blended and submerged regimes of a broad-crested sluice gate (Method 0, Head Reference 0)
  instead of stopping under `structure.gate_regime_unqualified`. Free flow is unchanged to the bit.
  Not at L2 on the derived fixtures (gates fully open: 0.0071 ft, 3.2e-3 relative flow), so it is
  off by default. `FAST_UNSTEADY_GATE_REGIME_LAW=mesh` selects the 2D gate law's partially
  submerged sluice head for qualification.
