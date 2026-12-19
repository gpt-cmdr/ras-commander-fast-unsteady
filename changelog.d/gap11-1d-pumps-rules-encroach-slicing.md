### FD 1D: inline weirs without gates (default)

- An inline weir with no gate groups or culverts, not operated by rules, elevation controls,
  navigation or observed operation, is admitted by default and reported as the supported feature
  `structure.inline_weir_only`. `--allow-unqualified-feature structure.inline_weir_only` is no
  longer an opt-in key. The execution sidecar reader now finds the crest of a structure without
  gate groups (it sits after the empty gate section, and after any culvert groups). L2 against
  HEC-RAS 7.0.2 on derived ContExp p01 fixtures with the gate removed: 0.0020 ft and 3.7e-4
  relative flow; 0.0002 ft and 8e-5 with the crest lowered.
- Without the opt-in, an operated inline weir without gates is refused under
  `structure.inline_weir_only` instead of ending as an invalid bundle.

### FD 1D: slice limits on 1D plans (default)

- `1D-2D Maximum Number of Time Slices` other than 20 and `1D-2D Minimum Time Step for
  Slicing(hours)` other than 0 are admitted on a 1D finite-difference plan without 2D flow
  areas and reported as supported under `plan.time_slicing`. HEC-RAS 7.0.2 wrote bitwise the same
  result with 5, 20 and 50 slices and 0.005 or 0.01 hour minimums on derived 3ReachUnsteady
  fixtures with critical-boundary slicing (up to 28 slices a step) and without it; the solve of
  each is bitwise on all graded datasets. `HDF Write Time Slices` and the plan-level slicing
  switch stay refused.

### FD 1D: encroachment and inline structure opt-ins

- New opt-in `--allow-unqualified-feature plan.encroachments` (FD 1D) admits an encroachment plan
  whose property tables were built with the encroachment stations; the steady initial profile
  blocks the ground outside each section's stations. On UnsteadyEncroachment p03 it is 0.0140 ft
  and 4.1e-4 relative flow against HEC-RAS 7.0.2, outside L2, so it stays off by default.
- `structure.inline_culvert`: the crest of a culvert-only inline structure is now read; graded
  against two derived fixtures (0.0038 ft and 1.05e-3; 0.49 ft and 5.2e-2), still opt-in.
- With `structure.inline_gate_regimes`, a rule-operated broad-crested sluice gate (Method 0) is
  read, and a rule opening above the gate height is taken at the gate height. The stock "Pumping Station with Rules" plan still stops at
  its steady initial profile (`ic.inline_regime`); the pump-rule opt-ins stay off by default.
