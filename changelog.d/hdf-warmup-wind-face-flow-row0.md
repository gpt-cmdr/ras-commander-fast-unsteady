### 2D output flags: `HDF Write Warmup` without warm-up steps runs by default

- A 2D plan with `HDF Write Warmup = True` and no warm-up steps (`1D-2D Number of Warmup Steps`
  absent or 0) is no longer refused under `plan.hdf_output_flag`. HEC-RAS 7.0.2 writes the
  standard result set for it: every `Results` dataset is bitwise equal to the flag-off result on
  six derived Chippewa_2D plans (diffusion wave and SWE-ELM; fixed step, Courant stepping and
  gridded rain), and the Rust solves grade as their flag-off bases do.
- With warm-up steps the plan still refuses, and the detail now names the step count. HEC-RAS
  prepends one Base Output row per warm-up step at negative times (BaldEagle p18 with 20 steps:
  885 rows against 865), which the 2D writer does not produce.
- `HDF Face Node Velocities` keeps its refusal. HEC-RAS 7.0.2 neither stores nor honours it, so
  it can only come from another release.

### 2D wind forcing (opt-in)

- The bundle reader recognises the HEC-RAS 7.0.2 wind record (`Event Conditions/Meteorology/Wind`
  with `Wind Speed`, `Wind Direction` and `Air Density`) instead of refusing every wind plan as
  unknown meteorology.
- `--allow-unqualified-feature event.wind` runs uniform Eulerian wind on one 2D-only SWE-ELM area
  without structures, with the Hsu, Garratt, Large and Pond or Andreas drag law the plan names.
  Against HEC-RAS 7.0.2 on derived Chippewa_2D Courant plans it is L2 at 10 ft/s and at 30 ft/s
  under three of the four drag laws, and not L2 at 30 ft/s under Hsu or at 60 ft/s. The run is
  recorded as unqualified.
- Diffusion-wave wind, Lagrangian wind, gridded wind and wind beside structures stay refused
  under `event.meteorology`.

### SWE-ELM `Face Flow`: starting row on stage boundaries

- On the first output row a stage-boundary face's `Face Flow` is now its written `Face Velocity`
  times the face area at its starting `Face Water Surface`, which is how HEC-RAS 7.0.2 writes it.
  Native values put through that product reproduce the native first-row `Face Flow` within
  0.023 cfs, where the boundary flow written before differed by up to 24 cfs. The
  diffusion-wave writer is unchanged: the same product leaves 11 cfs there.

### Calibration regions

- No change in admission. `docs/calibration-regions.md` records why no public HEC-RAS 7.0.2
  fixture with a calibration region in an admitted 2D-only form exists yet, and what would close
  it.
