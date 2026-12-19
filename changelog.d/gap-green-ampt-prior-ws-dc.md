### Deficit-and-constant infiltration admitted by default on diffusion wave and SWE-ELM

A 2D deficit-and-constant layer without a percent-impervious layer now runs without an opt-in on a
fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall.
Against HEC-RAS 7.0.2 (one core, oneMKL, Linux) the diffusion-wave reference is L2 with 72 of 88
datasets bitwise and bitwise loss series, and the SWE-ELM reference is L2 at 0.00153 ft. SWE-ELM
rainfall keeps its own opt-in. Beside a percent-impervious layer on SWE-ELM the layer keeps
`--allow-unqualified-feature geometry.2d_infiltration_deficit_constant`.

### Green-Ampt 2D infiltration behind an opt-in

`--allow-unqualified-feature geometry.2d_infiltration_green_ampt` runs a Green-Ampt layer (the
eight native members, no percent-impervious layer) on the same plan form, with the cumulative
infiltration and excess depth outputs. Loam, clay and sand references are L2 on diffusion wave and
loam is L2 on SWE-ELM; a soil near saturation is not (0.0777 ft), so the method stays opt-in. See
`docs/2d-infiltration.md`.

### Prior water surface start for one 2D area

A plan whose `Startup Mode` is `Prior WS` (the preprocessor's per-cell water surface and face
velocity under `Initial Conditions`) is now detected and reported as `ic.prior_ws` instead of a
generic per-cell initial-conditions refusal. A fixed-step single-area 2D-only diffusion-wave
plan on HEC-RAS 7.0 now starts from those values by default, with no warm-up: against HEC-RAS
7.0.2 it is L2 at 0.00916 ft with a bitwise first output row. SWE-ELM keeps
`--allow-unqualified-feature ic.prior_ws` (0.049 ft after 17 bitwise rows). See
`docs/2d-prior-ws.md`.
