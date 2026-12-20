### Curve number without precipitation and under Courant stepping; same-mesh connections under Courant stepping

- A qualified curve-number layer in a plan without precipitation input (no gridded rainfall and
  no precipitation hydrograph) now runs by default on a 2D-only HEC-RAS 7.0 plan with one 2D area,
  on diffusion wave or SWE-ELM, fixed or Courant step, with or without its native
  percent-impervious layer. HEC-RAS 7.0.2 leaves such a layer inert: on derived BaldEagle p03
  the native result with the curve-number and percent-impervious layers is bitwise equal to
  the result without them, on all 144 datasets (fixed step) and all 204 (Courant step). The engine
  skips the layer the same way: its result is bitwise equal to the run without the layers, and
  the plan reaches L2 against its native (water surface within 0.0088 ft). Other layers and
  contexts keep the `geometry.2d_infiltration` refusal.
- The curve-number layer under diffusion-wave Courant stepping
  (`route::admitted::RAIN_COURANT_CURVE_NUMBER`) is now admitted by default in the qualified form
  (one 2D area, gridded rain, no structures), for a run shorter than the layer's reset time and
  without a percent-impervious layer. A Chippewa_2D reference is L2 against HEC-RAS 7.0.2 with
  water surface, flow and the three cumulative loss series bitwise, on the native step clock.
  A run that reaches the reset time, and a percent-impervious layer, stay refused under Courant
  stepping. The percent-impervious refusal no longer depends on
  `FAST_UNSTEADY_CN_ROUNDING_NATIVE`; only its gate does.
- The diffusion-wave Courant loop now steps same-mesh connections, with their gates and crest
  faces taken over each accepted step. Their results are written in the four Courant output
  blocks: base, DSS hydrograph, DSS adaptive hydrograph and DSS profile. As HEC-RAS 7.0.2 does
  under Courant stepping, the DSS hydrograph block holds one row of zeros for the `HW TW Segments`
  flow and water surfaces. The plan still needs
  `--allow-unqualified-feature geometry.same_mesh_experimental` and
  `plan.2d_adaptive_time_step`. On derived BaldEagle p03 and p06 the step clock is bitwise
  against HEC-RAS 7.0.2, but the water surface fails L2:
  - p03: 8 cells whose native stage swings by up to 2.3 ft between rows.
  - p06: cells far from the dam during the rain recession. The same plan on a fixed step fails
    there by the same amount.

  Two-mesh and storage-area connections are still refused under Courant stepping
  (`route.model_rejected`).
