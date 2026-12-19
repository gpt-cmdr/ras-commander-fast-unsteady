### 2D losses: Green-Ampt drainage, deficit and constant with percent impervious, curve-number restarts

- **Green-Ampt** now drains the initial soil water below the wetting front at the Brooks-Corey
  conductivity of the initial water content (from the residual water content and the pore-size
  index), after each step with rain. Every continuous-rain reference against HEC-RAS 7.0.2
  (loam, clay, sand and seven near-saturation variants) is now L2 on diffusion wave with zero
  water-surface and flow differences; the near-saturation case was 0.0777 ft. Green-Ampt stays
  behind `--allow-unqualified-feature geometry.2d_infiltration_green_ampt`: after a dry spell,
  native infiltration recovers by a rule not yet established.
- **Deficit and constant beside percent impervious** runs by default on the fixed-step
  diffusion-wave and SWE-ELM routes. The reported cumulative percolation depth is now scaled by
  the pervious fraction, as infiltration is. Against HEC-RAS 7.0.2 the loss series are bitwise and
  the hydraulics L2 (zero differences on diffusion wave, 0.00055 ft on SWE-ELM).
- **Curve-number restart files.** The two unidentified values of the loss trailer are identified
  (the step-start water depth, and the excess rate times the cell surface area). A fixed-step
  diffusion-wave plan with a curve-number layer without percent impervious now writes and reads
  2D restart files. Engine-written files match HEC-RAS 7.0.2 files of the same time to within
  6.4e-11 ft in stage and 1e-16 ft in the loss state.
- **Evapotranspiration** refuses with `event.meteorology` and a specific reason. HEC-RAS 7.0.2
  references with a constant rate document where it is stored and how large its effect is; the
  rule is not established.
