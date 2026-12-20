### SWE-ELM rain follows the cells still changing, and prior water surface is on by default

A raining SWE-ELM step now opens on the full grid and narrows its later sweeps to the cells still
changing, as a dry step does. Against HEC-RAS 7.0.2 (one core, oneMKL, Linux) this takes the prior
water surface start from 0.0491 ft to bitwise water surface and flow, so it runs without
`ic.prior_ws`; deficit and constant goes from 0.00153 ft to bitwise, and the Courant rain reference
from 0.0072 ft to 0.000427 ft. Fixed-step SWE-ELM rain keeps its `event.2d_rainfall` opt-in. See
`docs/2d-prior-ws.md`.

### SWE-ELM Courant stepping with curve-number loss and reference locations

A standalone SWE-ELM area under Courant stepping now runs by default with gridded rain and an SCS
curve-number layer (no percent-impervious layer, a run shorter than the reset time): L2 with
bitwise water surface, flow and volume. Reference lines and points no longer stop such a plan; their
series are written with `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=1`. A SWE-ELM plan with rain and
Courant stepping, which `capabilities` reported as supported, is no longer refused by `solve`. See
`plan.2d_adaptive_time_step` in `docs/known-gaps.md`.

### Reference lines and points match HEC-RAS at time zero, and directions run 0 to 360 degrees

On both 2D equation sets the first row of a reference point now reports the state before warm-up,
and a reference line above the initial elevation reports its dry face stage (it was 3.4 ft off on
the diffusion-wave reference). Point `Direction` is written from 0 to 360 degrees instead of -180 to
180. See `docs/omitted-outputs.md`.

### SWE-ELM pool gates graded submerged; breach and same-mesh weirs behind opt-ins

Submerged gate flow of a level-pool connection is L2 under SWE-ELM on three derived BaldEagle p19
references. `--allow-unqualified-feature plan.breach` now also runs the storage-to-2D breach on
SWE-ELM; it misses L2 (0.0718 ft). `--allow-unqualified-feature geometry.same_mesh_experimental`
now also runs a mesh-overflow connection inside one SWE-ELM area: the water surface is within
0.00043 ft on a 2 min step, but HEC-RAS's connection flow at time zero is not reproduced. See
`docs/2d-breach.md` and `docs/same-mesh-connections.md`.
