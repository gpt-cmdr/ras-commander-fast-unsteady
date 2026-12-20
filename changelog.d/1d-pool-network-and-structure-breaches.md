### 1D plans: several storage areas in one river network (opt-in)

- `--allow-unqualified-feature geometry.pool_network` runs a 1D finite-difference plan that joins a
  river with several storage areas: two or more plain lateral weirs, linear-routing connections
  between storage areas, and a storage area that heads a reach. Levels, river stages and flows are
  solved in one matrix. Without the opt-in the plan is refused as before, under
  `geometry.storage_areas` and `geometry.structures`.
- Three shortened BaldEagleDamBrk runs (p04 for 25 and 32 hours, p05 for 41 hours) are at L2
  against HEC-RAS 7.0.2. The whole plans are not: near-level submerged weirs change flow from step to
  step in both programs, and not at the same steps. See `docs/1d-pool-network.md`.

### 1D inline and lateral structure breaches (opt-in)

- `--allow-unqualified-feature plan.breach` now also covers 1D plans: piping and overtopping
  breaches of an inline structure with an ogee crest and prescribed gates, and overtopping
  breaches of a plain lateral weir into a storage area. Progression tables of up to 21 points and
  several records per plan are read. `Breaching Variables` is written for each structure.
- Three derived BaldEagleDamBrk p05 breaches (inline piping, inline overtopping, lateral
  overtopping) are at L2 against HEC-RAS 7.0.2. The stock breach plans are not. See
  `docs/2d-breach.md`.
- A breach taller than wide grows at the rate of its height, and the width stops at its final
  value. This also applies to the storage-to-2D route, where no native result covers it.

### 1D finite difference: closer to HEC-RAS 7.0.2

These rules apply to every 1D plan. The 90 retained plans that the previous build and this one both
solve keep bitwise identical results.

- Upstream flow hydrographs are read from the boundary sidecar text, as HEC-RAS reads them.
- A uniform lateral inflow is shared by the segments without a bridge, culvert or inline structure.
  Before, the share of the structure segments was lost.
- When a step reaches the iteration limit, the lateral structure rows are those of the iteration
  that is kept.
- A lateral weir that flows back to the river takes the mean river stage of the whole crest piece in
  its submergence ratio.
- The submergence of an inline structure uses the velocity head of the section below it.
