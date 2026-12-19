### Same-mesh connections: Structure Variables without outlets

- A same-mesh SA/2D connection without a gate, culvert or overflow equation now writes its
  `Structure Variables` (Total Flow, Weir Flow, Stage HW, Stage TW) with the native station
  attributes, where the dataset was left out and reported as an omitted output. The stages are the
  accepted stages of the headwater and tailwater cells of the face interval that holds the first
  lowest point of the connection's centerline profile, which is also the written `Weir Sta for WS
  HW/TW`; both flow columns are the sum of the segment flows. On two benchmark plans the rule
  matches all 19 such connections on every row when fed the native cell stages; the written
  datasets now have the native paths, shapes, dtypes and attributes (51 and 6 datasets).
- A connection without a centerline profile keeps the dataset omitted and reported.

### Diffusion wave: a dry, unfed step is not solved (default rule)

- `FAST_UNSTEADY_DW_SKIP_DRY_STEP` is on by default: a step that starts with every cell at its
  minimum elevation, with no cell source and no face term that brings water into a cell, keeps its
  stages, reports a zero discharge on every face but the prescribed fluxes, and records a step
  without a solve (no iteration, no residual or correction cell, status 0, the full domain
  active). Graded against HEC-RAS 7.0.2 on a same-mesh rain plan whose rain starts after
  30 minutes: native records exactly that for each step before the rain, while the solve moved
  water between dry cells over connection faces whose crest lies below both cells (0.149 ft in
  one cell before any rain). The first 16 three-minute rows now match the native water surface,
  and the worst connection flow error over six hours falls from 0.162 to 0.040 of the
  connection's peak. Plans that start wet or fed are unchanged bit for bit.
- `FAST_UNSTEADY_DW_SKIP_DRY_STEP=0` restores the solve and prints a note; the receipt records the
  value as `dw_skip_dry_step`. The VRAM-resident backend applies the same rule on the device
  (see "VRAM-resident backend: dry steps and the face-velocity envelope").
