### Breaches of same-mesh and two-mesh SA/2D connections (opt-in)

- `--allow-unqualified-feature plan.breach` now also admits breaches of connections inside one 2D
  area (with `geometry.same_mesh_experimental`) and between two 2D areas. This supersedes the line
  "The same-mesh and two-mesh breaches stay refused" in the same-mesh gate coupling entry. Without
  the opt-in every active breach is still refused.
- Parity with HEC-RAS 7.0.2 at the stock output interval: derived BaldEagle p03 (Sayers Dam inside
  the mesh) reaches L2 at 0.0088 ft, p04 (Upper Levee inside the mesh) at 0.0039 ft and p18 (dam
  between two meshes) at 0.0031 ft. Derived p02 (Upper Levee beside a storage-area dam) misses L2:
  its breach flow is within 0.22 cfs, but a 40-minute transient at the dam, hours before the breach,
  is up to 0.1653 ft off. With output at every step, p03, p18 and a levee breach that
  forms over 40 hours exceed 0.01 ft in a few rows. `docs/2d-breach.md` has the table.
- An open breach inside a mesh is cut into the crest tables of the mesh faces. Where the cut goes
  below a cell's bed, the cell takes the cut as its bed, as HEC-RAS does. A pipe on a connection
  without a gate is reported but moves no water, also as HEC-RAS does.
- A plan may hold several breach records, and a formation table may have any number of points.
- A crest face cut by the breach no longer stops the run when it is read above its last knot. All
  other faces keep the stop.

### Storage-to-2D breach: the pipe discharges to one face

- The pipe of a storage-to-2D breach now discharges to the one perimeter face that holds the breach
  station. It was split over every face the pipe crossed. On derived BaldEagle p04 the largest
  water-surface difference falls from 3.43 ft to 0.0004 ft. BaldEagle p19 is unchanged.

### Storage area beside same-mesh connections; submerged and reversed storage crest

- A diffusion-wave plan may have one storage-to-2D connection beside connections inside the same 2D
  area. Such plans stopped with "DW coupling requires one storage area and one connection". Derived
  BaldEagle p04 with breaches off reaches L2 at 0.00006 ft and 0.016 cfs. The connections inside
  the mesh still need `geometry.same_mesh_experimental`.
- On diffusion-wave plans a storage-area ogee crest now runs with its tail water above the crest,
  where it stopped before. It takes the Small Dams submergence factor. Where the tail water is above
  the pool, water flows back into the storage area. SWE-ELM plans keep the stop.
- Water that flows back into a storage area is limited to what its mesh cell holds at the start of
  the step plus the inflow through the cell's other faces, as HEC-RAS limits a withdrawal at a flow
  boundary. The inflow is counted again at each outer iteration. The connection still reports the
  flow of the crest law.

### Local re-solve grid of the diffusion-wave solver (default)

- When a step needs several outer iterations on a local grid, each one now solves with the storage
  slopes of the stages reached until its volume residual is in tolerance. If only a few cells still
  move, a smaller grid around them, inside the one in use, takes over. Before, one grid and the matrix of its first solve
  served the rest of the step. `docs/2d-breach.md` has the evidence. The experimental
  `--solver gpu-amg-vram` path keeps the earlier rule.
