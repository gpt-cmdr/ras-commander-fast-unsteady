### Lateral culverts into a 2D area (opt-in); downstream direct split by section slices

- `--allow-unqualified-feature structure.lateral_culvert_to_2d` runs a circular culvert group
  through a finite-difference lateral structure into a diffusion-wave area, on the one-area and
  multi-area lateral routes. The barrels discharge between the reach water line at their station
  and the tailwater cell of the weir interval that holds them (HEC-RAS `Culvert CL Cell TW`).
  The culvert flow enters the reach solve with its slope and the area through that interval's
  face. The run writes the culvert group series, the outlet cell, and structure totals of weir
  plus culvert. On derived BaldEagle p13c against HEC-RAS 7.0.2, the outlet cell matches and
  the culvert flow is within 0.01 cfs while the base plan still agrees, up to 269 cfs. The
  route stays opt-in because the base multi-area plan misses L2. See
  [lateral culverts into 2D](docs/2d-lateral-culverts.md).
- A mesh lateral whose user-defined headwater connectivity names other sections than the
  default now cuts its segments and reports its headwater on the override axis, as HEC-RAS
  7.0.2 does (BaldEagle p13 RS 74000: 22 segments, as native, not 23). A station-only override
  keeps the default axis.
- A downstream reach end attached directly to a 2D area now splits the reach-end flow over
  the mapped faces by the end section's conveyance between each face's fractions along the
  section, at the reach water surface. On derived BaldEagle p15e0x against HEC-RAS 7.0.2 the
  largest 2D water-surface difference falls from 0.921 ft to 0.089 ft, cross-section flow from
  2.4e-4 to 2.7e-5 relative, and bitwise datasets rise from 56 to 62 of 156. The route stays
  opt-in. `FAST_UNSTEADY_DIRECT_XS_SPLIT=0` restores the split by face conveyance.
- BE17b's Lock Haven 35300 lateral flow difference (3.63e-3, 1.84e-3 before the pool-network
  work) is traced to the 1D lateral-weir lower surface for a reverse flow over a partly wet crest
  piece. The current whole-piece rule is kept, because the wet-part rule breaks the L2 1D p04
  breach plan cut at 32 seconds.
