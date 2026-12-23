# Finite difference with multiple diffusion-wave areas

BaldEagleCrkMulti2D p13 combines one finite-difference reach and three storage pools with
three diffusion-wave areas. Six lateral weirs join the reach to the meshes, five join the
reach to pools, and LockhavenTo190 drains a mesh to a pool. The reference uses HEC-RAS
7.0.2 at one core, a fixed 30 s step, and zero additional 1D/2D iterations.

Run `fast-unsteady capabilities <PLAN_HDF>` to check the bundle. Stock p13 also reports
`plan.breach` for two active river-structure breaches and keeps the 2D-to-storage
connection, so it stays refused. The generic `geometry.2d_multiple_areas` key covers other
unsupported multi-area layouts.

## Opt-in route: a reach laterally coupled to several areas and pools

`--allow-unqualified-feature geometry.coupled_2d_multiple_areas` admits one externally
bounded finite-difference reach whose lateral weirs reach two or more diffusion-wave areas,
with or without storage-area pools beside them (`1d_2d_coupled_diffusion_wave`). The run
reports `unqualified`. Without the opt-in the plan refuses under
`geometry.coupled_2d_multiple_areas`. The route requires:

- fixed-step diffusion-wave areas and zero additional 1D/2D iterations (no mesh warm-up);
- only plain water-surface-referenced lateral weirs into the areas (no overflow by 2D
  equations or velocity transfer); a circular culvert group beside such a weir runs under
  `structure.lateral_culvert_to_2d` ([lateral culverts into 2D](2d-lateral-culverts.md)) and a
  sluice-gate group under `structure.lateral_gate_to_2d` ([lateral gates into
  2D](2d-lateral-gates.md)). On this route both stay opt-in;
- pools reached only through supported 1D lateral weirs, with no reach end attached to a
  storage element and no SA/2D connection;
- the bridges on the reach under `geometry.coupled_bridges`, as on the one-area route.

The compiled storage elements interleave pools and areas in geometry order (g06: 190, 193,
194, 195, 255, LockHaven). Each pool takes its own skyline row and starting level (an
unauthored pool starts empty at its minimum); each area takes its starting level from the
same element-ordered list. Each lateral weir exchanges with its own area; the areas advance
in area order on the shared clock and their volume accounting is summed in that order. The
result's node labels come from the compiled node attributes.

A single area without pools keeps the qualified one-area route unchanged.

### Grade (derived p13d, HEC-RAS 7.0.2 Linux, one core; 0.3.0-exp)

p13d is stock p13 with the RS 81454 inline dam, its gate series, both breaches, the reservoir
starting elevation and the LockhavenTo190 connection removed, so the reach, its laterals, the
pools and the three-area exchange remain. Fast-unsteady (Linux, oneMKL PARDISO, one thread)
against the native, 491 datasets:

| Family | Largest difference | First output row past L2 |
|---|---|---|
| Cross-section water surface | 0.498 ft | 35 of 145 |
| Cross-section flow | 13,806 cfs (8.7 % of the local peak) | 56 |
| Area 193 water surface | within tolerance | none |
| Area 194 water surface | 0.838 ft | 77 |
| Area LockHaven water surface | 4.79 ft (wetting front, row 68) | 68 |

137 datasets are bitwise. The result misses L2 (0.01 ft, 1e-3 relative flow), so the route
stays opt-in. Rows 0 to 34 of the cross sections are within L2.

The RS 74000 lateral into area 194 carries a user-defined headwater connectivity that drops
the default's last section (five sections at 0, 1570, 2692, 3633 and 4484 ft against six).
HEC-RAS cuts its segments and reports its headwater on that override axis. The engine now does
the same, so the lateral's 22 segments, headwater river stations and tailwater cells match
native and its five segment datasets are compared (503 datasets, 140 bitwise; earlier 23
segments on the default axis left them out). A station-only override, as on Muncie p03, keeps
the default axis.

Three rules of HEC-RAS 7.0.2's lateral weirs into an area were then identified on the
fine-output natives (p13dF32 and p13dF46, output interval = 30 s computation interval):

- **Decay exponent.** The plan's `1D-2D Weir Flow Submergence Decay Exponent` (3 on p13) raises
  each crest piece's broad-crest submergence factor to that power. The engine had applied 1.
- **Tailwater line.** A crest piece is split at the midpoint of its tailwater face-point
  interval. Each half takes the tailwater at its centre, linear between its receiving cell's
  stage, held at that interval's midpoint, and the stage of the neighbouring interval's cell,
  held at that interval's midpoint. A dry neighbour leaves the cell's own stage. RS 74000
  segment 11 (2262.9 to 2595.0 ft) is bitwise through fine row 3719. At 31 h, when cells 1148
  and 1149 first wet, it enters submergence at 78.4575 cfs against native's 78.4511 (78.2017
  with the cell's own stage). The reported `Water Surface TW` instead follows the face points
  (each the mean of its wet adjacent cells), exactly on segments 7 and 13. Using that line for
  the flow made the onset worse (row 3721) and is not used.
- **Pieces across a river structure.** A crest piece whose headwater section pair straddles a
  bridge or another in-reach structure passes no flow. RS 21200's last segment lies between
  RS 15496 and RS 14914, across the bridge at RS 15127, and HEC-RAS reports zero on it. The
  engine passed up to 3,400 cfs there.

The XS `Flow Lateral` series now also books the mesh-lateral flow at its sections beside the
pools.

| Grade (one core, Linux) | Max WSE diff | Rel. flow | Bitwise |
|---|---|---|---|
| p13dF32, before (0.3.0-exp) | 0.138 ft | 0.270 | 301 / 503 |
| p13dF32, 0.4.0-exp | 0.0104 ft | 9.3e-3 | 303 / 503 |
| p13d (30 min), before | 2.759 ft | 2.5e11 (zero native series) | 140 / 503 |
| p13d (30 min), 0.4.0-exp | 2.836 ft | 0.841 | 146 / 503 |
| p13c (30 min), before | 2.759 ft | 2.5e11 | 144 / 509 |
| p13c (30 min), 0.4.0-exp | 2.836 ft | 0.842 | 150 / 509 |

The largest p13d water-surface difference is the reported RS 74000 segment 6 tailwater
(output row 92). It follows the area 194 state, which departs from native at cell 1180 from
about 37 h: 0.3 ft by fine row 4556 and 0.65 ft by row 4800. The first visible departure is
near level, from fine row 3921 (32.7 h): native segment 9 flow changes sign between
consecutive 30 s rows (3.8, 0.7, -0.6, 2.5 cfs) at a submergence ratio of 0.98 to 0.995, while
the engine stays positive. Segment 6 departs by more than 5 cfs from row 4373. The route stays
opt-in.

## Still refused

- The stock p13 2D-to-storage connection (LockhavenTo190) and both breaches.
- Additional 1D/2D iterations or a mesh warm-up with several areas.
- SWE-ELM areas, Courant stepping and rain with several coupled areas.
