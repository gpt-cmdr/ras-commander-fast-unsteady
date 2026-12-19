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
- only plain water-surface-referenced lateral weirs into the areas (no gates, culverts,
  overflow by 2D equations or velocity transfer);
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

### Grade (derived p13d, HEC-RAS 7.0.2 Linux, one core)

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
stays opt-in. Rows 0 to 34 of the cross sections are within L2; the cause of the later
departure is not yet identified. The RS 74000 lateral into area 194 also writes one more
segment than native (23 headwater segments and 22 tailwater cells against 22 and 21), so its
five segment datasets differ in shape.

## Still refused

- The stock p13 2D-to-storage connection (LockhavenTo190) and both breaches.
- Additional 1D/2D iterations or a mesh warm-up with several areas.
- SWE-ELM areas, Courant stepping and rain with several coupled areas.
