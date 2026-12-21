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
stays opt-in. Rows 0 to 34 of the cross sections are within L2.

The RS 74000 lateral into area 194 carries a user-defined headwater connectivity that drops
the default's last section (five sections at 0, 1570, 2692, 3633 and 4484 ft against six).
HEC-RAS cuts its segments and reports its headwater on that override axis. The engine now does
the same, so the lateral's 22 segments, headwater river stations and tailwater cells match
native and its five segment datasets are compared (503 datasets, 140 bitwise; earlier 23
segments on the default axis left them out). A station-only override, as on Muncie p03, keeps
the default axis. The lateral's headwater and tailwater match native through output row 62. In
that interval area cells 1148 and 1149 first wet, and the segment from 2262.9 to 2595.0 ft
carries 78.374 cfs against native's 78.451. From row 63 the tailwater cells run higher than
native, and the area 194 departure grows from there. The cause of that first flow difference is
not yet identified.

## Still refused

- The stock p13 2D-to-storage connection (LockhavenTo190) and both breaches.
- Additional 1D/2D iterations or a mesh warm-up with several areas.
- SWE-ELM areas, Courant stepping and rain with several coupled areas.
