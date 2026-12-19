### Coupled 1D/2D: downstream reach-end attachment and several laterally coupled areas (opt-in)

- A reach whose downstream end drains directly into a 2D area (BaldEagle p15) now runs on the
  direct route under `--allow-unqualified-feature geometry.direct_1d_2d_interface`, reported
  `unqualified`. The area takes the reach-end flow through the mapped perimeter faces, split
  by face conveyance at the reach water surface. The reach closes at the conveyance-weighted
  water surface of the wet interface cells. The area warms up with the reach's initial flow
  first, and its interface stage closes the reach's initial profile. On derived p15e0x
  against HEC-RAS 7.0.2, cross-section flow is within L2 (2.4e-4 relative). Water surface
  misses it: 0.120 ft on the reach, 0.921 ft in one 2D cell.
- One reach laterally coupled to two or more diffusion-wave areas, with or without storage
  pools beside them (BaldEagle p13 without its breaches and its 2D-to-storage connection),
  now runs under the new opt-in `--allow-unqualified-feature
  geometry.coupled_2d_multiple_areas`, reported `unqualified`. The interleaved pool and area
  storage elements, unauthored pool starting levels and area starting levels are read in
  element order. Result labels come from the compiled node attributes. On derived p13d
  against HEC-RAS 7.0.2, 137 of 491 datasets are bitwise. It misses L2: cross-section water
  surface 0.498 ft, area water surface 4.79 ft.
- Lateral structures with culverts or gates into a 2D area stay refused under
  `structure.lateral_to_2d`. A derived HEC-RAS 7.0.2 reference (p13c) is recorded for a later
  port.
- The one-area lateral-coupled route and the upstream direct route are unchanged.
