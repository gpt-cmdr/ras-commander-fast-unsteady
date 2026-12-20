### Calibration regions on by default; breach crest cut; direct handover; 1D_Q2D_VEL

- The 2D-only diffusion-wave route now writes `Calibration Regions` output by default, with
  fixed or Courant stepping, rain, infiltration, same-mesh gates, storage-area connections and
  two-mesh links. A connection or link flow enters on the mesh boundary faces and is booked on
  the region perimeter, with `Net Inflow - Internal` zero, as HEC-RAS 7.0.2 books it on derived
  BaldEagle p18 and p19 plans. `geometry.calibration_region_output` is now listed only beside
  another refusal; the opt-in `geometry.calibration_region_output.2d_diffusion_wave` is accepted
  and changes nothing. The SWE-ELM writer keeps its opt-in and is refused with pools or links.
- A region's first row after a warm-up reports the last warm-up step's perimeter rates, as
  HEC-RAS 7.0.2 does (BaldEagle p03 with its region: 26.25 cfs in, 31.26 cfs out); before, the
  row was zero.
- The open breach is now cut from the crest, not from the lower of the crest and the water
  surface. Fed the native stages, the crest cut matches HEC-RAS 7.0.2 Breach Flow Area on 644 of
  646 fully formed p19 rows; in the full run 636 rows now match bit for bit, up from 195. The p19
  peak water-surface difference stays at 0.010437 ft, so the breach stays an opt-in.
- The direct 1D-2D reach-end exchange now hands the mesh the binary32 sum
  `f32(theta * dz) + z_start` by default. On BE17b the mesh water surface stays within 1e-4 ft
  of native through base row 38 (row 2 before). Against the same HEC-RAS 7.0.2 result, the
  peak differences on the integrated build fall from 0.01007 ft to 0.00916 ft on water
  surface. On flow they rise from 2.95e-3 to 3.63e-3, all on the Lock Haven 35300 lateral
  structure (2.42 cfs); the handover's own branch measured 0.00903 ft and 1.84e-3.
  `FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER=0` restores the earlier accumulator.
- The `1D_Q2D_VEL` extra command is admitted on HEC-RAS 7.0 plans whose 2D areas are all
  diffusion wave. HEC-RAS 7.0.2 runs of BaldEagle p15 with and without it write bitwise-identical
  results (165 datasets stock, 162 with the breach off). It stays refused on SWE-ELM areas.
