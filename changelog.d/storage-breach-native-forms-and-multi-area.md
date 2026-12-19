### Storage-to-2D breach (opt-in): native piping, face-total and open-breach forms

- The piping weir term corrects the weir coefficient first, then scales it by the opening width
  and the head to the 1.5 power. All 38 piping rows of BaldEagle p19 now match the HEC-RAS 7.0.2
  breach flow bit for bit. Before, the first difference was at minute 1843; it is now at the pipe
  collapse (minute 1873).
- The breach transfer and the other transfers of its receiving face are totalled in float32,
  breach first, then gate openings, then crest spans. This matches the native segment flow of the
  breach face.
- After collapse the open trapezoid is cut into the level crest span that holds the breach. Each
  side slope runs from the crest down to the bottom and is clipped at the water surface. Every
  half-face piece adds to one running discharge and flow area, in station order. Fed native
  stages, this matches the native flow area on 645 of 646 fully formed rows (150 before). A
  breach whose full cut does not lie on one level crest span is now refused.
- `plan.breach` stays an opt-in. The peak water-surface difference on BaldEagle p19 is unchanged:
  0.010437 ft against stock HEC-RAS 7.0.2 and 0.111267 ft against the 20-second reference (20 s
  base and hydrograph output, regenerated and archived). Both peaks come from one convergence
  decision at 70.5 hours, which ulp-level flow-area differences while the open breach widens
  carry forward. Plans without a breach are unchanged bit for bit (BaldEagle p18 two-area and p19
  no-breach solves are identical to the previous build).

### SA/2D two-mesh route: two or more 2D flow areas

- The two-mesh route now takes any number of diffusion-wave areas in a 2D-only plan, joined only
  by qualified SA/2D connections. Two areas stay admitted by default. Three or more need
  `--allow-unqualified-feature geometry.2d_multiple_areas`, because no HEC-RAS result with three
  areas has been compared, and the run is recorded as unqualified. Weir-only and culvert
  connections between areas stay refused.
