### FD 1D: pump station rules and ramps, encroachments and inline culverts by default

- **Pump station operation rules** of a pool-fed station (`Turn Pump On`, `Turn Pump Off`,
  `WSEL On`, unconditional or behind a stage condition) and **pump start-up and shut-down times**
  now run by default. On the HEC-RAS 7.0.2 Pumps example p01 and seven derived fixtures the base
  is whole-file L1 and the other seven are L2 at 1.5e-5 ft and at most 3.5e-6 relative flow. A
  station flow limit that could bind, any other rule and a reach-fed station stay refused.
- **Encroachments** (`plan.encroachments`, `geometry.encroachment_tables`) of a 1D
  finite-difference plan with both markers run by default. A stage above an encroached property
  table extends each subarea with `K = Kt (A / At)^(5/3)` at the last row's wetted perimeter; other
  tables keep the linear extension. UnsteadyEncroachment p03 is L2 at 0.0015 ft (it was 0.0140 ft)
  and p02 stays whole-file L1. The eleven encroachment analysis datasets HEC-RAS writes are not
  written and are listed as the omitted output `encroachment_output` (exit 4).
- **Inline culverts** of a structure without gates run by default and now write
  `Culvert Groups/<name>` and the `Total Culvert Flow` column of `Structure Variables`.
  Two derived ContExp fixtures (a submerged box and a free circular outlet) are L2 against
  HEC-RAS 7.0.2 at 0.0040 and 0.0078 ft, with every native dataset written.
- **`1D Maximum Iterations Without Improvement`** ends a step's iterations after that many
  iterations without a lower error and keeps the best one. BaldEagleDamBrk p06 now solves; it is
  L2 over its first 25 and 33 hours and misses L2 on flow over the whole plan (1.8e-4 ft, 1.8e-3
  relative flow at one drowned lateral weir segment). All ten unsteady BaldEagleDamBrk plans
  (p02 to p11) now solve; p06 and the others below L2 keep the pool network an opt-in.

### 2D: Green-Ampt, evapotranspiration and SWE-LIA additional outputs

- **Green-Ampt** infiltration runs by default on fixed-step diffusion-wave and SWE-ELM plans with
  gridded rain. A pause in the rain redistributes the soil water behind the wetting front (after
  Ogden and Saghafian), and the rain that follows enters through a second front that joins the
  first. Every HEC-RAS 7.0.2 reference is L2: ten continuous storms and eighteen with dry spells
  on diffusion wave, and four on SWE-ELM, at 0 ft except one clay storm at 6.1e-5 ft.
- **Evapotranspiration** (a constant rate in in/hr) runs by default beside a deficit-and-constant
  layer on a fixed-step diffusion-wave plan with gridded rain. Standing water gives up the potential
  depth first. On a step whose rain is below 1e-10 ft/s, the soil gives up the rest: the deficit
  grows by it, up to the maximum. Eight HEC-RAS 7.0.2 references are L2 with zero water-surface
  difference and flow within 5.3e-8 relative, two of them graded unadjusted. `mm/day`, Green-Ampt
  and a plan without a loss layer stay refused.
- **SWE-LIA with `HDF Additional Output Variables`** on a fixed step without rain runs by default
  (L2, 0.0052 ft). The Coriolis term, additional outputs beside rain or Courant stepping, and
  wind stay opt-in: they are measured outside L2.
- **Wind** (`event.wind`, opt-in): the boundary-face depth is the area over the face length, and
  Large and Pond uses its linear law at every speed up to 25 m/s. Six of thirteen HEC-RAS 7.0.2
  references are L2; strong winds are not, so the key stays opt-in.
