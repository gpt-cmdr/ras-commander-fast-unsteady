# Known gaps (0.2.0-exp)

The engine refuses any plan feature it cannot reproduce, **before any output is written**. A refused
plan exits with code 3, and `fast-unsteady capabilities <PLAN_HDF>` lists every refusal with a
stable key, a short detail and the planned phase. Run that plan with official HEC-RAS. A plan that
runs but requests outputs the engine does not produce exits with code 4 (see
[omitted outputs](#omitted-outputs-reported-not-refused)).

The refusal policy is default-deny: a plan group, boundary-condition type or option the engine does
not recognize is refused even if it has no specific key below.

## Omitted outputs (reported, not refused)

Five plan outputs are outside what the engine produces, and one results dataset is left out. A plan that requests one still runs: the
results HDF is written, `<RESULT_HDF>.omitted_outputs.json` records each omission, stderr carries a
warning line per omission, and the CLI exits **4** instead of 0, for every omitted output including the DSS file. `capabilities` reports the same
record and exits 4 for a supported plan with omissions. Parity covers the results HDF only. The
layout, the keys read and the exit-code rules are in [omitted outputs](omitted-outputs.md).

| Family | Output not produced | Request seen in |
|---|---|---|
| `restart_write` | A restart or initial-conditions file at a time, at simulation end, or at a fixed date and time. A later plan that starts from it will not find it. | `.b##` `Write Restart File`; plan text `Write IC File*` |
| `dss_output` | The project DSS output file. | `.b##` `Write DSS File = T` (every sidecar in the retained oracle mirror) |
| `write_detailed` | Detailed computation output. | plan text `Write Detailed` |
| `computation_level_output` | Computation-level output. | plan text `Computation Level Output *` |
| `hdf_additional_output` | The additional 2D result variables the plan names that the run did not write: any name other than the five in [additional 2D outputs](#additional-2d-outputs), or those five on a SWE-ELM area coupled laterally to a 1D river. Names the run wrote are dropped from the entry after the solve; the entry goes when none is left. | plan HDF `Plan Parameters` `HDF Additional Output Variables` |
| `connection_output` | `Structure Variables` and its station attributes for a same-mesh SA/2D connection without gates and without a centerline profile. HEC-RAS 7.0.2 reports that dataset's stages at the low point of the profile; without one the dataset is left out, never filled. | plan HDF `Geometry/Structures/Attributes` (no `Gate Groups/Attributes` row for the connection) and `Table Info` |

The 2D diffusion-wave restart writer writes the files of a qualified plan and drops
`restart_write` from the omission record. A refused plan records the refusal in
`restart_write.refusal` and keeps the output in the omission record:

- `restart.write_2d_version`: release, units and rule set.
- `restart.write_2d_scope`: model form (curve-number infiltration included).
- `restart.write_2d_backend`: the VRAM-resident backend.
- `restart.write_time_unaligned`: a Courant write time off the ladder's largest step.
- `restart.write_2d_missing_step` and `restart.write_2d_state`: the accepted checkpoint.

See [restart output](restart-write.md).

Only `hdf_additional_output` is requested in the plan HDF; `connection_output` is read from its structure table. The plan text is read only when it sits beside
the plan HDF; without it the `write_detailed` and `computation_level_output` families and the
fixed-date and recurring restart requests are listed as `unchecked` in the record.

### Inputs the solver does not read

These run by default and are listed in the capability report. No HEC-RAS result has been compared
for any of them (assumed, ungraded).

| Input | What the run does |
|---|---|
| Reference lines and points (2D) | By default lists their series as omitted outputs (exit 4). See [omitted outputs](omitted-outputs.md). A line whose name contains `centerline` is refused. |
| `Observed Data` | Runs; the solver does not read the observations. |
| Ineffective-area polygon layer (2D) | Runs; the solver reads the stored mesh and cross section tables, not the polygons. |

### Input admitted on request

`--allow-unqualified-feature geometry.2d_ic_points`, on 2D-only diffusion wave, sets cells to the
initial-condition point levels stored in the plan HDF where they are above the start level. A level
below the area's starting level, or a nonzero `IC Point Fixed`, is refused. No HEC-RAS result has
been compared (assumed, ungraded).

`--allow-unqualified-feature bc.2d_precipitation_hydrograph` enables rainfall excess from one
area-wide record in a US customary 7.0 diffusion-wave plan. The record starts at the
simulation start and applies each interval depth uniformly across the physical cells. On a fixed
step rainfall stops at the end of the record. The form requires one 2D area without storage
areas or global precipitation, and without structures other than opted-in same-mesh connections.
A zero-ramp start requires every imposed flow hydrograph to start at zero.

An area record also selects the precipitation form of the reported normal-depth line stage.

A record whose dry first ordinate is one interval after time zero rains over that leading period
at the following period's rate. Same-mesh connection warm-up steps take the same rate, counted in
the cumulative depth and the starting volume. Both rules come from one reference comparison (a
fixed-step plan with two connections and no loss layer). A later first ordinate stays dry before
it, and a plan with a loss layer takes no warm-up rain.

A plan whose only connections are same-mesh ones runs its connection warm-up at the stored
warm-up step taken to five decimals of an hour: a stored 0.008333 h (30 s to six decimals) runs as
0.00833 h, 29.988 s, which is the first row's step length and the warm-up rain depth of that same
comparison. A stored value of five or fewer decimals is unchanged. Assumption, from one plan.

The record composes with the SCS curve-number layer and with Courant-controlled stepping (the
latter behind `plan.2d_adaptive_time_step` where the plan needs it, the curve-number layer under
Courant stepping behind `geometry.2d_infiltration.courant`, which acts only with
`FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`). Under Courant stepping the record is a constant-rate
period series: with ordinates `[days, inches]` stored as `f32`, `hours = f32(days * 24)`, the
constant interval `dt = hours[1] - hours[0]` and `ft_per_hour[k] = depth[k] * f32(1 / (dt * 12))`,
a step takes the row `k >= 1` with the smallest `hours[k] >= t_end` (`t_end` the step end in `f32`
hours), at the uniform rate `f64(f32(ft_per_hour[k] / 3600))` ft/s over the whole step. A step is
neither interpolated nor split where it crosses a record time, and the last row's rate is held
past the end of the record. Steps that end at or before `hours[0]` take row 0, which is zero
except under the leading-period rule above. Assumed, ungraded.

Curve-number layers that mark missing data are read only with `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`
(assumptions, ungraded): a negative minimum infiltration rate sets no floor (`0`), and a `NaN`
`SCS Initial Loss Reset Time` never resets, because the strict test `dry + dt > reset` is then
never true. Without the switch both layers keep their `route.model_rejected` refusal.

The default boundary refusal is `bc.unsupported_type`. With the opt-in, an empty group,
duplicate records or an unsupported table returns `bc.precip_hydrograph_out_of_scope`.


One-core HEC-RAS 7.0.2 reference runs of four derived Chippewa_2D p02 cases were compared
against Linux oneMKL. Each meets the 2D campaign bounds of 0.02 ft for water-surface
elevation and 0.1% of inflow for volume. The dry-start case uses two normal-depth perimeter boundaries and starts without any wet cells or imposed inflow.

| Case | Max WSE difference (ft) | Max relative flow difference | Volume difference (% of inflow) | Bitwise datasets |
|---|---:|---:|---:|---:|
| uniform | 0 | 2.72062915e-08 | 2.29403316e-10 | 63/85 |
| dry-start | 6.10351562e-05 | 7.20820103e-08 | 1.15922571e-08 | 55/85 |
| truncated | 0 | 2.72062915e-08 | 2.29403316e-10 | 63/85 |
| zero-control | 0 | 0 | 9.2202281e-11 | 65/85 |

A separate dry-start run with upstream flow and downstream stage boundaries matched
cumulative precipitation bitwise. The largest WSE difference in that run was
14.7094727 ft in the initial downstream stage per face. An upstream stage series
also differed. The flow difference was zero, the volume gap was 1.05929246e-8% of
inflow, and 51 of 85 datasets matched bitwise.

`--allow-unqualified-feature plan.2d_equation_set` admits one finite-difference reach linked to one
SWE-ELM area by broad-crested lateral weirs. This route uses fixed steps, unit theta and computed
initial conditions. The separate area warm-up and `Use Velocity into 2D` settings must be zero. The
same discharge enters both continuity equations with opposite signs. The SWE-ELM face velocity
uses the wetted crest area. The CLI refuses coupled SWE-ELM by default and marks opt-in runs as
`unqualified`.

### Additional 2D outputs

A plan that names `Face Flow`, `Face Water Surface`, `Face Shear Stress`, `Face Eddy Viscosity` or
`Cell Velocity` in `HDF Additional Output Variables` gets them in the results HDF, in the native
7.0.2 layout and attributes. The routes that write them are the fixed-step and Courant routes of
a standalone diffusion-wave area and of a 2D-only SWE-ELM area. A written name leaves the
`hdf_additional_output` omission entry, so it no longer makes the solve exit with code 4. A name
the route does not write stays in that entry: a SWE-ELM area coupled laterally to a 1D river
writes none of the five time series. The explicit VRAM-resident backend refuses such a plan, as it
refuses reference outputs.

- **`Face Flow`** (cfs): the face discharge the solver stored, through the table the face
  velocity uses.
- **`Face Water Surface`** (ft): the stage the face section was taken at. For an interior face
  this is the bed-limited stage of its two cells; a perimeter face is floored at its invert.
- **`Face Shear Stress`** (lb/ft², signed with the face velocity): water density 1.94 times
  `R g / K^2` times the friction speed times the face velocity. `g` is the plan's float32
  gravity; `R` and `K = R^(2/3) / n'` are the face section's. The friction speed is the solver's
  own: for diffusion wave, `K` times the root of the face's water-surface gradient magnitude from
  the step's face terms; for SWE-ELM, the speed of the accepted sweep's friction factor.
- **Summary `Maximum Face Shear Stress`**: zeros for every face, as HEC-RAS 7.0.2 writes it. It is
  not a usable maximum; take the maximum from the `Face Shear Stress` series.
- **`Face Eddy Viscosity`** with `Cell Eddy Viscosity - Eddy Viscosity X` and `- Y`: zeros, and only
  for a plan whose turbulence formulation is `None`; any other formulation is refused.
- **`Cell Velocity - Velocity X` and `- Y`** (ft/s): per cell, the least-squares fit of the face
  normal velocities weighted by each face's flow area over the cell plan area, floored at 0.001.
  The area is the one the reported `Face Flow` and `Face Velocity` imply. With HEC-RAS's own face
  values as inputs, this rule gives HEC-RAS's cell velocity for every cell of every row of the
  diffusion-wave and SWE-ELM natives below, so a cell that differs inherits the difference of its
  face velocities. Not written for SI projects, or for a plan that carries a
  `CELL_VELOCITY_PEROT`, `PEROT_UH` or `WLS` keyword.
- **Starting row.** On the first output row a perimeter face reports its own cell's stage,
  floored at the face invert, whatever the boundary. Its shear comes from that section. This is
  graded on flow and stage boundaries; a normal-depth line takes the rule by assumption. `Face
  Flow` keeps the boundary flow, which is HEC-RAS's own `Flow per Face` for the boundary line.

One-core Linux HEC-RAS 7.0.2 references of Chippewa_2D p02 (20 s base step, flow and stage
boundaries) name all five variables. They were graded against the engine on Linux oneMKL. The
SWE-ELM reference's 36 standard datasets are bitwise those of the same plan without the request.
Each cell is the largest absolute difference, with the first row (the starting state) left out
in brackets:

| Dataset (largest native value, diffusion wave) | Diffusion wave, fixed step | SWE-ELM, fixed step | Diffusion wave, Courant | SWE-ELM, Courant |
|---|---:|---:|---:|---:|
| `Face Velocity`, standard, for scale (4.9 ft/s) | 0.090 (0.090) | 0.105 (0.016) | 2.4e-7 (2.4e-7) | 0.0010 (0.0009) |
| `Face Flow` (13,060 cfs) | 46.0 (46.0) | 144.6 (20.8) | 28.3 (0.00049) | 24.2 (0.19) |
| `Face Water Surface` (708 ft) | 0.0100 (0.0026) | 0.0229 (0.0040) | 0.0099 (0) | 0.0229 (6.1e-5) |
| `Face Shear Stress` (0.23 lb/ft²) | 0.0015 (0.0015) | 0.0043 (0.0011) | 1.7e-5 (1.5e-8) | 8.1e-5 (1.2e-5) |
| `Cell Velocity - Velocity X` (1.8 ft/s) | 0.031 (0.031) | 0.058 (0.0074) | 0.0011 (1.2e-7) | 0.00041 (0.00015) |
| `Cell Velocity - Velocity Y` (4.8 ft/s) | 0.076 (0.076) | 0.041 (0.015) | 0.012 (4.8e-7) | 0.0061 (0.00043) |
| `Face Eddy Viscosity`, `Cell Eddy Viscosity - X` / `- Y` | bitwise | bitwise | bitwise | bitwise |
| Summary `Maximum Face Shear Stress` | bitwise | bitwise | bitwise | bitwise |

Every additional dataset carries the native attributes. Each additional dataset's difference
follows the `Face Velocity` difference of the same run: the fixed-step columns carry the
fixed-step residuals of the standard datasets. The diffusion-wave Courant run has bitwise water surfaces.
There, every additional dataset after the first row is HEC-RAS's to float32 rounding.

Known differences:

- **Starting-row flow on a stage boundary.** On the first row HEC-RAS writes a `Face Flow` for a
  stage-boundary face that differs from its own `Flow per Face` for the same face by up to 28 cfs
  (0.22% of the peak face flow) on the diffusion-wave references and 24 cfs on SWE-ELM. This is
  above the 1e-3 relative flow bar of L2. From the second row on the two agree. The
  engine writes the boundary flow; no rule tried reproduces the native value.
- **Starting-row water surface on one face.** One of the 79 perimeter faces
  differs from the own-cell rule by 0.010 ft (diffusion wave) and 0.023 ft (SWE-ELM) on the
  first row.

## Equivalence claims and native spread

Use L1 exact for bitwise agreement with the pinned Windows HEC-RAS 7.0.2 native at fixed inputs, mode,
and effective cores. Use L2 when WSE is within 0.01 ft, relative discharge is within 0.1%, and the
other L2 comparator checks pass. The proposed Envelope tier compares against the measured HEC-RAS
spread for the same case, including any spread among repeats at fixed settings. Report the metric,
observed envelope, and pair count. Use the strongest tier reached.

The native Chippewa SWE-ELM case spans 0.162720 ft WSE across 32 pairs. The p17 study variant spans
0.012573 ft WSE and 0.316829% relative discharge across 32 pairs. The C7 bridges-only Diffusion Wave
envelope is 0.00073242 ft WSE and 0.00001523% relative discharge across 32 pairs. Its Windows repeat
pairs at one and eight cores and Linux repeat pairs at one core meet L1. The Linux eight-core
mode-0 repeats fail L1 and meet L2, with maximum differences of 0.00018311 ft WSE and 0.00000812%
relative discharge. The measured envelope can explain the scale of a difference while the applicable
L2 limits and feature-admission rules remain in effect. See the
[C7 repeat and mode comparisons](../equivalence/README.md#c7-mode-0-repeat-pairs).

Known discrepancy, Rio Grande de Manati Lower Reach (MN01, MN02, MN03, MN06, MN07, MN09):

L1 on Windows 0.1.0-exp (Dec 2). Linux main against the same natives, labelled by maximum difference (1D L1 ≤ 0.01 ft, L2 ≤ 0.1 ft; volume ≤ 0.1% of inflow): MN01, MN02, MN03 and MN06 are 1D L1 (max WSE diff 3.05e-5, 6.87e-5, 0.0045 and 0.00061 ft); MN07 and MN09 are 1D L2 (0.0133 and 0.0102 ft). Every volume gap is at most 2.1e-4% of inflow. Each row's flow difference and bitwise count are in `equivalence/evidence.json`. Windows check of current main pending.

## Major gaps

| Key | Meaning |
|---|---|
| `ruleset.hecras_6_6` | The plan was compiled by HEC-RAS 6.6. The 6.6 rule set covers 2D-only plans. 6.6 diffusion-wave plans are qualified and admitted by default (L2 on Chippewa_2D and BaldEagle p18 and p19). 6.6 SWE-ELM is qualified only in the HEC-RAS 6.6 build (oneMKL 2021.3) and is otherwise refused unless `--allow-unqualified-ruleset` is given. 1D and coupled plans always refuse it. See [rulesets.md](rulesets.md). Releases other than 7.0.x and 6.6 fail bundle validation. |
| `plan.breach` | Active or unresolved breach data. The default route refuses it. A diagnostic opt-in covers one narrowly scoped [storage-to-2D diffusion-wave breach](2d-breach.md). The opt-in does not reach L2: on BaldEagle p19 its peak water-surface difference is 0.010437 ft against the stock HEC-RAS 7.0.2 run and 0.111267 ft against the 20-second reference (the same plan with 20-second base and hydrograph output), above the 0.01 ft limit. Both peaks come from one transient at 70.5 hours, where one cell's convergence test takes one more outer iteration than HEC-RAS. The breach flow now matches HEC-RAS bit for bit through piping, and the open-breach form matches the native flow area on 645 of 646 fully formed rows when fed native stages. The 82 rows while the open breach widens still differ by up to 0.035 ft2, and the run carries that difference to the 70.5-hour transient ([remaining difference](2d-breach.md#remaining-difference)). Plans with only phantom or inactive records may run when the rest of the bundle is supported. Reports list those records under `plan.breach_ignored`. See [breach admission](breach-admission.md). |
| `event.meteorology` | Meteorology other than gridded period-cumulative precipitation in inches, or gridded precipitation in a plan without 2D flow areas. Any `Event Conditions/Meteorology/Wind Speed` group refuses under this key, so wind-forced plans do not run. On derived copies of the Chippewa p02 SWE-ELM bundle both `capabilities` and `solve` exit 3 with `meteorology groups ["Wind Speed"]`. No retained HEC-RAS 7.0.2 wind-on plan HDF was available to confirm the storage form; the copies use the group and `Enabled` attribute that the ras-commander fixtures write. |
| `plan.2d_coriolis` | A SWE-ELM plan whose `Plan Data/Plan Parameters` attribute `2D Coriolis` cannot be used: a value other than the text `True` or `False`, or `True` with a `2D Latitude for Coriolis` that is absent, unset (the float32 maximum), outside -90 to 90 degrees, or different between areas. `True` with one usable latitude also refuses on a SWE-ELM area coupled to 1D reaches, which no native grades. A 2D-only SWE-ELM plan with Coriolis on runs by default with the Coriolis term (see [SWE-ELM parity](swe-elm-parity.md#coriolis)). A latitude alone, with `2D Coriolis = False`, is not refused and changes nothing. Diffusion-wave plans are not affected. |
| `event.2d_rainfall` | 2D gridded rainfall outside the qualified form. Admitted by default only on HEC-RAS 7.0 2D-only diffusion-wave plans with one 2D area, no structures and no storage areas (L2 against HEC-RAS 7.0.2 on Chippewa_2D, water surface and flow bitwise; see [2d-rain-adaptive.md](2d-rain-adaptive.md#default-admission)). Outside that form `--allow-unqualified-feature event.2d_rainfall` admits supported experimental combinations for qualification runs. The SWE-ELM combination requires one fixed-step, unit-theta 7.0 area with prescribed flow or stage boundaries and standard convergence. For experimental SWE-ELM combinations see [the fixed-step opt-ins](omitted-outputs.md#2d-reference-locations). Structures and storage areas still refuse with rain. Each raining step solves the full cell continuity system. Rainfall enters the cell target as volume (ft³) and is included in cumulative inflow, precipitation excess and the mass balance. On Windows, a solve that uses rainfall or Courant stepping reports `accuracy_tier` L2, not the diffusion-wave route's L1 ([default-on bar](2d-rain-adaptive.md#default-on-bar-d-4-re-measure-and-edge-cases)). On Linux every such solve reports `unqualified`, and so does the no-rain fixed-step control, because Linux builds are experimental ([Solvers and platforms](#solvers-and-platforms)). Under gridded rainfall the written `Stage` of a 2D normal-depth line follows a stage-band test on the line's last face, and that rule is confirmed against HEC-RAS only where the last face carries no flow: the flow thresholds (0.01, 0.1, 1 and 5 cfs) and the 20, 30 and 50 ft band edges are an assumption not yet seen in a result, and the stock BaldEagleDamBrk p06 result fits the rule on all 1,442 rows without depending on those thresholds. When a flow threshold or one of those band edges decides a written row, `solve` prints a warning on stderr and lists the line under `warnings` in its receipt. The hydraulic results do not depend on this column. |
| `event.2d_rainfall.straddling_step` | 2D gridded rainfall with structures, where a computation step straddles a rain record time at which the rain rate changes. The step is refused by default pending a native comparison. A fixed step is refused at admission; under Courant stepping the run stops at the first such step (`route.solve_rejected`, exit 3, nothing written). `--allow-unqualified-feature event.2d_rainfall.straddling_step` integrates the rainfall source across the covered rain periods using cumulative depths at the two step endpoints. The hydraulic step duration is unchanged. Plans without structures keep their behaviour. |
| `event.2d_rainfall.normal_depth_without_gridded_rain` | A 2D normal-depth line in a plan that holds a `Precipitation` group without gridded rainfall (`Mode` = `None`, for example). The written `Stage` rule of the line follows the group, not the rain; no HEC-RAS run confirms that case, so it is refused. No opt-in waives it. |
| `plan.2d_equation_set` | SWE-LIA, a missing or unknown 2D equation set, mixed per-area equation sets, and SWE-ELM coupled to 1D reaches. Supported: diffusion wave, and SWE-ELM in 2D-only plans. |
| `geometry.2d_multiple_areas` | More than one 2D flow area outside the SA/2D two-mesh form: diffusion-wave areas in a 2D-only plan, joined only by SA/2D connections between different areas, each a qualified connection (see `route.model_rejected`). Two such areas are admitted by default (BaldEagle p18). The model steps any number of areas and links, but no HEC-RAS result with three or more areas has been compared, so three or more are refused under this key unless `--allow-unqualified-feature geometry.2d_multiple_areas` is given; the run is then recorded as unqualified. Connections without a gate group (weir only) and connections with culverts stay refused for any area count: the result layout written for a connection needs one gate group, and no retained HEC-RAS run has the other forms. No public three-area 2D-only HEC-RAS project exists to grade against: the only BaldEagle geometry with three 2D areas couples them to 1D reaches (`geometry.coupled_2d_multiple_areas`), and building one needs new meshes and geometry completion. |
| `geometry.coupled_2d_multiple_areas` | Fixed-step HEC-RAS 7.0.2 FD with three DW areas, river laterals and a 2D-to-storage connection. The mixed operators, connection exchange and combined results require qualification. See [multi-area coupling](2d-coupled-multiple-areas.md). |
| `route.model_rejected` | The plan passed the first checks but its model is outside the qualified forms. Examples include a river reach connected directly to a 2D area and two areas joined by a connection other than the qualified SA/2D Dam (ogee crest, approach ratio 0.6, one sluice gate group, no culverts). |
| `geometry.same_mesh_connection` | An SA/2D connection within one 2D area that falls outside the experimental forms. The detail names the connection and each disqualifying property. The route covers 2D-only diffusion-wave plans under the HEC-RAS 7.0 rule set without breach, override HW/TW connectivity, or velocity transfer into 2D. Separate default-off switches enable one level culvert with mesh overflow, single-face broad-crested weir-equation overflow, and a method-4 user gate with that overflow. See [same-mesh connection switches](same-mesh-connections.md#additional-experimental-switches). Mode-32 bridge hydraulics use a separate opt-in route. |
| `geometry.same_mesh_experimental` | Same-mesh SA/2D routing admitted only by `--allow-unqualified-feature geometry.same_mesh_experimental`. The gate coupling (held per outer iteration, relaxed between iterations, with a flow test that can add iterations) is a set of assumptions that no HEC-RAS result has been compared with in its present form. An earlier form, on derived BaldEagle p03, failed L2 against HEC-RAS 7.0.2 on water surface (0.042 ft > 0.01 ft; flows within the flow limit, oneMKL). For a gated connection, Weir Flow leaves out the gate faces, which BaldEagle p06 cannot tell from the sum over all faces minus the gate flow, and native's Gate Area is up to 0.155 ft2 below the engine's on five one-minute p06 rows near the full opening. See [same-mesh-connections.md](same-mesh-connections.md). |
| `geometry.same_mesh_crest_above_last_knot` | A run-time stop on an experimental same-mesh connection: a step would read a stepped crest face's table (more than one knot) above its last knot, which is the crest range's top rounded up by the knot rule (683.00098 ft for BaldEagle's Sayers Dam). The section above that knot is not established and no HEC-RAS result has been compared with it. `capabilities` still reports the plan as supported, because the stages are not known before the run; the solve exits 3 under this key with `output_written` false. The detail names the connection, the mesh face, the height above the knot and the hour. A flat face (one knot) is not stopped. The retained BaldEagle N1 and p06 results stay at least 12 ft below the knot. `--allow-unqualified-feature geometry.same_mesh_crest_above_last_knot` lifts the stop for a qualification run. See [same-mesh-connections.md](same-mesh-connections.md). |
| `geometry.same_mesh_gate_range` | A run-time stop on an experimental same-mesh connection with a gate group: the run would take a submerged gate state (the lower water at 0.67 of the higher above the invert or more), the gate law has no value where it is evaluated (head below 1.25 openings with submergence 0.76 or more on a spillway that is not broad-crested), or the prescribed opening is above the gate height. The submerged sluice, orifice, submerged weir and reverse pieces of the law are assumptions that no HEC-RAS result of a same-mesh connection gate reaches. `capabilities` still reports the plan as supported, because the stages are not known before the run; the solve exits 3 under this key with `output_written` false. The detail names the connection, the gate group, the hour, the head and tail water and the opening. A stage the solver only passes through does not raise it. See [same-mesh-connections.md](same-mesh-connections.md). |
| *(admitted; two-mesh flow back over a dry head-water piece)* | A two-mesh crest piece whose head-water line is at or below the crest, under a wet tail-water line above it, computes zero flow: the flow back over it is dropped. `FAST_UNSTEADY_TWO_MESH_DRY_HEAD_STOP=1` (default off) stops the run there instead. The stop stays off until a verification run shows that it changes no verified result. |
| *(run-time stop; storage-connection gate outside the graded states)* | The level-pool SA/2D connection computes free sluice flow and, by default, the submerged band: submergence `S` (tail water over pool above the gate invert) from 0.67 to below 0.9 with the head above 1.25 openings, by the gate law of the same-mesh connections (the sluice law with `3 (H - T)` for `H`, blended linearly in `S` toward the group's orifice flow up to 0.8, and orifice flow `Co W B sqrt(2g (H - T))` from 0.8). Graded against HEC-RAS 7.0.2 one-core natives of derived BaldEagleDamBrk p19 (breach off, gate invert 582 ft, 2D Manning's n raised to 12, 20, 40 and 80 so that the tail water submerges the gate; 27 h windows before the pool reaches the ogee crest): water surface within 0.0025, 0.00085, 0.00012 and 0.000061 ft; gate flow within 0.021 cfs (8e-6 relative) on 407 submerged-sluice and 122 orifice base rows (4051 and 1221 hydrograph rows) at output-row `S` from 0.67 to 0.863. The bound 0.9 leaves the steps between rows that margin within the orifice equation. Any other state outside free sluice flow (weir flow through the opening and its band below 1.25 openings, `S` of 0.9 or more, reverse flow) stops the run with `storage connection left the free sluice range` (or `reverse flow through a storage gate`), as does every submerged state under a `1D-2D Gate Flow Submergence Decay Exponent` other than 1. `FAST_UNSTEADY_POOL_GATE_SUBMERGED=1` (default off) computes those weir and high-submergence states by the same law and records `structure.storage_gate_submerged_unverified`; reverse flow still stops. A submerged ogee crest (tail water at or above the crest) keeps its own stop. The SWE-ELM pool route shares this gate; its submerged states are not graded under SWE-ELM. |
| `geometry.sa_2d_crest_below_cells` | A two-mesh connection with a stored crest point more than 0.005 ft below the higher cell minimum of its saved segment. Two retained HEC-RAS 7.0.2 run logs report such a crest raised when the run started, so the stored crest is not the one those runs computed with. With the environment variable `FAST_UNSTEADY_TWO_MESH_CREST_LAWS=1` the run takes the raised crest, an assumption for a segment boundary. |
| `plan.2d_adaptive_time_step` | Courant-controlled 2D time stepping outside the qualified form. Admitted by default only on HEC-RAS 7.0 2D-only diffusion-wave plans with one 2D area, no structures and no storage areas, and on the same form with one standalone SWE-ELM area (with or without gridded rain; no reference lines or points, no infiltration), which is L2 against HEC-RAS 7.0.2 with the native step count on three Chippewa_2D fixtures ([swe-elm-parity.md](swe-elm-parity.md#courant-stepping)). On Windows, every dataset is bitwise against HEC-RAS 7.0.2 on Chippewa_2D without rain except one float32 ulp in one face of the summary `Maximum Face Courant` record (122 of 123 datasets); with rain, residual diagnostics after convergence differ at about 1e-10. On Linux (one thread, oneMKL, Rust math library) the same no-rain solve is L2 with 103 of 123 datasets bitwise: water surface and flow are bitwise and 20 diagnostic datasets differ. Outside that form `--allow-unqualified-feature plan.2d_adaptive_time_step` admits it for qualification runs. The Courant loop steps no connection: with a two-mesh, same-mesh or storage-area connection the route refuses the plan (`route.model_rejected`, in `capabilities` and `solve`, nothing written). |
| *(admitted)* Courant ladder and output rows | By default (`FAST_UNSTEADY_COURANT_ACCEPT_NATIVE` off) the Courant ladder stops at b x 2^(maximum doublings). When the base output interval is not a whole multiple of that step, HEC-RAS 7.0.2 run logs report a largest step one level higher, and the adaptive and profile blocks can leave out a row of the HEC-RAS result without a warning (three cases, each needing an instant off the step grid). Set the variable to `1` for our assumed ladder top and row rule, checked against HEC-RAS 7.0.2 results. See [2d-rain-adaptive.md](2d-rain-adaptive.md). |
| `plan.2d_adaptive_time_step.short_step` | Only with `FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1`: a Courant step of 0.288 s or less. The rule that decides which steps write an adaptive or profile output row is our assumption. HEC-RAS results agree with it on BaldEagleDamBrk p18c and stock p06 at the steps those runs take, and no HEC-RAS run we hold has a step this short, so the engine stops there: `solve` stops before the first one, exit 3, nothing written, the key in `refusals` and `error`, built as `engine.abort` is. `--allow-unqualified-feature plan.2d_adaptive_time_step.short_step` runs it and marks the run unqualified; the `plan.2d_adaptive_time_step` opt-in does not. `capabilities` keeps such a plan supported, because whether a run reaches a step that short depends on its Courant numbers. The bound is four times the rule's assumed 2e-5 h tolerance: above it the first test of the rule decides every row, at or below it the predicted step can change a row. A run whose steps all exceed it is unchanged. |
| `plan.2d_adaptive_time_step.courant_bounds` | Only with `FAST_UNSTEADY_COURANT_ACCEPT_NATIVE=1`: a Courant-controlled 2D plan whose Min Courant is not below half of its Max Courant. HEC-RAS 7.0.2 stopped such a plan at its data check and computed nothing, for a derived Chippewa_2D p02 with Min 5 and Max 10. The engine refuses it at `capabilities` and `solve`, and no opt-in waives it. |
| *(admitted; scope caveat)* | Large regional plans inside the rain and Courant qualified form. Default admission of gridded rainfall, Courant stepping, both together, and rainfall with a curve-number layer rests on HEC example evidence (Chippewa_2D p02, L2 against HEC-RAS 7.0.2) until the large-watershed coverage comparison (Linux HEC-RAS 7.0.2, L2) is in. Large single-area plans inside the form run by default meanwhile; check such results against HEC-RAS. The solve report's `qualified_form` field names the switch and evidence behind each such admission. |
| `plan.2d_matrix_solver` | 2D matrix solvers other than PARDISO (for example the iterative solvers). |
| `plan.hdf_output_flag` | A 2D plan whose `Plan Data/Plan Parameters` switches on `HDF Write Warmup` or `HDF Face Node Velocities`. Native results hold extra rows or datasets for these; the 2D result writer produces the standard result set only. Off forms are an absent attribute, `False`, `0`, and integer 0; any other value, including one that cannot be read, refuses. The layout flags (`HDF Chunk Size`, `HDF Compression`, `HDF Fixed Rows`, `HDF Flush`, `HDF Spatial Parts`, `HDF Use Max Rows`) change storage, not content, and do not refuse. The completed BaldEagleDamBrk p06 result HDF (`BE06_met_2h`) stores `HDF Write Warmup = True`. `HDF Write Time Slices` is refused under `plan.time_slicing`. `HDF Additional Output Variables` is reported as an [omitted output](#omitted-outputs-reported-not-refused), not refused. |
| `plan.2d_with_fv1d` | One US Customary theta-one FV reach can be coupled to one fixed-step diffusion-wave area through plain broad-crested lateral weirs with `--allow-unqualified-feature plan.2d_with_fv1d`. The result reports `unqualified`. The route requires a flow hydrograph at the inlet, normal depth at the outlet, dry laterals at steady startup, and the computation interval during warm-up. |
| `geometry.direct_1d_2d_interface` | A 1D reach end directly attached to a 2D flow area, as on BaldEagle p17 (upstream end) and p15 (downstream end). The detail identifies the endpoint and its compiled perimeter map. An upstream-end route (`1d_2d_direct_diffusion_wave`) runs only with `--allow-unqualified-feature geometry.direct_1d_2d_interface` and reports `unqualified`: on BE17b (p17 with the Lock Haven RS 21200 breach disabled) the Windows build misses the L2 bar against the one-core Windows native on both measures (0.010498 ft against the 0.01 ft limit and 2.8605e-3 relative flow against 1e-3; the Linux build gave 0.00964 ft and 2.88e-3), and on its lateral-free variant the Linux result misses it too (0.01007 ft and 1.06e-3). Re-measured after the route added the first river node's stage row into its flow row (Linux build, oneMKL, one thread): 0.0118 ft and 6.6e-3 against the Windows native, 0.0120 ft and 6.8e-3 against the Linux native; with `FAST_UNSTEADY_DIRECT_NATIVE_HANDOVER=1` 0.0117 ft and 2.5e-3 (Windows), 0.0116 ft and 2.3e-3 (Linux). The largest stage difference is a lateral structure tailwater in the last rows of the run. The two natives differ from each other by 0.0087 ft and 2.1e-3, so the flow measure is at the native spread and the stage measure is not. A downstream-end attachment (p15) has no route: it needs the reach's downstream boundary to take the stage of the mapped perimeter cells and the mesh to take the reach-end flow, the mirror of the upstream exchange, which the FD boundary set does not have. |
| `structure.lateral_to_2d` | 1D-to-2D lateral structures outside the qualified lateral-weir form, or with active breach data. |
| `geometry.pipe_networks` | Pipe networks (out of scope). |
| `geometry.2d_infiltration` | 2D infiltration outside the qualified form. Qualified: an SCS curve-number layer (exactly the native per-cell datasets and the single `SCS Initial Loss Reset Time` property) on a 2D-only diffusion-wave plan with one 2D area, a fixed step and gridded rainfall; against HEC-RAS 7.0.2 on Chippewa_2D every infiltration dataset is bitwise. On Windows, `cn_clamp_m2` is whole-file L1 and the reset fixtures are L2 only for the rain-only residual and iteration diagnostics, face velocities near 1e-7 ft/s and four volume-error attributes. On Linux (one thread, oneMKL, Rust math library) `cn_clamp_m2` is L2 with 69 of 87 datasets bitwise, and the reset fixtures are L2 at 69 of 87 as well; the 18 datasets that differ in `cn_clamp_m2` are iteration counts, residual and correction diagnostics and `Face Velocity` (up to 4.8e-7). Such plans run by default within the rainfall qualified form. A top-level `Geometry/Infiltration` group also refuses when an area carries infiltration or impervious parameters. See [2d-infiltration.md](2d-infiltration.md). |
| `geometry.2d_infiltration_deficit_constant` | Deficit-and-constant infiltration outside its admitted form. Admitted by default: the expected cell datasets, no `Properties` and no percent-impervious layer, on a fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall (diffusion wave L2 at 72/88 datasets bitwise with bitwise loss series; SWE-ELM L2 at 0.00153 ft and 58/88, one core, oneMKL, Linux). Beside a percent-impervious layer on SWE-ELM, `--allow-unqualified-feature geometry.2d_infiltration_deficit_constant` runs it for qualification; no HEC-RAS reference of that form exists. See [2d-infiltration.md](2d-infiltration.md#deficit-and-constant-qualification). |
| `geometry.2d_infiltration_green_ampt` | Green-Ampt infiltration. `--allow-unqualified-feature geometry.2d_infiltration_green_ampt` runs exactly the eight native members without a percent-impervious layer on a fixed-step HEC-RAS 7.0 single-area 2D-only diffusion-wave or SWE-ELM plan with gridded rainfall. Against HEC-RAS 7.0.2 (one core, oneMKL, Linux) loam, clay and sand are L2 on diffusion wave (at most 6.1e-5 ft) and loam is L2 on SWE-ELM (0.00665 ft), but a soil near saturation (initial water content 0.44 of 0.46) fails at 0.0777 ft: native infiltrates more there by a rule not established. It stays opt-in until that rule is found. Other layers and contexts stay refused. See [2d-infiltration.md](2d-infiltration.md#green-ampt). |
| `geometry.2d_percent_impervious` | 2D percent-impervious layers outside the qualified form. Qualified: exactly the three native members (`Cell Center Classifications`, `Face Center Classifications`, `Percent Impervious`) beside a qualified curve-number layer, in the curve-number plan context; L2 against HEC-RAS 7.0.2 on two Chippewa_2D derivations. On Windows the two derivations are 68/87 and 69/87 datasets bitwise, the curve-number base's level when they were measured; they predate the four-lane rain-rate sum described in [2d-infiltration.md](2d-infiltration.md#why-l2-and-what-l1-takes), after which the curve-number base is 69/87, and have not been re-measured: water surface, flow, infiltration and precipitation bitwise, `Cell Cumulative Excess Depth` bitwise or within 9.76e-18 in (3 values). On Linux (one thread, oneMKL, Rust math library) they are 69/87 and 70/87, and the curve-number base is 69/87; water surface, flow, infiltration and precipitation are bitwise there as well. Refused: other members, no infiltration layer, or beside deficit and constant. See [2d-infiltration.md](2d-infiltration.md#percent-impervious). |
| *(admitted)* curve-number rounding forms | **Assumption.** The default rounding forms of the curve-number loss are not confirmed by any HEC-RAS 7.0.2 result. `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`, off by default, applies an alternative set of forms that are also our own assumptions ([2d-infiltration.md](2d-infiltration.md#native-rounding-forms-switch-off-by-default)). Its forms of the retention S and the SCS denominator move last bits of the hydraulics; they are consistent with HEC-RAS 7.0.2 results, exact form not singled out. Its forms of the minimum rate, the pervious fraction and the reported infiltration depth are **assumptions**: on every native held they give the same bits as the default forms, so no held result tells them apart. What would close it: a HEC-RAS 7.0.2 run of a curve-number plan where the forms differ in an output (a minimum rate that binds at a value where the two products differ, and a percent-impervious layer with values where f differs), then a per-form A/B against that native. |
| *(admitted)* `geometry.2d_mesh_authoring` | 2D mesh-authoring inputs (`2D Flow Area Break Lines`, `2D Flow Area Refinement Regions`) are admitted, empty or populated, whenever the geometry stores the built mesh for every 2D area. Admission assumes the bundle's mesh was built by HEC-RAS from the same geometry. HEC-RAS reads them only while it generates the mesh; the solver reads the stored cells, faces and face points. On BaldEagle p18 (frozen 7.0.2 bundle, break lines present), solving with the break-line group removed is bitwise equal to solving with it. The report lists one `supported` feature per group and its authored-feature count, with the same classification on every route and whether or not another feature refuses the plan. |
| `geometry.2d_mesh_authoring_unbuilt` | Authoring groups beside a geometry that does not store the built mesh. The mesh would have to be regenerated from the authoring inputs. |
| `geometry.2d_ic_points`, `ic.2d_startup_mode` | 2D initial-condition points and 2D startup modes other than the qualified ones. |
| `geometry.xs_minor_loss` | A non-zero cross section `Minor Loss` (`Geometry/Cross Sections/Attributes`) on a route other than the FD 1D one (FV 1D and the coupled 1D/2D routes), which do not apply it. The FD 1D route applies it by default and reports the key as supported: the steady initial profile adds `K` times the section's velocity head over the reach to the next section downstream, and the unsteady momentum equation adds `K V\|V\|/(2 g dx)` with the section's velocity to the segment that ends at the section, as it places the contraction/expansion loss. Graded against HEC-RAS 7.0.2 (Linux Wine build, one core): bitwise on all 32 result datasets of three derived 3ReachUnsteady fixtures (K 0.3 and 0.6 at one section, 0.3 at two); ContExp p04 (26 loss sections) 0.0026 ft and 1.9e-4 relative flow, the same stage residual as the loss-free p01 (the inline gate initialization below). |
| `ic.2d_initial_conditions` | Per-cell initial conditions. A `2D Flow Areas/<area>` dataset under `Initial Conditions` with a finite value (the form a prior water surface would take; HEC-RAS writes the dataset NaN where none is set) or any member the engine does not know. On a 2D plan the all-NaN group and the IC point datasets are named by this key too. No route applies other per-cell values. A prior water surface (`Startup Mode = Prior WS` with the per-area `Water Surface` and `Face Velocity` datasets) is reported under `ic.prior_ws` instead. |
| `ic.prior_ws` | A prior water-surface start (`Startup Mode = Prior WS`) outside the applied form, or a prior water-surface group without that startup mode. Applied: one standalone 2D area on a HEC-RAS 7.0 plan (2D-only, no structures or storage areas, fixed step, the area's two prior datasets alone). Diffusion wave runs by default (L2 against HEC-RAS 7.0.2 on Chippewa_2D p02 started from p01: 0.00916 ft, 52/85 datasets bitwise, one core, oneMKL, Linux); SWE-ELM needs `--allow-unqualified-feature ic.prior_ws` (bitwise for 17 output rows, then 0.049 ft, outside L2). See [2d-prior-ws.md](2d-prior-ws.md). |
| `structure.bridge_family_gap_state` | Only with `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP=0`: a run-time stop on a 1D bridge or culvert whose accepted state (the initial condition or any step) has a tailwater below the lowest submerged curve of its rating family and more than 0.1 ft above the free-flow headwater, a state the table does not cover. `capabilities` still reports the plan as supported. The detail names the river, reach and RS, the time step or IC, the tailwater, the free-flow headwater and the first submerged curve's tailwater. BaldEagle p01 (RS 23828) ends here with the lookup off. `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP` (an assumption, on by default; `0` turns it off) turns the stop off and takes an extrapolated headwater. See the paragraphs on river crossings below. |
| `structure.gate_regime_unqualified` | A run-time stop on a broad-crested sluice gate (Method 0, Head Reference 0) whose state, trial or accepted, fails a free-flow test (a closed gate, a head below 1.25 openings, or a tailwater fraction of 0.67 or more). `capabilities` still reports the plan as supported and L2-capped. The detail names the structure, the gate, the failed test, the state and the step. `engine.structure_flow` is kept for a structure that cannot be assembled without a recorded gate test. The opt-in `--allow-unqualified-feature structure.inline_gate_regimes` evaluates those regimes instead (see the inline gate paragraph below); it is not qualified. |
| `geometry.calibration_region_output` | Land-cover calibration regions are admitted on the coupled diffusion-wave path for a mesh that stays dry. The 2D-only diffusion-wave writer is tested for fixed steps without rain or connections and remains guarded at CLI dispatch. Its rain, infiltration, Courant-stepping and same-mesh forms are static-confirmed, ungraded. For standalone fixed-step SWE-ELM, `--allow-unqualified-feature geometry.calibration_region_output.2d_swe_elm` enables the experimental writer. Storage pools and two-mesh links are outside these opt-ins. See [Calibration Regions](calibration-regions.md). |
| `ic.restart_file` | Restart starts are qualified for 1D finite-difference plans when a HEC-RAS 7.0.2 Windows restart file is staged beside the bundle (Rio Grande de Manati p03 and p06 are whole-file L1). This key refuses a restart file that is missing, is not beside the bundle, or is not in the 7.0.2 Windows format. For a 7.0.2 Windows standalone single-area diffusion-wave plan, `--allow-unqualified-feature ic.2d_startup_mode` enables a fully implicit restart with fixed or Courant stepping, with or without precipitation, for manual qualification. Chippewa_2D p02 reached whole-file L1 across its 00:20–00:40 restart window, with all 82 datasets bitwise. Against a HEC-RAS 7.0.2 restart from the same native file, every derived Chippewa_2D p02 restart is L2 with no wet/dry flips: fixed 2 min steps from 00:20 (hydraulic datasets 14/14 bitwise), gridded rain with Courant stepping from 01:00 (14/15, face velocity within 1.5E-11 ft/s), and gridded rain with fixed 20 s steps from 00:45 (12/15, face velocity within 3.0E-8 ft/s, flow within 1.1E-7 of peak) and from 01:00 (14/15, within 1.5E-11 ft/s); the other differences are solver diagnostics within 1.2E-7 ([restart-write.md](restart-write.md#starting-a-2d-plan-from-a-restart-file)). A Courant restart starts the ladder at its starting step, as HEC-RAS 7.0.2 does. The 2D reader also refuses, with this key and in `capabilities` as well as `solve`, a checkpoint whose file name or recorded clock time differs from the plan start, a mesh dimension that differs from the bundle, non-finite saved state, a window that does not end on a computation step, a Courant window that is not a whole number of base output intervals, a 2D infiltration layer (the restart file also carries soil state, which is not restored; the curve-number state is decoded but ungraded, since no HEC-RAS 7.0.2 restart of a curve-number plan on a graded mesh is held), additional output variables and multirate screening. Default 2D admission still requires the opt-in. 1D finite volume, SWE-ELM and coupled 1D + 2D restart starts remain refused. |
| `restart.write_*` | Restart-file output. A plan that asks for a restart (`Write IC File`) solves as before; the file is written only for a single river reach with an inflow hydrograph upstream and a stage hydrograph downstream, no structures, storage or warm-up, and a write time on the computation grid. Other plans report the typed refusal in the `restart_write` block of the solve receipt and write no file. A write at midnight is refused as `restart.write_time_name` unless that key is given to `--allow-unqualified-feature`; the file is then named with the previous date and `2400`, the form of held HEC-RAS 6.3.1 and 6.5 files (assumption for 7.0.2). 2D diffusion-wave restart output is written, without a template, for a 7.0.2 Windows, US Customary, 7.0-rule standalone single-area plan from computed initial conditions, with fixed or Courant stepping, with or without precipitation; it is refused (`restart.write_2d_*`) for an infiltration layer (curve number included), theta other than 1, additional output variables, multirate screening, pools, links, bridges, a run started from a restart and the VRAM-resident backend. On Chippewa_2D p02 derivations the written file has the native prefix, clock and step words and footer, and HEC-RAS 7.0.2 started from it matches HEC-RAS started from its own file: every hydraulic dataset bitwise for fixed and rain Courant plans, L2 (7.9E-4 ft) for a rain fixed-step plan, the engine's own difference on that plan. Shallow-water and coupled restart output is not implemented. See [restart-write.md](restart-write.md). |
| `plan.1d_methodology`, `plan.window`, `plan.friction_slope_method` | 1D methods and options outside the qualified set. |
| `plan.theta` | Finite difference: a `1D Theta` below 0.6, above 1 or not finite, refused as unmeasured. The finite-difference route has L1 evidence against HEC-RAS 7.0.2 at 1 and at 0.6 (Ungaged_area p03). A value strictly between 0.6 and 1 is admitted as **interpolated, not measured**, and `capabilities` says so in the feature detail. A stored float32 value within 1e-6 of 0.6 or 1 counts as that end (0.6 is stored as 0.6000000238). `capabilities` and the finite-difference model read apply the same check. Finite volume: any value other than 1. On the 2D and coupled paths a value other than 1 is refused as `route.unqualified_feature`. The HEC-RAS User's Manual gives 0.6 to 1.0 as the range of the factor ([Unsteady Flow Simulation Options](https://www.hec.usace.army.mil/confluence/rasdocs/rasum/latest/performing-a-1d-unsteady-flow-analysis/performing-unsteady-flow-calculations/unsteady-flow-simulation-options), Computational Options and Tolerances). |
| `plan.theta_warmup` | Finite difference: a `1D Theta Warmup` below 0.6, above 1 or not finite, the same range as `plan.theta`. The value is read, but a 1D-only finite-difference warm-up steps with `1D Theta`; only the placeholder reach of an all-2D plan steps with it. The L1 evidence against HEC-RAS 7.0.2 is at warm-up theta 0.8: Ungaged_area p03, 1D ledger row 74, graded input u9e762e612600 (1D Theta 0.6, one warm-up step). Other admitted values are interpolated, not measured, and the feature detail says so. Also refused: more than one warm-up step (`1D-2D Number of Warmup Steps` > 1) with a warm-up theta different from `1D Theta` (stored float32 values compared exactly; this includes the default warm-up theta 1 against a `1D Theta` below 1), detail "multi-step warm-up with warm-up theta ≠ 1D Theta: engine warm-up uses 1D Theta; unmeasured". Only one warm-up step at a different warm-up theta is measured, and over several steps the engine may run a different scheme from HEC-RAS. One step, or equal values, stays admitted. Lifting this refusal needs a derived native run with 3 warm-up steps at warm-up theta 0.8 and `1D Theta` 0.6 (not requested). Finite volume: any value other than 1 (the finite-volume solver does not read it). On the 2D and coupled paths a value other than 1 is refused as `route.unqualified_feature`. |
| `plan.encroachments`, `geometry.encroachment_tables` | Encroachment inputs. `plan.encroachments` is reported when the plan HDF holds `Plan Data/Encroachments` (the unsteady 1D encroachment table and options, or a 2D floodway analysis). `geometry.encroachment_tables` is reported when the cross-section property tables carry the native `Encroachment_L_R` dataset, which marks tables the preprocessor rebuilt with encroachment stations applied. The solvers read the property tables as they are and never read `Plan Data/Encroachments`, so each marker refuses on its own. The 1D finite-difference, 1D finite-volume and 2D library readers refuse both keys too, so a direct library caller cannot bypass the capability report. Stock evidence: UnsteadyEncroachment p03 (Method 1, explicit stations) carries both markers; p02 carries neither and is whole-file L1. |
| `plan.hdf_write_warmup` | Writing warm-up steps to the HDF in finite-volume plans. |
| `plan.time_slicing` | Time slicing requested by plan setting: `1D-2D Maximum Number of Time Slices` other than 20, `1D-2D Minimum Time Step for Slicing(hours)` other than 0, `HDF Write Time Slices` true, or the boundary-sidecar `Time Slicing Parameters` flag set. No solver reads these. Critical-boundary slicing (per-boundary `Critical Flow`) is a separate, qualified path. |
| `plan.2d_ws_convergence_tolerance` | A non-zero `2D WS Max Tolerance`, `2D WS RMS Tolerance` or `2D WS Stalling Tolerance` while `2D Advanced Convergence` is on (or in an unknown form). With the test off or absent the tolerances are admitted: HEC-RAS 7.0.2 wrote a result bitwise identical to the stock plan's on a derived Chippewa_2D fixture with 0.15 / 0.002 / 1 and the test off, and the Rust solve of that fixture grades as the stock plan does (water surface 0 ft). The opt-in below admits them with the test. |
| `plan.2d_advanced_convergence` | A 2D plan with `2D Advanced Convergence` on for any 2D area. HEC-RAS then also ends iterations by its max/RMS/stalling tests, which are not implemented. A missing attribute means off. `--allow-unqualified-feature plan.2d_advanced_convergence` (2D-only diffusion wave) solves the plan with the standard water-surface test and reports it unqualified. Native evidence on derived Chippewa_2D fixtures: with the default 2D tolerance the test changed nothing (bitwise, three settings); with a 0.0001 ft tolerance and a 3-iteration cap it changed the iteration diagnostics (iteration counts, status, corrections) but no water surface (bitwise) and no flow by more than 0.002 cfs. With the opt-in, the solve grades L2 (harness/compare.py) against every advanced-on native: 0 ft with the default tolerance (three settings), 0.00006 ft with the cap (three settings), the figures of the same plans with the test off. The rule itself is not identified and the evidence is one model, so the key is not admitted by default. |
| `plan.friction_slope_method_br` | `Friction Slope Average Method (BR)` other than `Average Conveyance`. |
| `bc.old_river_diversion`, `bc.ground_water_interflow`, `bc.stage_flow_ungaged` | Boundary-sidecar sections the solve does not read (old river diversions, ground-water interflows, stage-and-flow boundaries with ungaged areas) when they are not at their default (empty) value. |
| `plan.gate_submergence_decay_exponent` | `1D-2D Gate Flow Submergence Decay Exponent` other than 1.0 when a structure has a gate group. No solver reads the exponent. |
| `plan.weir_submergence_decay_exponent` | `1D-2D Weir Flow Submergence Decay Exponent` other than 1.0 when a structure is a `Connection`. Only the direct-coupled lateral weir reads it. The experimental same-mesh route accounts for it, and the opt-in of the same name admits it on a 2D-only diffusion-wave plan whose connections all overflow through mesh faces ([same-mesh connections](same-mesh-connections.md)). |
| `plan.extra_commands` | A boundary-sidecar `Extra Commands` list with any command other than `SOFT_LINK` (measured on Chippewa_2D p02). No solver reads the list. |
| `plan.auto_calibration` | A Manning's n auto-calibration in the boundary sidecar (the `Manning's n Calibration` block with its iteration controller or any `Observed DSS stage data for Calibration` series). The engine does not iterate on roughness, so an unrefused run would write one uncalibrated solve in place of the native iterated result. The plan HDF alone does not show it; the key reads the sidecar. |
| `plan.flow_roughness_factors` | Plan-level flow-roughness factor tables other than all 1.0, any seasonal table, or a block whose layout does not match the observed one (`Flow and Seasonal Roughness Factors (plan)`). The engine applies no factor, so the roughness is not the native one. The factors live only in the boundary sidecar. Identity tables (every factor 1.0) are not refused. |
| `bc.forced_stage_internal` | Internal boundaries of class `IBCTYP` 10 (`UF`, forced stage) in `Geometry/GeomPreprocess/IBC_CON/IBCTYP`. The solver has no model for them. |
| `input.boundary_sidecar_unreadable` | The boundary sidecar could not be read to check for the sidecar-only inputs above. |
| `route.backend_unavailable` | The build has no linear solver for the plan (only possible in custom builds without the `faer` or `mkl-link` features). |

## Structure and boundary-condition gaps

Specific structure and boundary forms that have not been qualified are refused with keys in these
families. The detail text names the structure and the unsupported option.

| Family | Examples |
|---|---|
| `geometry.*` | `geometry.structures`, `geometry.inline_structure`, `geometry.river_crossings`, `geometry.pump_station`, `geometry.storage_areas`, `geometry.sa_2d_connections`, `geometry.preissmann_slot`, `geometry.routing_reach` (a Modified Puls routing reach, whose routing tables in the execution sidecar no engine evaluates) |
| `structure.*` | lateral weir, culvert and gate variants (`structure.lateral_culvert_*`, `structure.lateral_gate_*`), storage-area culvert and gate variants (`structure.storage_culvert_*`, `structure.storage_gate_flow`), weir crest and submergence variants |
| `bc.*` | boundary types and forms outside the qualified set: `bc.navigation_dam`, `bc.operation_rules`, `bc.gate_control`, `bc.interior`, `bc.nested`, irregular or offset hydrographs, unknown datasets |
| `ic.*` | initial-condition forms such as `ic.prescribed_internal_stage`, `ic.storage_stage`, `ic.zero_flow` |
| `event.*`, `plan.*`, `geometry.*` `unknown_group` | Any plan, event or geometry group the engine does not recognize |

A pump station driven by operation rules is refused under `bc.operation_rules`. The boundary
sidecar's `Rules` block carries `Pump Stations` operations (for example `Turn Pump On`,
`Station.Pump Flow Maximum`), and native follows them instead of the geometry `WS On` / `WS Off`
elevations. The plan HDF holds no trace of the rules and the 1D pump engine evaluates none, so
the stock "Pumping Station with Rules" plan (3 pumps; pump 1 unconditional, pump 2 above stage
206 ft, pump 3 above 207 ft) ran with pumps off while native pumped from the first output step.
The qualified Pumping Station plan (`Rules` block `0 0 0`) is unaffected.

The CLI refuses FD inline gates with opening-centerline head under `geometry.inline_structure`.
The library qualification reader accepts prescribed Method 0 sluices with a broad-crested sill
and the energy equation. Complete-plan qualification is pending.

A prescribed Method 0 sluice gate on a broad-crested spillway with Head Reference 0 (head from the
gate invert, `Sluice Coef` the free coefficient) is admitted for free flow only. The evidence is
one structure, Bald Eagle Loc Hav 81500 gate #1, on BaldEagle p01 and ContExp p01, p03 and p04:
every native row of those four results is free sluice flow (Linux census run). A closed
gate, a head below 1.25 openings (the native sill regime) or a tailwater fraction of 0.67 or more
(the blended and submerged regimes) ends the solve with `structure.gate_regime_unqualified` (a
run-time stop, phase P2; it is not an admission refusal, because `capabilities` reports the plan
as supported, and `engine.structure_flow` is kept for a structure that cannot be assembled
without a recorded gate test); the sill, blend and submerged equations of this form are not
implemented. The detail names the structure, the gate, the failed test, the state and the step.
The test applies to every evaluation, including the trial states of the Newton iteration and the
differencing states that the accepted result never takes, so a plan whose accepted states are all
free flow can still end on a trial state: a possible false refusal, never a wrong result. The
retained ContExp p01 and p03 results differ from
the Windows natives by at most 0.0027 ft in stage and 3.4e-4 relative in flow on the Linux build.
The residual follows the headwater the steady initialization selects: on BaldEagle p01, whose
first output row is that initialization, native stops its iteration 0.0025 ft below the iterate
this engine converges on. The native initial-condition termination chain is not reproduced; a
constant fitted to one structure would be overfit and was not made. The opt-in
`--allow-unqualified-feature structure.inline_ic_native` starts that search from the upstream
critical stage and the stage at which the gates alone pass the flow, and takes standard gravity
in the gate law in place of the plan gravity; for a plan that stores 32.17405 the two are the same
number. It is off by
default and no solve with it has been graded. A plan with this gate reports
the supported feature `geometry.inline_gate_sluice_broad` in `capabilities`, and that key is in
`L2_CAPPED_FEATURES`: a Windows solve reports `accuracy_tier` `L2` with `accuracy_tier_cap` naming
the feature, never `L1`. Lifting the cap needs the Windows CI L1 result (Q-079). With
`FAST_UNSTEADY_LOW_TAILWATER_LOOKUP=0`, BaldEagle p01 is refused at its initial condition under
`structure.bridge_family_gap_state` (next paragraph); by default it solves. ContExp p04, whose
cross sections carry minor losses, solves at 0.0026 ft and 1.9e-4 relative flow.

The opt-in `--allow-unqualified-feature structure.inline_gate_regimes` replaces the stop for this
gate with every regime: a closed gate or a head of 0.001 ft or less passes nothing; at 1.25
openings of head or more the free sluice law (bitwise the qualified one), blended from a tailwater
fraction of 0.67 toward the orifice equation with the group's `Orifice Coef`, which applies alone
from 0.8; at one opening or less the broad-crested weir over the gate invert with the group's
`Weir Coef` and its submergence factor; between them the weir blended into the sluice law. The
partially submerged band uses the free law by default; `FAST_UNSTEADY_GATE_REGIME_LAW=mesh`
(qualification switch) takes the 2D gate law's `3 (HW - TW)` sluice head instead. Measured against
HEC-RAS 7.0.2 (Linux Wine build) on derived ContExp p01 fixtures with the gate schedule changed,
the result is not at L2: gates fully open for the whole event (the sill regime) 0.0071 ft and
3.2e-3 relative flow; a 1 ft opening 0.0103 ft and 1.7e-4. Neither fixture reaches the partially
or fully submerged bands, so the two laws give one result. Fixtures that close the gate made the
native solution go unstable and grade nothing. The opt-in stays off by default.

Inline culvert groups (`structure.inline_culvert`) and inline weirs without gates
(`structure.inline_weir_only`) are admitted only with those opt-ins and have no HEC-RAS
comparison. A submergence reduction of culvert flow at small energy differences is not
modelled. With `structure.inline_culvert`, an inlet-controlled result is solved again under
outlet control when the downstream stage reaches the outlet invert plus the depth and velocity
head at the barrel inlet, with the velocity head at the plan gravity. This is untested: no held
plan has an inline culvert that can be solved.

With `FAST_UNSTEADY_LOW_TAILWATER_LOOKUP=0`, a river crossing whose accepted state is in the gap of
its preprocessor rating table ends the solve with `structure.bridge_family_gap_state`. The gap is a tailwater below the lowest submerged
curve, where the family has no entry, that is also more than 0.1 ft above the free-flow headwater,
where the free-flow curve is not the control. The initial condition is checked like a step; the
detail names the river, reach and RS, the time step or IC, the tailwater (TW), the free-flow
headwater (HW) and the first submerged curve's TW, and says `result not produced`; a unit test
pins the full text. The check depends on the solution state, so
`capabilities` still reports the plan as supported. Evidence: BaldEagle p01's bridge at RS 23828 is
in this state in 15 of its 150 native rows, where native headwater stays within 0.06 ft of the
tailwater and the free-flow curve gives a headwater 1.0 to 1.1 ft below it; the engine followed
the free-flow curve and was 1.12 ft low. The only L1 crossing with rows below its lowest curve is
Rio Grande de Manati RS 9.1, where the free-flow headwater matches native (Linux census run).
Over every accepted step and the initial condition of the 13 L1 bridge plans (Linux margin run, a
measurement build that logs the same state the rule reads), the states of that crossing with a
tailwater below the lowest curve keep the free-flow headwater at least 4.08 ft above the
tailwater, so the 0.1 ft tolerance has 4.18 ft of room, and no state in the 13 plans reaches it.
BaldEagle p01 sits at +1.05 ft at its initial condition. The Rust check over the L1 crossing plans
is recorded in the 1D legacy receipt.

The initial condition at a rated crossing is the largest of the free-flow headwater (kept a
small depth above the first point of that curve), the submerged headwater where the family applies,
and the tailwater. At every rated crossing of the 13 L1 bridge plans this and the previous initial
condition give the same headwater bit for bit, at the recorded row-0 flow and tailwater and from
the engine's own initial condition where the plan computes one. Row 0 of JunctionHydraulics p01
and p02, UnsteadyEncroachment p02, Canal p01 and Diamond p01 follows 1 to 20 warm-up steps, and
four Rio Grande de Manati plans start from a restart file, so those rows do not grade the initial
condition. The 13 plans' solves are bitwise identical at this head and the previous one (Slurm
array 100849).

`FAST_UNSTEADY_LOW_TAILWATER_LOOKUP` (environment variable, on by default; `0` turns it off) is an
assumption: below the lowest submerged curve the free-flow row applies when the flow reaches that
curve's last flow, and otherwise the two lowest submerged curves are extrapolated down to the
tailwater, and the stop above does not apply. With it, the initial-condition headwater of
BaldEagle p01 RS 23828 in the retained HEC-RAS 7.0.2 result is reproduced bit for bit from
recorded values; that bridge is below its lowest curve in 15 of its 150 native rows. Solved with
it, BaldEagle p01 (bundle and native-run inputs) grades L2 against its stored result. Over the 55
capability units with a rated crossing, solved with it on, with it at `0` and at the previous head
(Slurm arrays 100849 and 100850), 53 units and the 14 inputs of the 13 L1 bridge plans are bitwise
identical in all three, and only the two BaldEagle p01 inputs differ: they stop with it at `0` and
solve with it on. The solve receipt records it as `low_tailwater_lookup`; a note goes to standard
error only when the variable is set.

`structure.bridge_curve_memory` (`--allow-unqualified-feature`, off by default) is an assumption:
each rated crossing keeps the curve pair it last used and searches from it.
It differs from the default only where the tailwater equals a curve's base tailwater exactly, and
no retained result has such a tie.

In a replay of a mixed 1D/2D dam-break variant of BaldEagleDamBrk (river bridges beside lateral
structures, not admitted by default), one bridge regime change at RS 36737 falls one output minute
before HEC-RAS's (minute 4974 against 4975). The published tailwater of the preceding step differs
from HEC-RAS's by one unit in the last binary32 place, a difference that starts upstream in the
reach state, so no change to the bridge lookup is planned. The event is expected to move with the
correction of that stage state and has not been measured again.

`capabilities` reads the FD 1D model that `solve` reads and reports its refusals, so the two
commands give one verdict on a plan (ContExp p04 reports `geometry.xs_minor_loss` as supported at both; the
ScienceBase Toro Negro and Rio Grande Manati plans whose `.rst` restart header is the legacy
"Version 4.1.0" one report `ic.restart_file` at both; an FV plan with a stage hydrograph reports
`route.solve_rejected` at both on a build whose FV backend is not the linked oneMKL one).
Critical-boundary time slicing combined with storage areas, pump stations, lateral or inline
structures, operation rules or a computed-start warm-up is predicted at model build from the
boundary ordinates and reported as `bc.critical_flow` at both commands; a plan whose boundaries
never request a slice stays supported. Two divergences remain by construction. A refusal that
depends on the solution state, such as a gate leaving the regime in which its equation is
qualified, is raised during the solve and cannot be predicted from the bundle; the solve then ends
with exit 3, `verdict` `failed` and `output_written` false, and the stop is the one entry of its
`refusals` list. The same holds for `engine.abort`, a stage change beyond the plan's abort
tolerance (`UNET DZMax Abort`): the 12-hour MixedConfluence p02 plan aborts at 475.99445 ft against
100 ft while the 4-hour plan, which differs from it only in the simulation end time, completes, so
no bundle feature predicts it. The slice prediction takes each flow hydrograph's node flow as the
hydrograph value at the previous step end, so a step whose change lies within the solved flow's
departure from that value of the threshold can still be refused in the step loop, under the same
key.

BE17 total inflow shifts −5.43 acre-ft (≈8e-6 of inlet volume, 0.0007% of total boundary inflow)
under the 9bfa0ad duration fix. 97% of the duration-fix increment falls in steps 2401–2600 on the
rising limb (onset step 2401). ce73515 applies native's 60.0 s time step exactly; the shift follows
FD head sweep/retry decision divergence, which separates both builds from native from step 10. The
specific acceptance test that flips is not identified, because per-sweep values are retained only
for the ce73515 replay.

Direct connections between a river reach end and a 2D area remain outside the qualified routes;
the opt-in upstream-end route in `geometry.direct_1d_2d_interface` above is unqualified.
The DW solver can apply an internally supplied stage to mapped perimeter faces during warmup and
time stepping. A qualified reach-end route still requires the coupled flow exchange.

The first output row of a flow-hydrograph boundary line follows the plan's `1D-2D Number of Warmup
Steps` (count) and the area's `2D Initial Conditions Ramp Up Time (hrs)` (ramp). With count 0 and a
ramp above 0 the row holds 0. With a count above 0, or a ramp of 0, it holds the hydrograph's
first ordinate, unramped. Later rows follow the hydrograph. A line driven by a stage keeps its
computed first-row flow. In a same-mesh area that has taken no step (no warm-up steps), row 0
also reports each face of a flow line at its cell stage, not floored at the face invert, and the
line at its lowest face stage, as BaldEagle p06 holds it; that rests on p06 alone and is an
assumption for another such plan. An area with no connection, no warm-up steps and a zero ramp
does the same (one rain-on-grid reference plan whose inflow line starts dry: the faces of the
line hold their dry cells' stages, below the face inverts, on row 0 only). Other areas keep the
floored stage. On row 0 the `Time` value is +0.0 for a count above 0 and -0.0 for count
0, and a dry face's zero is +0.0 when the count is 0 (-0.0 otherwise); every later row writes -0.0.
Evidence is ten retained 7.0.2 results. BaldEagle p17 and five Chippewa p02 results (count 0,
ramp above 0) hold 0 on the flow line; Chippewa's stage-driven Downstream line holds 18057.734
cfs. BaldEagle N1 (p03), p05 and p18 (count above 0) hold the first ordinate: 1000 cfs on N1 and
p18, 499.99997 cfs on p05 as a float32 sum over the line's faces. BaldEagle p06 (count 0, ramp 0)
holds 1000 cfs with +0.0 on its dry faces. The engine reproduces row 0 bitwise on N1 and p18 for
every boundary-line dataset, and N1's `Time` now matches native. A scratch copy of N1 with count 0
and ramp 0, a plan no native ran, writes 1000 cfs and +0.0 on its dry faces on row 0, and with
count 0 and a 1 h ramp it still writes 0. p05 and p17 are refused, so only their inputs are
checked, in unit tests.

No retained result covers a 2D area without a connection (storage pool, mesh link, same-mesh
connection or bridge trial) in a plan with a count above 0 or a ramp of 0. By default such an area
keeps 0 on row 0, and row 0's `Time` of a plan without any connection stays -0.0.
`--experimental-first-row-rule` applies the rule there too, as an assumption; the run lists
`output.first_row_rule_unverified` among its unqualified features. A plan that starts from a
restart file is not covered either, and is refused before the run. No default-admitted 2D unit of
the 863-unit set has a flow line in the uncovered cases. Its 120 2D units are five plan families
(Chippewa p02, Muncie p03 and p04, BaldEagle p18 and p19, the last in diffusion-wave and SWE-ELM
forms), and one solve of each family before and after this rule differs in no dataset except the
wall-clock line of the compute messages. With the switch off, the sign of row 0 `Time` changes only
for a plan whose connections are all same-mesh ones and whose count is above 0 (before, -0.0), such
as the N1 plan, which is not default-admitted. When the count is 0 and the ramp is 0, the first-row
flow is split over the line's faces by the stage search the later rows use; a line with no stage
for that flow stops the run. The retained p06 face split has not been compared with an engine
result, so the line total is graded and the per-face split is not. The SWE-ELM boundary writer
keeps its own first-row handling.

Two cases apply the rule by default and are static-confirmed, no HEC-RAS result yet: the flow line
on row 0 of a storage-pool plan (it writes the first ordinate when the count is above 0 or the ramp
is 0, and wrote 0 before), and a two-mesh plan with 0 warm-up steps and a ramp above 0 (it writes 0,
and wrote the face flows before).

A collapsed cell, whose face ring doubles back over the same two points and encloses no area, keeps
its stored center for the gradient distances. A remeshed 300,000-cell geometry holds several hundred
of them, and the plan was refused as an invalid polygon before. Whether those cells are inactive,
and whether the stored center is the position the native solver gives them, is not measured.

On a same-mesh plan with a connection whose printed crest lies below both cells of a face, the
engine no longer raises the crest to the cell minimum (see `docs/same-mesh-connections.md`). The
headwater and tailwater stages at the connection now match the native result to 0.01 ft on the
connection's segments. The native file reports a flow on faces whose two cells stay dry: the face
conductance at the bed-limited stage times the difference of the two cell minimums. The engine now
reports discharges from the floored stages by default and matches that flow to 0.2% on the
largest such face; the worst connection flow relative to its peak is 0.16, from 1.0. With the
native solve limit (on by default for ungated same-mesh plans) the six-hour maximum cell WSE
difference is 4.927 ft, from 6.318.

Before any rain falls, the native result of that plan records no solve, no wet cell and a zero
face velocity for the first 30 minutes. The engine now skips the solve of a diffusion-wave step
that starts with every cell at its minimum, with no cell source and no face term that brings water
into a cell (`FAST_UNSTEADY_DW_SKIP_DRY_STEP`, on by default). Before, it moved water into a cell
next to the connection through two dry neighbors whose faces carry a large conductance at their
bed-limited stage (0.149 ft after ten 3-minute steps, 0.064 ft still at one hour). At the 3-minute
output interval the first 16 rows now match the native water surface to 0.008 ft, the native row-0
display of a few cells below their minimum. The worst connection flow error over the six hours
falls from 0.162 to 0.040 of the connection's peak (0.0134 on the connection beside that cell, from
0.162). The VRAM-resident backend still solves such a step.

The normal-depth outflow lines do not lose a rule. Their outlet cells empty and refill on
alternate 3-minute steps in both results (0 and about 3 ft deep, 0 and over 1,000 cfs), because
the explicit outflow taken at the step-start stage drains more than such a cell holds. The two
results follow the same cycle to 0.01 cfs for 4.5 hours, after which differences from elsewhere in
the mesh shift its phase, and each sampled row then compares opposite halves of the cycle (0.77
of the line's peak on one row). Over the six hours the volume through each of the four lines
agrees to 0.4% or better. The differences elsewhere start at about 0.85 h in shallow cells that
also alternate wet and dry, on steps that both solvers end at the 20-solve limit with the same
iteration counts. Smoothing either cycle would move the engine away from the native result.

On a Courant-stepped rain plan with 980,635 cells, one cell with a 49 ft2 storage slope over its
first 4.69 ft alternates by up to 3.2 ft on successive 15-s steps from about 1.6 h on. Its outlet
conductance, evaluated at the step-start stage, changes between 1.74 and 0.009 ft2/s from one
step to the next. The native result shows the same cycle: the engine's stage at 2 h, taken in the
middle of it, equals the native stage to the stored precision (3037.6277 ft). After 2 h the cycle
amplifies differences below 0.05 ft elsewhere in the mesh, and the 3-h sample lands on another
phase (3.49 ft off with oneMKL, 3.00 with faer, between -0.26 and 1.87 on the GPU backends). No
hydraulic rule is missing there; smoothing the cycle would move the engine away from the native
result.

## Solvers and platforms

- **faer** (`--solver faer`) is not bitwise against HEC-RAS on SWE-ELM and some 1D finite-volume
  plans. It misses L2 on SWE-ELM Chippewa p02 and on the 1D finite-volume river-crossing plan 3R p01
  (0.0111 ft WSE; 6.7% relative discharge). The river-crossing plans JH p01 and JH p02 meet L2 under
  faer (0.0018 ft WSE; 0.017% relative discharge). faer has no qualified row on the river-crossing
  route, so the CLI reports those runs as `unqualified`. Use the default oneMKL solver for exact
  comparisons; with oneMKL all three river-crossing plans are L1.
- **1D finite-volume JH p04** is L2, not L1, with oneMKL and faer. Every hydraulic dataset is bitwise.
  One value of the diagnostic `1D Iteration Error` dataset differs from native by one float32 ULP.
- **Linux** builds are experimental. Only the 1D finite-difference engine with pure-Rust math has a
  Linux qualification (bitwise equal to the Windows result on four plans).
- **HEC-RAS Intel math library** (`FAST_UNSTEADY_INTEL_LIBM`) is Windows-only and uses the file from
  the user's own HEC-RAS 7.0.2 installation. Without it, 1D and 2D results can differ from native;
  `--require-intel-libm` refuses such runs ([libm](libm.md)).
- SWE-ELM runs one worker thread by default. `--threads N` is opt-in; on the qualified SWE-ELM plans
  every thread count above 1 was slower
  ([benchmark](benchmarks/2026-12-04-thread-scaling.md)).
- **AMG solvers (`--solver amg`, `--solver gpu-amg`) are opt-in, experimental and capped at L2.**
  A run with either solver reports an accuracy tier of `unqualified` for now: the earlier L2 entry
  for `gpu-amg` on the diffusion wave came from a build that was never distributed, and it returns
  only with the release grade of the exact shipped plugin file. Neither is the default and neither
  is a speed option. They run on the 2D diffusion wave and
  coupled diffusion wave engines only; SWE-ELM and every 1D route are refused
  (`solver.amg_route_unqualified`), because the AMG comparisons on SWE-ELM (Chippewa p02 off by
  0.371 ft, a Bald Eagle SWE plan failing at 1e-6) are outside L2. `gpu-amg` needs a build with the
  `gpu-amg` feature and the CUDA plugin at run time; a GPU failure ends the run and nothing falls
  back. The tolerance the CPU AMG solver stops at is 1e-10 and the GPU hybrid's is 1e-9, and
  **the GPU solver accepts a solve when its squared residual is within 1.05 times the squared
  tolerance**: a residual up to 1.0247 times the tolerance (about 1.025e-9) is accepted. The report
  prints the factor (`gpu_amg.acceptance_factor_squared`) and the effective tolerance. A setting
  in `FAST_UNSTEADY_AMG_*` or `FAST_UNSTEADY_GPU_AMG_*` that cannot be used is refused
  (`solver.setting_invalid`), never replaced by a default. `engine_report.solver` names the solver
  that ran: a `gpu-amg` run in which the GPU solved no system is a CPU AMG result and reports
  `amg`, whatever the device name is.
- **The GPU hybrid is not faster than oneMKL in general.** On the tested card (a GTX 1660 Ti, one
  core of oneMKL, one thread per solve) the shipped default is 5 % to 19 % faster than oneMKL on
  three 5,391-cell Muncie plans, and slower on both Bald Eagle plans: there every system is under
  `min_n` (4,096 unknowns), so the default sends both plans to the CPU AMG solver (2.5 and 3.2
  times the oneMKL time), and forcing the GPU still leaves them 1.10 and 1.41 times slower. For
  plans like these two, oneMKL, the default solver, is the faster choice. CPU AMG is slower than
  oneMKL on all five plans (1.38 to 3.19 times). `min_n` is not changed in this release. No Windows machine, other card, multi-core oneMKL
  run or plan above 5,391 cells has been timed (clean node-exclusive run, three
  repeats, redone on the merging head before release).
- **GPU solver: the VRAM-resident diffusion-wave path is not in this release.** The only GPU path
  is the hybrid `gpu-amg-spd` solver: the CPU assembles each system and the GPU solves it, for
  systems of at least 4,096 unknowns (smaller ones go to the CPU AMG solver and are counted as
  delegated, not as GPU solves). The path that kept the whole step in GPU memory (`fu_gpu_dw_*`,
  public `vram_dw.rs` at c76b8c6d) is held back for a defect between the warm-up step and the
  base step (public `vram_dw.rs` lines 287 and 499). It has not passed a plan of 4,096 cells or
  more. It is left out entirely: its engine source is not in `cuda/`, a plugin built from `cuda/`
  exports only the six `fu_gpu_agmg_*` entry points, no Rust code binds anything else, and no
  setting enables it. With `--solver amg` or `--solver gpu-amg`, a request through the old
  `FAST_UNSTEADY_GPU_DW_VRAM` switch, or a `--solver` value that names an AMG solver and that path,
  is refused (`solver.vram_resident_unavailable`, exit 3, before the model is read), never run on
  another path. The default solver and `mkl`/`faer` do not read the switch. The path returns, with its engine source, when the defect
  is fixed and a plan of 4,096 cells or more passes against a native.

## Reporting a gap

Open an issue with the output of `fast-unsteady capabilities` for the plan and, if the model is
public, where to obtain it. Do not attach confidential model data.
