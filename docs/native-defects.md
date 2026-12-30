# Native HEC-RAS defects

fast-unsteady reproduces HEC-RAS by default, including behaviour that looks like a defect, so its
results can be checked against native output bit for bit. The one exception is a 2D step that HEC-RAS accepts without
convergence: the engine takes it again in smaller pieces, records that, and accepts it as HEC-RAS does under
`--follow-ras-exactly` ([steps that do not converge](converged-steps.md)).

- **A bug of the engine alone** is fixed for every run. It never gets a flag.
- **A defect that HEC has fixed** in a supported release: the engine follows the fix under the rule
  set of that release.
- **A defect that HEC has not fixed** gets an id (`ND-n`) here. The native behaviour is the default,
  with a warning where it matters (a volume error of 0.1 % or more, for example). One flag,
  `--correct-<defect>`, off by default, selects the corrected behaviour for that defect only.

A run lists the corrections it applied in the solve report (`corrections`) and in the
`Results/Unsteady` attribute `Fast Unsteady Corrections`. A route that does not have a correction
refuses its flag before anything is written (`correction.<defect>`, exit 3). Where the route has it
but the plan cannot show the defect, the run goes on and lists no correction. `capabilities` with the
flag refuses the same plans under the same key. A run that lists a correction is not HEC-RAS's result:
it reports the accuracy tier `unqualified` and no evidence row, whatever the plan is. ND-1 and ND-2 cover
standalone 2D diffusion-wave plans, ND-3 standalone SWE-ELM plans, and ND-5
standalone 2D plans.

Tests in `crates/fast-unsteady-cli/src/flag_policy.rs` hold the flags, `--help` and this page to
these rules.

| Id | Area | Native behaviour | Correction | Flag | Status in HEC-RAS |
|---|---|---|---|---|---|
| ND-1 | 2D summary `Maximum Face Courant` (Courant stepping) | Each step a face's record is replaced when the binary32 Courant number exceeds the record's stored *time of maximum* in days (binary32(binary32(hours) / 24)) instead of its stored value; for example, Chippewa_2D face 451 reports its end-of-run value although earlier steps were larger. | The record keeps each face's largest Courant number and its time. | `--correct-face-courant-record` | Present in 7.0.2 output. |
| ND-2 | 2D volume accounting with a flow-hydrograph line that withdraws (negative flow) | The water the line takes out of the area leaves the cells but is booked nowhere: neither `Cum Outflow` nor `Total Boundary Flux of Water Out` includes it, so the reported `Error` absorbs it. A 292k-cell watershed, 0–6 h (1-minute DSS), reports Cum Outflow 0 and Error −2.1127640e-5 acre-ft, which is minus the withdrawn volume (99.998 % of the error). | The withdrawn volume (the volume-limited flows actually taken) is booked as area outflow. | `--correct-bc-withdrawal-volume` | Present in 7.0.2 output. |
| ND-3 | SWE-ELM equations of an SI Units plan | HEC-RAS computes an SI plan in feet, and the plan's `Gravity` attribute holds 32.174 (ft/s^2) for that. The SWE-ELM solver converts it from metres to feet a second time and solves with 105.558 ft/s^2 (32.174 m/s^2), 3.28 times the gravity. The SI run of Chippewa_2D SWE-ELM differs from the run of the same plan in US Customary units in all 354 cells, by up to 0.334 m. The diffusion wave does not use gravity and is not affected. | The equations are solved with the plan's gravity, 32.174 ft/s^2. | `--correct-si-swe-gravity` | Present in 7.0.2 output. |
| ND-4 | Diffusion wave where cells drain | A step ends when the volume residual of the wet cells is within tolerance. A cell that gave away more water than it held ends below its bed and is not tested; it is raised back to the bed, and the overdraft stays as new water. A 20-cell channel at theta 0.6 makes 10,540 ft³ (0.242 acre-ft, `Error Percent` 0.804) this way. | A cell gives no more water than it holds, first at its boundary faces and then at its interior faces, and each step books the water its faces carried. | `--correct-drying-cell-mass` | Present in 7.0.2 output. |
| ND-5 | 2D boundary-condition lines | A line names its 2D flow area and also carries a number, `Node Index`: the area's row, from 1, in the compiled node table (`Geometry/GeomPreprocess/Node Info/Node Attributes`), where storage areas count too. HEC-RAS goes by the number. A line with the number of no 2D flow area is left out without a message: its faces are closed and it has no output. HEC-RAS interfaces write the right number; a plan put together by a script may not. | Every line is applied to the area it names. | `--correct-bc-node-index` | Present in 7.0.2. |

Evidence for ND-1: `docs/2d-rain-adaptive.md`; Chippewa_2D Courant stepping without rain reproduces the native record for 813 of 814
faces bitwise (one face one float32 ulp).

Evidence for ND-2: a 292k-cell watershed (derived, no rain), 0–6 h and 0–24 h against native
7.0.2. Its upstream inflow line has negative flow while the area is dry next to it; the volume the
limiter lets it take reaches the cells, and native books it in no volume attribute. With the
native default the 0–24 h `Error`, `Error Percent`, `Cum Outflow` and `Total Boundary Flux of
Water Out` match native bitwise.

Evidence for ND-3: [SI Units plans](si-units.md#swe-elm-gravity-nd-3). The US Customary view of an
SI plan (`harness/si_us_view.py`) run by HEC-RAS 7.0.2 with its `Gravity` set to 105.558 equals the
SI run of the same plan in 90.9% of cell-times on Chippewa_2D relabelled SI, and within 4.2e-4 m
on Weise; with the plan's own `Gravity` the two runs differ by 0.334 m and 0.037 m. The engine's
default result equals HEC-RAS on the view with 105.558, and its corrected result equals HEC-RAS on
the view with 32.174, in all 578,082 cell-times of the Chippewa plan.

Evidence for ND-5: on BaldEagle p02 (one 2D area, one storage area) HEC-RAS 7.0.2 leaves out a normal-depth line
that carries the number of the storage area, of a connection, or of nothing; on Muncie the same holds for a flow, a
stage and a normal-depth line. On BaldEagle p18, with two 2D areas, a line that carries the other area's number goes
to that area or HEC-RAS stops with an error; the engine refuses such a line (`bc.2d_node_index`). In all saved plans
written by HEC-RAS, with and without storage areas, the number is the row of the line's area. A merged basin model
of 5.37 million cells, 20 minutes with Courant stepping, numbers its 152 lines 1 to 152: HEC-RAS writes one line, and the
engine, which leaves out the same 151, gives every water surface bitwise equal in all six output rows (v0.6.0: 7,194 cell-times
above 0.01 ft, at most 2.36 ft). With all 152 numbers corrected in the file, so that every line works, the two are again
bitwise equal in every water surface of the six rows and in the maximum water surface; the flows of the single lines were
not compared. A merge of three models (1.34 million cells, 28 minutes, 78 lines, default settings) equals
HEC-RAS bitwise in every water surface of all eight rows, both as built (one line applied) and with every number corrected
(all 78 applied). Plans with cross sections were not measured and are not checked.

## ND-4: water made by draining cells

**Evidence.** A 20-cell sloping channel with an inflow wave (420 cfs peak, 30 s steps, two hours) and a
normal-depth outlet, run by HEC-RAS 7.0.2 (Linux, one core) and by the engine on the same preprocessed
files, with every step written. Errors are in ft³. "Balance" counts withdrawals as outflow, which the
reported accounting does not ([ND-2](#native-hec-ras-defects)).

| Plan | HEC-RAS `Error` | Engine default `Error` | Default balance | Balance with the flag | Largest water-surface difference of the flag's run from HEC-RAS |
|---|---:|---:|---:|---:|---:|
| Wave, theta 0.6 | 10,540.49 | 10,540.49 | 10,540.49 | -1.2e-8 | 0.0011 ft |
| Wave, theta 1 | 65.60 | 65.60 | 65.60 | 4.4e-10 | 0.0014 ft |
| Inflow, then a 20 cfs withdrawal, theta 1 | -479.25 | -479.25 | 42.41 | -1.2e-8 | 0 |
| The same, theta 0.6 | -511.06 | -509.10 | 90.90 | -1.6e-8 | 0.0013 ft |
| Wave over prismatic cells (one surface area at every depth), theta 1 | -2.2e-9 | 9.5e-10 | 9.5e-10 | 9.5e-10 | 0 |

In the first two rows all 4,820 stored water levels of the default run equal HEC-RAS's bit for bit, with
oneMKL and with faer. The water is made at the outlet: the normal-depth flow of a step is set by the
stage at its start, so a nearly empty outlet cell is asked for more than it holds. HEC-RAS says so only in
the volume error at the end of its log.

**What the flag does.** After a step is accepted, every face gets one volume, the term it had in the
solved balance. A cell that would end below empty gives less, first through its boundary faces, which
leaves the water surface as solved, and only then through its interior faces, whose receiving cells are
checked again. A cell whose stage does not hold its volume (also within the solver's tolerance) takes the
stage that does. The boundary hydrographs report the flow that left, and the accounting books it, not the
theta mean of two steps' flows. In the theta 0.6 plan the outflow falls by the 10,540 ft³ that never
existed, and single reported outlet flows by up to 36 cfs.

**What it does to real models.** The corrected run against HEC-RAS 7.0.2:

| Model | Largest water-surface difference | Cells over 0.01 ft |
|---|---:|---:|
| Muncie | 0.0235 ft | 23 |
| UPGU3 | 0.0436 ft | 5 |
| 138k-cell plan | 0.0439 ft | 111 |

All three are over the 0.01 ft of L2, so a corrected run is not a parity run. The corrected runs took 1.4
to 2.8 times as long as the default ones. On a plan with warm-up steps
the correction works in the warm-up too, and the run starts from another volume: the 138k-cell plan starts with
571.47 acre-ft and not 577.15. Compare volume changes, not end volumes, between the two.

**Where it runs.** On a standalone 2D diffusion wave with a CPU solver or `gpu-amg`, on fixed and Courant
steps. Refused before anything is written (`correction.drying_cell_mass`, exit 3): a plan with a 2D
connection, a storage area, a bridge, a flow on an internal boundary line or evapotranspiration,
`gpu-amg-vram`, SWE-ELM, SWE-LIA, coupled and 1D plans.

**Without the flag** results are unchanged. A diffusion-wave run whose balance is off by 0.1 % or more of
its starting storage and inflow now gets a warning on standard error and in the report's `warnings`.
Part of such an error can be the accounting alone: with theta below 1 an outflow is booked as a mean of
two steps, which does not cancel when the time step changes.

**A withdrawal from a dry mesh.** HEC-RAS keeps the mesh dry and its volumes at zero but writes the
requested flow (-20 cfs in the test) in the boundary hydrograph. The engine takes nothing either, and
writes 0. In a direct library call of `DiffusionWave::step`, which has no withdrawal limit, a flux out of a
dry mesh used to come back with a zero volume residual. The residual is now the volume that was not
delivered; with `set_conserve_drying(true)` the face reports 0 and nothing is left over.
