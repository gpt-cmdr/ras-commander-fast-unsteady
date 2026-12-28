# Native HEC-RAS defects

fast-unsteady reproduces HEC-RAS by default, including behaviour that looks like a defect, so its
results can be checked against native output bit for bit. For a defect HEC has fixed, the engine
follows the fix. For a defect HEC has not fixed, the native behaviour is the default and one
correction flag selects the corrected behaviour for that defect only. A run lists the corrections
it applied in the solve report (`corrections`) and in the `Results/Unsteady` attribute
`Fast Unsteady Corrections`.

| Id | Area | Native behaviour | Correction | Flag | Status in HEC-RAS |
|---|---|---|---|---|---|
| ND-1 | 2D summary `Maximum Face Courant` (Courant stepping) | Each step a face's record is replaced when the binary32 Courant number exceeds the record's stored *time of maximum* in days (binary32(binary32(hours) / 24)) instead of its stored value; for example, Chippewa_2D face 451 reports its end-of-run value although earlier steps were larger. | The record keeps each face's largest Courant number and its time. | `--correct-face-courant-record` | Present in 7.0.2 output. |
| ND-2 | 2D volume accounting with a flow-hydrograph line that withdraws (negative flow) | The water the line takes out of the area leaves the cells but is booked nowhere: neither `Cum Outflow` nor `Total Boundary Flux of Water Out` includes it, so the reported `Error` absorbs it. A 292k-cell watershed, 0–6 h (1-minute DSS), reports Cum Outflow 0 and Error −2.1127640e-5 acre-ft, which is minus the withdrawn volume (99.998 % of the error). | The withdrawn volume (the volume-limited flows actually taken) is booked as area outflow. | `--correct-bc-withdrawal-volume` | Present in 7.0.2 output. |
| ND-3 | SWE-ELM equations of an SI Units plan | HEC-RAS computes an SI plan in feet, and the plan's `Gravity` attribute holds 32.174 (ft/s^2) for that. The SWE-ELM solver converts it from metres to feet a second time and solves with 105.558 ft/s^2 (32.174 m/s^2), 3.28 times the gravity. The SI run of Chippewa_2D SWE-ELM differs from the run of the same plan in US Customary units in all 354 cells, by up to 0.334 m. The diffusion wave does not use gravity and is not affected. | The equations are solved with the plan's gravity, 32.174 ft/s^2. | `--correct-si-swe-gravity` | Present in 7.0.2 output. |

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
