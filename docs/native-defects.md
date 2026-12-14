# Native HEC-RAS defects

fast-unsteady reproduces HEC-RAS by default, including behaviour that looks like a defect, so its
results can be checked against native output bit for bit. For a defect HEC has fixed, the engine
follows the fix. For a defect HEC has not fixed, the native behaviour is the default and one
correction flag selects the corrected behaviour for that defect only. A run lists the corrections
it applied in the solve report (`corrections`) and in the `Results/Unsteady` attribute
`Fast Unsteady Corrections`.

| Id | Area | Native behaviour | Correction | Flag | Status in HEC-RAS |
|---|---|---|---|---|---|
| ND-1 | 2D summary `Maximum Face Courant` (Courant stepping) | Each step a face's record is replaced when the binary32 Courant number exceeds the record's stored *time of maximum* in days (binary32(binary32(hours) / 24)) instead of its stored value; for example, Chippewa_2D face 451 reports its end-of-run value although earlier steps were larger. | The record keeps each face's largest Courant number and its time. | `--correct-face-courant-record` | Present in 6.6 and 6.7 Beta 5 (static inspection of the Linux solvers) and in 7.0.2 output. |
| ND-2 | 2D volume accounting with a flow-hydrograph line that withdraws (negative flow) | The water the line takes out of the area leaves the cells but is booked nowhere: neither `Cum Outflow` nor `Total Boundary Flux of Water Out` includes it, so the reported `Error` absorbs it. UPGU3 0–6 h (1-minute DSS) reports Cum Outflow 0 and Error −2.1127640e-5 acre-ft, which is minus the withdrawn volume (99.998 % of the error). | The withdrawn volume (the volume-limited flows actually taken) is booked as area outflow. | `--correct-bc-withdrawal-volume` | Present in 7.0.2 output. |

Evidence for ND-1: `docs/2d-rain-adaptive.md` ("Native arithmetic from the HEC-RAS Linux
binaries"); Chippewa_2D Courant stepping without rain reproduces the native record for 813 of 814
faces bitwise (one face one float32 ulp).

Evidence for ND-2: UPGU3 (derived, no rain) 0–6 h and 0–24 h against native 7.0.2. The inflow
line `Inflow_from_UPGU2` has negative flow while the area is dry next to it; the volume the
limiter lets it take reaches the cells, and native books it in no volume attribute. With the
native default the 0–24 h `Error`, `Error Percent`, `Cum Outflow` and `Total Boundary Flux of
Water Out` match native bitwise.
