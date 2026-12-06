# Native HEC-RAS defects

fast-unsteady reproduces HEC-RAS by default, including behaviour that looks like a defect, so its
results can be checked against native output bit for bit. For a defect HEC has fixed, the engine
follows the fix. For a defect HEC has not fixed, the native behaviour is the default and one
correction flag selects the corrected behaviour for that defect only. A run lists the corrections
it applied in the solve report (`corrections`) and in the `Results/Unsteady` attribute
`Fast Unsteady Corrections`.

| Id | Area | Native behaviour | Correction | Flag | Status in HEC-RAS |
|---|---|---|---|---|---|
| ND-1 | 2D summary `Maximum Face Courant` (Courant stepping) | Each step a face's record is replaced when the binary32 Courant number exceeds the record's stored *time of maximum* in days (binary32(binary32(hours) / 24)) instead of its stored value; for example, Chippewa_2D face 451 reports its end-of-run value although earlier steps were larger. | The record keeps each face's largest Courant number and its time. | `--correct-face-courant-record` | Present in HEC-RAS 7.0.2 output. |

Evidence for ND-1: `docs/2d-rain-adaptive.md` ("Native arithmetic"); Chippewa_2D Courant stepping without rain reproduces the native record for 813 of 814
faces bitwise (one face one float32 ulp).
