### SWE-ELM Coriolis

A 2D-only SWE-ELM plan with `2D Coriolis = True` and a latitude now runs with the Coriolis term
(`f = 2 Omega sin(latitude)`, an implicit rotation of the departure velocity at unit weight)
instead of being refused under `plan.2d_coriolis`. Against one-core HEC-RAS 7.0.2 runs of
Chippewa_2D p02 at 30 and 45 degrees, the Courant-stepped plans reach L2 (WSE 0.00037 and
0.00031 ft, flow 3.2e-5 of peak). On the fixed 20 s step the engine's Coriolis response matches
HEC-RAS's to a regression slope within 0.0003 of 1 on water surface, face velocity and boundary
flow. A plan with
Coriolis off is bitwise unchanged. An unusable latitude and Coriolis on a SWE-ELM area coupled to
1D reaches still refuse. See `plan.2d_coriolis` in [known gaps](docs/known-gaps.md#major-gaps).

### Additional 2D outputs written

`Face Flow`, `Face Water Surface`, `Face Shear Stress`, `Face Eddy Viscosity` (with the two
`Cell Eddy Viscosity` series) and `Cell Velocity` named in `HDF Additional Output Variables` are
now written on the fixed-step and Courant routes of a standalone diffusion-wave area and of a
2D-only SWE-ELM area. Written names leave the `hdf_additional_output` omission, so they no longer
make the solve exit with code 4; a name not written stays listed. `Face Shear Stress` is new; `Cell Velocity` now also
covers SWE-ELM, and its face weight is the area the reported flow and velocity imply. On the
Courant diffusion-wave reference, whose water surfaces are bitwise, every additional dataset
matches HEC-RAS 7.0.2 to float32 rounding after the first output row. On that row a
stage-boundary face's `Face Flow` keeps the boundary flow, up to 28 cfs (0.22% of peak) from
HEC-RAS's value. See
[known gaps](docs/known-gaps.md#additional-2d-outputs).
