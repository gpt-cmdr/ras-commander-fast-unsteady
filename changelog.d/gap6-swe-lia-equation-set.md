### SWE-LIA equation set

A 2D plan with the SWE-LIA (local inertia approximation) equation set now runs by default instead
of being refused, on a HEC-RAS 7.0 2D-only plan with one 2D area, flow and stage boundaries, and no
structures, storage areas or infiltration. Fixed and Courant steps are covered, with and without
gridded rainfall. Against one-core HEC-RAS 7.0.2 runs of Chippewa_2D p02 all six fixtures reach L2:
at most 0.0052 ft of water surface and 1.9e-4 of peak flow, with no wet/dry disagreement. With a
1 min fixed step water surface and flow are bitwise. The engine name in the reports is
`2d_swe_lia`.

`--allow-unqualified-feature plan.2d_equation_set` also runs SWE-LIA with the Coriolis term or with
additional output variables, which miss the L2 flow limit, and with a normal-depth boundary, which
has not been compared. Other SWE-LIA forms stay refused under `plan.2d_equation_set`. SWE-ELM
results are unchanged. See `plan.2d_equation_set` in [known gaps](docs/known-gaps.md#major-gaps).
