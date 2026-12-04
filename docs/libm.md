# Math routines and parity

The 1D finite-difference engine uses Rust math by default. On Windows, set
`FAST_UNSTEADY_INTEL_LIBM` to the `x64\libmmd.dll` shipped with HEC-RAS 7.0.2
to use Intel `powf` for unsteady friction method 3 and local partial inertia (LPI).

```powershell
$env:FAST_UNSTEADY_INTEL_LIBM = 'C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll'
fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF>
```

Check `libm.unsteady_friction_powf` in the JSON solve report. `"Rust"` selects a
binary32 square root. `{"IntelDll": "<path>"}` confirms that the DLL export
loaded. The legacy `engine_report.powf` field carries the same selection.
If the configured DLL cannot be loaded, `solve` and `time` exit with the DLL
path and loader error. Placeholder solves and refusals before engine selection
report `libm: null`.

Both modes use the same steady math. The conveyance calculation uses a
fixed-exponent polynomial for the binary32 value of `2/3`. Near a binary32
rounding midpoint it falls back to a promoted power. The report identifies these
paths as `steady_conveyance_powf: "fixed_two_thirds"` and
`steady_other_powf: "f64_promoted"`. The latter covers the steady half powers
and the power-of-three retry in the standard-step solver.

## Measured accuracy and speed

These the reference host measurements use Rust 1.100.1 x86-64 MSVC, HEC-RAS 7.0.2's
`libmmd.dll` 2026.0.0, and MPFR 4.2.2 at binary32 precision, round-to-nearest
even. Timings are median throughput per call on operands recorded from P1
plans. The wider samples cover the inclusive recorded input ranges.

| Hydraulic operation | Implementation | ns/call | Max ULP, recorded and wider | Mean ULP, recorded and wider | Disagrees with Intel, recorded and wider |
| --- | --- | ---: | --- | --- | --- |
| Friction method 3, half power | Rust square root | 0.776 | 0 / 0 | 0 / 0 | 10/11,295 / 452/524,288 |
| Friction method 3, half power | Intel `powf` | 7.383 | 1 / 1 | 0.000885 / 0.000862 | 0 / 0 |
| Steady conveyance, `f32(2/3)` | Guarded polynomial | 8.748 | 0 / 0 | 0 / 0 | 33/33,665 / 463/524,288 |
| Steady conveyance, `f32(2/3)` | Previous promoted `powf` | 16.823 | 0 / 0 | 0 / 0 | 33/33,665 / 463/524,288 |
| Steady conveyance, `f32(2/3)` | Intel `powf` | 6.071 | 1 / 1 | 0.000980 / 0.000883 | 0 / 0 |

The default method-3 solve is L2 on JH_fs3, with maximum absolute water-surface
error of 0.0000076294 ft against the one-core native result. The same case is
whole-file L1 with Intel selected. Every other P1 plan is whole-file L1 in both
modes. Both computed and oracle initial stages were checked. The sampled ULP
results apply to the tested operands. The FV and 2D engines still need
measurements on recorded operands from their own parity plans.

The CLB evidence record at
`the project notes`
contains the engine timings, the full candidate comparison, the function
inventory and reproduction details.
