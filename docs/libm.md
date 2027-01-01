# Math routines and parity

The engines use Rust math by default. On Windows, set `FAST_UNSTEADY_INTEL_LIBM`
to the `x64\libmmd.dll` shipped with HEC-RAS 7.0.2 to use the Intel power
functions where native HEC-RAS calls them:

- 1D finite difference: `powf` for unsteady friction method 3 and local partial
  inertia (LPI).
- 2D diffusion wave, 2D SWE-ELM and the coupled 1D finite difference + 2D
  diffusion wave route: `pow` for boundary-condition face conveyance and the
  SWE-ELM face conveyance, and `powf` for the weir, gate and critical-depth
  powers of lateral structures, storage and mesh connections, structure
  velocities and SWE-ELM. The 2D engines use Intel only when the DLL exports
  both functions; otherwise both fall back to Rust.

```powershell
$env:FAST_UNSTEADY_INTEL_LIBM = 'C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll'
fast-unsteady solve <PLAN_HDF> --out <RESULT_HDF> --require-intel-libm
```

A single 1-ULP power difference can change a solution. On a large diffusion-wave
benchmark plan, nine boundary-condition face evaluations differed by 1 ULP between Rust and
Intel `pow`, and the Rust run first left the native solution at step 546. Runs
that are compared with native HEC-RAS must load the Intel library.

## Report fields

The JSON solve report records what each engine loaded:

| Field | Routes | Value |
| --- | --- | --- |
| `libm.unsteady_friction_powf` | every computed route | `{"IntelDll": "<path>"}` or `"Rust"` |
| `libm.two_d_pow` | 2D diffusion wave, SWE-ELM, coupled 1D + 2D | `{"IntelDll": "<path>"}` or `"Rust"` |

`{"IntelDll": "<path>"}` confirms that the exports loaded from that DLL. With
`"Rust"`, `unsteady_friction_powf` selects a binary32 square root and
`two_d_pow` selects Rust `f64::powf` and `f32::powf`. The legacy
`engine_report.powf` field repeats `unsteady_friction_powf`. `two_d_pow` is
absent on 1D routes. If the configured DLL cannot be loaded, `solve` and `time`
exit with the DLL path and loader error. Placeholder solves and refusals before
engine selection report `libm: null`. Nothing about the selection is written to
the results HDF.

## Warning and requirement

On Windows, a 2D route that runs on Rust `pow`/`powf` prints one warning line to
standard error before it solves:

```text
fast-unsteady: warning: the 2D engine uses Rust pow/powf because the Intel libm is not loaded, ...
```

The run continues and its results are written as usual.

`--require-intel-libm` on `solve` or `time` turns the warning into a refusal.
`FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1` does the same for every invocation
(unset, empty or `0` is off; any other value is a usage error, exit 2). The
command exits 3 with nothing written when a power function the route uses would
be Rust:

- before the bundle is opened, when `FAST_UNSTEADY_INTEL_LIBM` is unset;
- after routing, when a 2D route's `two_d_pow` is `"Rust"`.

`solve` prints a refusal with the key `libm.intel_required` and the `libm`
block; `time` prints the reason on standard error. Placeholder solves compute no
hydraulics and ignore the requirement. Without the flag or variable, behaviour
is unchanged, and the DLL is never loaded unless `FAST_UNSTEADY_INTEL_LIBM`
names it.

Tests that drive the 2D engines directly, such as the diffusion-wave and SWE-ELM
fixture oracles, call `fast_unsteady_2d::require_intel_libm_from_env()` and fail
when the variable is `1` and the 2D engines would use Rust.

The release-parity harness (`harness/release-parity.ps1`) sets
`FAST_UNSTEADY_REQUIRE_INTEL_LIBM=1` and passes `--require-intel-libm` to every
CLI solve, except for the one deliberate Rust-math fixture row. The sweep,
timing and FV-pair scripts in `harness/` pass the flag too.

## Steady math

Both modes use the same steady math. The conveyance calculation uses a
fixed-exponent polynomial for the binary32 value of `2/3`. Near a binary32
rounding midpoint it falls back to a promoted power. The report identifies these
paths as `steady_conveyance_powf: "fixed_two_thirds"` and
`steady_other_powf: "f64_promoted"`. The latter covers the steady half powers
and the power-of-three retry in the standard-step solver.

## Measured accuracy and speed

These Windows workstation measurements use Rust 1.100.1 x86-64 MSVC, HEC-RAS 7.0.2's
`libmmd.dll` 2026.0.0, and MPFR 4.2.2 at binary32 precision, round-to-nearest
even. Timings are median throughput per call on operands captured from P1
plans. The wider samples cover the inclusive captured input ranges.

| Hydraulic operation | Implementation | ns/call | Max ULP, captured and wider | Mean ULP, captured and wider | Disagrees with Intel, captured and wider |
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
ULP measurements on captured operands from their own parity plans.

The CLB evidence record at
`ras-commander/feature_dev_notes/fast_unsteady/evidence/2026-11-30-libm-accuracy.md`
contains the engine timings, the full candidate comparison, the function
inventory and reproduction details.

## HEC-RAS 6.6 lateral warm-up

The initial lateral-flow weight uses a quotient of two integer step counts raised separately
to the binary32 power 0.3. Rounding the powers after division changes the weight. Even the
usual binary64 power rounded to binary32 can differ from the 6.6 runtime by one unit in the
last place, which changes the next Newton system.

The Rust fallback uses the six exceptional binary32 values in `lateral_gate::ramp_power`.
To reproduce the table, evaluate `powf(n, 0.3f)` with the 6.6 math runtime for integers
from 0 through 4096 and compare the result bits with `(float)pow((double)n, (double)0.3f)`.
For other inputs the usual power function applies. The correction is specific to the 6.6
lateral ramp. Selecting an external math library still uses that library for both powers.

## Circular lateral culverts in HEC-RAS 6.6

The width of a partly full circular barrel depends on the cosine of its section angle.
A sweep of synthetic angles shows a periodic rounding difference from a binary64 cosine
rounded to binary32. This affects the discharge during warm-up and subsequent steps.

For 6.6 lateral culverts the Rust fallback reduces the angle to the nearest multiple of
pi/64. It evaluates the residual cosine and sinc with even quadratic Chebyshev approximations
and combines them using the angle addition formula. This approximates native rounding.
It does not guarantee identical bits at every angle. Other culverts retain the previous
calculation. An explicitly selected math library still supplies its own cosine when available.
