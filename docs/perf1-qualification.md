# PERF-1 diffusion wave measurements

## Paired BaldEagle p06 runs

Mean CPU wall time went from **138.617 s to 124.727 s** across two pairs,
a 10.02% decrease. The paired mean met the 8% reduction target.
A single four-CPU allocation ran the same five-day input in the order base,
candidate, candidate, base. All four HDF files compared byte for byte and
matched the p06 hash from the four-plan sweep.

| Run order | Base s | PERF-1 s | Wall reduction |
|---|---:|---:|---:|
| Base first | 136.796 | 121.751 | +11.00% |
| PERF-1 first | 140.437 | 127.703 | +9.07% |

In these pairs, mean solve time went from 62.062 s to 50.465 s.
Subtree factorization went from 22.204 s to 15.809 s and
upper-level factorization from 23.940 s to 18.698 s.

Two archived eight-core OCI HEC-RAS 7.0.2 runs took 154.818 s and 155.266 s.
The first time divided by the paired PERF-1 mean gives 1.241×. This comparison
spans different hardware and thread counts. PERF-1 used no cloud instances.

### Scheduling experiment

In a separate 24-hour prefix trial, serial upper levels took 29.899 s versus
38.272 s for threaded upper levels. A small-system cutoff was then tested on
the whole plan in two paired allocations. It took 144.414 s versus 145.921 s
with the base first, and 141.549 s versus 132.951 s with the cutoff first.
All output hashes matched. The cutoff was discarded because the second pair
regressed. The final solver keeps threaded upper levels.

## Four-plan CPU sweep

The same four allocated CPUs on one shared Linux node ran both revisions in sequence.
One timed process per case includes initialization, solve and writing the HDF. The comparison
uses `935e3dce8f66e8d4b32060a333b1415b149b5a22` and its PERF-1 changes. Both binaries
used Rust 1.99.1, the locked release profile with LTO off and eight codegen units, features
`faer-parallel,dss,gpu-amg,phase-profile`, and `FAST_UNSTEADY_CN_ROUNDING_NATIVE=1`.
The CPU command used `--solver faer --threads 4 --faer-threads 4`.
Load on this host varied substantially. The base p06 time alone changed from
233.525 s to 136.796 s across allocations. The paired timings above give a more
controlled comparison of p06.

| Public DW plan | Base s | PERF-1 s | Wall reduction | Whole-file SHA-256 |
|---|---:|---:|---:|---|
| BaldEagle p06 | 233.525 | 220.271 | +5.68% | identical |
| UPGU3 p01 | 17.578 | 17.579 | -0.01% | identical |
| Kalamazoo p44 | 95.845 | 97.722 | -1.96% | identical |
| MIDG02 p01 | 643.767 | 590.016 | +8.35% | identical |

In the sweep the 33,088 p06 linear solves took 148.409 s before and 133.955 s after.
Numeric factorization took 131.343 s and 117.150 s respectively. Subtree time fell
from 26.404 to 18.277 s and upper levels from 102.549 to 96.467 s. The kernels
skip zeroing pack buffers whose readers only use initialized panels, copy complete B
panels contiguously, and accumulate four rows at a time for small indexed updates.
Those direct updates fit in one 64-column reduction block and keep the same product
order. Narrow consecutive levels share one spindle team.

## GPU and routing

The Quadro P2200 had 5,120 MiB of VRAM. All GPU solves used four host threads,
`--solver gpu-amg-vram --allow-unqualified-feature solver.gpu_dw_vram` and
`FAST_UNSTEADY_GPU_AMG_MAX_ITERS=1000`. This path remains experimental.

* Kalamazoo p44 recorded six Courant base rows through one asynchronous session in
  96.176 s. With `FAST_UNSTEADY_GPU_IO=sync` the session count was zero and the run
  took 96.491 s. Both complete HDF files had SHA-256
  `cd04319c0dc6b9443a6f1ad28d2b31f7ee87ed10be57a125e776277972ccca99`.
* BaldEagle p06 used the synchronous path for its same-mesh connections. The default
  run took 199.012 s and `--follow-ras-exactly` took 198.977 s. The receipts confirmed
  both settings, zero unconverged steps and identical output hashes. The two DW
  step-splitting tests and the SWE rollback test exercised undo on the device.
* The Muncie p01 input here has 7,257 physical cells. Explicit `--solver auto` chose
  faer (3.219 s). The explicit resident GPU selection ran on the device (5.106 s).
  The base CLI already preferred faer for standalone DW. The new explicit auto
  rule also covers small 2D-only plans that otherwise select certified PCG.
* Six live device tests passed, including same-mesh Courant DW, streamed versus
  synchronous rows and a starting stage boundary whose GPU Face Water Surface
  matched CPU. The two DW and two SWE keep/undo exports were present.

Both clocks already used threaded rain evaluation and worker-backed face forcing
for large meshes. The writer also uses that forcing setup. The original shared
upload cache held weak references. Releasing the session's ownership immediately
after copying makes its lifetime explicit. Borrowing stage and four curve-number
arrays in mesh order avoids up to 40 bytes per cell in temporary copies, about
205 MiB for 5.37 million cells. The 5 GB device was not used to run the full
Guadalupe mesh. A 4–7 GiB reduction in peak host memory remains unverified.

## Native comparisons

Each reference is an archived eight-core HEC-RAS 7.0.2 result. Its SHA-256 matched
the native receipt and the baseline recorded by `harness/compare.py --require L2`.
The HDF comparison uses the sweep files and the references below, separate from the OCI timing above.
WSE columns are in feet. Physical-cell statistics use each cell's worst saved-row
difference. The outlier column counts cells above 0.01 ft. The volume gap is a
percentage of the comparison basis. Flow is relative to the reference maximum.
The last column counts bitwise datasets against native.

| Plan | Backend | Native s | PERF-1 s | Strict L2 | WSE max | Physical max | p99.99 | Within 0.01 ft | Outliers | Volume gap | Flow | Bitwise |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BaldEagle p06 | faer | 173.970 | 220.271 | pass | 0.000122070312 | 0.000122070312 | 6.10351562e-05 | 100% | 0/18066 | 4.6586392e-07% | 5.2122753e-06 | 133/246 |
| UPGU3 p01 | faer | 29.510 | 17.579 | fail | 0.0120849609 | 0.0120849609 | 0.00048828125 | 99.99932% | 2/292677 | 0.021529601% | 0.00055032676 | 77/119 |
| Kalamazoo p44 | faer | 104.580 | 97.722 | pass | 6.10351562e-05 | 6.10351562e-05 | 6.10351562e-05 | 100% | 0/48124 | 2.5158258e-08% | 3.005333e-07 | 97/123 |
| MIDG02 p01 | faer | 1028.800 | 590.016 | fail | 0.784851074 | 0.784851074 | 0 | 99.99902% | 5/507853 | 4.9475628e-11% | 4.1831339e-07 | 441/528 |
| Muncie p01 | auto (faer) | 9.260 | 3.219 | pass | 0 | 0 | 0 | 100% | 0/7257 | 5.8428115e-06% | 0.00033231072 | 65/90 |
| Muncie p01 | P2200 | 9.260 | 5.106 | pass | 0.00201416016 | 0.00201416016 | 0.00109863281 | 100% | 0/7257 | 0.0018494564% | 0.00030706134 | 50/90 |
| Kalamazoo p44 | P2200 | 104.580 | 96.176 | pass | 0.000122070312 | 6.10351562e-05 | 6.10351562e-05 | 100% | 0/48124 | 3.1869313e-08% | 2.0035553e-07 | 91/123 |
| BaldEagle p06 | P2200 | 173.970 | 199.012 | pass | 0.00152587891 | 0.00146484375 | 6.10351562e-05 | 100% | 0/18066 | 3.0549971e-07% | 5.4354775e-05 | 119/246 |

The UPGU3 and MIDG02 strict misses were present in the base revision. Their
unchanged output hashes establish regression parity only. No threshold changed.

## Instruction checks

Disassembly found zero FMA instructions in both Windows release binaries (default
and `faer,dss`) and both profiled Linux executables. AGMG, RAS2025, Mode 2 and Mode 2
LTS were compiled for SM 6.1 with `-fmad=false` and host contraction off. Each
plugin had zero host and zero user-kernel PTX FMAs. The CUDA checker separately
reported 39 libdevice PTX FMAs in AGMG and compiler-generated SASS instructions
for division and square root. Those counts are outside the user-kernel PTX gate.
