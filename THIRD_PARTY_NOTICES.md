# Third-party notices

ras-commander-fast-unsteady is licensed under the MIT License (see [LICENSE](LICENSE)). The release
binaries also contain or ship next to the third-party components below. Each keeps its own license.

## Summary

| Component | Where | License | Redistributed |
|---|---|---|---|
| Rust crates from crates.io | compiled into `fast-unsteady` | permissive (table below) | yes, in the binary |
| HDF5 writer adapted from Terrio | `crates/fast-unsteady-h5` | MIT | yes, in the binary |
| Intel oneMKL 2026.1.0 runtime (standard build) or 2021.3.0 runtime (HEC-RAS 6.6 build) | next to the executable in every release archive | Intel Simplified Software License | yes |
| HEC-RAS `libmmd.dll` (Intel math library) | the user's own HEC-RAS 7.0.2 installation, only when `FAST_UNSTEADY_INTEL_LIBM` points at it | HEC-RAS terms | no |

## Intel oneMKL

Standard release binaries link Intel oneMKL 2026.1.0, and the HEC-RAS 6.6 build links oneMKL
2021.3.0 (the release HEC-RAS 6.6 ships), through its single dynamic library (`mkl_rt`) and use
PARDISO and vector-math functions through the documented API. The binaries select oneMKL's
**sequential** threading layer at start-up, so no OpenMP runtime is loaded or shipped; on Linux a
2D diffusion-wave MKL solve asked to run on more than one thread selects the GNU OpenMP layer
(`mkl_gnu_thread`, with the system libgomp), which the archive ships too. Each release
archive ships the oneMKL runtime files the binary needs: `mkl_rt`, `mkl_core`, `mkl_sequential`, and
the CPU-specific kernel and vector-math libraries (`mkl_def`, `mkl_mc3`, `mkl_avx2`, `mkl_avx512`,
`mkl_avx10` and their `mkl_vml_*` counterparts; for 2021.3.0, `mkl_def`, `mkl_mc`, `mkl_mc3`,
`mkl_avx`, `mkl_avx2`, `mkl_avx512` and their `mkl_vml_*` counterparts). They are the unmodified
files from the PyPI `mkl` wheel of that release (2021.3.0 is also under the Intel Simplified
Software License), staged by `scripts/fetch-onemkl.py`, which checks each wheel's SHA-256 before
extracting it. The archive also contains `LICENSE-oneMKL.txt` and `onemkl-manifest.json` with the
file hashes.

oneMKL is not part of the MIT-licensed source and is not committed to this repository. Builds
without the `mkl-link` feature do not use it.

Copyright (C) Intel Corporation. oneMKL is licensed under the following terms:

```
Intel Simplified Software License (Version October 2022)

Use and Redistribution.  You may use and redistribute the software, which is provided in binary form only, (the “Software”), without modification, provided the following conditions are met:

* Redistributions must reproduce the above copyright notice and these terms of use in the Software and in the documentation and/or other materials provided with the distribution.
* Neither the name of Intel nor the names of its suppliers may be used to endorse or promote products derived from this Software without specific prior written permission.
* No reverse engineering, decompilation, or disassembly of the Software is permitted, nor any modification or alteration of the Software or its operation at any time, including during execution.

No other licenses.  Except as provided in the preceding section, Intel grants no licenses or other rights by implication, estoppel or otherwise to, patent, copyright, trademark, trade name, service mark or other intellectual property licenses or rights of Intel.

Third party software.  “Third Party Software” means the files (if any) listed in the “third-party-software.txt” or other similarly-named text file that may be included with the Software. Third Party Software, even if included with the distribution of the Software, may be governed by separate license terms, including without limitation, third party license terms, open source software notices and terms, and/or other Intel software license terms. These separate license terms solely govern Your use of the Third Party Software.

DISCLAIMER.  THIS SOFTWARE IS PROVIDED "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT ARE DISCLAIMED. THIS SOFTWARE IS NOT INTENDED FOR USE IN SYSTEMS OR APPLICATIONS WHERE FAILURE OF THE SOFTWARE MAY CAUSE PERSONAL INJURY OR DEATH AND YOU AGREE THAT YOU ARE FULLY RESPONSIBLE FOR ANY CLAIMS, COSTS, DAMAGES, EXPENSES, AND ATTORNEYS’ FEES ARISING OUT OF ANY SUCH USE, EVEN IF ANY CLAIM ALLEGES THAT INTEL WAS NEGLIGENT REGARDING THE DESIGN OR MANUFACTURE OF THE SOFTWARE.

LIMITATION OF LIABILITY. IN NO EVENT WILL INTEL BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

No support.  Intel may make changes to the Software, at any time without notice, and is not obligated to support, update or provide training for the Software. 

Termination. Your right to use the Software is terminated in the event of your breach of this license.

Feedback.  Should you provide Intel with comments, modifications, corrections, enhancements or other input (“Feedback”) related to the Software, Intel will be free to use, disclose, reproduce, license or otherwise distribute or exploit the Feedback in its sole discretion without any obligations or restrictions of any kind, including without limitation, intellectual property rights or licensing obligations.

Compliance with laws.  You agree to comply with all relevant laws and regulations governing your use, transfer, import or export (or prohibition thereof) of the Software.

Governing law.  All disputes will be governed by the laws of the United States of America and the State of Delaware without reference to conflict of law principles and subject to the exclusive jurisdiction of the state or federal courts sitting in the State of Delaware, and each party agrees that it submits to the personal jurisdiction and venue of those courts and waives any objections. THE UNITED NATIONS CONVENTION ON CONTRACTS FOR THE INTERNATIONAL SALE OF GOODS (1980) IS SPECIFICALLY EXCLUDED AND WILL NOT APPLY TO THE SOFTWARE.
```

## HEC-RAS Intel math library (not redistributed)

`FAST_UNSTEADY_INTEL_LIBM` can point the solver at the `libmmd.dll` that ships with the user's own
HEC-RAS 7.0.2 installation. The file is loaded from that installation at run time. It is not part of
this repository or of any release archive. The default math is pure Rust.

## HDF5 writer (crates/fast-unsteady-h5/src/writer.rs)

The writer was adapted from the CLB fork of Terrio's HDF5 writer
(`crates/terrio/src/drivers/hdf5_write.rs`), by way of the RAS Commander pure-Rust plan pre-compute
prototype. The image reader (`crates/fast-unsteady-h5/src/image.rs`) ports `export.rs` from the same
prototype. Used under the MIT license:

```
MIT License

Copyright (c) 2026 Qiusheng Wu and Terrio contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## atomic-wait (BSD-2-Clause)

`atomic-wait` 1.1.0 (a dependency of `spindle`, compiled into the release binary) is available
only under the BSD 2-Clause license. Its license file, reproduced as published:

```
Copyright (c) 2022, Mara Bos <m-ou.se@m-ou.se>

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSEARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Rust crates compiled into the release binary

Generated by `python scripts/third-party-crates.py` from `Cargo.lock` for the shipped
configuration (`--features release`, Windows and Linux x86-64). CI checks that this table is current.

`faer-fast` is a fork of faer by sarah quiñones (MIT), maintained by CLB Engineering Corporation
(https://github.com/gpt-cmdr/faer-fast); its NOTICE file carries the upstream credits.
Every crate is used under one of the licenses shown; where a crate offers a choice, the MIT option
applies where available.

| Crate | Version | License |
|---|---|---|
| `adler2` | 2.0.1 | 0BSD OR MIT OR Apache-2.0 |
| `atomic-wait` | 1.1.0 | BSD-2-Clause |
| `bitflags` | 2.13.2 | MIT OR Apache-2.0 |
| `block-buffer` | 0.10.4 | MIT OR Apache-2.0 |
| `bytemuck` | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| `bytemuck_derive` | 1.12.1 | Zlib OR Apache-2.0 OR MIT |
| `cfg-if` | 1.0.5 | MIT OR Apache-2.0 |
| `cpufeatures` | 0.2.17 | MIT OR Apache-2.0 |
| `crc32fast` | 1.5.6 | MIT OR Apache-2.0 |
| `crossbeam` | 0.8.5 | MIT OR Apache-2.0 |
| `crossbeam-channel` | 0.5.17 | MIT OR Apache-2.0 |
| `crossbeam-deque` | 0.8.8 | MIT OR Apache-2.0 |
| `crossbeam-epoch` | 0.9.21 | MIT OR Apache-2.0 |
| `crossbeam-queue` | 0.3.14 | MIT OR Apache-2.0 |
| `crossbeam-utils` | 0.8.23 | MIT OR Apache-2.0 |
| `crypto-common` | 0.1.7 | MIT OR Apache-2.0 |
| `digest` | 0.10.7 | MIT OR Apache-2.0 |
| `dyn-stack` | 0.13.2 | MIT |
| `dyn-stack-macros` | 0.1.3 | MIT |
| `either` | 1.19.0 | MIT OR Apache-2.0 |
| `equator` | 0.2.2 | MIT |
| `equator` | 0.4.2 | MIT |
| `equator` | 0.6.0 | MIT |
| `equator-macro` | 0.2.1 | MIT |
| `equator-macro` | 0.4.2 | MIT |
| `equator-macro` | 0.6.0 | MIT |
| `equivalent` | 1.0.3 | Apache-2.0 OR MIT |
| `faer-fast` | 0.24.401 | MIT |
| `faer-traits` | 0.24.0 | MIT |
| `flate2` | 1.1.11 | MIT OR Apache-2.0 |
| `foldhash` | 0.2.0 | Zlib |
| `gemm` | 0.19.0 | MIT |
| `gemm-c32` | 0.19.0 | MIT |
| `gemm-c64` | 0.19.0 | MIT |
| `gemm-common` | 0.19.0 | MIT |
| `gemm-f16` | 0.19.0 | MIT |
| `gemm-f32` | 0.19.0 | MIT |
| `gemm-f64` | 0.19.0 | MIT |
| `generativity` | 1.2.1 | MIT OR Apache-2.0 |
| `generic-array` | 0.14.7 | MIT |
| `half` | 2.7.1 | MIT OR Apache-2.0 |
| `hashbrown` | 0.17.2 | MIT OR Apache-2.0 |
| `hdf5-core` | 0.13.1 | MIT OR Apache-2.0 |
| `hdf5-reader` | 0.13.0 | MIT OR Apache-2.0 |
| `indexmap` | 2.15.0 | Apache-2.0 OR MIT |
| `itoa` | 1.0.19 | MIT OR Apache-2.0 |
| `libc` | 0.2.191 | MIT OR Apache-2.0 |
| `libdeflate-sys` | 1.27.1 | Apache-2.0 |
| `libdeflater` | 1.27.1 | Apache-2.0 |
| `libm` | 0.2.16 | MIT |
| `lock_api` | 0.4.14 | MIT OR Apache-2.0 |
| `lru` | 0.19.2 | MIT |
| `matrixmultiply` | 0.3.11 | MIT/Apache-2.0 |
| `memchr` | 2.8.3 | Unlicense OR MIT |
| `memmap2` | 0.9.12 | MIT OR Apache-2.0 |
| `miniz_oxide` | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| `nano-gemm` | 0.2.2 | MIT |
| `nano-gemm-c32` | 0.2.1 | MIT |
| `nano-gemm-c64` | 0.2.1 | MIT |
| `nano-gemm-core` | 0.2.1 | MIT |
| `nano-gemm-f32` | 0.2.1 | MIT |
| `nano-gemm-f64` | 0.2.1 | MIT |
| `ndarray` | 0.17.2 | MIT OR Apache-2.0 |
| `num-complex` | 0.4.6 | MIT OR Apache-2.0 |
| `num-integer` | 0.1.47 | MIT OR Apache-2.0 |
| `num-traits` | 0.2.19 | MIT OR Apache-2.0 |
| `num_cpus` | 1.17.0 | MIT OR Apache-2.0 |
| `once_cell` | 1.21.4 | MIT OR Apache-2.0 |
| `parking_lot` | 0.12.5 | MIT OR Apache-2.0 |
| `parking_lot_core` | 0.9.12 | MIT OR Apache-2.0 |
| `paste` | 1.0.15 | MIT OR Apache-2.0 |
| `private-gemm-x86` | 0.1.22 | MIT |
| `proc-macro2` | 1.0.107 | MIT OR Apache-2.0 |
| `pulp` | 0.22.3 | MIT |
| `pulp-wasm-simd-flag` | 0.1.1 | MIT |
| `qd` | 0.8.0 | MIT |
| `quote` | 1.0.47 | MIT OR Apache-2.0 |
| `raw-cpuid` | 11.6.0 | MIT |
| `rawpointer` | 0.2.1 | MIT/Apache-2.0 |
| `rayon` | 1.12.0 | MIT OR Apache-2.0 |
| `rayon-core` | 1.13.0 | MIT OR Apache-2.0 |
| `reborrow` | 0.5.5 | MIT |
| `scopeguard` | 1.2.0 | MIT OR Apache-2.0 |
| `seq-macro` | 0.3.6 | MIT OR Apache-2.0 |
| `serde` | 1.0.230 | MIT OR Apache-2.0 |
| `serde_core` | 1.0.230 | MIT OR Apache-2.0 |
| `serde_derive` | 1.0.230 | MIT OR Apache-2.0 |
| `serde_json` | 1.0.154 | MIT OR Apache-2.0 |
| `serde_spanned` | 1.1.3 | MIT OR Apache-2.0 |
| `sha2` | 0.10.9 | MIT OR Apache-2.0 |
| `simd-adler32` | 0.3.10 | MIT |
| `smallvec` | 1.16.6 | MIT OR Apache-2.0 |
| `spindle` | 0.2.6 | MIT |
| `syn` | 2.0.119 | MIT OR Apache-2.0 |
| `syn` | 3.0.10 | MIT OR Apache-2.0 |
| `thiserror` | 2.0.21 | MIT OR Apache-2.0 |
| `thiserror-impl` | 2.0.21 | MIT OR Apache-2.0 |
| `toml` | 1.2.3+spec-1.1.0 | MIT OR Apache-2.0 |
| `toml_datetime` | 1.1.3+spec-1.1.0 | MIT OR Apache-2.0 |
| `toml_parser` | 1.1.7+spec-1.1.0 | MIT OR Apache-2.0 |
| `toml_writer` | 1.2.0+spec-1.1.0 | MIT OR Apache-2.0 |
| `typenum` | 1.20.1 | MIT OR Apache-2.0 |
| `unicode-ident` | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| `windows-link` | 0.2.1 | MIT OR Apache-2.0 |
| `windows-sys` | 0.42.0 | MIT OR Apache-2.0 |
| `windows_x86_64_msvc` | 0.42.2 | MIT OR Apache-2.0 |
| `winnow` | 1.0.5 | MIT |
| `zerocopy` | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| `zerocopy-derive` | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| `zlib-rs` | 0.6.9 | Zlib |
| `zmij` | 1.0.23 | MIT |
