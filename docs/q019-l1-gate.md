# Q-019 Windows L1 gate: design note

The gate decides whether the Windows build solves the broad-crested sluice cases (Q-019) at the
bitwise comparator tier (L1) against the retained Windows natives. It is a dispatch-only job in
`.github/workflows/ci.yml` (`q019-l1`) driven by `harness/q019-l1.ps1`. Nothing is claimed for a
head until the job has run on that head; the Linux solves in the receipts carry no L1 credit
(Q-079). The job runs the engine binary only. It never starts HEC-RAS, `Ras.exe` or any other HEC
executable.

## Runners

The job uses the same `runs-on` labels as the Windows qualification jobs in `ci.yml`
(`[self-hosted, Windows, X64, clb-ci-windows]`). The self-hosted Windows runners carry exactly
those labels.

## Input probe: skipped, not passed

A separate job, `q019-inputs`, runs first on the same runner labels. It checks only that the
inputs are present: the manifest, the data root (it can be listed) or the pinned tarball, and the
Intel libm at its pinned path. Each probe has 60 s, so an unreachable share counts as absent
instead of hanging the job. When any of them is absent, the gate job `q019-l1` is **skipped**,
not passed. The probe's summary then reads "inputs not available on this runner, see receipt",
and the comparison's result lives in the receipt of the lane that ran it where the inputs are
(the Windows lane). Empty dispatch inputs are a dispatch error and fail the probe. The probe
never hashes anything: the gate job below checks every SHA-256 and fails closed on a mismatch.

## Steps of the gate job, in order

1. Checkout.
2. **Intel libm check** (`harness/check_intel_libm.ps1`). The manifest's own SHA-256 is checked
   against the dispatch input. The path is the one `harness/release-parity.ps1` uses
   (`C:\Program Files (x86)\HEC\HEC-RAS\7.0.2\x64\libmmd.dll`, or the manifest's
   `intel_libm.path`). The DLL's SHA-256 is printed to the log and compared with the manifest's
   `intel_libm.sha256`. A missing pin, a missing file or a different build stops the job with
   an error naming the path and both hashes. `release-parity.ps1` pins the path only, so the
   hash pin lives in the manifest, which is itself pinned by SHA-256.
   Loading the DLL is the existing release-parity practice (`FAST_UNSTEADY_INTEL_LIBM`).
3. Rust toolchain, oneMKL staging, release build, harness Python dependencies.
4. `harness/q019-l1.ps1`: repeats the libm check, then probes the data root.
5. Cleanup of the staged inputs and the candidates (runs even after a failure).

## Inputs

The data root is read in place from the NAS share, `\\192.0.2.20\...` for
`jobs/ras-commander/s2-sweep-20261209/inputs/fucover/native`, laid out as `<label>/bundle` and
`<label>/native`. The script probes it first (the folder exists and can be listed) and stops with
a clear error when it cannot be read. If the runners cannot read the share, the same four case
folders are staged from a tarball that the manifest pins: `-Tarball` (dispatch input
`q019_tarball`) names it, its SHA-256 is checked against `tarball.sha256`, it is unpacked under
the work folder with `tar.exe`, and the staging step then re-checks every extracted file against
its manifest SHA-256. Every file, from the share or the tarball, is hashed at the source, copied
into the runner temp folder and hashed again before any solve; one mismatch stops the run.
Model inputs are never committed and never uploaded as artifacts, and nothing is written under the
data root.

## Manifest (`q019-l1-manifest/v3`; `/v2` still read)

Names, sizes and SHA-256 values only, no model data:

- `intel_libm`: `sha256` (required) and `path` (optional, default as above).
- `tarball`: `name`, `bytes`, `sha256` (needed only for the tarball route).
- `cases[]`: `label`, `source_dir`, `bundle_hdf`, `bundle_files[]` (`name`, `sha256`),
  `native_hdf`, `native_sha256`, `expect`, and `refuse_key` for a refuse case.

`expect` is one of:

- `l1`: passes only on the comparator verdict L1. Unchanged by v3.
- `l2` (v3 only): the solve writes a result (exit 0 or 4), the comparator verdict is L1 or L2 and
  nothing worse, **and** the engine's own reported `engine_report.accuracy_tier` is exactly `L2`.
  A case the engine reports as L1, or with no tier, fails an `l2` expectation. An `l2` case is
  never an L1 claim.
- `c1-only`: written and graded for the record, never an L1 claim.
- `refuse`: exit 3, the typed `refuse_key` in the output, no result file.

A `/v2` manifest that uses `l2` is refused before anything is staged. BaldEagle p01 is a refuse
case with `structure.bridge_family_gap_state`. ContExp p01 and p03 are `l2` cases: the engine caps
the free-flow broad-crested sluice (`geometry.inline_gate_sluice_broad`) at L2, and the Q-079 run on
a Windows host (retained receipt) graded both L2 against `expect: l1`, so that run did not pass.

The rule is the function `Test-CaseMet` in `harness/q019-l1.ps1`. `pwsh harness/q019-l1.ps1
-SelfTest` checks it on fixed cases (no inputs, no engine); the `q019-inputs` job runs it before
the probe on every dispatch. The cases include: L2 passes; worse than L2 fails; an engine tier of
L1 under an `l2` expectation fails; an `l1` case that is only L2 still fails.

## Result

The job fails unless every case meets its expectation. For every written candidate the log gives
the L2 figures, which never gate: maximum WSE difference (ft), maximum relative flow difference over
the comparator's flow datasets and over the true flow datasets alone (cumulative-volume datasets
excluded), and the volume-accounting gap as a percentage of the native inflow. The L2 bounds are
0.01 ft, 1e-3 relative and 0.1% of inflow.

## Dispatch

One run per head, one head at a time:

```
gh workflow run ci.yml --ref <branch> -f qualify=false -f q019_l1=true \
  -f q019_data_root=<share path> -f q019_manifest=<path on the runner> \
  -f q019_manifest_sha256=<sha256> [-f q019_tarball=<path on the runner>]
```
