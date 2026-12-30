# Agent contract: ras-commander-fast-unsteady

- **Refuse, don't guess.** An unsupported plan feature must produce a refusal in `fast-unsteady-bundle::capability` (or the 2D route precheck) before any output is written. Unknown groups and boundary-condition types default to refusal. Keep [docs/known-gaps.md](docs/known-gaps.md) in step with new keys.
- **Parity claims** go through `harness/compare.py` against a reference run of official HEC-RAS on a public model. Every claim records its level (L0–L3), metric, plan, HEC-RAS reference version and core count, and both run times. Update `equivalence/evidence.json`.
- **Isolated cycling sliver cells:** Degenerate mesh micro-slivers that exhibit unphysical step-to-step wet/dry limit-cycle oscillations in native HEC-RAS (where even mathematically equivalent solver orderings shift the peak phase) are **not** behavior to mimic or tune the solver to match. Do not add solver hacks to chase isolated cycling-cell `L∞` spikes. Always report both bulk 2D physical-cell agreement (`%` of cells within `0.01 ft`, `p99.99`, and volume conservation) alongside the raw `L∞` max and outlier-cell count (`cells > 0.01 ft` / total cells) via `harness/compare.py` (`l2.metrics.wse_2d_bulk`), while keeping the strict L1/L2 gates unchanged.
- **Aliased crest limit cycles:** The same rule covers a storage-connection crest segment whose tail cell holds less water than one step's crest flow. HEC-RAS 7.0.2 and the engine both flip it between filling and draining every step, as on BaldEagleDamBrk p01 Dam segment 18 (cell 83699) from 19.15 h. Its phase comes from round-off at the onset. An output interval that is a whole even number of steps then samples one phase only. The 1-minute HEC-RAS rows report about 482 ac-ft of flow back into the pool, and the pool's own balance does not show it. The engine's rows show the opposite phase. Grade the pool balance on output at every step, not on the sampled rows. Do not damp the cycle or shift its phase to match the HEC-RAS rows ([p01](docs/2d-breach.md#baldeagledambrk-p01)).
- **Command-line flags and native defects** follow the [policy below](#command-line-flags-and-native-defects). In short: fix engine bugs without a flag, reproduce unfixed HEC-RAS defects by default, and correct each one only behind its own `--correct-*` flag.
- **oneMKL is the parity backend** and the default direct solver, except on the standalone 2D diffusion wave, where faer is the default when it is built in (L2, several times faster at the solve). `--solver mkl` selects oneMKL there. Standalone CPU SWE-ELM defaults to certified Jacobi-PCG. Explicit mkl and faer requests run the selected direct solver. Use Intel oneMKL only through its documented API.
- **Proved kernels:** `crates/fast-unsteady-gpu-dw-cuda/cuda/cert_enclosure.h`, `cuda/mode2_proved/` and `crates/fast-unsteady-swe-mode2/src/proved.rs` are hand copies of kernels proved with Rattle, rounding included. Do not reorder, fuse or "simplify" their arithmetic. Change the proved crate first, then every copy and `mode2_proved/SHA256SUMS`. Unit tests compare the headers with that file and the bits of `proved.rs` with the headers (`cuda/test_proved_copies.cpp`). When one fails, undo the edit or start at the proved crate. Never just update the number. Say "copied from a proved kernel and tested against it", never "the solver is proved". Which run uses which kernel: [crate README](crates/fast-unsteady-swe-mode2/README.md#proved-arithmetic).
- **No model data in git.** HDF, DSS and sidecar files stay outside the repository.
- **Never run `Ras.exe` or `RasUnsteady.exe` directly.** Reference runs go through RAS Commander's APIs.
- **Gates:** `cargo fmt --check`; clippy `-D warnings` on the default, `faer`, `mkl-link` and `release` feature sets; the workspace tests; no FMA in the default and MKL-only binaries; `scripts/third-party-crates.py --check THIRD_PARTY_NOTICES.md`.
- CI and release jobs use GitHub-hosted runners. The Windows CUDA plugin builds on manual dispatch. Run device and model qualification separately. Feature work goes on branches with a pull request.
- **PR CI budget:** Finish the default checks in 5 minutes or less, with a target of about 2 minutes. Fix CI slowdowns in the PR that introduces them. Keep heavy fixture and oracle suites in manual or scheduled jobs or in the parity harness.
- **Release qualification:** The CI workflow runs the full Windows and Linux release-configuration checks on each push to main and supports manual qualification. Confirm both jobs are green for the release commit before creating a release tag. The tag workflow also checks the built binaries and bundles before upload.

## Command-line flags and native defects

1. **A bug of the engine alone is fixed for every run.** Never put the fix, or the old behaviour, behind a flag.
2. **A native HEC-RAS defect that HEC has not fixed** gets the next `ND-n` id in [docs/native-defects.md](docs/native-defects.md):
   - The default reproduces HEC-RAS bit for bit. It warns where the defect matters to a user, for example at a volume error of 0.1 % or more.
   - The correction is opt-in through one flag for that defect alone, `--correct-<defect>`, off by default. No other flag, opt-in key, environment variable or solver choice turns it on.
   - A run that applies it says so in the solve report (`corrections`), in a batch summary and in the `Results/Unsteady` attribute `Fast Unsteady Corrections`.
   - A route that does not have the correction refuses the flag with `correction.<defect>` (exit 3) before anything is written. It never ignores the flag.
   - The table row and the evidence, with numbers from a comparison with HEC-RAS, are part of the same pull request.
3. **When HEC fixes a defect** in a supported release, the engine follows the fix under the rule set of that release. Older rule sets keep the native behaviour.
4. **Every other flag and key:**
   - No default departs from HEC-RAS without a record of it. A setting that can change results is recorded in the receipt.
   - Names say what they do, and no two are easily confused. A flag that is replaced stays accepted as an alias.
   - Every `--allow-unqualified-feature` key has an entry in `run_with_warning.rs` and in [docs/known-gaps.md](docs/known-gaps.md).
   - Every flag and key is in `--help`. Tell the maintainers of the RAS Commander wrapper (`RasFastUnsteady`) about a new one.

The tests in `crates/fast-unsteady-cli/src/flag_policy.rs` check the parts of this that can be checked, and read the flags and defects from the sources. Do not weaken them to land a change.

## Documentation site

- The docs in `docs/` publish to https://rascommander.info/fastunsteady/ on every push to `main`. The build infrastructure is in `CLB-Engineering-Corporation/ras-commander-docs`. A broken `mkdocs.yml` or a missing nav page fails the live build.
- The site build adds the shared cross-product theme (product switcher, `stylesheets/clb-branding.css`) into `docs/overrides/` at publish time. Keep `theme.custom_dir: docs/overrides` and the `extra_css` entry in `mkdocs.yml`, and do not copy the shared theme into this repository.
- User-facing guidance for ras-commander users stays on the ras-commander site (https://rascommander.info/ras/native-engine/#unsteady-engine); link to it rather than duplicating it here.
