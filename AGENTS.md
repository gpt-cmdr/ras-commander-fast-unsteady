# Agent contract: ras-commander-fast-unsteady

- **Refuse, don't guess.** An unsupported plan feature must produce a refusal in `fast-unsteady-bundle::capability` (or the 2D route precheck) before any output is written. Unknown groups and boundary-condition types default to refusal. Keep [docs/known-gaps.md](docs/known-gaps.md) in step with new keys.
- **Parity claims** go through `harness/compare.py` against a reference run of official HEC-RAS on a public model. Every claim records its level (L0–L3), metric, plan, HEC-RAS reference version and core count, and both run times. Update `equivalence/evidence.json`.
- **Isolated cycling sliver cells:** Degenerate mesh micro-slivers that exhibit unphysical step-to-step wet/dry limit-cycle oscillations in native HEC-RAS (where even mathematically equivalent solver orderings shift the peak phase) are **not** behavior to mimic or tune the solver to match. Do not add solver hacks to chase isolated cycling-cell `L∞` spikes. Always report both bulk 2D physical-cell agreement (`%` of cells within `0.01 ft`, `p99.99`, and volume conservation) alongside the raw `L∞` max and outlier-cell count (`cells > 0.01 ft` / total cells) via `harness/compare.py` (`l2.metrics.wse_2d_bulk`), while keeping the strict L1/L2 gates unchanged.
- **oneMKL stays the default solver** and the parity backend. faer is opt-in. Use Intel oneMKL only through its documented API.
- **No model data in git.** HDF, DSS and sidecar files stay outside the repository.
- **Never run `Ras.exe` or `RasUnsteady.exe` directly.** Reference runs go through RAS Commander's APIs.
- **Gates:** `cargo fmt --check`; clippy `-D warnings` on the default, `faer`, `mkl-link` and `release` feature sets; the workspace tests; no FMA in the default and MKL-only binaries; `scripts/third-party-crates.py --check THIRD_PARTY_NOTICES.md`.
- CI and releases run only on CLB self-hosted runners. Feature work goes on branches with a pull request.
- **PR CI budget:** Finish the default checks in 5 minutes or less, with a target of about 2 minutes. Fix CI slowdowns in the PR that introduces them. Keep heavy fixture and oracle suites in manual or scheduled jobs or in the parity harness.
- **Release qualification:** The CI workflow runs the full Windows and Linux release-configuration checks on each push to main and supports manual qualification. Confirm both jobs are green for the release commit before creating a release tag. The tag workflow also checks the built binaries and bundles before upload.

## Documentation site

- The docs in `docs/` publish to https://rascommander.info/fastunsteady/ on every push to `main`. The build infrastructure is in `CLB-Engineering-Corporation/ras-commander-docs`. A broken `mkdocs.yml` or a missing nav page fails the live build.
- The site build adds the shared cross-product theme (product switcher, `stylesheets/clb-branding.css`) into `docs/overrides/` at publish time. Keep `theme.custom_dir: docs/overrides` and the `extra_css` entry in `mkdocs.yml`, and do not copy the shared theme into this repository.
- User-facing guidance for ras-commander users stays on the ras-commander site (https://rascommander.info/ras/native-engine/#unsteady-engine); link to it rather than duplicating it here.
