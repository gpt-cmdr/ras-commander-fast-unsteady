# Contributing

Thank you for helping. This engine is experimental, and its value depends on staying exact where it
claims to be exact.

## Ground rules

- **Refuse, don't guess.** A plan feature the engine cannot reproduce must be refused in the
  capability check, with a stable key, before any output is written. Unknown groups and
  boundary-condition types default to refusal.
- **Parity claims need evidence.** A change that affects results records the plan, the parity level
  (L1, L2 or L3), the metric, the HEC-RAS reference version and core count, and both run times. Use
  `harness/compare.py` against a reference run of official HEC-RAS on public example models.
- **Run HEC-RAS through RAS Commander.** Reference runs go through RAS Commander's APIs.
- **No model data in git.** HDF, DSS and sidecar files stay outside the repository. Use public models
  (HEC example projects, USGS/ScienceBase, FEMA BLE) for tests and evidence.
- **Intel oneMKL is used only through its documented API.**
- Code from elsewhere needs a compatible license and an entry in `THIRD_PARTY_NOTICES.md`.

## Checks

Pull requests must pass these checks, which CI runs on GitHub-hosted runners in the public repository:

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings            # also with --features faer, mkl-link
cargo test --locked --workspace
python scripts/third-party-crates.py --check THIRD_PARTY_NOTICES.md
```

The default and MKL-only binaries must contain no fused multiply-add instructions
(`harness/check_no_fma.ps1`); the shipped binary may contain them only inside faer's kernels.

## Pull requests

Open a branch in this repository and a pull request against `main`. Keep each pull request to one
feature or fix, with tests. By contributing, you agree that your contribution is licensed under the
MIT License.
