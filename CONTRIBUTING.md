# Contributing

Thank you for helping. This engine is experimental, and its value depends on staying exact where it
claims to be exact.

## Ground rules

- **Refuse, don't guess.** A plan feature the engine cannot reproduce must be refused in the
  capability check, with a stable key, before any output is written. Unknown groups and
  boundary-condition types default to refusal. A feature that is reproduced but was never compared with
  HEC-RAS runs with a warning; one that a comparison showed to differ stops the plan unless its key is
  given. The table is `crates/fast-unsteady-cli/src/run_with_warning.rs`; every new key needs an entry.
- **Parity claims need evidence.** A change that affects results records the plan, the parity level
  (L1, L2 or L3), the metric, the HEC-RAS reference version and core count, and both run times. Use
  `harness/compare.py` against a reference run of official HEC-RAS on public example models.
- **Run HEC-RAS through RAS Commander.** Reference runs go through RAS Commander's APIs.
- **No model data in git.** HDF, DSS and sidecar files stay outside the repository. Use public models
  (HEC example projects, USGS/ScienceBase, FEMA BLE) for tests and evidence.
- **Intel oneMKL is used only through its documented API.**
- Code from elsewhere needs a compatible license and an entry in `THIRD_PARTY_NOTICES.md`.

## Share a comparison with HEC-RAS

Some plan features run with a warning because nobody has compared them with HEC-RAS yet, or only on a few
models. If you have run such a plan in both programs, your result helps everyone, **whether it matches or
not**. A mismatch is as useful as a match.

1. Run the plan in HEC-RAS 7.0.2 and with `fast-unsteady solve`. Use one core for HEC-RAS if you can: it
   does not repeat its own result exactly on several.
2. Compare the two results files, for example with `python harness/compare.py <hec-ras.hdf> <fast-unsteady.hdf>`,
   or with your own tools.
3. Fork this repository and open a pull request that adds one file, `comparisons/<short-name>.md`, with:
   - the feature key the warning named, and the plan's 2D equation set, time step and cell count;
   - the versions of HEC-RAS and `fast-unsteady`, the solver and the platform;
   - the largest difference in water surface (ft) and in flow (cfs, and relative to the peak), the volume
     difference, and how many cells differ by more than 0.01 ft;
   - where and when the largest differences are, and whether HEC-RAS reached its iteration limit there;
   - for a public model, where to get it. For any other model, say so and leave it out.

**Do not add model files, and do not name a client, a site or a project** unless you may publish it. The
figures alone are enough. If you would rather not open a pull request, an issue with the same points is welcome.

A maintainer checks the comparison before the feature's warning changes or goes away.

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

Open a branch in this repository, or in your fork, and a pull request against `main`. Keep each pull request to one
feature or fix, with tests. By contributing, you agree that your contribution is licensed under the
MIT License.
