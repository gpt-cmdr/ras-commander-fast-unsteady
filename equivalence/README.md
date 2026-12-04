# Equivalence evidence

[`evidence.json`](evidence.json) lists, per plan, how the fast-unsteady result compares with
official HEC-RAS. Each row follows the shared RAS Commander engine-status schema:

| Field | Meaning |
|---|---|
| `source` | Model collection: `HEC` (HEC-RAS example projects) or `ScienceBase` (USGS) |
| `project`, `prj`, `plan`, `geom` | Project and plan identifiers |
| `stage` | Always `unsteady` here |
| `status` | `exact` (bitwise, L1), `near` (within tolerance, L2), `partial`, `open`, `refused` |
| `detail` | What matched or differs, with numbers |
| `hec_version` | HEC-RAS reference version (one core unless stated) |
| `evidence` | Where the record is kept |
| `as_of` | Date of the newest evidence |

Status `refused` means the engine refuses the plan before writing anything; see
[docs/known-gaps.md](../docs/known-gaps.md).

**Release-build matrix.** Every row was re-run on the 0.1.0-exp release binary (oneMKL 2026.1 with
its sequential threading layer, Windows) through `fast-unsteady solve` and `harness/compare.py`, and
the fixture gates passed on the same build. Each row's `detail` ends with the release-build result.
The 0.1.1-exp release build was run through the same matrix: every result file (93, including the
faer rows) is whole-file bitwise against the 0.1.0-exp result of the same case, so every level
above holds for 0.1.1-exp unchanged.

The references are runs of official HEC-RAS 7.0.2 on public models, driven through RAS Commander.
HEC-RAS itself varies between runs: 2D results change with the number of cores, so 2D comparisons
use one core on both sides.
