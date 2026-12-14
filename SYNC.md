# Private ↔ public synchronisation

The private repository (`gpt-cmdr/ras-commander-fast-unsteady-private`) is the development source.
The public repository (`gpt-cmdr/ras-commander-fast-unsteady`) receives scrubbed release syncs, made
by the reproducible public-tree scrub. A change that lands in public first is ported back to
private at once.

| Direction | Last synced commit (source) | Landed as | Date | Contents |
|---|---|---|---|---|
| private → public | `deafd25` (0.1.1-exp release tree) | public root `c182654` (tree `3767aee`) | 2026-12-04 | public cutover, scrubbed single root commit |
| public → private | public `1b52342` (#1–#3: release workflow) | this branch (`release/port-public-1-3`) | 2026-12-05 | Windows upload handed to a Linux job; crates.io job runs on manual dispatch; `crates_packages` resume with bounded 429 retries |
| public → private | public `2dbd93e` (#4: calibration-region refusal) | private PR #9 | 2026-12-05 | `geometry.calibration_region_output`; messages fixed (public #6) |
| private → public | private `7c53b2e` (PR #11: 2D flow BC rules R1–R4) | **pending public sync** | — | Native 2D flow-hydrograph split for tiny, zero and negative flow (equal 1/N when ΣK ≤ 0; withdrawals weighted at the cell stage; per-face volume limiter; R4 line/face stage and zero-sign output). Release parity bitwise against 0.1.1-exp |
| public → private | public `122d600` (#7: `ic.restart_file` row in docs/known-gaps.md) | private PR #15 (same change, merged first) | 2026-12-05 | docs only; already in private, so the next public sync must not re-apply it |

Update this table on every sync in either direction.
