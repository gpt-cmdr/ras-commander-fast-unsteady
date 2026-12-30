# Output profiles and storm ensembles

## Choose the file you need

```text
fast-unsteady solve Project.p01.tmp.hdf --out map.hdf --output-profile fim-slim --slim-deflate-level 4
fast-unsteady solve Project.p01.tmp.hdf --out peaks.hdf --output-profile envelope-only
```

| Option | Effect |
|---|---|
| `--output-profile full` | The default. Keeps the plan and the full results tree. Required for SI Units and `--in-place`. |
| `--output-profile fim-slim` | Writes selected mapping series, summaries and minimal geometry. Use `fim-slim-full-geom` to keep the full geometry and event groups. |
| `--output-profile envelope-only` | Writes peak summaries without the full time series. |
| `--slim-deflate-level 0..9` | Chooses the compression level for slim output. |
| `--slim-quantize FT` | Opt-in lossy rounding for compact output. The tolerance is in feet. The combined numerical and storage error has no L2 guarantee. The receipt reports unqualified. |
| `--shared-geometry FILE` | Links `/Geometry` from an existing HDF in slim or envelope output. Each relative link resolves from the final containing file, including a campaign pack. The engine compares geometry with the plan before solving. Keep the target with the outputs. |
| `--mesh-cache DIR` | Caches hydraulic tables as `.fumesh`. Every lookup hashes the complete input. The HTAB checks run on hits too. |
| `--stage-dir DIR` | Builds output locally, then publishes it at the destination. A failed transfer leaves the finished file at the path printed in the error. |
| `--in-place` | Replaces the input with a full result. An incompatible profile exits 2 before writing. Keep a separate original when you need one. |

Compact output and packs require standalone 2D plans in US Customary units. An SI compact
request exits 2. `--correct-si-swe-gravity` opts into corrected gravity for SI SWE runs.
Their comparison scope is described in [SI units](si-units.md).

Keep plan files unchanged until all solves and writers finish. Network inputs use owned bytes.
Local mappings are checked for file identity, length and modification time. Set
`FAST_UNSTEADY_MMAP=0` to read into memory if a local plan may be truncated by another process.

## Run several storms

```text
fast-unsteady solve-ensemble Project.p01.tmp.hdf --rain-scales 0.5,1,2 --out-dir storms --cpu-workers 2 --campaign-pack peaks.h5 --output-profile full --events ndjson
```

A `--campaign-pack FILE` collects the peak fields for successful storms. With no explicit
profile it selects envelope-only and writes just the pack. Request `full` or `fim-slim` for
individual files as well. A partial success keeps the successful rows at their original storm
indices, reports failed storms and exits 1. `--cpu-workers N` needs no separate writer setting.
The pack is written again after every storm that adds to it, so a campaign that ends early, by a
crash or a full disk, leaves the peaks of the storms finished so far. `--campaign-checkpoint N`
writes it after every N storms instead, and `0` only at the end; each write replaces the file as a
whole.
`--writer-threads N` selects 1–16 background encoders. Their queue limits retained bytes
and job count, admitting one oversized job in isolation.

A pack says by itself whether its rows reproduce HEC-RAS. `Campaign/Storms/Corrections` holds
the [native-defect corrections](native-defects.md) each storm applied and
`Campaign/Storms/Unqualified Features Used` the unqualified features it used, one text per
storm, separated by `; ` as in a result file. Empty text means none. A pack from version 0.6.0
has neither dataset, so it does not show whether its storms were corrected.

Use `--bundles FILE1,FILE2` or `--manifest FILE.json` for different plans on an identical mesh.
A shared, byte-checked initial warm-up is enabled on eligible runs. `--no-warmup-fork` disables
reuse. Storm clustering defaults on for GPU-resident solves and off on CPU. Override with
`--cluster-storms` or `--no-cluster-storms`. Groups follow rain intensity and device capacity.

Bundle and manifest runs print individual solve receipts and a final summary. For one plan
and several scales, the default output is the summary. `--events ndjson` emits one JSON document
per line. A provisional `staged` event reports local bytes. Use each final receipt and its exit
code to confirm delivery. Exit 4 indicates computed output with named omissions.

## Times and work in a receipt

`total_s` is the wall time of the solve from the start of the process, or of the storm in an
ensemble. `timing` splits it into `geometry_read_s`, `model_build_s`, `session_s`, `loop_s`,
`teardown_s` and the times around the engine, with the rest in `other_s`, and counts the time
steps. On a 2D plan `engine_report.work` counts the analyses, factorizations and solves of the
direct solver. A staged solve ends when a row of results can no longer be written, for example on a
full disk, and does not run on to the end of the plan.

## Research physics

`--physics swe-sx` requires `--allow-unqualified-feature physics.swe_sx`, an input with saved
initial conditions and output times, and a new `--out` path. It writes experimental final-state
output. It cannot replace a native reference run. CPU LTS is the default for this mode.
A plan with rain needs that rain in the file: `Cell Cumulative Excess Depth`, or
`Cell Cumulative Precipitation Depth` on a plan without infiltration and evapotranspiration.
Otherwise the run is refused before anything is written. The receipt says what was used
(`rain_forcing`).

`--physics ras2025-explicit` requires `--allow-unqualified-feature physics.ras2025_explicit`, a
prepared HEC-RAS 2025 file and a new `--out` path. It writes every output row. See
[HEC-RAS 2025 explicit scheme](ras2025-explicit.md).
