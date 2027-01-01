# Output profiles and storm ensembles

## Choose the file you need

```text
fast-unsteady solve Project.p01.tmp.hdf --out map.hdf --output-profile fim-slim --slim-deflate-level 4
fast-unsteady solve Project.p01.tmp.hdf --out peaks.hdf --output-profile envelope-only
```

| Option | Effect |
|---|---|
| `--output-profile full` | The default. Keeps the plan and the full results tree. Required for SI Units. |
| `--output-profile fim-slim` | Streams selected mapping series with summaries and minimal or linked geometry. |
| `--output-profile fim-slim-full-geom` | Streams the same series with the complete geometry and event groups in a self-contained HDF5 file. |
| `--extra-series NAME` | Retains an additional 2D dataset produced by the plan. Repeat for multiple names. |
| `--output-profile envelope-only` | Writes peak summaries without the full time series. |
| `--slim-deflate-level 0..9` | Sets slim compression. Level 4 is the default. Level 0 writes unfiltered tiles. |
| `--slim-quantize FT` | Opt-in lossy rounding for compact output. The tolerance is in feet. The combined numerical and storage error has no L2 guarantee. The receipt reports unqualified. |
| `--shared-geometry FILE` | Links `/Geometry` from an existing HDF in `fim-slim` or envelope output. Each relative link resolves from the final containing file, including a campaign pack. The engine compares geometry with the plan before solving. Keep the target with the outputs. |
| `--mesh-cache DIR` | Caches hydraulic tables as `.fumesh`. Every lookup hashes the complete input. The HTAB checks run on hits too. |
| `--stage-dir DIR` | Builds output locally, then publishes it at the destination. A failed transfer leaves the finished file at the path printed in the error. |
| `--in-place` | Atomically replaces the working input with `full` or `fim-slim-full-geom` output. Keep a separate original. The other profiles exit 2 before writing. |

Both FIM profiles write directly to a staged file at any mesh size. Each kept mesh series uses
one 16-row band, split into chunks up to 16,384 columns wide. `Face Velocity` is the fallback
when a mesh has no `Face Flow`. Check `fim_slim.streaming`, `kept_series`, `dropped_series` and
`face_velocity_fallback_meshes` in the receipt. See [streaming output](streaming-output.md)
for the exact dry-cell rules, memory bound and publication checks.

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

## Vary boundary conditions on one plan

```text
fast-unsteady solve-ensemble Channel.p01.tmp.hdf --manifest members.json --out-dir runs --solver faer --threads 1
```

With a positional plan, `--manifest` takes one JSON object with a `members` list. For example,
these two runs change the split between two inlets. The first keeps the plan's outlet. The
second imposes a water-surface elevation at that outlet.

```json
{
  "members": [
    {"id": "q50", "flows": {"inflow_north": 250, "inflow_east": 125}},
    {"id": "q100", "flows": {"inflow_north": 380, "inflow_east": 160},
     "stages": {"outlet_south": 100.5}}
  ]
}
```

- Give 1 to 64 members. Each `id` must be unique ignoring ASCII case and contain 1 to 128
  ASCII letters, digits, underscores or hyphens. Windows device names are reserved.
- Both maps are optional. Omit a line to keep its original hydrograph or normal depth.
  Use the exact, case-sensitive BC line name. Each name must identify one active 2D line
  and occur only once per member. Unknown fields, ambiguous names and invalid values stop
  the batch before any member writes a result.
- `flows` gives absolute, nonnegative discharge for Flow Hydrograph lines, including internal
  inflows on plans admitted for them. The energy slope and face or cell mapping stay in effect.
- `stages` gives water-surface elevation on external outlets. It replaces Normal Depth with
  a Stage Hydrograph with Use Initial Stage enabled. On an existing Stage Hydrograph the
  plan's Use Initial Stage setting stays in effect.
- Use the plan's units (cfs and ft, or m³/s and m). Values round to the same float32
  ordinates as plan hydrographs. They apply from time zero, including the plan's normal
  initialization and warm-up rules. The solver and its usual admission checks still apply.
- Use a standalone 2D plan. The ensemble shares the plan and geometry across CPU or GPU
  workers. Omit `--bundles`, `--rain-scales` and `--correct-bc-node-index` (the correction
  requires a private copy of the plan). Without a positional plan, `--manifest` still takes
  a list of plan paths or `{"storms":[{"plan":"Channel.p01.tmp.hdf","rain_scale":2}]}`
  with paths relative to the manifest.

Outputs keep the input order and zero-based names `storm-0.hdf`, `storm-1.hdf`, and so on.
Match the member in `solve_ensemble.per_storm[].member` to each receipt's `provenance.member`.
Full results keep the original plan as their input template. The `Fast Unsteady Provenance`
attribute of `Results/Unsteady` records the member and its overrides. For a campaign pack,
keep the summary with the pack to associate rows with member IDs and overrides.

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
