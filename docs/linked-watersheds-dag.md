# Linked watersheds (`solve-dag`)

Large watersheds are often split into several HEC-RAS models, where the outlet flow of one model
is the inflow of the next. HEC-RAS links them through DSS files: the upstream run writes the flow
of its outlet line, and the preprocessor of the downstream plan reads it back into the flow table
of an inflow line.

`fast-unsteady solve-dag` solves such a set of 2D plans in one process. The upstream flows reach
the downstream solve in memory: it takes no DSS file and no plan is edited. It is opt-in and
experimental.

```bash
fast-unsteady solve-dag --graph basin.toml --out-dir results --dag-mode stream --solver faer
```

Each result is written to `<out-dir>/<node>/<storm>.hdf`. The downstream plans must already be
preprocessed (a `.p##.tmp.hdf` with its `.b##` and `.x##`), with a flow hydrograph on the inflow
line. The values of that table are not used.

## The graph file

TOML, or JSON with the same fields when the file name ends in `.json`. Paths are relative to the
graph file. Unknown fields are errors.

```toml
[nodes.upper]
plan = "upper/Upper.p01.tmp.hdf"

[nodes.side]
plan = "side/Side.p01.tmp.hdf"

[nodes.lower]
plan = "lower/Lower.p01.tmp.hdf"
allow = ["geometry.2d_infiltration.courant"]

[[edges]]
from = "upper"
line = "Outflow"
to = "lower"
to_line = "Inflow"
aggregate = "sum"

[[edges]]
from = "side"
line = "Creek_Gage"
from_kind = "reference"
to = "lower"
to_line = "Inflow"
aggregate = "sum"
scale = 0.5
time_shift_seconds = 1800
```

The same graph in JSON has the form `{"nodes": {"upper": {"plan": "..."}}, "edges": [{...}]}`.

| Node field | Meaning |
|---|---|
| `plan` | The plan HDF. |
| `plans` | A table of storm name to plan HDF, for storms that have their own plan. A storm without an entry uses `plan`. The plans of one node must have identical geometry. |
| `x` | The `--x` value of the node's solves. |
| `allow` | `--allow-unqualified-feature` keys for this node only. |

| Edge field | Meaning |
|---|---|
| `from`, `line` | The upstream node and the line its flow is taken from. |
| `from_kind` | `bc` (the default) for a boundary-condition line, `reference` for a reference line. |
| `to`, `to_line` | The downstream node and its inflow line, which must be a flow hydrograph. |
| `from_area`, `to_area` | The 2D flow area. Needed only when lines of several areas share the name. |
| `scale` | Multiplies the flow. Default 1. |
| `time_shift_seconds` | Added to the upstream times. Default 0. Where the shift uncovers part of the downstream window, the first or last flow is held. |
| `transfer` | `exact_f32_dss` (the default) or `f64_native`; see [Transfer modes](#transfer-modes). |
| `aggregate` | `"sum"`. Required on every edge when several edges feed one inflow line. |

**Sign.** Flow is taken with the sign the upstream result file has. The flow of an outlet line is
positive when water leaves the upstream model, so a normal link needs no `scale`. A reference
line is positive in the direction HEC-RAS gives the line; use `scale = -1` when it points
upstream.

**Fan-in.** Several edges may feed one inflow line, as at a confluence of sub-basins. Their
scaled flows are added in float64, in the order of the graph file, and the sum is rounded once.
Without `aggregate = "sum"` on each of them the graph is refused, so a line that is named twice by
mistake is not summed.

**Multipliers.** The flow multiplier and minimum flow the downstream plan sets on its own DSS
link (in the `.u##` file) are not read. Use `scale` for a multiplier. A minimum flow has no
equivalent.

## Checks before the first solve

The whole graph is checked before anything is solved or written. `--check` stops after the checks
and prints the solves and links it would run. A graph that is understood but not supported exits
3 with a `refusals` list, each with a key, a sentence, and the edges concerned:

| Key | Reason |
|---|---|
| `dag.cycle_unsupported` | Nodes feed each other. `edges` holds the edges of the cycle in order. |
| `dag.unknown_node` | An edge names a node that is not in the graph. |
| `dag.unknown_outflow_line`, `dag.unknown_inflow_line` | The plan has no such line, or the inflow line is not a flow hydrograph. The text lists the lines the plan has. |
| `dag.ambiguous_line` | Several 2D areas have a line of that name. |
| `dag.duplicate_target` | Several edges feed one line without `aggregate = "sum"`. |
| `dag.mixed_transfer` | Edges that feed one line ask for different transfer modes. |
| `dag.interval_mismatch` | The hydrographs that feed one line are not on one time grid. |
| `dag.window_not_covered` | The upstream run does not cover the downstream simulation window. |
| `dag.node_not_2d` | The plan has 1D cross sections. |

### Cycles

Two models that feed each other need to be solved together, step by step. `solve-dag` does not
do that, and refuses the graph:

```text
fast-unsteady: dag.cycle_unsupported: the graph has a cycle: east (Out) -> west (In),
west (Out) -> east (In). Each of these models needs the flow of another at the same time, ...
```

To run such a pair, merge the two models, or drop the weaker of the two links from the graph and
supply that flow as an ordinary table.

## Running order

| `--dag-mode` | A solve starts when | Shortest turnaround |
|---|---|---|
| `wave` (default) | the hydrographs it takes are complete | the slowest path through the graph |
| `stream` | the first row of each hydrograph exists | near the slowest single solve |
| `sequential` | the solve before it has ended | the sum of all solves |

- **`wave`** runs independent branches and storms at the same time. A downstream solve starts when
  the upstream results are computed, before the upstream result file is written.
- **`stream`** also overlaps a solve with the ones upstream of it. Each hydrograph row is handed
  on when it is recorded, and a downstream solve that needs a later row waits for it. A model that
  is slower than the one upstream of it never waits after its start.
- The results are the same bits in every mode: when a row arrives has no effect on what is
  computed from it.

A streaming upstream solve never waits for its readers. Its hydrograph is kept whole, which costs a
few kilobytes, so a full device or job limit cannot block the graph.

`--jobs N` limits the solves that run at once. The default is the number of CPUs divided by
`--threads`; with `--solver gpu-amg-vram`, where device memory is the limit, it is every solve.
Overlapping solves share the machine. On a machine with no idle cores, or on one GPU, `stream`
gains little over `wave`.

`--cpu-workers W` replaces `--jobs` for CPU solvers: at most W solves run at once, each with its own
`--cpu-threads-per-worker T` threads, bound to cores by `--cpu-pin auto|ccd|none` as in
`solve-ensemble`. The factorizations of different solves then share no thread pool.
The results are the bits of a sequential graph. That holds for any T from 2 up; faer with one thread
adds in another order, in every mode, so T = 1 matches a sequential graph with one thread.

On an 8-core node, one hour of three linked basins (1.3 million cells together) with four storms took
84 s with `--cpu-workers 4 --cpu-threads-per-worker 2`, 100 s with the best `--jobs` setting tried and
160 s in sequence. Pinning made no difference there; the node has a single L3 cache.

When a solve fails, the solves downstream of it do not run, or stop without writing a result.
Other branches go on. The exit code is 0 when every solve exits 0 or 4, else 1.

## Several storms

List the storms in the graph, or give `--rain-scales X1,X2,...`:

```toml
[[storms]]
name = "aep10"
rain_scale = 0.8

[[storms]]
name = "aep01"
rain_scale = 1.4
```

Every node is solved once per storm, and each storm's flows stay within that storm. The storms of
a node share one read of its plan, as in [`solve-ensemble`](gpu-dw-vram.md#several-storms-at-once-solve-ensemble).
With `--solver gpu-amg-vram` they also share the static device arrays, a solve that does not fit in
free device memory waits, and `--gpu-devices` spreads solves over several cards:

```bash
fast-unsteady solve-dag --graph basin.toml --out-dir results --dag-mode stream \
  --rain-scales 0.8,1.0,1.2,1.4 --solver gpu-amg-vram \
  --allow-unqualified-feature solver.gpu_dw_vram
```

One command runs at most 256 solves (nodes times storms).

## Transfer modes

**`exact_f32_dss`** gives the downstream `Results` that a solve of the same plan gives when its
flow table holds the upstream flows: every dataset and attribute, bit for bit. The flows are the
float32 values of the upstream `DSS Hydrograph Output` block at the upstream hydrograph interval,
and the times are float32 days, as HEC-RAS stores them for a table read from DSS. Before a
downstream `wave` solve starts, the rows handed on are compared bit for bit with the upstream
results; a `stream` run makes the same comparison when the upstream solve ends, and a difference
fails the run. The `Event Conditions` of the downstream result file record the flows that were
used, not the table of the plan.

**`f64_native`** adds, shifts and interpolates in float64. The upstream flows are the same float32
result values. No plan file reproduces this mode exactly, so it has no bitwise baseline.

The guarantee is about this engine: `solve-dag` against the same plans run one by one through
files. How closely each model follows HEC-RAS is stated per route in
[known gaps](known-gaps.md). A linked run has not been compared with a HEC-RAS run linked through
DSS.

## Limits

- 2D-only plans. A link carries flow, not stage: the downstream water level does not act on the
  upstream model.
- The upstream hydrograph must start no later and end no earlier than the downstream window.
- Taking the flow of a reference line requires the reference output of the upstream solve, as
  `FAST_UNSTEADY_WRITE_REFERENCE_OUTPUT=1` does. The other results are unchanged.
- The transfer writes and reads no DSS file. A plan with `Write DSS File = T` still gets its own
  [project DSS file](dss-output.md) in `--out-dir`. Two nodes that name one file share it, and two
  nodes with the same Plan ShortID as well write the same records, so the later one stays.

## Validation

Each graph was compared with the same plans run one after another through files: `solve`, then a
separate script that reads the outlet flow from the result file and writes it into a copy of the
next plan, then `solve` again. The comparison covers the values, types, shapes and attributes of
every object under `Results` and `Event Conditions`. No object differed in any run below, and no
water surface differed in any bit.

| Graph | Solver | Mode | Through files or one at a time | `solve-dag` |
|---|---|---|---:|---:|
| Three models in a row: 413,150, 622,548 and 292,677 cells | `faer`, 4 threads each | `wave` | 1,204 s | 1,199 s |
| same | same | `stream` | 1,204 s | **727 s** |
| same | `gpu-amg-vram`, one Quadro P2200 | `wave` | 454 s | 441 s |
| same | same | `stream` | 454 s | **361 s** |
| Two models in a row, 12,926 cells each | `faer` | `wave` | 48.3 s | 47.8 s |
| same | same | `stream` | 48.3 s | **31.9 s** |
| Two models into one inflow line, 12,926 cells each | `faer` | `wave` | 73.5 s | **50.9 s** |
| same | same | `stream` | 73.5 s | **33.6 s** |

One run per entry; the CPU runs had 8 CPUs and the GPU runs 4. The three-model chain is a rain-on-grid
watershed over its first 3 hours with six times the design rain, so that a flood wave (1,130 cfs)
crosses the first link in a short run; the small graphs ran for 24 hours. The 12,926-cell times
through files are those of `--dag-mode sequential`.

- In a plain chain `wave` has nothing to run side by side and saves only file handling. Its gain
  is on branches and storms.
- `stream` cut the three-model chain by 40 % on the CPU and 20 % on the GPU, where the three
  solves share one card and each runs slower.
- The two small graphs were also compared with `--solver mkl` in all three modes, with the same
  outcome.
- Four storms with different inflows (peaks at the link of 117, 119, 491 and 883 cfs) went through
  the two-model chain at once in `wave` and `stream`; each matched its own chain through files.
- The GPU chain needed a limit of 1,000 iterations, now the default. With the earlier default of 100
  the second model stopped without converging, in `solve` as in `solve-dag`.
- A GPU result is compared with a run on the same card. Different cards need not give the same
  bits.

Automated tests cover chains of two and three plans, fan-in, two and four storms, a reference
line, diffusion wave and SWE-ELM on fixed and Courant steps, cycles, wrong lines and windows, and
a failing branch (`crates/fast-unsteady-cli/tests/solve_dag.rs`).
