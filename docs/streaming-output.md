# Streaming 2D output

A full-output 2D run writes a value per cell or per face for every base-output row. On a long run
with a short output interval these series are far larger than the model. A 7-day run with 1-minute
output has 10,081 rows. On a mesh of about 290,000 cells and 590,000 faces, `Water Surface`,
`Face Velocity`, `Face Flow` and cumulative precipitation are about 50 GiB of `f32` values.

The solver can stage these rows while it runs. The `full` profile uses native row chunks on
large meshes. The two FIM profiles use time bands on every mesh. Both paths publish a finished
HDF5 file atomically and discard an incomplete stage if the solve fails.

## FIM profiles

```text
fast-unsteady solve Channel.p01.tmp.hdf --out map.hdf --output-profile fim-slim-full-geom
```

Use `fim-slim-full-geom` for a self-contained file. The stage copies the plan's stored geometry
and event chunks verbatim. The writer records linked inflows, preserves the plan's root
attributes (including `Projection`, `File Type`, `File Version` and `Units System`), and writes
the selected results directly into the same file. There is no intermediate full result,
external link, virtual dataset or external storage. The smaller `fim-slim` uses the same result
writer with minimal embedded geometry or the validated `--shared-geometry` link.

The recorder selects series before collecting values. It keeps `Water Surface`, `Face Flow`
(or `Face Velocity` on a mesh without flow), cumulative precipitation and excess depths, and
`Depth` wherever available. Repeat `--extra-series NAME` to keep additional datasets the plan
produces. An omitted output array takes no row buffer. Calculations used by the solver, face
flow, diagnostics and summaries still run.

1. Each kept series has one reusable band of 16 rows on the staging thread. The solver sends
   completed rows through a bounded queue. When a GPU output ring moves recording to another
   thread, the sink and the series cursors travel with it. Written warm-up rows precede the
   main rows in the same bands.
2. On a full band or the final partial band, the writer replaces dry water surfaces at or below
   the cell minimum with the exact minimum elevation and nonpositive depths with positive zero.
   Optional `--slim-quantize FT` runs before compression. It leaves dry values exact.
3. The writer splits each band into tiles up to 16,384 columns wide and uses the same shuffle
   and deflate encoder as in-memory slimming. Defaults are 16 × 16,384 and level 4. A dimension
   shorter than a tile reduces the chunk size. Otherwise edge tiles are padded to the same
   shape. Level 0 writes tiles without either filter.
4. The stage appends each small batch of encoded tiles immediately and retains only their
   offsets and sizes. It validates the final shape, filters, generation and complete row
   sequence before publication. Summaries use the same in-memory rules as before, with up to
   two rows per chunk and deflate capped at 4. The time-of-extremum row stays exact.

For a series of width `N`, the band holds at most `16 × N` binary32 values, or `64 × N` bytes.
The solver and queue hold a bounded number of individual rows. The codec uses bounded tile
scratch. Chunk indexes grow with the tile count, and time axes, boundary records and step
diagnostics still grow with the run length. The bound applies to mesh time-series values.
It does not describe total process memory.

The JSON receipt reports `fim_slim.streaming` when the writer actually streamed series.
`fim_slim` also lists kept and dropped paths, fallback meshes, geometry mode, chunk and filter
settings, dry and quantized value counts, maximum quantization error and rechunked dataset
counts. `hdf_staging.streamed_rows` counts rows across series and `row_chunks` counts tiles.
See [output profiles](output-and-ensembles.md) for staging and in-place publication.

## When native full series are streamed

The following conditions apply to the `full` profile.

- The run writes full output (not a compact profile such as `--envelope-only`) of a 2D plan with
  at least 50,000 physical cells. This is the condition under which the writer opens its staging
  file during the solve ("Streaming full output" in the repository README).
- The run uses a diffusion-wave driver that records its base rows through the shared area
  recorder. That covers the CPU fixed-step and Courant drivers, the 1D/2D lateral and direct
  couplings, and the `gpu-amg-vram` driver.
- The series is one of `Water Surface`, `Face Velocity`, `Face Flow`, `Face Water Surface`,
  `Face Shear Stress`, or the cell cumulative precipitation, infiltration, excess, percolation and
  evapotranspiration depths.
- One row of the series holds at least 50,000 values. The native storage rule
  (`floor(200000 / row bytes)` rows per chunk) then gives one row per chunk, so a row can be
  compressed on its own into the chunk the final encoder would write.
- The series is written from the first base row on.

Every other series is held in memory and written at the end, as before. That includes series
narrower than 50,000 values, cell velocity, eddy viscosity, boundary-line series, the
computation-block and DSS-block series, and all summaries. Each output decides once per series, at
its first base row. A file can therefore hold both streamed and in-memory series.

For native full output, SWE-ELM, SWE-LIA and coupled SWE keep their own rows in memory.
The 1D engines write no 2D series.

## How native full streaming works

1. **Reserving.** An area output built inside a staged solve (`fast_unsteady_h5::stage::is_active`)
   reserves one row, not every row of the run, for each series at least 50,000 values wide.
   Reserving every row would commit `O(T * N)` memory before the first row is recorded. Outside a
   staged solve, and for narrower series, every row is reserved as before.
2. **Taking the sink.** When an area output records its first base row inside a staged solve, it
   takes a sink to the staging thread (`fast_unsteady_h5::stage::Sink`). Each sink has its own
   generation number. Later rows go to the same sink, whatever thread records them.
3. **Each row.** After the row's ghost-cell corrections and velocity signs are final, the recorder
   copies the row of each streamed series into a `Row` and sends the batch to the staging thread.
   It then folds the row into the running `Maximum Value of Data Set` and
   `Minimum Value of Data Set` and clears the series. The sync channel holds one batch, so a solve
   that gets ahead of the compressor waits. At most three rows of each series are in memory: one
   being built, one queued, and one being compressed.
4. **The staging thread** deflates each row at level 1 on the codec pool and appends it to the
   sibling file `.<name>.partial-<pid>`. It records the chunk's offset under the series path and
   the sink's generation. A gap, a repeated row or a change of width marks that series as out of
   order.
5. **The results tree** names each streamed series as a dataset with its shape, native storage and
   attributes, and no values. It lists these datasets in `ResultsTree::streamed` with their path,
   generation, row count and width.
6. **Finishing.** `Stage::finish(image, streamed)` places the staged chunks under each listed
   dataset and writes the metadata, the chunk B-trees and the in-memory series after them. It then
   backpatches the superblock and renames the file into place. Before it writes anything, it checks
   every listed series. The staged rows of that path and generation must be complete and in order:
   rows `0..T`, each of the dataset's width. The dataset must be `f32`, `[T, width]`, chunked
   `[1, width]`, deflate 1 with no shuffle, and must hold no values.

The running extremes use the same operations, in the same order, as the in-memory
`iter().filter(is_finite).reduce(f32::max)`. This includes the order between signed zeros, so the
attributes have the same bits. Rows from an earlier attempt or from another output carry another
generation, so they are never placed under the dataset the results name.

## Failure behaviour

The output file appears under its name only when it is complete:

- A solve that fails after streaming rows drops the stage, which removes the staging file.
  Nothing is written at the output path.
- A streamed series that is incomplete or does not match its dataset stops the write with an
  error. Nothing is published, and the staging file is removed.
- A series listed in `streamed` that has no dataset in the results also stops the write.
- A valueless chunked dataset that no stage places is refused by the encoder (`no values to write
  and no staged chunks`), also through `write_new`. A tree with streamed series and no stage is
  refused by the CLI.
- A streamed series whose row changes width stops the solve with an error.
- An I/O error on the staging thread is returned when the file is finished.

## Native full memory

On the solve thread, a streamed series holds no values between rows, in a field of about one row.
The staging thread holds the chunk index: one entry per row and series, under 100 bytes each. At
the end it holds the B-tree nodes written from that index. That is the only part that grows with
`T`, and it is about 1/2,000 of the series for a 50,000-value row.

The h5 crate's `stream_memory` test streams three series of 50,000 values through a stage,
measuring the live heap with a counting allocator:

| Output rows `T` | Peak live heap while streaming and writing | The same series held in memory |
|---|---|---|
| 50 | 2.93 MiB | 28.6 MiB |
| 1,000 | 3.10 MiB | 572 MiB (about twice that with the tree copy) |

That is about 60 bytes per added 200,000-byte chunk. The 2D crate's `stream_tests` check that each
streamed series of an area output is empty after every row, in a field of no more than two rows.

### End to end

This check compares the engine before and after the change. It is not a parity claim against
HEC-RAS. It used the HEC-RAS example plan BaldEagleDamBrk p02: diffusion wave, one area of
87,039 cells, a 5-minute output interval and a 10 s step. The run used `--solver faer --threads 8`,
with the breach and same-mesh opt-ins, on an 8-core Windows workstation. The window was cut to
12 h with `FAST_UNSTEADY_STOP_AFTER_HOURS=12`, which gives 145 base rows. Two series were
streamed, `Water Surface` (145 x 89,879) and `Face Velocity` (145 x 177,301), 147.8 MiB of
values in all.

| Build | Peak working set | Total time | Output file |
|---|---|---|---|
| main before this change (0.4.0-exp staged writer) | 2,360.8 MiB | 123.9 s | reference |
| this change | 2,128.6 MiB | 120.3 s | byte-identical |

The peak fell by 232 MiB, about 1.6 times the streamed series: the series held in memory plus its
copy in the results tree. The saving grows with the number of output rows. At 10,081 rows, the same
two series would take about 10 GiB, or 16 GiB counting the copy. A 1-hour window gave
byte-identical files as well.

## Native full layout

- **Values and layout.** Dataset paths, `f32` type, shapes, unlimited time axis, native one-row
  chunks, deflate level 1 and attributes are those of the in-memory path. The stored chunk bytes
  are identical too.
- **Addresses differ.** Chunks are placed in the order they were streamed, ahead of the metadata.
  File hashes differ from those of a file written at the end, as they already did for the staged
  writer (0.4.0-exp). Compare files by object with `harness/tree_compare.py` or `harness/compare.py`.
  Readers that follow the chunk index, such as libhdf5 and h5py, read the same values. These files
  have not been opened in HEC-RAS or RAS Mapper as part of this check.
- The solve report's `hdf_staging` adds `streamed_series` (series streamed) and `streamed_rows`
  (rows summed over them).

## Tests

- `fast-unsteady-h5` `stage::tests::slim` compares stored chunks, decoded bits, filters and
  counters with the in-memory writer for 1, 17, 32 and 35 rows spanning multiple spatial
  chunks. The band allocation remains 262,256 floats for a 16,391-column series at both
  16 and 160 rows. A gap prevents publication.
- The CLI's `streaming_slim` tests compare a synthetic US Customary channel with full output
  and in-memory slimming, including the plan objects, extras, truncated output, warm-up rows,
  progress reporting, local staging and in-place replacement.
- `fast-unsteady-2d` `model::stream_tests` records synthetic outputs with no stage and inside a
  stage. It checks the two files bitwise: every object, every attribute, every value and every
  stored chunk. It covers 1, 2, 3 and 7 rows; the 50,000-value boundary; narrow cell series beside
  streamed face series; `Face Flow` on and off; precipitation and loss depths; NaN payloads,
  infinities, signed zeros and dry rows. It also covers failed solves, short or missing streamed
  lists, an earlier output's rows on the same paths, and a row that changes width.
- `fast-unsteady-h5` `tests/roundtrip.rs` covers staged plan chunks, linked inflow replacement,
  aborts, and staging beside a one-thread storm pool. `tests/stream_memory.rs` checks that memory
  stays flat as `T` grows.
- `fast-unsteady-results` `twod::series` checks that the row-by-row extremes fold gives the same
  bits as the whole-series reduction for every row width.
