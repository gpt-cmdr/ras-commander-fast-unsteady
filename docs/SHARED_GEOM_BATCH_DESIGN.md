# Sharing geometry across resident SWE storms

## Decision

Keep independent solves and the existing immutable buffer pool. The prototype batches only the face midpoint operation. Its results bound the opportunity for that kernel under ideal alignment. A pressure solve, a wetting decision or an accepted step never depends on another storm. No production batch mode or new public interface is enabled.

## Memory on one device

Let S be the sum of the byte counts passed to the SWE static upload helper for one mesh. D is the largest sampled count of mutable allocations plus solver workspace for one session. These are logical allocation counts that exclude CUDA contexts, allocator costs and host buffers. Some solver buffers can also be pooled. The process-level pool reports resident and saved bytes independently at run time.

| Plan | S, bytes | Sampled D, bytes | 4 copies to 1, bytes saved | 8 copies to 1, bytes saved |
|---|---:|---:|---:|---:|
| MIDG02 | 565,876,839 | 299,398,095 | 1,697,630,517 | 3,961,137,873 |
| Cummins | 1,723,185,737 | 964,773,167 | 5,169,557,211 | 12,062,300,159 |
| Kalamazoo | 53,817,176 | 45,964,199 | 161,451,528 | 376,720,232 |
| Galveston | 440,584,005 | 342,728,918 | 1,321,752,015 | 3,084,088,035 |

Private meshes require B × S + ΣDᵢ. One shared mesh requires S + ΣDᵢ. The exact difference for identical static uploads is (B − 1) × S. With the pool already sharing those arrays, lockstep saves **zero additional mesh allocation bytes**. The scheduler must still admit a batch against the free device memory, with headroom for context, outputs and possible AMG fallback. These counts do not establish that eight complete sessions fit. The microbenchmark allocates just 80 × B × F bytes of synthetic state and two outputs, plus a four-byte comparison counter, beside the mesh session.

## Logical reads in a step

For each sampled step, sum over all sweeps. Let F be processed midpoint faces, E perimeter faces among F, N selected nodes and K the total length of their fit stencils. Count data operands in the two indicated kernels. Mask checks, launch metadata, indices of compact lists, stores, tracing and the separate pressure system are excluded. These counts describe logical accesses, independent of cache hits and transaction widths.

- `k_midpoints` reads 92F geometry bytes. Each face needs two binary64 normal components, a four-byte side, six four-byte face IDs and six binary64 coefficients. It reads 64F − 8E storm bytes for seven velocities and the interior area, and writes 32F bytes.
- `k_node_fit` reads 8N + 24K geometry bytes and 32K storm bytes if both components read each term separately. With reuse of the face ID and both velocities across components this becomes 8N + 20K geometry bytes and 16K storm bytes. It writes 16N bytes.

Medians for the two kernels combined, measured on the modified engine at B=1 with separate instrumentation. Sampling includes the first accepted step and every fifth step thereafter for the larger grids, every fiftieth for Kalamazoo including warm-up. The reuse columns count the same fit twice only for its two distinct weights.

| Plan | Samples | Geometry bytes/step | State bytes/step | Geometry with reuse | State with reuse |
|---|---:|---:|---:|---:|---:|
| MIDG02 | 216 | 162,969,794 | 144,532,324 | 153,924,636 | 108,351,692 |
| Cummins | 60 | 894,524,128 | 794,441,008 | 844,864,000 | 595,800,496 |
| Kalamazoo | 234 | 17,172,996 | 15,172,296 | 16,223,916 | 11,375,976 |
| Galveston | 72 | 159,127,780 | 141,304,824 | 150,295,192 | 105,974,472 |

## Midpoint experiment

On an NVIDIA A10, one thread per face loads the static stencil once, then loops over storm-major arrays. The reference launches `k_midpoints` once per storm on the same stream. The prototype preserves the reverse three-term dot product and the boundary and wet-area branches. It uses the four real meshes, deterministic distinct velocity vectors and a mixture of zero and positive areas. It checks all four binary64 results per face per storm for finiteness and equality of bits before timing. All 282,564,204 comparisons passed. These are synthetic kernel checks. Whole-storm comparisons use the independent solver.

One warm-up pair precedes eleven alternating pairs of CUDA-event measurements. Each measurement averages eight evaluations of the batch. The speedup is the ratio of median times. Saved reads are per full midpoint pass versus B separate launches. The last column gives the B=4 midpoint share p of baseline profiled GPU kernel time and a projection 1 / (1 − p + p / speedup) applying the isolated speedup with every other activity fixed. This ignores staging, synchronization, skipped faces and occupancy changes. It is not a wall-time measurement.

| Plan | B | Separate ms | Lockstep ms | Kernel ratio | Geometry bytes saved | B=4 share / GPU projection |
|---|---:|---:|---:|---:|---:|---:|
| MIDG02 | 1 | 0.3834 | 0.3835 | 1.000× | 0 | — |
| MIDG02 | 4 | 1.5330 | 0.9768 | 1.569× | 305,756,940 | 2.24% / 1.0082× |
| MIDG02 | 8 | 3.0674 | 1.8897 | 1.623× | 713,432,860 | — |
| Cummins | 1 | 1.0536 | 1.0523 | 1.001× | 0 | — |
| Cummins | 4 | 4.2118 | 2.6348 | 1.599× | 856,637,208 | 2.84% / 1.0108× |
| Cummins | 8 | 8.4289 | 5.0934 | 1.655× | 1,998,820,152 | — |
| Kalamazoo | 1 | 0.0429 | 0.0430 | 0.997× | 0 | — |
| Kalamazoo | 4 | 0.1709 | 0.1187 | 1.440× | 32,743,260 | 1.59% / 1.0049× |
| Kalamazoo | 8 | 0.3420 | 0.2290 | 1.494× | 76,400,940 | — |
| Galveston | 1 | 0.3792 | 0.3796 | 0.999× | 0 | — |
| Galveston | 4 | 1.5136 | 0.9448 | 1.602× | 304,626,444 | 2.89% / 1.0110× |
| Galveston | 8 | 3.0301 | 1.7966 | 1.687× | 710,795,036 | — |

## Integration and correctness checks

1. Group ready sessions by device, exact immutable geometry identity, operation and layout. Require the same full-grid extent for the first version. Exclude mutable cut tables from shared storage. Use the current single-session path for partial grids, incompatible layouts or insufficient ready sessions.
2. Record an event on each producer stream. A batch stream waits on those events and receives per-session pointers for velocities, areas and destinations. Use B=4 only after measuring the cost of this exchange. Record a completion event for the consumers. Keep the pool references and all session buffers alive through completion, including cancellation and error paths.
3. Do not advance time to form a batch. Preserve each session's Courant steps, warm-up state, halo, sweep limits, Newton decisions, CG sums, residual tests, error reporting and output clock. A storm that departs the group continues independently. Keep the existing warm-up fork restricted to identical prefixes.
4. For a future partial-grid experiment the exact midpoint saving in bytes is 92 × (Σ |Fᵢ| − |∪ Fᵢ|) per group before mask and index costs. A skipped momentum face can still be needed by the tangent fit. Reject a union batch when list construction and divergence erase its gain.
5. Before enabling any whole-solver dispatch, compare mixed storms with independent runs for identical accepted states, outputs, step and iteration counts and strict L2 against HEC-RAS 7.0.2. Measure end-to-end time and peak memory with realistic arrivals and exits. The current experiment alone does not justify enabling it.

## Reproduction

Use a disposable copy of `crates/fast-unsteady-gpu-dw-cuda/cuda`. Copy [the experiment](harness/swe_geometry.cuh) there as `geometry.cuh`. In that copy of `swe_vram_engine.cu` include `geometry.cuh` immediately after `k_midpoints`, before `fan_average`, and insert `measure_geometry(h->m, h->stream)` immediately before the assignment `*out = h` in the create function. Compile and link a separate plugin using CUDA 12.8, `-O3 -std=c++17 -arch=sm_86 -fmad=false -Xcompiler -ffp-contract=off` for the SWE translation unit. Load the plugin with `FAST_UNSTEADY_GPU_AMG_LIB` for one full-output SWE solve per mesh in a separate process. The test exits after printing `GEOM,faces,B,rep,doubles_compared,mismatches,separate_ms,lockstep_ms,speedup` on standard error. Never use the benchmark plugin for a simulation.
