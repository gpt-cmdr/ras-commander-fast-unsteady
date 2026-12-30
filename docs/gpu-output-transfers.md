# Output transfers of the GPU engines (experimental)

`--solver gpu-amg-vram` keeps a run's state on the card. This page covers how results leave it:
the summaries accumulated in device memory, and the output rows copied through page-locked buffers
while the solver goes on. Neither changes a computed value. `FAST_UNSTEADY_GPU_IO=sync` restores the
earlier blocking transfers, for comparison.

## Summaries in device memory

On a fixed step the SWE engine folds every accepted step into running extremes on the card: largest and smallest
water surface, largest iteration error, and largest and smallest face velocity, each with its time.
The rules are those of the host summaries:

- values are compared as binary32, as the result file holds them, except the iteration error, which
  is compared in binary64;
- a tie keeps the earlier step;
- the first nonzero velocity of a face only starts its record;
- the minimum velocity skips the steps the host skips.

They are copied to the host once, at the end of the run. With `--output-profile envelope-only` no
water surface or face velocity leaves the card before that. A step still returns its small report
(iteration counts, volumes, the values on the boundary lines).

The diffusion-wave engine already kept its extremes on the card. With `envelope-only` it now also
skips the state copies at output times that only fed rows nobody writes.

Eligible CPU and GPU SWE plans in US Customary units can both write
`--output-profile envelope-only`. The transfer savings apply to device-resident state.
When the host needs each step's data, the solver still writes a compact file
([What stays synchronous](#what-stays-synchronous)). SI plans require full output.

## Output rows beside the solver

At an output time the state is copied on the card into a staging buffer, and the next step is
launched at once. A second CUDA stream copies the staging buffer into one of two page-locked host
buffers. A writer thread waits for the copy, converts the row and hands the buffer back.

```
compute stream   step k | state -> staging | ready(k) | step k+1 ...
copy stream      wait ready(k) | staging -> buffer k%2 | done(k)
writer thread    wait done(k) | build row k | release buffer k%2
```

- The solver waits only when both buffers are still in use, which the receipt reports as
  `solver_wait_s`.
- The footprint is fixed: two page-locked buffers and one device staging buffer of one row each. They
  are freed when the session ends, after the copies in flight.
- Every storm of `solve-ensemble` has its own buffers, copy stream and writer. A storm's rows are
  written in order.
- A plugin built without these functions still loads, and the run uses the blocking transfers.

## What stays synchronous

| Run | Transfers |
|---|---|
| SWE, fixed step, standalone area | summaries on the card, rows beside the solver |
| SWE with storage pools, bridges, calibration regions, reference or additional outputs, overflow links, a combined warm-up, volume balance output, or linked by hydrograph files | state read back each step, as before |
| SWE on the Courant clock | state read back each step |
| Diffusion wave, fixed step, one area | rows beside the solver |
| Diffusion wave, fixed step, with infiltration, same-mesh connections, withdrawals, calibration regions, planned restart files, a velocity check, or linked by hydrograph files | state read back at each output time |
| Diffusion wave on the Courant clock, full output | The solver samples face Courants and records adaptive hydrographs. A background writer records subsequent base rows on eligible single-area plans. |
| Diffusion wave with `envelope-only`, either clock | no output rows; calibration regions, planned restart files, a velocity check and hydrograph links keep the readback |
| Diffusion wave with several areas, pools or two-mesh links | state read back each step |

A diffusion-wave flow line that withdraws water needs the state before each of its steps, as the host
limits the withdrawal. Such a plan reads the state back every step with either profile.

The Courant diffusion-wave writer starts after the initial row has attached the HDF sink.
Each queued row carries the last accepted piece’s duration, its boundary state and rainfall,
and the Courant maximum for the whole interval. The solver still reads the state for face
Courant records and interpolation. Plans with infiltration, connections, reference or additional
outputs, calibration regions, planned restart writes, a velocity check or hydrograph links
keep synchronous base rows. Missing device envelopes or copy buffers also leave rows synchronous.
Set `FAST_UNSTEADY_GPU_IO=sync` to compare both paths.

For either diffusion-wave clock, large host forcing updates and rain interpolation share the
worker pool. The GPU upload borrows stages and curve-number parameters on an unpermuted mesh.
Each session releases the static upload as soon as the device copies it. Concurrent sessions
can finish reading the same upload before its last owner frees it.

## Receipt

`engine_report.gpu_amg.vram_io` describes the transfers of the process:

| Field | Meaning |
|---|---|
| `mode` | `async`, or `sync` with `FAST_UNSTEADY_GPU_IO=sync` |
| `async_sessions` | sessions that used the page-locked buffers |
| `rows`, `row_bytes`, `row_copy_s` | rows copied beside the solver, their total bytes and their time on the copy stream |
| `solver_wait_s` | time the solver waited for a free buffer |
| `ring_pinned_bytes`, `ring_vram_bytes` | page-locked host memory and device memory of one storm's buffers |
| `blocking_reads`, `blocking_bytes`, `blocking_s` | state and summary reads the solver waited for |

## Measured

GTX 1660 Ti (6 GB, PCIe x16), i9-11900K, 2026-12-27. *Before* is commit `850b0868`. SWE runs use the
point-Jacobi preconditioner and `FAST_UNSTEADY_GPU_SWE_FUSED=1`. The blocked time is the time the
solver waited for copies to the host, added up over the storms. Single-storm times are means of one to
three runs, batches are one run each. The older build does not count its bytes: the volumes before, and
the blocked time of the diffusion-wave runs, come from builds of this change that still made those
copies.

| Plan | Storms at once | Solver blocked, s, before / after | Copied to the host, MB, before / after | Wall, s, before / after full / after `envelope-only` | Peak device MiB, before / after full |
|---|---:|---:|---:|---:|---:|
| Kalamazoo SWE-ELM, 48k cells | 1 | 7.00 / 0.004 | 31,518 / 14 | 117.9 / 109.2 / 109.4 | 188 / 194 |
| Kalamazoo SWE-ELM, 48k cells | 4 | 38.26 / 0.019 | – / 56 | 275.0 / 267.1 / 266.3 | 342 / 344 |
| MIDG02 SWE-ELM, 508k cells | 1 | 5.53 / 0.029 | 31,068 / 170 | 65.3 / 54.1 / 53.6 | 966 / 1,008 |
| MIDG02 SWE-ELM, 508k cells | 4 | 38.57 / 0.212 | – / 680 | 191.9 / 167.1 / 166.5 | 1,878 / 2,046 |
| Galveston SWE-ELM, 533k cells | 1 | 1.70 / 0.030 | 9,441 / 112 | 18.0 / 14.4 / 14.2 | 882 / 926 |
| Cummins SWE-ELM, 1.51M cells | 1 | 3.85 / 0.087 | 22,191 / 292 | 63.3 / 56.1 / 55.1 | 2,560 / 2,676 |
| Galveston diffusion wave, 533k cells, 2 h | 1 | 0.026 / 0.018 | 66 / 66 | 19.2 / 19.1 / 19.0 | 926 / 946 |
| Kalamazoo diffusion wave, Courant, 48k cells | 1 | 0.644 / 0.005 | 2,895 / 17 | 73.4 / 72.6 / 72.9 | 172 / 174 |

- Every full result file of *after* has the SHA-256 of *before*. The values of an `envelope-only` file
  equal the same datasets of the full file.
- The gain is larger than the blocked time on the large plans, because the host no longer goes through
  every cell and face after each step to keep the summaries.
- Kalamazoo with four storms gains 3 %: the card was already busy 98.6 % of the time.
- The diffusion-wave runs hardly get faster. Copies held them up for less than 1 % of the time.

## The C functions, and Mode 2

`cuda/gpu_io_stream.h` and `cuda/gpu_io_stream.cu` need only the CUDA runtime, so another engine
library can compile the one file in. The header documents each function.

| Function | Use |
|---|---|
| `gpu_pinned_alloc`, `gpu_pinned_free` | page-locked host memory |
| `gpu_envelope_update_f64_to_f32` | fold one step into running extremes, optionally with the largest depth |
| `gpu_io_ring_create`, `gpu_io_ring_wait`, `gpu_io_ring_release`, `gpu_io_ring_stats`, `gpu_io_ring_destroy` | the buffers of a run |
| `gpu_stream_snapshot_async` | start the copy of one output row and return |

Counts, kinds, null pointers and the buffer size are checked before any launch. An error is a return
code with a message in `gpu_io_last_error`; nothing throws.

Each ticket can be claimed by one waiter. A second wait on the same ticket is rejected
even while the first is waiting for the transfer. Release makes the buffer available
for another row. A snapshot must use a ring on the same GPU as the solver.

The experimental Mode 2 local time step engine (`swe_mode2_lts.cu`) uses a separate
library. Its `--physics swe-sx` CLI writes the final state and uses synchronous readback.
The asynchronous row transfers described here apply to Mode 1.
