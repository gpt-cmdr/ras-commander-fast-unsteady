# Shared warm-up of an ensemble (`--warmup-fork`)

Eligible fixed-step SWE-ELM storms in one `solve-ensemble` run share the initial-condition
warm-up by default. This includes storms supplied with `--bundles` or `--manifest`. Use
`--no-warmup-fork` to run each warm-up independently. `--warmup-fork` requests sharing explicitly.

```sh
fast-unsteady solve-ensemble --bundles a.p01.tmp.hdf,b.p01.tmp.hdf --out-dir storms \
  --solver faer --ensemble-mode sequential --threads 2
```

## When storms share a warm-up

An eligible warm-up holds each boundary at its value at model start and takes no rain.
Two storms with different later hydrographs can therefore use the same initial state.

- The ensemble checks the `Geometry` groups of the plans. Different filenames are fine.
- Each storm records the plan and event settings, initial boundary conditions, solver settings,
  step and iteration controls, transition step and starting state. The digest finds a candidate.
  The complete records must match byte for byte before a storm can adopt its state.
- The CPU snapshot must have completed exactly the requested number of steps and pass its
  checksum check. A failed build leaves no reusable snapshot.
- A GPU build with `--solver gpu-amg-vram --allow-unqualified-feature solver.gpu_swe` can share
  a prefix of at least one step. Each storm replays the last warm-up step for its own boundary
  samples and iteration report. If the first storm fails while warming up or exporting its state,
  it reports that error and the remaining storms run their own warm-ups.

Courant stepping, SA/2D connections, bridges, calibration regions, a prior water surface,
reference-location output and saved warm-up rows can prevent sharing. So can faer settings
that depend on previous factorizations, including factor reuse and `FAST_UNSTEADY_FAER_STRIP_DIAG`.

## Receipt

When the CPU checks for reuse, `engine_report.warmup_fork.role` is `built` for the storm that
saved the state, `forked` for one that reused it, or `own` with a `reason`. The first two
include the `key` and step count. GPU sessions log exported and restored step counts on stderr
under `[gpu-swe-fork]`.

## Plan snapshots and mesh cache

Keep inputs unchanged until the ensemble finishes. Plans of at least 16 MiB on recognized
local filesystems can use a read-only memory map. The solver checks the file ID, size and
modification time before publishing. These checks cannot prevent a concurrent truncation
from invalidating a Unix mapping. Set `FAST_UNSTEADY_MMAP=0` to read into memory when another
process might edit an input. UNC and mapped network drives, SMB and NFS mounts, unknown
filesystems and in-place solves use owned plan bytes.

`--mesh-cache DIR` or `FAST_UNSTEADY_MESH_CACHE=DIR` stores reusable 2D mesh and hydraulic
tables as `.fumesh` files. Each lookup hashes the full open plan with SHA-256, including
interior edits that preserve file length and timestamps. A hit still runs the requested
HTAB audit or strict certification. A failed checksum triggers a rebuild. A failed
certification stops the solve. This cache survives across invocations, while a warm-up
snapshot belongs to one ensemble.

## What to expect

The saving is the share of the run that the warm-up takes. If it is a fraction *w* of one storm,
*N* storms one after another take `(1 - w) + w / N` of the time. With several workers the others
wait while the first takes the warm-up, so the gain in wall time is smaller for few storms per
worker.
