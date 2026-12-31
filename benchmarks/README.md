# Benchmarks & Corpus Reproducibility

This directory holds the public benchmark runner and deterministic corpus rebuild tooling for
`ras-commander-fast-unsteady`. Its design and privacy contract mirror
`ras-commander-fast-dss/benchmarks/`.

- [`reproduce_corpus.py`](reproduce_corpus.py) — Downloads official public models (Bucket A),
  rebuilds deterministic derivatives (Guadalupe 5.37M with `Node Index = 1`, 323-storm campaigns,
  RAS 2025 backports, Mode 2b `.r2r.h5` migrations), fetches `Cummins2D` from Zenodo DOI
  (Bucket B), and verifies SHA-256 digests against [`corpus_manifest.json`](corpus_manifest.json).
- [`bench_public.py`](bench_public.py) — Runs isolated subprocess benchmarks for `fast-unsteady`
  (`faer`, `mkl`, `gpu`, `ras2025-explicit`) and optional official HEC-RAS reference runs via
  `ras-commander`, grades output parity with [`harness/compare.py`](../harness/compare.py), enforces
  a quiet-host CPU load guard, and publishes privacy-scrubbed `bench_public.json` and
  `bench_public.md` reports.
- [`../fixtures/public/README.md`](../fixtures/public/README.md) — Complete provenance, license,
  public URL, and SHA-256 registry for every model in the corpus.

> **Never invoke `Ras.exe`, `RasUnsteady.exe`, or `ras.exe` directly.** All native HEC-RAS
> preparation and reference solves go through `ras-commander` (`RasCmdr.compute_plan`,
> `RasExamples`, `RasEbfeModels`, `ras_commander.ras8`).

---

## Quick Start

### 1. Prepare the quick public corpus tier (small USACE / USGS models)

```sh
python benchmarks/reproduce_corpus.py verify --corpus-dir ./work/corpus
# Or generate the quick public tier (BaldEagle, Chippewa_2D, Muncie 2025, Tuolumne 2025, Kalamazoo):
python benchmarks/reproduce_corpus.py prepare --tier quick --out-dir ./work/corpus
```

### 2. Run the public benchmark harness

```sh
# Quick smoke run on prepared bundles (default: 1 warm-up + 1 timed rep in --quick mode)
python benchmarks/bench_public.py --quick --corpus-dir ./work/corpus \
    --fast-unsteady /path/to/fast-unsteady --out ./bench_public_results

# Quiet-host timed benchmark (refuses to time if CPU load exceeds 15% or cannot be measured)
python benchmarks/bench_public.py --corpus-dir ./work/corpus \
    --fast-unsteady /path/to/fast-unsteady --solvers faer,mkl \
    --reps 3 --max-cpu 15 --max-wait 600 --out ./bench_public_results
```

### 3. Build derived large-scale benchmarks (Guadalupe 5.37M & 323-storm campaigns)

```sh
# Merge UPGU1-4 + MIDG01-06 into the 5.37M-cell Guadalupe fixture (Node Index = 1 default)
python benchmarks/reproduce_corpus.py merge-guadalupe \
    --sources-json ./guad_sources.json --out-dir ./work/guadalupe_537m

# Generate all 323 deterministic storm deltas (seed 20261226)
python benchmarks/reproduce_corpus.py generate-campaigns \
    --midg02-hdf ./work/corpus/midg02/MIDG02.p01.tmp.hdf \
    --out-dir ./work/campaigns
```

---

## Correctness & Parity Grading

Every timed case writes to a fresh output file and, when a native reference HDF is available
(either supplied via `--baseline-dir` or produced through `ras-commander`), is graded with
[`harness/compare.py`](../harness/compare.py):

- **L1 (exact):** Bitwise identical `Results/Unsteady` datasets and nonvolatile summary attributes.
- **L2 (engineering):** Max `|dWSE| <= 0.01 ft`, flow and volume-accounting checks, plus bulk 2D
  physical-cell agreement (`%` within `0.01 ft`, `p99.99`, and outlier-cell count).
- **Capabilities / Refusal honesty:** Refused bundles (exit code 3) are recorded explicitly and
  never misreported as passing solves.

Exit status of `bench_public.py`:
- `0` — Every attempted case passed.
- `2` — Usage error (prints a fixed message without echoing rejected arguments).
- `3` — At least one parity or checksum mismatch.
- `4` — At least one solver/worker error or run-level failure.
- `5` — Load guard refused to time (busy host or unmeasurable CPU load without `--allow-unmeasured-load`).

---

## Output & Privacy Contract

`bench_public.json`, `bench_public.md`, and console output **never** contain:
- Raw exception text or stack traces (failures are published only as structured, allowlisted
  categories + validated exception class names).
- Local workstation paths, usernames, hostnames, or temp/home directories (scrubbed by defence in
  depth).
- OS-reported CPU model prose (`machine.cpu_model` is always `"not recorded"`; hardware is
  described only by validated architecture and integer core counts).
- Unvalidated tool version strings (validated against PEP 440 / semver patterns, with local
  `+...` labels stripped; anything else becomes `"unspecified"`).

Pass `--diagnostics FILE` to capture raw error details, tracebacks, and OS-reported CPU model in a
local-only file stamped `NOT FOR PUBLISHING`.
