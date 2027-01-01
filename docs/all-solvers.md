# Compare solvers for one plan

```sh
fast-unsteady capabilities Channel.p01.tmp.hdf --all-solvers
```

Use this Fast Unsteady Engine command to populate a solver picker. It opens and validates one bundle,
checks five explicit solver requests against it and prints one JSON object. It
doesn't run a time step or write results. Without `--all-solvers`, the existing
single-solver report and exit codes still apply.

**Exit 0 means at least one solver can run the plan on this host**, including
a solver that still needs the listed opt-ins. **Exit 3 with a matrix means
none can run it here.** Read stdout in both cases. A row is eligible when
`available_on_host` is true and `status` is not `refused`.
Invalid arguments, unreadable or invalid bundles and command-wide assessment
errors retain the individual command's error code and diagnostic. For example,
an invalid reference output setting during model assessment produces an error
on stderr and no matrix. A setting that only applies to one solver family stays
in the affected rows under `refusals[].detail`.

Use `--all-solvers` in place of `--solver`, `--backend` or `--fv-backend`.
The same `--x`, `--x-from-sibling-plan`, `--ruleset`, `--allow-unqualified-ruleset`,
`--allow-unqualified-feature KEY` and `--qualified-only` choices apply to every
row. A warning accepted for one solver never grants a key to another.
In matrix mode `--allow-unqualified KEY` and `--allow-experimental KEY`
also mean `--allow-unqualified-feature KEY`. Each requires a single named
feature. Use the full flag when passing the same key to `solve`.

## JSON contract

| Field | Meaning |
| --- | --- |
| `schema` | `fast-unsteady-solver-matrix/v1` |
| `ruleset` | Effective [rule set](rulesets.md), `7.0` or `6.6` as a string, or `null` if unknown. |
| `prepared_by` | Original HDF `File Version` text or `null` if absent. Choosing a different rule set leaves this field unchanged. |
| `plan_summary` | Plan facts and the result of the host GPU probe, described below. |
| `solvers` | Exactly five rows in order, `mkl`, `faer`, `amg`, `gpu-amg`, `gpu-amg-vram`. |
| `recommended` | An object with `solver` and a factual `hint` of at most ten words, or `null` when no available solver qualifies. |

For example, a synthetic channel on a CPU-only build can produce the following `plan_summary`.

```json
{
  "has_1d": false,
  "has_2d": true,
  "cell_count_2d": 20,
  "equation_set": "Diffusion Wave",
  "route_kind": "2d-only",
  "host_gpu_available": false
}
```

`route_kind` is `1d`, `coupled` or `2d-only`. The two booleans follow the
dispatcher's geometry and `2D Only` checks so placeholder cross sections do not
create a coupled plan. `cell_count_2d` sums physical cells across all areas,
excluding ghosts. It is zero for 1D and `null` if the count cannot be read.
`equation_set` is the common plan value (such as `Diffusion Wave`, `SWE-ELM`
or `SWE-LIA`), `mixed` for different area settings, or `null` when absent.

### Solver rows

Use the identifier on the command line and in JSON. A solver picker can show
the corresponding display name.

| Identifier | Display name |
| --- | --- |
| `mkl` | Intel MKL |
| `faer` | Pure Rust |
| `amg` | Multigrid |
| `gpu-amg` | GPU-assisted |
| `gpu-amg-vram` | Full GPU |

The matrix reports the following fields for each solver.

| Field | Meaning |
| --- | --- |
| `solver` | Canonical name to pass to `--solver`. |
| `status` | `supported` runs under the supplied flags, including automatic warnings. `supported_with_opt_in` needs all of the listed additional grants. `refused` has no verified set of grants that admits the whole plan. |
| `available_on_host`, `unavailable_reason` | Boolean for this build and host, plus a short explanation if false or `null` if true. |
| `opt_in_keys` | Additional keys for `supported_with_opt_in`, otherwise `[]`. Pass each as `--allow-unqualified-feature KEY` except the literal `--allow-unqualified-ruleset`, which is a flag on its own. |
| `plain_reason` | One human-readable sentence explaining the refusal or required permission. This is `null` for supported rows. |
| `reason_key` | Primary refusal or opt-in key behind that sentence, or `null` for supported rows. |
| `qualified` | Whether the route, solver, platform, rule set and plan features have qualification evidence before solving. Refusals, pending grants, automatic warnings, unqualified features, sibling reuse, the experimental first-row rule on 2D routes and native defect corrections are unqualified. |
| `route` | Canonical route identifier (for example `fd1d`, `fv1d`, `2d_diffusion_wave`, `2d_swe_elm`, `1d_2d_coupled_diffusion_wave`) for `supported` and `supported_with_opt_in` rows, or `null` when refused. Matches `route_threading` in `fast-unsteady describe`. |
| `threading` | How the solver responds to `--threads N` on this plan's route: `single` (ignores `--threads N > 1`, runs on 1 CPU thread), `multi` (honors `--threads N` across multiple CPU threads), `device` (resident GPU stepping; `solve` reports `threads: null`), or `null` when refused. |
| `max_threads` | Route CPU thread cap under `--threads N`: `1` for single-threaded routes (1D FD, 1D FV, and coupled 1D+2D diffusion-wave routes), `4` for standalone 2D diffusion wave below 10,000 physical cells, or `null` when unbounded (`multi`), GPU-stepped (`device`), or refused. |
| `exit_code` | Exit of the individual `capabilities --solver NAME` with the flags as given. Usually 0 for supported, 4 for supported with [omitted outputs](omitted-outputs.md), or 3 for a refusal, including one that additional grants would lift. |
| `refusals` | Refused entries from `features`, including their keys, details and any per-feature hints, or the early setting refusal from `refusals`. |
| `warnings`, `unqualified_keys` | The individual report's `run_with_warning` records and `unqualified_features_used` keys. Absent lists become `[]`. |
| `omitted_outputs`, `opt_in` | The individual report's structured output omissions and opt-in analysis when present. Partial remedies can appear in `opt_in` even when the solver remains refused. |

For example, a SWE-ELM outlet can run with a warning by default. Under
`--qualified-only` the same outlet can require `bc.2d_normal_depth.swe_elm`.
Use the row's `opt_in_keys` to construct the command. An individual `opt_in`
report may address only the first refusal. The matrix follows newly exposed
requirements and tests the complete set on the same bundle, including the
equation-specific grant for a resident GPU request that stopped before admission.
If those grants expose a model build failure, both capability reports show
`route.model_rejected` with the reader's detail. Plan facts such as `2D Only`
drop out of the refusals once a probe settles them. A probe never grants consent.
`--no-opt-in-hints` skips these extra checks and leaves blocked rows refused.
No recommendation grants an opt-in. The matrix uses the same qualification
table as the solve receipt. A supported solver can be unqualified. Only a
completed solve can account for events during the run, such as repeated steps.

Full GPU requires a 2D-only plan. A 1D or coupled plan gets
`solver.amg_route_unqualified` even when the GPU grant is missing.
A compatible diffusion-wave plan needs `solver.gpu_dw_vram` plus any
listed plan grants. A CPU-only build can report this requirement while
`available_on_host` stays false and the solver remains ineligible for
recommendation. The individual command still refuses a missing backend.

The host check uses the compiled backend list, the linked Intel MKL runtime
version and the configured CUDA device's plugin, ABI and FP64 checks.
`host_gpu_available` means the hybrid backend can use that device. A resident
run also needs the plugin entry points for its equation set. These checks
don't reserve device memory or predict convergence.

## How the recommendation is chosen

Skip unavailable and refused rows. Consider supported rows first, then rows
that require opt-in. Within each group take the first eligible solver in the
first matching row of this table.

| Plan | Preference order |
| --- | --- |
| 2D-only diffusion wave with a usable GPU and at least 292,000 physical cells | `gpu-amg-vram`, `gpu-amg`, `faer`, `mkl`, `amg` |
| Other 2D-only diffusion wave, or any 2D-only plan with 1 to 7,999 physical cells | `faer`, `mkl`, `amg`, `gpu-amg`, `gpu-amg-vram` |
| 1D, coupled, and remaining plans including larger SWE meshes | `mkl`, `faer`, `amg`, `gpu-amg`, `gpu-amg-vram` |

The CPU order follows the direct defaults and the small-mesh rule of
`--solver auto`. The GPU threshold uses the smaller of the two large meshes
in the [CPU measurements](benchmarks/2026-12-17-unified-sprint.md) and
[resident GPU measurements](benchmarks/2026-12-17-gpu-wave5.md).
It is a conservative selection rule. Actual speed depends on the hardware and
plan. Use [advise](advise.md) for a timing estimate.

For the example above, with faer available and supported, `recommended` is
`{"solver":"faer","hint":"2D only, Diffusion Wave, 20 cells"}`.
The command leaves the defaults of `solve` unchanged.
