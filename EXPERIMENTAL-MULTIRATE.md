# The multirate experiment: not for project use

This branch, `experimental/multirate-not-for-project-use`, keeps the code of one experiment, a way of
time stepping called *multirate*. Do not use it for studies, design, permits or any other project
work. For real models use `main` and its default solver, which keeps the plan's own time step.

- **It does not do what this project is for.** The goal is to run a model as it is and get the same
  answer. Multirate stepping changes the answer.
- **Nobody has reviewed this code independently.** A review of an earlier state found errors and sent
  it back. They were fixed afterwards, and the fixes have not been reviewed.
- **No result of this branch has been compared with HEC-RAS.** The version in the releases was, once,
  and it was far off (see below).
- **The mode is off by default.** When a command or a Rust program switches it on, a warning is
  printed.

## What multirate stepping is

Normally all cells of a 2D mesh take the same time step. In a plan with Courant steps the fastest
cells decide how long it may be. Multirate stepping treats fast and slow cells differently:

1. The fast cells, and the cells next to them, take M short steps while the slow cells wait. M = 4 and
   M = 8 have been tested.
2. The slow cells then take one step that is M times as long, and receive the water that has crossed
   over in the meantime.

Where only few cells are fast, this can save work. It did on p06, but not on p03, the one river flood
that was timed (see [Speed](#speed)).

## Why it does not meet the goal

**The slow cells take longer steps than the plan asks for.** This changes the answer even where the
code has no error.

**It refuses plans that the default solver runs as published:** the public BaldEagle plans p06, for
its dam connection, and p03, p18 and p19, for their fixed time steps. (The default solver runs p03
and p19 only when breaches are allowed.)

### Against single-rate stepping at the same settings

*Single-rate* means one time step for all cells, as in every run without the mode. All runs in this
section and under [Speed](#speed) used the linear solver faer on one thread. oneMKL, the default of a
build that is linked against it, was not part of them.

To get any numbers, two of these plans had to be changed until the mode accepted them. p06 ran without
its dam connection. p03 ran without its dam connection and its breach, and with Courant steps in place
of its fixed 30 s. Each changed plan then ran with and without the mode at the same step settings,
which on p06 are the published ones. The runs cover the whole events (120 h and 72 h) on a mesh of
18,066 cells, and the stages of all cells were compared every 10 minutes.

| | p06, M = 4 | p06, M = 8 | p03, M = 4 | p03, M = 8 |
|---|---:|---:|---:|---:|
| Mean time step (single-rate: 21 s on p06, 11 s on p03) | 77 s | 151 s | 42 s | 81 s |
| Largest difference in stage | 2.06 ft | 2.98 ft | 8.33 ft | 6.83 ft |
| Root mean square of all stage differences | 0.0040 ft | 0.0057 ft | 0.032 ft | 0.022 ft |
| Cells that were ever more than 1 ft off | 17 | 34 | 547 | 194 |
| Largest difference in peak stage | 0.10 ft | 0.24 ft | 0.74 ft | 0.51 ft |
| Cells with a peak more than 0.1 ft off | 0 | 6 | 3 | 3 |
| Cells the water reached more than 10 minutes earlier or later, or in one run only | 38 | 66 | 567 | 207 |

On p03, a river flood, the water arrives late: by more than an hour in 94 (M = 4) and 31 (M = 8) of
9,860 cells, and by up to five hours in single cells. "Reached" means a first rise of 0.5 ft.

### Against a run with half the time step

This is a different question: how close is a run to one with finer steps? The reference is the
single-rate run with half the time step. These numbers do not say whether a run gives the same answer
as the plan as it is.

| Largest difference in stage / root mean square / largest difference in peak stage | p06 | p03 |
|---|---:|---:|
| Single-rate | 2.27 / 0.0028 / 0.01 ft | 2.12 / 0.0023 / 0.005 ft |
| Multirate, M = 4 | 2.06 / 0.0038 / 0.11 ft | 8.33 / 0.032 / 0.74 ft |
| Multirate, M = 8 | 1.01 / 0.0048 / 0.24 ft | 6.82 / 0.022 / 0.52 ft |

### Against HEC-RAS

Only the version in the releases was compared, once, with M = 8, on two larger plans
([benchmark page](docs/benchmarks/2026-12-17-unified-sprint.md)). Both runs of a pair used faer on 8
threads. With oneMKL, the single-rate run of the 980k-cell plan was off by 3.5 ft in stage and by
0.012 ft in maximum water surface. Nothing here says that this branch does better than the version in
the releases.

| Multirate / single-rate, against HEC-RAS 7.0.2 | 980k-cell plan, first 3 h | 292k-cell plan, first 6 h |
|---|---:|---:|
| Largest difference in stage | 8.3 / 3.0 ft | 1.95 / 0.003 ft |
| Largest difference in maximum water surface | 28.2 / 0.014 ft | 1.95 / 0.0007 ft |
| Volume gap, share of the inflow | 2.57 / 0.0 % | 0.0022 / 0.000004 % |

## What was wrong in the releases, and what this branch changes

The mode is in 0.2.0-exp, 0.3.0-exp and 0.4.0-exp. **Rerun results made with it**, with the plan
unchanged and the default solver. The result file of such a run names `solver.multirate_screening` in
the attribute `Fast Unsteady Unqualified Features Used` of `Results/Unsteady/Summary`.

| In the releases | On this branch |
|---|---|
| Short steps were kept even when their equations had not been solved, and the reported residual left the fast cells out. Water could appear or disappear without a message. | Such a step is dropped and repeated with short steps in the whole mesh, halved if necessary. If that fails, the run stops with an error. The reported residual covers all cells and all short steps. |
| Cells that ran dry were not tested, and neither was the volume balance of a step. | Every cell and the volume balance of every step are tested. |
| Nothing kept the exchange between fast and slow cells stable. In a test, a steady channel between flood plains drifted by 5.5 ft although its volume balance closed. | The exchange has a limit. A step beyond it is repeated with more cells in the fast group, or with short steps in the whole mesh. |
| A matrix factorization was reused after the cells had changed too much, which could stop a run. | It is reused only while the storage of the cells stays close to what it was made for. |
| With time weighting (theta) below 1, the volume through an outlet could be booked wrongly: 76.5 ft³ in place of 127.5 ft³ in a test. | It is booked as applied. |
| The first short step read a stage boundary at the time of the last one. | It reads it at its own time. |
| With short steps in the whole mesh, an inflow line lost its stage from one step to the next. | It keeps it. |

In 1,440 random test cases made for the review, the released version lost or gained more than a
millionth of the water in 558 and stopped with an error in 57. This branch did neither. These cases are
built to be violent and do not say how often such errors occur in real plans.

[Known gaps](docs/known-gaps.md#solvers-and-platforms) describe the mode in more detail, including what
its limit does not cover.

## Speed

Processor time over the whole event, as a share of the single-rate time at the same settings (faer, one
thread, two runs each, shared workstation):

| | M = 4 | M = 8 |
|---|---:|---:|
| p06, rain on the whole mesh | 0.63 | 0.51 |
| p03, river flood | 1.31 | 1.01 |

So no gain was seen on p03. That is one flood, timed twice, and does not settle it for other floods.

Background only: longer time steps **change the answer**, so they are no way to save time here.
Single-rate runs with 2, 3 and 4 times the plan's Courant limits and base step took 0.66, 0.45 and
0.37 of the time on p06, and 0.79, 0.53 and 0.37 on p03 (also faer, one thread).

## What must happen before it could return to `main`

All four points:

1. **It runs published plans without any change**, at least the four BaldEagle plans above and the
   292k-cell and 980k-cell plans of the benchmark page.
2. **It gives the same answer.** On each of these plans it reproduces the default solver's run of the
   plan as it is, and the HEC-RAS results that exist for it, within a tolerance that is written down
   before the first run.
3. **It is clearly faster** than the default solver in the same runs. The margin is written down
   before the first run, too, and is larger than the spread of repeated runs.
4. **An independent review accepts the code.** The reviewer had no part in writing it. An AI reviewer
   comes from another model family than the one that wrote it.

Being faster than a run with longer time steps does not count.

## Running it for an experiment

```
fast-unsteady solve <plan.hdf> --out <result.hdf> --allow-unqualified-feature solver.multirate_screening --screening-ratio 4
```

The key `solver.multirate_screening` only permits the mode. One of these turns it on:
`--screening-ratio`, `--screening-macro-dt`, `FAST_UNSTEADY_SCREENING_MULTIRATE=1` or
`FAST_UNSTEADY_2D_FLUXREG_IMR=1`. With the key alone, the run is single-rate.

The mode takes 2D diffusion-wave plans with Courant steps. It refuses connections, internal boundary
lines and restarts. With the mode off, this branch wrote the same result files as `main`, byte for
byte, for the whole events of p03, p06, p18 and p19 as published (faer, one thread).

From Rust, set `route::Switches::screening_multirate`. Code that lists every field of `Switches` must
add `multirate_warning_printed: false`, so that the solve prints the warning. Set it to `true` only
if your program has already printed it for that solve.
