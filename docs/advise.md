# Choosing hardware, solver and packing: `advise`

`fast-unsteady advise` predicts the cheapest and the fastest way to run storms on a 2D plan, before
any of them runs. It is experimental, and its times are estimates.

```bash
fast-unsteady advise Model.p01.tmp.hdf --probe-steps 80 > advice.json
```

The JSON report goes to stdout and a table of it to stderr. Other flags go to the probes, which take
those of `solve`: a plan that needs `--allow-unqualified-feature` to run needs it here too.

| Flag | Effect |
|---|---|
| `--probe-steps N` | time the plan's own steps (1 to 1000); without it the report ranks machines but its times mean little |
| `--probe-seconds S` | end a probe after S seconds of time stepping (1 to 86400; default 300) |
| `--probe-window auto\|onset\|peak` | which part of the storm to probe (`auto`) |
| `--gpu-probe auto\|on\|off` | run the same steps on this machine's GPU. `auto`: if it can. `on`: it must, or the command ends with exit 1; needs `--probe-steps` |
| `--hardware NAME,...` | `local`, `e5-32c`, `x9-32c`, `rtx6000`, `a10`, `a100`, `h100`, `w1370p`, `gtx1660ti` |
| `--usd-per-hour X` | the price of this machine, so its rows get costs too |

## What it reads

**Without a hydraulic step:** cells, faces, cell-area contrast, equation set, theta, window, base step,
the shortest step the Courant control allows and the warm-up; the depth of water the plan's rain and
inflow bring over time; and, if the build has faer, from its symbolic analysis of the pressure matrix
the exact nonzeros of the Cholesky factor `L`, its bytes, and the work `sum c_j^2` over its column
counts.

**With `--probe-steps N`:** the plan's own steps run until N of them have solved a system or the time
is up. They run with faer unless `--solver` names another solver or the build has no faer; `solver`
under `probe` in the report is the one the probe itself says it used. A probe is a process of its own
that passes the checks of `solve` and then hands back only the record of its steps. It has no result
to write, not even when it reaches the end of the plan.

- **Only 2D-only plans can be probed.** The time loop of a plan that couples its 2D area to a 1D
  reach neither records its steps nor stops early. Such a plan gets the priors and exit 1.
- **A probe ends.** Its time counts from the first step, dry steps included. A process that is still
  there half an hour after its time is up is stopped, and `nvidia-smi` gets 15 seconds to answer.
- **A probe that fails says why** (exit 1), and the report then rests on the priors.
- **The peak is probed too.** Many storms start on a dry mesh: one plan of the validation had 6 % of
  its cells coupled in its first 40 steps and 91 % over the storm. When the first probe ends with less
  than 90 % coupled, a second one starts with the rain and the boundary series moved to the wettest
  part of the storm, found from the plan's forcing without a step. A start below 15 % is flagged
  (`dry_onset`). A start that solves nothing does not discard the steps measured at the peak.
- **Multigrid iterations are sampled.** The first solving step, and then every (N/8)th, also hands its
  systems to the CPU's multigrid solver, stopped by the error limit the GPU uses, to count its
  iterations. No step is sampled after a minute has gone into this. A short storm or a large mesh can
  therefore end with a few samples, or with the first alone. The counts ranged from 3 to 93 a solve
  over the plans measured. From 60 on the report calls the mesh stiff.
- **The report says where that count comes from.** `iterations_from` is `probe`, `first_solving_step`
  when no later step gave a count, or `prior` (30 a solve) when none did.
  Solves that do not converge are listed as `failed_samples` and left out of the mean. A mesh of up to
  256 cells is solved directly, and its count is truly 0.
- **An NVIDIA GPU of this machine runs the same steps** if the build has `gpu-amg` and its plugin,
  `nvidia-smi` finds the card, the device path supports the plan and `--gpu-probe` is not `off`. Its
  solver takes the same iterations on every card, so one small card times the plan for the large ones.

## From the probes to the storm

The storm is integrated over its window. Each part of it takes the steps probed at the nearest depth
of water fallen so far. Beyond the deepest probed state

- the Courant-limited step shrinks as `depth^(-2/3)`, as Manning's velocity grows, in the halvings of
  the plan and down to its shortest step;
- the coupled share grows by the power of the depth it followed in the probe, at most the square, as
  runoff does while losses still fill;
- iterations go with the square root of the step, and each halving takes 10 % off the solves of a step;
- the host's part of a device step falls to 65 %, as the solver rebuilds its multigrid hierarchy less
  often once the wet front has settled. Any value from 40 to 80 % predicted about as well.

**Why 80 steps:** while a thin film of rain spreads over the mesh, multigrid takes three to eight
times the iterations it takes later. A 40-step probe can end on that hump and overstated the device
time of two plans two- to fourfold. With 80 steps eight of nine plans were within 30 %.

## The model

| Part | CPU (faer) | GPU (`gpu-amg-vram`) |
|---|---|---|
| Arithmetic | flops of `L` x coupled share; cells, and more per coupled cell | |
| Memory traffic | passes over `L`, bytes per cell / the lane's part of the bandwidth | bytes of the solves and iterations / the card's bandwidth, for every storm of a batch |
| Launches | | 0.2 ms an iteration on any card, once per batch |
| Host | | building the multigrid hierarchy / the speed of the host's cores; 9 % more for each further storm |
| Does not speed up with threads | 30 % of the solve, 35 % of the step | |
| Start | cells | cells x the host's speed |

With a device probe the three device parts come from its times and iterations, without one from the
counts of the CPU probe.

**Why a fast card gains little on one storm:** only the bytes get faster with it. An A100 has 5.4
times the bandwidth of a GTX 1660 Ti, but ran one storm of the 508k-cell plan 2.1 times as fast, and
4.9 times for each further storm of a batch. An efficiency of its own for each card did not help
meshes left out of the fit, and the A100's came out as 1.00. So a new card needs only its bandwidth
and the speed of its host.

`local` is the machine `advise` runs on: its cores, memory, measured triad bandwidth, and its first
NVIDIA GPU. Its rows are scaled to the times the probe took on it with faer; the time of another
solver is not used for them. Where the memory cannot be read, only the cores limit the storms at once,
and the report says so (`host_memory_known` is false). `x9-32c` (Ice Lake) follows from its data sheet
only (`fitted` is false).

**The commands of the rows** leave out the plan, `--out` and the opt-ins the plan itself needs. A row
whose solver this build does not have is marked `*`: `build_features` names what a build needs, and
`in_this_build` says whether this one has it. A build without faer cannot analyse the factor, so it
gives a diffusion-wave plan no CPU rows and no pick between CPU and GPU.

Metrics that do not depend on the time step: `cell_sim_seconds_per_second` (cells x simulated seconds
per second of wall time) and `usd_per_mcell_sim_hour`. The report also has dollars per 100 storms and
the peak host and device memory with every cell wet. `native_gib_per_storm` estimates native HEC-RAS
7.0.2, which holds a mesh per storm: about 9.5 GiB per million cells. A note says where that memory,
not the cores, limits native storms at once.

**SWE-ELM plans** have constants of their own (`equation_model`), per solve and per cell and solve.
They come from four meshes only.

## How well it predicts

The errors below are for meshes **left out of the fit**: the constants that predict a plan never saw a
run of its mesh, with any storm. The counts are those of the command's own 80-step probes, made on a
Quadro P2200 and scaled to the machine of the run. They cover nine diffusion-wave meshes, ten storms
and seven kinds of machine.

**What these figures are not:** a blind test. The five later meshes were in view while the method was
worked out, and the 21 runs on rented machines led to one change of the model after they had been
scored; only the constants leave a mesh out. Nor do they score the constants the command ships, which
are fitted to every mesh: those are off by 17.5 % on average over the 135 runs they were compared with.
The one blind score is that of the 21 rented runs before that change: 21.5 %. And 17 % takes a device
probe. Without one, GPU times are off by about 34 %.

| Mean error of the seconds (R²) | Runs | First version | With a device probe |
|---|---|---|---|
| All | 146 | | 17.2 % (0.90) |
| Four first meshes | 80 | 23 % (over 40 of them) | 17.5 % (0.80) |
| Five later meshes, office machines | 45 | 47 % (-0.16, over 35) | 15.6 % (0.87) |
| Five later meshes, rented machines | 21 | 42 % (0.35) | 19.3 % (0.905) |
| CPU runs | 52 | | 15.6 % (0.82) |
| GPU runs | 94 | | 18.0 % (0.94) |
| A100 runs | 21 | | 21.2 % (0.64) |

These are 146 paired times. For 87 of them there is also a measured and a predicted cost; the other 59
are runs on office machines, which have no hourly rate.

Without a device probe the GPU error is about twice as large: 34 % against 15 % when both are worked
out from the first 80 steps of recorded runs. Such a replay gives 15 % over all runs, a little better
than a real probe, which has to be carried over from another card.

For the choice of a machine, runs of the same storm on the same hardware with the same configuration
are averaged first.

| Right machine, of the options measured | First version | With a device probe |
|---|---|---|
| Later plans: GTX 1660 Ti or 8 cores faster | 3 of 6 | 5 of 5 with the mesh left out. The sixth, the SWE-ELM plan Kalamazoo, is right too, but was in the fit |
| Ten storms, rented machines: the cheapest | | 8 (7.45 and 10.11 % dearer on the others) |
| Ten storms, rented machines: the fastest | | 8 (1.31 and 14.58 % slower on the others) |

- **What the rented runs changed:** they came in when this version was first complete, and as it then stood
  it missed them by 21.5 % (R² 0.91, replayed probes). They showed that a batch shares its launches and
  host time, which became part of the model. The 19.3 % in the table is after that change.
- **The spread:** half of the 146 runs are within 13 %, two thirds within 20 %, and the worst is off by 57 %.
- **Probe a GPU for GPU times.** The 300k-cell plan is one reason: the device took 18 solves a step
  where the CPU took 7, which nothing on the CPU shows.
- **The largest misses,** by up to about half: two of the first meshes on a GPU (413k and 981k cells, too
  slow) and the 1.13M-cell coastal plan on the CPU (too slow: its steps get cheaper late in the storm).
  The 138k-cell plan on a GPU comes out a third too fast: its iterations double after the probe.
- With the counts of the whole run in place of the probes, the GPU error is 10 % (R² 0.97). The rest is
  what 80 steps do not show.
- **SWE-ELM is much rougher.** The one plan probed and timed came out 59 to 73 % too slow on the CPU and 41 to
  59 % too slow on the GPU, with its own runs in the fit: its first 80 steps take 21 solves each, the storm 12.
  With the counts of whole runs and the mesh left out, the errors over four meshes are 46 % on the CPU and
  17 % on the GPU. The faster machine was still the right one.
- `typical_error` in the report repeats these figures for the case at hand. It is null where they do not
  apply: without a probe, for CPU times when the probe ran with neither faer nor oneMKL, and for GPU
  times when no GPU ran the steps and no iterations were counted beyond the first solving step.
- Without a probe only the order means something: the prior is a fully wet mesh.
- Some large wet plans need several hundred iterations per solve on the device path; the default limit is 1000.
  The device probe uses 5000 unless `FAST_UNSTEADY_GPU_AMG_MAX_ITERS` is set.
- A plan the device path does not support still gets GPU rows, with a note that its probe failed.

## Mostly dry meshes

When at most 10 % of the cells are coupled over the storm, `advise` prints two opt-in settings:

```bash
FAST_UNSTEADY_FAER_STRIP_DIAG=1 FAST_UNSTEADY_FAER_STRIP_MAX_FRAC=0.1
```

They leave the uncoupled rows out of the factorization. On three plans with 1 to 3 % of their cells wet the run was
16 to 22 % faster. They are off by default because the output is not always the same bits: every
water surface was, but on two of the three plans a few face velocities differed by at most
5e-9 ft/s, and on one so did the cell named in some iteration records.

## Recording the steps of a run

Two environment variables work with the `solve` of a 2D-only plan. Neither changes a step.

| Variable | Effect |
|---|---|
| `FAST_UNSTEADY_STEP_STATS=<FILE.csv>` | one line per 2D step: size, wall time, wet and coupled cells, solves, solve time and, on `gpu-amg-vram`, the multigrid iterations and the solves they were counted over |
| `FAST_UNSTEADY_STOP_AFTER_STEPS=N` | stop without a result (exit 3) after N steps that solved a system, or after 100 N steps in all. A plan that ends sooner gives its ordinary result |

- Each solve starts the file anew, so of storms solved in turn the record of the last one stays. Storms
  solved at the same time cannot share one file and are refused (`output.step_stats`, exit 3), even
  when all of them are 1D plans, which record nothing.
- **No variable starts a plan inside its storm or shortens its warm-up.** Only the probes of `advise` do
  that, and they have no result to write. A variable whose name starts with `FAST_UNSTEADY_PROBE_` is
  refused wherever it is set (`run.probe_setting`, exit 3). Windows does not tell upper from lower case
  in these names, and neither does the check there.
