### Multirate stepping is withdrawn: rerun results made with it

- **What to do.** Rerun every result made with the opt-in multirate mode. Leave the plan unchanged and
  use the default solver, which keeps the plan's own time step.
- **Releases that contain it.** 0.2.0-exp, 0.3.0-exp and 0.4.0-exp. The mode was off unless a command
  asked for it, and results made without it are not affected.
- **How to find such results.** The attribute `Fast Unsteady Unqualified Features Used` of
  `Results/Unsteady/Summary` in the result file contains `solver.multirate_screening`.
- **Why it was withdrawn.** It could return wrong results without a message. It kept steps whose
  equations had not been solved in the fast cells, and the residual it reported left those cells
  out, so water could appear or disappear. Nothing kept the exchange between fast and slow cells
  stable. It also moved slow cells with longer steps than the plan asks for.
- **What old commands do now.** `--allow-unqualified-feature solver.multirate_screening`,
  `--screening-ratio`, `--screening-macro-dt`, `FAST_UNSTEADY_SCREENING_MULTIRATE=1` and
  `FAST_UNSTEADY_2D_FLUXREG_IMR=1` end `capabilities`, `solve`, `time`, `solve-ensemble` and
  `solve-dag` with exit code 3 and a short message, before a plan is opened or a file is written.
  The key in the `allow` list of a `solve-dag` node does the same.
- **Runs without the mode are unchanged.** For the public BaldEagle plans p03, p06, p18 and p19, whole
  events, the result files are byte-identical to those of the build before this change (single-rate,
  faer, one thread). An independent review found the same for p18 and p19 with oneMKL.
- **The code** is kept for experiments only, on the branch
  `experimental/multirate-not-for-project-use`.

### Known gap recorded: cells that empty within a step (diffusion wave)

- The default solver does not test the balance of a cell that drains completely within a step, a rule
  taken from HEC-RAS, and such a step can add water without a message. The behaviour is not
  new and has not changed. [Known gaps](docs/known-gaps.md#solvers-and-platforms) gives the figures:
  58 ft³ in one of 71,157 steps of four public plans.
