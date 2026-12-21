### VRAM-resident diffusion wave: several 2D areas, storage pools and two-mesh links

The VRAM-resident diffusion-wave path (`--solver gpu-amg-vram`, behind
`--allow-unqualified-feature solver.gpu_dw_vram`) now runs fixed-step plans with more than one
2D area, a storage pool connected to a 2D area, or a two-mesh link. No further opt-in is needed.

- Every area's cell solve runs on the device, inside the host multi-area driver.
- The host connection stepper computes the link and pool flows once per step from the
  step-start stages, as on the CPU solvers.
- Each area's host face forcing is uploaded as stage and flux faces.
- Each area keeps one device session for the run and is read back after every step.

Refused with a named reason under `solver.vram_resident_unavailable`:

- the Courant clock and same-mesh connections in such a plan;
- bridges, rain and infiltration;
- calibration-region, additional and reference outputs;
- rule sets other than 7.0, native-defect corrections, and assumed rules that change the device
  arithmetic;
- local-grid structure seeds;
- a restart that carries a loss state.

A breach still needs `plan.breach`, and no breached plan has been graded on this path.

Measured on a GTX 1660 Ti against HEC-RAS 7.0.2, with 0 wet/dry disagreements on both plans:

| Plan | GPU vs native, WSE | Wall, CPU / GPU |
|---|---|---|
| BaldEagle p18, two areas and a two-mesh link | 0.0028 ft summary, 6.1e-5 ft series | 67.6 s / 50.8 s |
| BaldEagle p19, storage pool to 2D, breach off | 0.0035 ft summary, 6.1e-5 ft series | 53.5 s / 30.1 s |

### VRAM-resident diffusion wave: the GAP-15 local re-solve rule

The device's local re-solve grid now follows the host local rule of the same-mesh breach work
by default, so the CPU and GPU paths take the same rule:

- each outer iteration is solved to volume tolerance, with the storage diagonal refreshed
  after every solve;
- solves and outer iterations are counted as the host counts them;
- a grid that does not settle picks a nested grid from the cells that moved;
- cut faces keep the discharge they held.

`FAST_UNSTEADY_GPU_DW_LOCAL_RULE=solve` restores the earlier device rule, in which each local
solve counts as one outer iteration; `outer` or an empty value keeps the default, and any other
value is refused. `FAST_UNSTEADY_DW_DIAG=1` prints the local-grid counts.

On a 980k-cell rain-on-mesh plan, on the released build, the GPU's envelope difference from the
8-thread faer CPU step is 0.029 ft under the new default and 0.033 ft under the earlier `solve`
rule. Its largest water-surface difference from HEC-RAS 7.0.2 falls from 0.745 to 0.590 ft; the
envelope difference from HEC-RAS is 0.015 ft against 0.012 ft. BaldEagle p18 and p19 are bitwise
unchanged.

### Known gap: OB-Ref-2M west-boundary pocket, root cause narrowed

The 0.2253 ft Maximum Water Surface difference at four toe cells of the overtopped berm is
unchanged by the local re-solve rule, by the solver and by the iteration cap. Native never
reaches its iteration limit there.

The spill amplifies any difference about tenfold a minute from 1.68 h to 1.75 h. The engine's
own faer and `gpu-amg-vram` runs part by 0.42 ft in that window and then rejoin. Afterwards the
toe cells settle on one of two branches; the engine and native settle on different ones. See
`docs/known-gaps.md`.
