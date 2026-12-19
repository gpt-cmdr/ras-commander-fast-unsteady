### VRAM-resident diffusion wave: Prior WS, restart start and restart writes

The VRAM-resident diffusion-wave path (`--solver gpu-amg-vram`, behind
`--allow-unqualified-feature solver.gpu_dw_vram`) now admits more plan forms:

- **Prior WS starts.** The first row reports the prior state's ghost cells and flow-line faces,
  and the area warm-up is skipped, as on the host path.
- **Restart starts without an infiltration loss state.** The run uploads the saved cell stage,
  reports the saved state on its first row and runs the restart tail window.
- **Restart writes.** The run reads back the device state at each save time and writes the same
  2D restart file as the host diffusion-wave engine. This covers fixed and Courant stepping,
  with the same day clock and following-step time.

With the fixed step, the Courant assumed-rule switches are now ignored instead of refusing the
run. A plan that does not qualify now names the reason in
`solver.vram_resident_unavailable: ... : <reason>`; before, it gave a generic refusal.

These forms are still refused, each with a named reason:

- more than one 2D area, a storage area or a two-mesh connection;
- a restart start that carries an infiltration loss state;
- additional or reference outputs.

Both drivers keep their host routes for gridded rain, SCS curve number, Deficit-Constant and
Green-Ampt losses.

Measured on Chippewa_2D p02 derivations with the same binary on the host and VRAM paths, against
HEC-RAS 7.0.2. There were 0 wet/dry flips and no missing datasets in any case.

| Case | VRAM vs host, max WSE |
|---|---|
| Fixed restart start | 0.0013 ft |
| Rain restart start, fixed step | 6.1e-5 ft |
| Rain restart start, Courant | 6.1e-5 ft |
| Prior WS | 0.00055 ft |
| Deficit-Constant | 0 ft |
| Green-Ampt | 6.1e-5 ft |
| Fixed, rain fixed and rain Courant runs that write restarts | 0 ft |

The written restart files match the host and native files:

- the size and prefix bytes are identical;
- the clock, counter, following-step and step words are bitwise equal;
- the cell stage differs by at most 6.2e-8 ft and the face velocity by at most 1.1e-7 ft/s.

A 138k-cell rain-on-mesh plan with two outlet-free same-mesh connections runs its whole 88 h
window on the VRAM path with `FAST_UNSTEADY_GPU_AMG_MAX_ITERS=5000`. Against native, the Maximum
Water Surface envelope differs by at most 0.0004 ft. There are 0 wet/dry disagreements, and the
connection flows differ by at most 6.3e-6 of peak.
