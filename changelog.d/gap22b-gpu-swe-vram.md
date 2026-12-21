### VRAM-resident SWE-ELM and SWE-LIA (experimental, opt-in)

- `--solver gpu-amg-vram` now steps a 2D SWE-ELM or SWE-LIA plan on the CUDA device. Behind
  `--allow-unqualified-feature solver.gpu_swe` or `FAST_UNSTEADY_GPU_SWE=1`; without either, the
  solver value is refused on a SWE plan (`solver.gpu_swe`, exit 3). The default solver is
  unchanged.
- The new engine (`swe_vram_engine.cu`, `fu_gpu_swe_*` exports of the CUDA plugin) runs on the
  device, in binary64:
  - the outer sweeps;
  - the inner Newton pressure solves on the embedded AGMG;
  - the terminal velocity fit;
  - the partial-grid reselection;
  - the acceptance.

  The host samples the boundaries and the rain, and reads the accepted state back once per step.
- Admitted: one area, 7.0 rules, flow, stage and normal-depth lines, fixed or Courant stepping,
  uniform or gridded rain, and a storage-area connection without a breach. Refused, by name:
  Coriolis, wind, the 6.6 SWE rules, breaches, same-mesh and mesh-to-mesh connections, reference
  lines, calibration regions and the additional face outputs.
- `engine_report.gpu_amg.vram_swe` reports the device counters. The parity and timing measured
  against HEC-RAS 7.0.2 are in [docs/gpu-swe-vram.md](docs/gpu-swe-vram.md).
