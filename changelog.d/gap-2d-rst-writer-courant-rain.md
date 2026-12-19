### 2D diffusion-wave restart files are written without a template

The standalone diffusion-wave engine now writes the restart file a 2D plan requests in the
HEC-RAS 7.0.2 Windows form, built from the plan and the accepted state alone.
`FAST_UNSTEADY_2D_RESTART_TEMPLATE` is removed. The writer records the plan's
`Initial Storage Elev` and the starting step: the base interval, or the Courant ladder's
starting step. It also writes the running clock, the day clock and the following-step time.

Admitted plans: 7.0.2 Windows, US Customary, 7.0 rule set, one standalone area from computed
initial conditions, fixed or Courant stepping, with or without precipitation. Such plans no longer
carry the `restart_write` omission. Refused plans keep the omission and name the reason
(`restart.write_2d_version`, `restart.write_2d_scope`, `restart.write_2d_backend`,
`restart.write_time_unaligned`, `restart.write_2d_missing_step`, `restart.write_2d_state`). A
Courant write time must be a whole multiple of the ladder's largest step, which is where HEC-RAS
writes it. `capabilities` reports the planned 2D write.

Measured on Chippewa_2D p02 derivations:

- The written files have the native bytes outside the mesh state.
- HEC-RAS 7.0.2 started from a written file matches HEC-RAS started from its own file. Every
  hydraulic dataset is bitwise for the fixed and rain Courant plans; the rain fixed-step plan is
  L2.
- 26 retained native files decode and re-encode byte for byte.

Reading a 2D restart (behind `--allow-unqualified-feature ic.2d_startup_mode`) now admits
precipitation and Courant stepping. A Courant restart starts its ladder at the starting step, as
HEC-RAS 7.0.2 does; the saved following step is not used. Rain and Courant restarts are L2
against the HEC-RAS 7.0.2 restart from the same file. Infiltration layers stay refused on both
read and write.
