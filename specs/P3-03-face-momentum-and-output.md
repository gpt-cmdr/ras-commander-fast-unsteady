# P3 face momentum, iteration evidence and results layout

The channel, left overbank and right overbank each contribute to the finite-volume face momentum terms. The hydraulic reference presents the semi-Lagrangian velocity and semi-implicit pressure and friction treatment. [HEC-RAS 7.0 Hydraulic Reference Manual, Numerical Methods (1D FV)](https://www.hec.usace.army.mil/confluence/rasdocs/ras1dtechref/7.0/theoretical-basis-for-one-dimensional-and-two-dimensional-hydrodynamic-calculations/1d-unsteady-flow-hydrodynamics/semi-implicit-finite-volume-scheme/numerical-methods-1d-fv)

## Face terms

Use area `A_j`, hydraulic radius `R_j` and conveyance `K_j` from the wet face bathymetry. The Rust implementation sums in channel, left-overbank, right-overbank order. At each face evaluate `C = abs(V) * sum(A_j) / max(sum(K_j), 1e-20)`. A zone contributes when `R_j >= 1e-10 ft`. For contributing zones compute `F_j = ((A_j * g) * C / K_j) * K_j` and `D_j = (sqrt(R_j * g) * R_j) * C * K_j`. The momentum multiplier is `K / (dt * sum(F_j) + K)`, where `K = sum(K_j)`. The distribution scale is `sum(D_j) / K`. Both reduce to zero when the total hydraulic radius is below the wet cutoff.

With that multiplier `M`, form `W = (dt * theta) * A * M`, where `A = sum(A_j)`. For a wet interior face, calculate its pressure coefficient by summing `((A_j * ((dt * g) * W)) / A) * (1 / L_j)` across the three dual lengths `L_j`. The constant volume at the face before implicit pressure uses `W * B` plus `(dt * (1 - theta)) * A * V_old`. The value `B` includes the trajectory and explicit pressure terms. The test uses traced input velocities and stages for these expressions. Its cases both have `theta = 1`.

| 7.0.1 native plan, one core | Sampled coefficient frames | Max off-diagonal difference (ft²) | Max constant face-volume difference (ft³) | Max normal-depth volume difference (ft³) |
|---|---:|---:|---:|---:|
| JunctionHydraulics p04 FV | 145 | 6.985e-10 | 8.731e-11 | 5.821e-11 |
| 3ReachUnsteady p02 FV | 135 | 1.863e-9 | 1.164e-10 | 2.328e-10 |

These are Rust component checks using native states for each sampled assembly. The first native Linux and Windows pressure/storage matrices matched bitwise in all 19 and 35 entries. On 3ReachUnsteady, the first native RHS vectors differed by at most 2.980e-8 ft³ across the two builds.

The follow-up trace supplied the first RHS on both plans. Rust assembled those systems using the input geometry, computed initial cell stages and velocities, hydrograph and outlet boundary inputs, and computed characteristic departures. All 12 trial face stages on JunctionHydraulics and all 20 on 3ReachUnsteady match bitwise. The low-capacity inlet at 3ReachUnsteady face 1 uses the computed normal-depth branch. Internal departure velocities matched all 9 JunctionHydraulics and all 17 3ReachUnsteady faces bitwise.

| Plan | Max first-matrix difference (ft²) | Max first-RHS difference (ft³) |
|---|---:|---:|
| JunctionHydraulics p04 FV | 2.910e-11 | 1.863e-9 |
| 3ReachUnsteady p02 FV | 2.328e-10 | 1.490e-8 |

## Characteristic departure on an ordinary reach

For downstream flow at an ordinary face, start the backward trajectory with a blend of the arithmetic mean of the two trial velocities and the mean trial discharge divided by the starting face area. The weight on the velocity mean is `clamp(((V_face - V_upstream) / channel_length) / 0.2, 0, 1)`. Use the effective cell length divided by the tracking speed for each crossing time. After a complete crossing, continue at the trial velocity of the face reached. Interpolate the previous accepted velocities where the remaining time places the departure between faces. Use the previous boundary velocity if the path leaves an external upstream face.

| Plan | Seed observations | Max seed-speed difference (ft/s) | Reach departures | Max departure difference (ft/s) |
|---|---:|---:|---:|---:|
| JunctionHydraulics p04 FV | 72 | 1.776e-15 | 56 | 4.441e-16 |
| 3ReachUnsteady p02 FV | 102 | 8.882e-16 | 96 | 8.882e-16 |

The departure gate uses two traced timesteps per plan and supplies the effective transport lengths, trial face velocity and area, and previous accepted velocity. A separate gate constructs the effective lengths from the trial stages. Weight each zone's sidecar reach length by the wet area of that zone summed across the two bounding faces, then divide by the total area across zones. This reproduces all 72 sampled JunctionHydraulics lengths bitwise and matches 102 3ReachUnsteady lengths within 5.684e-14 ft.

In the downstream-flow junction cases, the shortest opposing branch supplies the starting velocity and area for the entry-speed blend. Track across the junction into each positively flowing upstream branch using its junction length and the entry speed. When a trajectory leaves the junction, restart it in the upstream reach with the ordinary-face seed. Weight the resulting velocities by the trial discharges of the incoming branches. For a sampled path that remains inside the split, scale the uniform junction weights by the fraction of the half-length to the nearer endpoint and add the remaining weight to the entry face. This reproduced the 22 observed junction-entry speeds bitwise and 44 departure velocities within 8.882e-16 ft/s using the captured trial state. The first-pass gate computes the initial transport state and these trajectories from the startup profile.

The Windows JunctionHydraulics trace captured the first two pressure passes and the three junction weights. In the Windows assembly experiment, both passes matched all measured face stages, wet areas, trial flows and trial velocities bitwise. The second pass differed at face 6, with a computed departure of 2.9536321103822596 ft/s and a native value of 2.9536321103822600 ft/s. The native interpolation divides each weight by the accumulated weight sum before multiplying by the velocity. The second-pass weights summed to 0.9999999999999999 in double precision. Applying that normalization to the captured weights reproduces the native face-6 departure bitwise. A whole-plan trial of normalized interpolation with the Windows assembly still returned L2 on both plans. The face and weight captures are in `p3/round2/windows-capture/captures/JH_p04_fv/p3-face` and `p3-bary`.

### Junction arm crossing

In the Linux 7.0.1 ELF, `advection1d_mp_advtrackjunction_` first tests the remaining time against the entry-arm length divided by the absolute tracking speed. A path that stops on that arm passes `time * speed` as the distance for the junction weights. A path that reaches the junction center subtracts that travel time and tests the time left against each outgoing tracking arm. For a departure before the end of that arm, subtract `time_left * speed` from the arm length to obtain the distance measured from the branch face. All operations are float64. Using the first-arm and second-arm calculations with the appropriate arm length reproduced all eight traced weight vectors inside the JunctionHydraulics split bitwise. The combined-length shortcut reproduced six.

`gridgeometry1d_mp_computebarycoords_` divides the distance by the arm length, multiplies that fraction by the reciprocal of the number of incident faces, and adds `1 - fraction` to the entry-face weight. `gridgeometry1d_mp_baryinterpcellvelplunge_` accumulates the eligible face weights and, on the nonzero-sum path, divides each eligible weight by that sum before multiplying by the previous velocity. It adds the products in incident-face order. This reconstruction matches all eight Linux 7.0.1 departures inside the split bitwise. Omitting normalization differs by one ULP in one of the eight cases. The Windows split samples also exercise normalization. The short 3ReachUnsteady trace contains no departure inside the confluence. For paths continuing through the junction, the ELF weights eligible branches by discharge and the projection between branch directions. The current wet gate covers the two retained geometries. [Paired output comparisons](P3-02-continuity-and-solvers.md#paired-plan-gate)

## Step and iteration observations

Evaluate the pressure bathymetry at the time-centered cell stages. The ordinary face takes the larger adjacent stage unless a shallow drop in the flow direction activates the smoothing curve. For upstream depth `h` and bed drop `d > 0`, set the base stage to the larger of the face bed and downstream stage. Its depth relative to the upstream bed is `h_base`. The smoothed stage is `base + (h² - h_base²) / (2d)`, blended back to the upstream stage for `d < h < 2d`. This projection matches all 66 JunctionHydraulics and 72 3ReachUnsteady sampled stages bitwise.

Recover interior discharge from the solved stage gradient for each zone. Evaluate each gradient as the upstream stage times inverse length minus the downstream stage times inverse length. Multiply each gradient by its zone area, sum the three contributions and multiply by `dt * g`. Add the departure velocity times total face area, then apply the resistance multiplier to the sum. Dividing this discharge by the current pressure area gives the solved velocity. With traced states the discharge calculation matches all 72 sampled JunctionHydraulics values bitwise and 98 of 102 sampled 3ReachUnsteady values within 2.274e-13 cfs. The next trajectory uses the average of the previously accepted velocity and the just-solved velocity. Its area averages the previously accepted area and the preceding pressure-pass area. The mean velocity agrees with the native feedback samples within 4.441e-16 ft/s. On acceptance, carry the final pressure area to the next step at all faces. Flow inlets post the prescribed float32 velocity.

The wet-step test starts from the pre-solve bundles and compares the accepted stages, face discharge, face velocity and outer change after every step. The maximum stage difference across both plans and backends is 1.961e-12 ft. The maximum discharge and velocity differences are 3.008e-9 cfs and 6.373e-12 ft/s. The test matches the inner and outer iteration counts at each of the 1,748 time steps. JunctionHydraulics takes 1,407 outer passes and 1,513 inner solves. 3ReachUnsteady takes 1,338 outer passes and 1,378 inner solves.


The Linux 7.0.1 trace recorded 884 JunctionHydraulics calls to the 1D timestep routine, comprising 20 warm-up steps and 864 simulation steps. It recorded 864 calls for 3ReachUnsteady. Both runs use a 300 s step. The fixed-step Rust schedule reads the computation interval, time window and warm-up count from the bundle. It uses zero elapsed hours for hydrograph lookup during warm-up and accumulates the step length in double-precision hours through the simulation. That schedule reproduces all 2,612 native inlet discharges bitwise. The routine updates hydraulic controls, loops through successive face coefficient calculations and inner cell corrections, and evaluates the volume balance once per step. The trace contains 1,407 JunctionHydraulics and 1,338 3ReachUnsteady face coefficient frames.

Both native output files have zero in the `Number of Iterations` column for the tested runs, including rows that took multiple solves. The accepted native outer stage change, rounded to float32, matches all 865 traced JunctionHydraulics and 864 traced 3ReachUnsteady computation-block `1D Iteration Error` values. The JunctionHydraulics comparison includes the final warm-up step at time zero. The outer continuation rule includes a cumulative linear solve limit, and the inner rule uses the maximum normalized residual. [P3-02](P3-02-continuity-and-solvers.md)

### MixedFlow follow-up

On a one-core Windows 7.0.2 MixedFlow p02 FV capture, the Rust diagnostic with MKL matched the first correction and the first two matrices bitwise. The second pass still had bitwise cell stages, face stages, trial velocities and pressure areas. Fourteen of the 153 departures differed by up to 1.776e-15 ft/s. The second RHS differed in 17 of 152 entries and by up to 2.199e-10 ft³ at the downstream cell. Reconstructing that RHS with the traced Windows residual subtraction order recovered the outlet value bitwise. The remaining 14 RHS differences were within 1.819e-12 ft³. The record is in `p3/round4/mixed-first-mkl-diff.txt`, `mixed-feedback.txt` and `mixed-reduction.txt` on the validation host.

The whole-plan MKL diagnostic matched 32 of 51 datasets and reached a maximum WSE difference of 0.0242844 ft. It took 341.321 s once on the heavily loaded validation host host, including 341.098 s in the hydraulic loop. The native one-core baseline unsteady times were 7.953 and 8.375 s. The later selective native run completed but did not attach, so it yielded no hydraulic trace at row 1337. The output comparison and capture receipts are in `p3/round4/mixed-threshold-compare` and `p3/round4/mixed/captures/Mixed_p02_fv/windows-threshold`.

Round 5 captured 25 selected solve steps, 41 sparse systems and 82 Newton evaluations from the one-core Windows 7.0.2 run. The traced HDF matches the retained native reference at L1. Independently restarting individual steps with the captured float64 state kept the sparse matrices bitwise through steps 1443–1447. At step 1444, the largest difference was in the inlet face stage, 0.00372925 ft, and the inlet velocity feedback. The [initial-bracket correction](P3-01-grid-and-boundaries.md#mixedflow-inlet-before-and-during-the-rising-limb) removed that sampled difference. The known-stage boundary was enabled for the diagnostics. The whole-plan MKL result after the correction matches 32 of 51 datasets, with maximum WSE difference 0.0205536 ft. The first computation-block iteration-error difference above 0.001 ft moved from row 1445 to row 1523. The diagnostic solve and write took 3.954 s, including 3.731 s in the loop, under load. The traced native launch-through-completion took 33.24 s. At that checkpoint the CLI still refused the full prescribed-stage FV plan.

At solve step 1524, corresponding to computation row 1523, the post-fix trajectory enters with up to `7.923408801957521e-06` ft of cell-stage drift and matches the native inlet stage bitwise. The first outer change is `0.020007687837249932` ft in native and `0.019996701047929832` ft in Rust. Native continues across the 0.02 ft threshold and accepts the second pass. A Rust restart from the captured native state also takes two passes and matches the accepted stages within `7.105427357601002e-15` ft. The one-step replay and the trajectory comparison are in `p3/round5/rising-roll-compare.txt` and `p3/round5/trajectory-diff.txt`. The follow-up native HDF is L1 against the reference and its traced launch-through-completion took 46.64 s.

The alternative MKL diagnostic combines the upper-anchored area inversion with the captured Windows pressure and residual arithmetic. It matches 33 of 51 datasets, with maximum WSE difference 0.00974274 ft and relative flow error 0.00127742 against the L2 limit 0.001. The first iteration-error difference above 0.001 ft moves to zero-based row 10482. Its solve and write took 4.184 s, including 3.949 s in the loop, under load. This trial remains outside L2 and the isolated inversion fails the paired faer gate. The report is `p3/round5/mixed-inverse-windows-mkl-compare`.

The earliest traced hydraulic discrepancy is still the 14 ordinary-reach departures at step 1, pass 2. The extra native departure trace reproduced the native result file and collected six startup systems. The Windows junction barycentric hook yielded no ordinary-reach weights. The tested seed blends, direct and reciprocal travel fractions, and alternate interpolation orders did not improve the 14-value result. The evidence is in `p3/round5/departure-followup` and `p3/round5/pass2-two-weights.txt`. The matching first system and seeded late steps give no evidence for applying the finite-difference LPI scaling to these FV equations.

### Round 6 MixedFlow replay

A new one-core Windows 7.0.2 trace captured the prior float64 stages, face velocities and face areas at every solve through step 1526. One-step restarts and a free roll from the startup state located the earliest accepted-state difference at step 1. The original solver differed in 150 cell stages, up to 61 ULP or 8.669e-13 ft. The native trace took 42.04 s through RAS Commander under load.

After a complete ordinary-cell crossing, the backward trajectory reconstructs the speed by multiplying the reached face's trial velocity by its lagged area and dividing by that same area. This operation matched all 153 departures in step 1, pass 2, including the 14 one-ULP differences. The Windows pressure residual subtracts the trial volume before subtracting the pressure product. Together these two changes reproduced the complete first accepted state bitwise. The selective tracking trace took 67.90 s through RAS Commander under load.

The Linux 7.0.1 bathymetry update uses oneMKL VML power and division for Manning conveyance. Its velocity postprocessor uses VML division again when recovering velocity from discharge and area. The native Windows captures differed from scalar division in seven sampled accepted velocities. The oneMKL 2026.1 VML division matched all of them. The first divergence with VML power and both divisions moved to step 497. At that step a float32 downstream ghost stage differed by one ULP. Convert both sample times to hours before subtracting them in the stage interpolation denominator. With that change the free roll matched every captured accepted cell stage, face velocity and face area through step 1525. The stage change at step 1524 selected two passes on both engines.

The full oneMKL diagnostic then matched 51/51 result datasets bitwise. Counting the startup step for the volume summary and taking the starting reach volume from the steady profile reduced the remaining differences to six summary attributes. Both reported boundary totals are one float32 ULP below native, and the volume error differs by 1.4991e-5 acre-ft. This whole-file comparison is L2. The Rust diagnostic solve and write took 4.312 s once under load. Retained native unsteady times were 7.953 and 8.375 s. Evidence is under p3/round6 on the validation host. The Windows engine SHA-256 is 5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f.

The production gate reached whole-file L1 on MixedFlow p02 FV with oneMKL 2026.1. For this prescribed-stage path, evaluate the starting reach volume before the startup solve and include that solve in the boundary budget. Convert the time increment in hours to float32. The reported boundary totals use that hour value promoted to float64. For the volume error, convert the float32 hours to seconds with a float32 multiplication by 3600, then evaluate each boundary volume in float32 before accumulating it in float64. Keep the cumulative time-series flow volumes on the simulation clock. The release solve and write took 4.226 s under load, with 3.996 s in the hydraulic loop. All 51 datasets and nonvolatile summary attributes matched native. The report is p3/round6/mixed-release-check/mixed-mkl on the validation host.

## Submerged crossing rating

The sampled Linux 7.0.1 forward submerged branch selects two curves that bracket the trial tailwater. Form each tailwater weight by dividing its distance from the opposite curve by the bracket width, in float32. When headwater is at or below the upper tailwater or at or above the lower curve's maximum headwater, apply the same head drop to both curve tailwaters. Invert each curve using the upper-anchored expression and blend the discharges and headwater slopes. The tailwater slope is the negated headwater slope.

The other sampled branch forms the sorted union of the two curves' discharge knots and blends both curves' headwater at every knot. Invert the blended curve for discharge and headwater slope. For the tailwater slope, divide the difference of the two independently inverted discharges at the trial headwater by the bracket's tailwater width. The common-discharge inverse follows the descending knot search and interpolates from the lower discharge. Multiply the float32 head offset by the flow interval before dividing by the head interval. Compute the headwater derivative by dividing the flow interval by the head interval. The sampled three outputs agree bitwise at all 21 active transient rating calls in the 3ReachUnsteady p01 trace.

on the validation host, set `FAST_UNSTEADY_Q1D_CROSSING_JH_P01`, `FAST_UNSTEADY_Q1D_CROSSING_JH_P02` and `FAST_UNSTEADY_Q1D_CROSSING_3R_P01` to the three pre-solve bundle HDFs under `p3/round3/derived`. Set `FAST_UNSTEADY_Q1D_CROSSING_CAPTURE` to `p3/round6/three-reach-crossing-ratings.json`, reduced from the Linux trace by `p3/round6/crossing-fixtures.py`. Run `cargo test --release --locked -j 2 -p fast-unsteady-fv1d --no-default-features --test crossing_oracle -- --ignored --nocapture --test-threads=1`.

The native setup assigns boundary type -9 only to each upstream crossing face. `q1d_compute_ib_a_` stores the rating discharge and derivatives as float64 after evaluating them in float32. It resets the outer convergence check when `rating_q > 0.0001` cfs and `abs(rating_q - upstream_face_q) / rating_q > 0.001`. The component evaluates this relative flow check in float32. Native inner assembly for this face type still uses zoned face areas and stage-gradient terms. The following sections cover the free-flow and warm-up components and the experimental coupling of the rated flow to the outer solver. Windows 7.0.2 remains the whole-file oracle for the three crossing plans.

### Crossing rating selection and warm-up

The Linux `rchy_q1d_` routine selects the higher stage as headwater. At or below the free-curve starting headwater it returns zero flow and zero derivatives. It inverts the free-flow curve with the lower-anchored float32 interpolation used by `yiint_`. The in-range submerged response is selected when it is smaller than the free flow. When the tailwater leaves the family or the headwater exceeds the upper neighbor's terminal stage, the routine uses the free-flow response. For the common-discharge interpolation, the tailwater derivative is the difference of the two upper-anchored inverse flows divided by the tailwater interval.

`us_flow_get_time_delta_` derives the initial-flow weight from the remaining warm-up steps. For a warm-up of at least ten steps, let `split = total_steps / 3` rounded down. When `remaining >= split`, calculate the float32 ratio of `pow(remaining - split, 0.3)` to `pow(total_steps - split, 0.3)`. At ratios at least 0.9, let `offset = ratio - 0.9` and use `(sqrt(ratio) * offset) / 0.1 + (1 - offset / 0.1) * ratio`. At smaller ratios, multiply by the clamped value of `(remaining - split) / split`. For an increase over steady flow, blend with that weight on the original flow. The two rating derivatives retain their unblended values.

The resulting discharge and both derivatives matched 45 JunctionHydraulics p01 samples from the first two warm-up steps bitwise. Twenty-eight of the discharges use the warm-up blend. The original 21 3ReachUnsteady p01 samples also remain bitwise. on the validation host, set `FAST_UNSTEADY_Q1D_CROSSING_JH_CAPTURE` to `p3/round7/junction-crossing-ratings.json` and run the existing crossing oracle command. This gate uses supplied cell stages and steady flows. The component also reproduces all 648 transient bridge and culvert discharges bitwise at the sampled Windows result stages on the three plans. The test reads all 72 noninitial base-output samples per crossing and uses the same Windows results as the steady-profile check. The full-plan comparison below quantifies the remaining transient and output differences.

The computed startup gate reads each bundle and computes the steady face profile with its rated crossings. It matches the 20 Windows time-zero cross-section elevations and 20 discharges bitwise for each of 3ReachUnsteady p01, JunctionHydraulics p01 and JunctionHydraulics p02 FV. Set the three corresponding environment variables with the suffix `_RESULT` to their retained Windows HDFs and run `crossing_oracle`. The transient rating gates use the Linux reference, and the computed steady-profile gate uses Windows 7.0.2 at one core.

## Finite-volume results schema

The Windows 7.0.2 one-core FV files each have 51 unique datasets and 64 dataset paths under `Results/Unsteady`. The computation block's global `Cross Section Only` hard-links the geometry dataset. The DSS hydrograph block's `Summary Output` hard-links the base summary group. Relative to the corresponding FD files, each of the three output blocks adds one `Unsteady Time Series/Cross Sections/Cells` dataset. The writer adds those datasets and both hard links through `computed_fv1d` with one input stage row per computation step. The base and DSS output blocks sample those rows at their respective output intervals.

| Output block | JunctionHydraulics shape | 3ReachUnsteady shape |
|---|---|---|
| Base Output | (73, 13) | (73, 21) |
| DSS Hydrograph Output | (73, 13) | (73, 21) |
| DSS Profile Output | (37, 13) | (37, 21) |

The datasets are float32 in feet and have an unlimited first dimension, one chunk, gzip level 1 and no attributes. Real cells use matrix order. The three additional columns in the sampled runs copy the real cell next to each external boundary. The hydrograph block's rows matched base output, and the profile block's rows matched every other base output row on these plans. The writer test supplies native base cell rows and independently writes and reopens the file. It checks all dataset paths, shapes, types and attribute names, and verifies the cell data in all three blocks bitwise. The other hydraulic datasets use FD values to exercise the common writer. The production FV path supplies the independently computed cell histories, pressure face stages, accepted face discharges and total velocities. It reuses the 1D writer for output sampling, cumulative flow and stage/flow envelopes, velocity flow distribution and volume accounting. Write zero for the channel velocity in the time series. At the initial row without warm-up, seed the channel envelopes with the initial discharge divided by the channel area. At each base output time, including time zero, update the velocity flow-distribution envelopes.

### JunctionHydraulics iteration-error exception

The one-core Windows HEC-RAS 7.0.2 comparison returns L1 for both 3ReachUnsteady p02 FV backends and L2 for both JunctionHydraulics p04 FV backends. The native engine SHA-256 is `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f`. The sole difference per JunctionHydraulics file is in `Results/Unsteady/Output/Output Blocks/Computation Block/Global/1D Iteration Error`.

| Backend | Zero-based index | Native float32, ft (bits) | Rust float32, ft (bits) |
|---|---|---|---|
| MKL | `[861, 0]` | `5.163662081031362e-06` (`0x36ad4385`) | `5.1636625357787125e-06` (`0x36ad4386`) |
| faer | `[864, 0]` | `3.874363869726949e-07` (`0x34d000da`) | `3.8743644381611375e-07` (`0x34d000dc`) |

Round 5 tested the captured Windows pressure reduction and residual subtraction order on the current MKL branch. The trial remained L2, with three differences in the same dataset and a maximum of `2.2737367544323206e-13` ft. The paired gate uses the production arithmetic above. Its reports and the discarded trial are in `p3/round5/paired-exact-allowance` and `p3/round5/jh-windows-residual-compare` on the validation host.

## Reproduce the component gate

The reduced `feedback.json` fixtures use the `wave6` velocity, area and stage feedback traces. The `inlet.json` fixtures use the `wave8` boundary measurements. The `accepted.json` fixtures use the final `wave9` states, one row per completed step.

on the validation host, set `FAST_UNSTEADY_Q1D_TRACE_ROOT` to `the configured working directory`. Each case subdirectory contains `components.json`, `advection.json`, `lengths.json`, `convergence.json`, `outer.json`, `startup.json` and `junction.json`. The first RHS, effective lengths and ordinary departure fixtures use the follow-up traces retained in `wave2`. The normalized inner residuals use the full `wave3` traces. The outer decisions and starting velocities use `wave4`, and the junction data use `wave5`. Use the two pre-solve HDF environment variables and the MKL settings documented in [P3-02](P3-02-continuity-and-solvers.md). Run:

```powershell
cargo test --release --locked -j 4 -p fast-unsteady-fv1d --features mkl-link --test face_state_oracle -- --ignored --nocapture --test-threads=1
```

For the writer test, also set the two FV oracle paths from P3-02 and set `FAST_UNSTEADY_JH_BUNDLE` and `FAST_UNSTEADY_3R_BUNDLE` to the corresponding P1 FD pre-solve bundles. Run `cargo test --release --locked -j 4 -p fast-unsteady-fv1d --test results_oracle -- --ignored --nocapture`.

The native Linux ELF SHA-256 is `caae44088b52fb66cbfd7eeca92d0ec8a3f5d7abff2c03eea05e7fca344c250f`. The corresponding Windows executable SHA-256 and linear-solve timings are in P3-02. The Linux diagnostic wall times, 136.012 s and 197.724 s respectively, include per-step tracing and file transfer within the container. The accepted-step test reports the elapsed Rust hydraulic loop, excluding bundle loading, cross-section output and HDF writing.


### Crossing momentum and convergence

For the rated upstream face, use the normal zoned gradient volume from the trial stages. Form the denominator as the sum of `(dt * g) * gradient_volume`, the rated discharge, and the wetted area times the departure velocity minus the previous accepted face velocity. Divide the rated discharge by this denominator and use it to correct the ordinary friction multiplier. Keep the ordinary multiplier if the denominator magnitude is below 1e-10. Otherwise divide the quotient by the larger of 1e-10 and the ordinary multiplier. Use a correction of 1 for a negative ratio or negligible ordinary multiplier, cap the correction at 10, and multiply it back by the ordinary multiplier. This follows the Linux 7.0.1 face-friction override path. Apply the adjusted multiplier to both the time-integrated pressure coefficients and the recovered discharge.

When a rating discharge greater than 0.0001 cfs is out of balance with its upstream face by more than 0.001 relative, the outer solver checks the stage tolerance. Evaluate this flag on the trial state that assembled the current pass. The convergence logic also checks the solve cap and zero stage correction regardless of the crossing flag. [Sparse-system and outer-limit evidence](P3-02-continuity-and-solvers.md#rated-crossing-first-system-and-outer-limit)

At a confluence in the rated cases, use the incoming branch with the largest resolved forward discharge to seed the downstream face departure speed. Use the ordinary discharge-weighted branch blend if the departure crosses the junction. The selected branch and seed match all ten first-step JunctionHydraulics pass traces at the first face downstream of the confluence. The linked oneMKL crossing path uses the same reached-discharge reconstruction and residual arithmetic as the qualified prescribed-stage path.

### Crossing whole-file diagnostics

The experimental Rust path reads native rating families and computes the startup and timesteps. It writes the bridge and culvert series on the base, DSS hydrograph and DSS profile cadences. Native uses the last rating evaluation for the transient crossing results and the steady face stages and flows for a cold time-zero row. Exclude crossing spans from the reach storage accounting. The three comparison files have all 60 dataset paths, shapes and types from the one-core Windows HEC-RAS 7.0.2 references.

| Plan | Backend | Whole-file result | Bitwise datasets | Maximum WSE error | Maximum relative flow error | Rust solve and write | Retained native unsteady pair |
|---|---|---|---:|---:|---:|---:|---:|
| 3ReachUnsteady p01 FV | faer 0.24.4 | Fails L2 | 31/60 | 0.0111465 ft | 0.0670545 | 0.117 s | 3.766 / 1.563 s |
| 3ReachUnsteady p01 FV | oneMKL 2026.1 | L2 | 31/60 | 0.000236511 ft | 0.000217504 | 0.651 s | 3.766 / 1.563 s |
| JunctionHydraulics p01 FV | faer 0.24.4 | Fails L2 | 29/60 | 0.0240402 ft | 0.0671225 | 0.112 s | 1.688 / 9.297 s |
| JunctionHydraulics p01 FV | oneMKL 2026.1 | Fails L2 | 29/60 | 0.0240402 ft | 0.0671215 | 0.694 s | 1.688 / 9.297 s |
| JunctionHydraulics p02 FV | faer 0.24.4 | Fails L2 | 29/60 | 0.0240402 ft | 0.0671225 | 0.119 s | 2.438 / 1.672 s |
| JunctionHydraulics p02 FV | oneMKL 2026.1 | Fails L2 | 29/60 | 0.0240402 ft | 0.0671215 | 0.711 s | 2.438 / 1.672 s |

The one-shot parity receipts were taken under load. validation host report directories are `p3/round7/<case>-<faer|mkl>-rating-product-compare`. Correcting the common-discharge interpolation moved the first 3Reach oneMKL computation-block difference from step 63 to step 230 and removed all sampled rating discrepancies at matching stages. One-core Linux 7.0.1 and Windows 7.0.2 first differ in this diagnostic at step 233. Their capped-step trajectories diverge during the peak. Both JunctionHydraulics plans now pass the volume-error gate on both backends and miss the stage and flow gates. The bridge and culvert CLI capability remains refused pending qualification. To reproduce the comparison, set `FAST_UNSTEADY_Q1D_CROSSING_BUNDLE` and `FAST_UNSTEADY_Q1D_CROSSING_OUTPUT` and run `write_crossing_results` in the ignored `results_oracle` tests with faer or linked MKL.

#### Round 9 Windows divergence capture

Two owned one-core Windows HEC-RAS 7.0.2 runs captured 3ReachUnsteady p01 FV through `RasCmdr.compute_plan`, with Frida attached by PID. The first run recorded the per-Newton system for steps 222–234 and the step-start state for every step through 236; it took 33.31 s with tracing. The second recorded steps 7–9 and took 17.07 s. Each run held the shared lock only for its own run, and both scheduled tasks were unregistered. The engine SHA-256 is `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f`. Evidence is under `p3/round9/captures/3R_p01_fv/{cap-window,cap-step8}` on the validation host.

- **Carried discharge.** The first outer pass of a rated step uses the previous step's accepted face discharge as its trial discharge, not the previous velocity times the lagged area. Windows face lane `e0` and the Linux 7.0.1 step-object lane `e0` both equal the prior accepted discharge at every face. `p3/fv1d@fc06e04` carries it in `WetStepState` for rated crossings only.
- **First divergence.** Rust and Windows step-start stages are bitwise through step 8. Step 8 is not capped: it takes 2 outer passes and 4 Newton evaluations. Its first Newton system differs only in the source terms of rows 1 and 14, by 1.455e-11 ft³. Those rows share face 15, the first face below the junction, whose departure velocity is 2.798901890176519 ft/s on Windows and 1 ULP lower in Rust. The second pass matches Windows. Step-start differences then grow from 4.3e-14 ft at step 9 to 1.9e-11 ft at step 222. The capped steps from 226 amplify that drift until it shows in the float32 iteration error at step 230.
- **Junction arm weights.** In the Linux `advection1d_mp_advtrackjunction_`, each arm's weight is `(|q_i| / S) * c_i` with `S = Σ |q_j| * c_j`. Here `c_i = -(x_e * x_i + y_e * y_i)` is formed from float32 junction face normals promoted to float64, stored at junction-data offsets `0xa0` and `0xe8`. In-junction positions use `gridgeometry1d_mp_computebarycoords_` with fraction `distance / length`. The normals are not in any input file of the run folder, so native computes them in memory. Rust weights by `q_i / Σ q_j`. Scanning a common factor `c` against the four face 15 and 16 samples fit no single value. The normals' computation is the next archaeology target.
- **Cap and relaxation.** The capped steps make 20 one-solve outer passes. Native applies the PARDISO correction with unit weight: across all 200 Linux solves, `stage + correction` reproduces the next stage within 1.4e-14 ft, while a 0.7 relaxation misses by 0.059 ft. At the limit, native restores the best-error pass and recomputes the accepted flows with the last pass's frozen coefficients. The rating derivative enters only through the rated face's momentum multiplier, which matched Windows lane `1ae0` and Linux lane `1b0` bitwise in every compared pass.
- **Linux reduction order.** The Linux 7.0.1 trace sums the four-entry junction row in reverse. Windows 7.0.2 uses the `(p0 + p2) + (p1 + p3)` grouping that Rust implements. The Linux trace therefore cannot validate residual reduction order.

Whole-file results with the carried discharge against the retained Windows one-core files (single receipts under load):

| Plan | Backend | Result | Bitwise datasets | Max WSE error | Max relative flow error | Rust solve and write | First iteration-error difference |
|---|---|---|---:|---:|---:|---:|---:|
| 3ReachUnsteady p01 FV | oneMKL 2026.1 | L2 | 31/60 | 0.000236511 ft | 0.000185588 | 0.764 s | step 230 |
| 3ReachUnsteady p01 FV | faer 0.24.4 | Fails L2 | 31/60 | 0.0111465 ft | 0.0670548 | 0.110 s | step 230 |
| JunctionHydraulics p01/p02 FV | oneMKL 2026.1 | Fails L2 | 29/60 | 0.034256 ft | 0.0671214 | 0.710 / 0.712 s | step 209 |
| JunctionHydraulics p01/p02 FV | faer 0.24.4 | Fails L2 | 29/60 | 0.0341187 ft | 0.0671223 | 0.121 / 0.107 s | step 212 |

The first iteration-error steps are unchanged from `c14cc99`. The JunctionHydraulics peak errors changed because a ULP-level difference passes through the capped steps. They do not measure distance from native. Reports are in `p3/round9/<case>-<backend>-carryq` on the validation host.

#### Round 10 native junction transit

`Junction Face Normals`, `Junction Branch Lengths` and `Junction Face and Orientation Values` are read by `gridgeometry1d_mp_readjunctiondata_`, but no HEC binary writes them. For Q1D, `jobinit_q1d_` fills them in memory.
- **Normals.** For each arm on the multi-reach side the normal is `(sinf(a), cosf(a))` promoted to float64. Here `a` is the float32 junction angle multiplied by the float32 constant 0.017453292. Arms on the opposite side are negated. The trunk normal is `(0, -1)` at a confluence and `(0, 1)` at a split. The arm factor `c_i = -(n_e · n_i)` is therefore exactly 1.0 for the zero or blank angles in every 3ReachUnsteady and JunctionHydraulics geometry.
- **Branch lengths.** With `h = 0.5f * min(L)` in float32, each arm on the multi-reach side stores `(f64)(L_i - h)` and the trunk stores `(f64)h`.

The arithmetic in `advection1d_mp_advtrackjunction_` is:
1. If `L_e / |v| > t`, the departure is the junction-cell interpolation at fraction `t|v| / L_e`, with weight 1.
2. Otherwise set `t1 = t - L_e/|v|`. Over incoming junction faces in junction-face order, form `S = Σ |q_j| c_j` and weight each arm by `w_i = (|q_i| / S) * c_i`.
3. If `L_i/|v| > t1`, the arm contributes the junction-cell interpolation at fraction `(L_i - t1|v|) / L_i`. The extra weight goes to the entry face.
4. Otherwise the arm tracks back along the reach for `t1 - L_i/|v|`, and its contribution is `w_i` times the linear departure.
5. The face velocity accumulates `0 + departure_i * w_i` in junction-face order.

`gridgeometry1d_mp_baryinterpcellvelplunge_` divides the junction-cell weights by their sum when that sum exceeds 0.001.

The 3ReachUnsteady p01 step-8 operands reproduce the Windows face-15 departures bitwise: 2.798901890176519 ft/s on pass 1 and 2.798369729862325 ft/s on pass 2. The previous single-crossing calculation is one ULP lower on pass 1, because the arm-0 remaining time changes from 281.5401824099886 s to 281.54018240998863 s. `advection::native_junction_tests` records the replay.

With the transit enabled on rated crossings (`p3/fv1d@a75fb82`), the Rust MKL Newton systems for steps 7–9 match all 12 Windows systems bitwise. Step-start stages match through step 50. At step 51 all 18 cells differ by up to 2.842e-13 ft with one sign.

The ordinary JunctionHydraulics p04 and 3ReachUnsteady p02 plans keep the earlier transit. Enabling it there turned 3ReachUnsteady p02 MKL L2 at the recorded row-205 iteration error, 4.657e-10 ft.

#### Round 10 arm discharge reconstruction

An owned one-core Windows 7.0.2 capture of 3ReachUnsteady p01 steps 49–51 (21.8 s with tracing) found the first post-step-8 difference at step 49, pass 2. The face-15 departure was 2.91539467178112 ft/s in Rust and 2.9153946717811197 ft/s natively. Both arms track past their junction-adjacent face. Rust called the ordinary reach tracker for the arm walk, which carries the reached face's trial velocity. Native reconstructs the reached trial discharge, `(v * A) / A`, on each arm, as it does on the entry reach. With that reconstruction, all six independent Windows face-15 and face-16 junction departures in steps 49–50 match bitwise. `advection::native_junction_tests::confluence_departure_matches_windows_step_49_pass_2` replays the pass-2 sample.

With the change (the commit after `p3/fv1d@a75fb82`), the Rust oneMKL step-start stages match the retained Windows step-start record through step 174. That record now covers steps 1–224 and combines the round 9 window and the round 10 captures. Before the change, the first difference was at step 51.

A second owned capture of steps 173–175 (13.7 s) finds the next difference at step 173, pass 2, face 16. The Rust value is 2.782337431717387 ft/s and native is 2.7823374317173863 ft/s. In this sample both arms depart inside their junction-adjacent cells. Every input matches the Windows lanes: both arm trial discharges (lane `e0`), the arm trial velocities and areas (lanes `1930` and `2978`), and the entry speed. A shift of one ULP in either arm's departure reproduces native. Evaluating that cell as `down + f * (up - down)` fits this sample, but it contradicts 684 reference junction calls from steps 1–174 and moves the first step-start difference back to step 30. Variants in the arm speed length, the fraction form, and how the remaining time is formed also fail on the references. In the Linux 7.0.1 ELF, `advtrackjunction_` computes the arm departure speed inline and hands every arm walk to `advtracklinear_`. That routine, like `addtrkresults_` and `advfromface_`, only records departure points: weight, cell and `computebarycoords_` weights. The routine that evaluates the recorded points is the next archaeology target.

Whole-file results against the retained Windows one-core files (single receipts under load):

| Plan | Backend | Result | Bitwise datasets | Max WSE error | Max relative flow error | Rust solve and write |
|---|---|---|---:|---:|---:|---:|
| 3ReachUnsteady p01 FV | oneMKL 2026.1 | L2 | 31/60 | 0.00063324 ft | 0.000179182 | 0.641 s |
| 3ReachUnsteady p01 FV | faer 0.24.4 | Fails L2 | 31/60 | 0.0111465 ft | 0.0670518 | 0.101 s |
| JunctionHydraulics p01/p02 FV | oneMKL 2026.1 | L2 | 30/60 | 0.00025177 ft | 0.0000500168 | 0.682 / 0.679 s |
| JunctionHydraulics p01/p02 FV | faer 0.24.4 | Fails L2 | 29/60 | 0.0343857 ft | 0.0671202 | 0.108 / 0.116 s |

The JunctionHydraulics oneMKL volume error is 0.44592 acre-ft, against 0.445978 natively. These whole-file figures come after the capped-step amplification and do not measure distance from native. Retained native unsteady times were 3.766/1.563, 1.688/9.297 and 2.438/1.672 s. Reports are in `p3/round10/g2` on the validation host.

#### Round 11 junction branch lengths

The branch lengths used by `advtrackjunction` are not fixed. `equivlength1d_mp_updateequivlengthall_` refreshes them on every outer pass, in the same loop that forms the area-weighted cell lengths. For a junction cell with `n` incident faces, it works as follows:

1. Sum each zone's wet area (channel, left overbank, right overbank) over the junction faces in junction-face order, starting from zero. Divide each sum by `n` to get `mean_z`.
2. If `(mean_ch + mean_l) + mean_r` is below `1e-12`, keep the previous lengths.
3. For each branch face `k`, set `w_z = (mean_z + A_z[k]) * 0.5`.
4. Compute `L_k = ((len_k*w_ch + len_k*w_l) + len_k*w_r) / ((w_ch + w_l) + w_r)`. Here `len_k` is the zone length of the branch, the float32 `L_i - h` (incoming arms) or `h` (entry) that `jobinit_q1d_` stores for all three zones.

The result differs from `len_k` by a few ULP whenever more than one zone is wet. For example, 3ReachUnsteady p01's first junction call reads `[24.999999999999996, 35, 24.999999999999996]`, and the lengths change between passes. The entry crossing, each arm crossing, and the in-junction barycentric fraction all use these refreshed lengths.

Evidence: one-core Windows 7.0.2 3ReachUnsteady p01 step 173, captured through RAS Commander with Frida attached to the run's own engine. At the `advtracklinear` entry, arm 1's remaining time was 66.76421937209982 s natively and 66.7642193720998 s with the static length. With the refreshed lengths, the Rust oneMKL run of 3ReachUnsteady p01 and JunctionHydraulics p01 and p02 matches every Base Output time-series dataset bitwise. The `advtrackjunction` evaluator was ruled out first. In both 7.0.1 and 7.0.2, `computefaceadvvars1dall_` evaluates each stored record through `baryinterpcellvelplunge_`. For a linear cell that is `(0 + b0*v_first) + b1*v_second`, accumulated as `out += value * weight`, which is Rust's existing arithmetic.

#### Remaining crossing summary envelope

After the length fix, the only non-bitwise datasets in the three crossing plans are the six Base Output `Summary Output/Cross Sections` envelopes (maximum and minimum water surface, flow and channel velocity). The differences are confined to the cross sections that bound each culvert or bridge (0-based columns 2, 3, 9, 10, 16 and 17 in 3ReachUnsteady). The hourly time series match bitwise, but native's per-step envelope at those columns records values that are not the accepted face stage. At step 380 (1900 min), column 2 records 86.30774 ft with a flow of 1292.6241 cfs. The Rust face discharge at that step is bitwise 1292.6241, but the accepted face stage is 86.30703 ft (also native's lane value), and no captured face, cell or structure lane at steps 378–381 holds 86.30774. The capture is `p3/round11/captures/3R_p01_fv/cap-env380`. Step 380 reaches the 20-pass limit. Next step: locate the 7.0.1 routine that updates the cross-section envelope (search the callers that write the summary maxima) and capture its operands.

#### Round 12 crossing summary envelopes

The summary envelope update does not read the accepted face values directly. Native keeps a float32 node stage and node discharge per cross section between steps.

1. During each outer pass of a rated step, the crossing routine writes, for every culvert or bridge whose headwater or tailwater cell is above its bed, the float32 headwater cell stage to the upstream node, the float32 tailwater cell stage to the downstream node, and the float32 face discharge entering the pass to the upstream node. A dry crossing leaves its nodes unchanged.
2. At the end of the step, for every node, form `d = accepted - current` in float32, where `current` is the node value after the last pass.
3. The envelope stage is `(f32)((f64)stored + (f64)d)`, where `stored` is the node stage stored at the end of the previous step. The envelope discharge is `current + d` in float32.
4. Update the maximum and minimum water surface, flow and velocity envelopes from those values.
5. Store the accepted face stages as the new node stages and the envelope discharges as the new node discharges.

Ordinary nodes keep `current == stored`, so their envelope reads the accepted value. Crossing-bounding nodes read a value shifted by the last pass's trial stage. That accounts for, for example, 86.30774 ft against the accepted 86.30703 ft at 3ReachUnsteady p01 step 380. After warm-up, the first envelope update reads the last warm-up step's node values. `fv1d::node_envelope` implements this. With it, 3ReachUnsteady p01 and JunctionHydraulics p01 and p02 on oneMKL are whole-file L1 (60/60) against the one-core Windows 7.0.2 baselines.

#### Round 12 faer departure from oneMKL

A factorial run on the crossing plans (validation host `p3/round12/exp-e1..e3`) separated the solver from the arithmetic. The table gives the maximum WSE difference against the Windows baseline.

| Solver | Arithmetic | 3ReachUnsteady p01 | JunctionHydraulics p01 |
|---|---|---:|---:|
| PARDISO | `vdPowx`/`vdDiv` | 0 (L1) | 0 (L1) |
| faer | `vdPowx`/`vdDiv` | 0.00063 ft (L2) | 0.00025 ft (L2) |
| PARDISO | `powf` and `/` | 0.0111 ft | 0.00025 ft |
| faer | `powf` and `/` (before round 12) | 0.0111 ft | 0.0240 ft |

- The dominant cause was a behaviour flag, not arithmetic. The reached-discharge reconstruction on junction and reach walks (round 10) was enabled through the oneMKL arithmetic switch, so faer crossing runs never used it. It now follows the plan (crossings or stage boundaries), so oneMKL is unchanged.
- The rest comes from ULP differences in `vdPowx` and `vdDiv`, amplified through the capped (20-pass) steps. In one 3ReachUnsteady p01 run, `powf` differed from `vdPowx` in 276 of 266,806 conveyance evaluations, and `/` differed from `vdDiv` in 84 of 90,580 velocity divisions and 66 conveyance divisions. A double-double, correctly rounded pow differed from `vdPowx` in 279 cases, so `vdPowx` is not correctly rounded either. Matching those results bitwise without MKL would require reproducing MKL's vector-math rounding, which is out of scope (no MKL analysis).
- The crossing trajectories are bimodal: 3ReachUnsteady p01 lands either near 0.0006 ft or on a 0.0111465 ft branch, depending on which ULP flips occur. Do not treat a single arithmetic variant that happens to land on the good branch as a fix.
