# SWE-ELM parity

### Approved SWE-ELM L3 acceptance

Use the same US Customary plan, mesh and output times from a completed one-core
native reference, a completed eight-core run of the same native build, and the
candidate. Treat the measured cross-core differences as a plan-specific
empirical envelope. One native core-count pair supplies a comparison, with no
confidence interval. The user approved this gate as written on December 1, 2026.

- For Base Output WSE, compare physical cell-time samples wet in either native
  run. For face-normal velocity, compare all aligned face-time samples. For each
  field, require absolute signed bias, mean absolute difference, RMS difference
  and the 95th, 99th and 99.9th absolute difference percentiles to be no larger
  than their native 8-vs-1 counterparts. Report the single-sample maxima.
- Use the maximum-WSE envelope to compare per-cell peak stages and elapsed peak
  times wherever both native runs record inundation. Apply the same distribution
  checks and require coverage of those cells. Also apply the native limits to the
  absolute area-wide peak stage and peak-time differences, selecting the
  earliest saved time on a tie.
- Classify a physical cell as wet when its stage exceeds its minimum elevation.
  Compare the wet/dry cell-time mismatch count, mean and maximum per-frame area
  of the symmetric difference, and the area of the symmetric difference of the
  event inundation footprints. Weight area by mesh-cell surface area. Use the
  maximum-WSE envelope together with the Base Output wet masks for the footprint.
- Require the change in the signed volume-accounting error to fall within the
  native cross-core spread and its magnitude to stay within the larger native
  magnitude. Use acre-ft and report all three original values.

The harness evaluates the gate with `--swe-native-8` and enforces it with
`--require L3`. Each area must satisfy every gate. Existing L1 and L2 reporting
still runs for the one-core comparison.

### Chippewa p02 SWE-ELM cross-core result

The 816-hour sediment-off Chippewa p02 variant uses Windows HEC-RAS 7.0.2,
solver SHA-256 `5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f`.
One and eight native cores took 29.422 s and 206.672 s of unsteady computation.
Sequential faer 0.24.4 took 9.990 s for solve and result collection under load.

| Metric | Native 8 vs 1 cores | Sequential faer vs native 1 core |
|---|---:|---:|
| WSE p99 / p99.9 / max (ft) | 0.000427 / 0.014709 / 0.135925 | 0.000427 / 0.023865 / 0.144775 |
| Face-normal velocity p99 / p99.9 / max (ft/s) | 0.0001855 / 0.005357 / 5.719849 | 0.0001977 / 0.005511 / 5.719850 |
| Face-normal velocity RMS (ft/s) | 0.013922 | 0.013604 |
| Peak stage and time differences, 354 physical cells | 0 ft / 0 s | 0 ft / 0 s |
| Wet/dry cell-time differences | 188 | 34 |
| Maximum frame inundation symmetric difference (ft²) | 145,139 | 222,935 |
| Event inundation symmetric difference (ft²) | 0 | 0 |
| Volume-accounting error difference (acre-ft) | 0.001502 | 0.025680 |

Sequential faer is L3-fail on WSE and velocity distributions,
maximum per-frame inundation difference and volume accounting. Its volume
error is 0.309701 acre-ft versus 0.284021 and 0.282519 acre-ft in the native
one- and eight-core runs. The native eight-core control and the retained
one-core oneMKL 2026.1 result pass the proposal. The retained MKL result took
19.129 s with result collection under load and preserves whole-plan L1.

validation host receipts are under
`p4b/reports/Chippewa_p02_swe/r4-{faer,native,mkl}-l3*`.

## BaldEagle stock structure dependencies

The inventory uses the stock g03 and g01 structure records, the plan breach
cards, and the materialized result HDF breach names from the retained 30-minute
Windows 7.0.2 runs. The connection names below use the stored HDF spelling.

| Plan | Structure rows | Work required in the 2D solver |
|---|---|---|
| p05, g03 | Seven same-mesh bridge openings: Highway 120, Highway 150, Highway 150 Lowe, Highway 220, Hwy 220 Upper, Mountain Rd and Railroad Bridge. Highway 150 and Hwy 220 Upper have bridge coefficient method ID 1. The other five have ID 0. The geometry has 21 pier records. | Implement the 2D bridge geometry and loss path, including the preprocessed face and cell attachments, deck and pier layers, cloned faces and plunging-face handling. Implement each selected bridge method against its own native oracle. |
| p05, g03 | Same-mesh Lower Levee, Middle Levee, Upper Levee and Sayers Dam. Broad-crested. Sayers Dam has a two-opening scheduled sluice group and uses 2D for overflow. | Route equal-and-opposite flow across the two sides of each connection, with same-mesh overflow-face treatment for the dam, submergence/reverse flow, and internal gate momentum transfer. There is no level pool in this geometry. |
| p05, p05 | The materialized breach names are `Connection|Dam` and `UnknownType|Bald Eagle Cr.|Lock Haven|81454`. Sayers Dam is explicitly inactive in the plan breach cards. | Resolve the active records against native structure IDs and observe their runtime treatment. The retained records do not establish that either identifier binds to an active mesh connection. |
| p01, g01 | Reservoir Pool to BaldEagleCr through the ogee Dam and its two-opening scheduled sluice group. Lower Levee, Middle Levee and Upper Levee are broad-crested same-mesh connections. All four structures select 2D overflow. There are no bridge openings. | Reuse the p19 level-pool, gate and spillway route for the Dam once SWE transfer parity is established. Add same-mesh overflow routing, bidirectional wetting and submergence for the levees. |
| p01, p01 | `Connection|Dam`, `Connection|Upper Levee` and `UnknownType|Bald Eagle Cr.|Lock Haven|81454` are materialized. | Bind both named connection breaches. Implement trigger state, progression, breach discharge, changing effective crest/opening and associated mesh flux and momentum. Establish the runtime meaning of the legacy river/reach/station record before admitting it. |

P2a `45bd375` provides level-pool continuity, linearized weir transfer and
free/submerged spill arithmetic. P2b `7ea5d1c` provides scheduled gates and
1D tabulated bridge and pressure/rating paths. The current SWE experiment
reuses the pool, conventional sluice and free-ogee subset already adapted for
the 2D perimeter on p4a `ea485c0`, including its Round 6 arithmetic and result writer at `c2bd60c`. Same-mesh source/sink distribution and 2D
momentum coefficients remain specific to P4. P2b's 1D bridge tables do not
supply the 2D bridge face coefficients. P2c `2d73097` and the FD1D integration
`3e28147` still refuse `Plan Data/Breach Data`. The latter supplies qualified
lateral, gate and navigation control machinery for 1D, with no 2D breach
implementation to port.

The Linux 7.0.1 ELF distinguishes the hydraulic setup for internal
and external flow boundaries. The SWE coefficient path
`solvercoeffsv_mp_computebridgeminorlosses_` calls
`bridges_mp_computebridgefaceminorlosscoefall_`. The bridge module also
exposes cloned-face geometry, pier/deck layers and per-face loss routines.
This locates the remaining P4 work in the mesh and momentum path. Native
7.0.2 stock-plan parity remains open for both plans.

## BaldEagle p19 no-breach SWE-ELM

The 72-hour reference uses Windows HEC-RAS 7.0.2 at one core, launched through
RAS Commander 0.124.0. Native unsteady compute took 165 s and driver wall time
was 179.631 s under load. The solver SHA-256 is
`5d9efa539681a5f80830c1c4bdee43c686bb5aa22deb2e783ad2858e7e07c95f`.
The named BaldEagleCr area uses SWE-ELM, a 20 s time step and zero longitudinal,
transverse and Smagorinsky mixing coefficients. The native HDF labels the
zero-mixing path Non-Conservative. All hydraulic ordinates use US Customary
units. The project retains NAD83 State Plane Pennsylvania North in US survey
feet.

The connection delivers gate and crest discharge to the receiving cells with
no prescribed velocity injection. The native early SWE capture has a nonzero
carried gate face velocity at the next step's entry and a zero gate face
velocity at solve exit. The current pressure and characteristic solver uses
the latter as hydraulic momentum. The native carried and reported
connection-face velocities remain an output and state parity gap.

The 30-minute native trace reproduces the first four base WSE, face velocity
and pool-stage rows of the full reference bitwise. The first computational
step has a dry mesh and opens with 122 physical rows and 331 stored upper
entries. Add all 12 tailwater perimeter ghosts of the Dam to the eight
normal-depth boundary ghosts. Expand five face-adjacency layers and keep
native row order. Held native stages and this rule reproduce opening CSR
patterns of 122/331, 135/369, 135/369, 139/380, 139/380 and 139/380 for the
first six steps. The rebuilt driver uses that opening selection, then
falls back to the full grid when the existing partial-grid cap is exceeded.

The Linux 7.0.1 ELF routine `hdf_q2d_write_bc_norm_wsel_` accumulates the
absolute discharge and stage-weighted discharge in float64. Use the quotient
above the native widened float32 cutoff of `1e-5`. At negligible flow,
report the minimum face stage. Held Windows 7.0.2 normal-depth terms are
consistent with full-face Manning conveyance evaluated at the lagged
boundary stage.

### Coupled SWE-ELM comparison

The independent one-core oneMKL 2026.1 run with Intel libm completed the full
72-hour plan in 112.742 s for solving and result collection under load. It
writes all 136 native result dataset names, with 46 datasets bitwise. The
cumulative iteration lookup differs in shape.

| Metric | Result against native one core |
|---|---:|
| Pool stage, gate opening and gate discharge | Each 433/433 bitwise |
| Weir discharge | 352/433 bitwise, maximum difference 0.015625 cfs |
| Base WSE including ghosts | 1,333,095/1,743,258 bitwise, maximum difference 2.4960938 ft |
| Base face velocity | 2,327,777/3,230,613 bitwise, maximum difference 12.583504 ft/s |
| Physical wet/dry disagreements | 104 |

The maximum physical WSE difference is at base row 300, cell 3031. The
replay remains below L1 and L2. The first startup divergence in the
full-grid experiment is small. The retained partial-grid trace establishes
the row selection and keeps the first six matrix systems available for
arithmetic comparison. Later spillway transport, the carried connection
face velocity and output precision require further qualification.

validation host evidence is `p4b/r4-swe-p19-opening-partial.log`,
`p4b/reports/BE19_swe/r4-opening-partial/report.json` and
`p4b/captures/BE19_swe/startup2`.

The independent Rust solve matches all 331 matrix entries, 122 RHS values and 122 corrections bitwise in the first captured system. It follows the dimensions and solve counts of all 38 captured systems in the first six timesteps. The first arithmetic difference appears in the second pressure system, where three entries differ and the largest diagonal difference is 0.007878. The retained arithmetic comparison is `p4b/r4-swe-p19-pressure-compare.log`.

### Round 5 pressure assembly checkpoint

The first wet interior coefficient at the second pressure solve is the shared
face 7391 between cells 3292 and 3411. Native and Rust use the same 225.84881003118966
ft² wetted area, unit friction multiplier and inverse centroid separation of
0.001758390815061891 ft⁻¹. The Windows 7.0.2 one-core capture shows that
The native pressure weight entering `ComputeCoeffRhsSV` uses the plan gravity.
Read `Plan Data/Plan Parameters/Gravity` at engine initialization, narrow to
binary32 and widen for momentum, friction and pressure calculations. The stored
values are 32.17405 ft/s² for p19 and 32.174 ft/s² for Chippewa. With the plan
value, both diagonals, the off-diagonal and both affected RHS values in the
second system match bitwise.

The first 34 p19 pressure systems now match in pattern, coefficients, RHS and
correction on one-core oneMKL 2026.1. All 38 captured matrices match. The
next difference is system 35, timestep six, at the gate-fed cell 3411. Its
RHS differs by 7.275957614183426e-12 ft³. System 36 repeats this residual
difference and systems 37 and 38 match again.

The 72-hour gravity-only replay took 109.952 s under load, compared with
165 s native unsteady. It preserves the 433 bitwise pool stages, gate
openings and gate flows. The maximum physical WSE difference remains
2.4961548 ft and there are 104 wet/dry disagreements. Chippewa retains
whole-file L1 at 84/84 datasets and all compared summary attributes.
It took 19.251 s under load versus 29.422 s native unsteady.

validation host evidence is `p4b/captures/BE19_swe/r5-geometry2`,
`p4b/r5-pressure-probe-gravity.log`, `p4b/scripts/p4b-r5-next.py` and
`p4b/reports/BE19_swe/r5-gravity/report.json`.

### Round 5 partial-grid reduction and crest velocity

A one-core Windows capture shows the first substantial startup trajectory
difference at warmup step 25, pressure system 96. Native reduces from
164 physical rows and 451 upper-triangle CSR entries to 51 rows and
137 entries. The Linux `EvaluatePrtNextLoopPartGrid` selection seeds the
five-layer halo from cells in the current selection whose latest outer
stage correction exceeds tolerance. At this reduction, the cap is 30% of
the current selection rounded down. Include ghosts attached to the
outermost selected boundary faces in both counts. At step 20 the candidate
has 62 total cells and is rejected by the cap of 61. At step 25 both the
opening 208-cell map and the reduced 61-cell map match native.

Connection faces use the maximum of the two previous/current mean stages
for hydraulic-table lookup. During the sweep the connection ghost follows
the current receiving stage. Step acceptance restores the face invert
floor. The injected face momentum stays zero. Output reconstructs wetted
crest face velocity with the narrowed flow and the larger of ordinary face
area and summed wetted crest area, using the area floor shared with
p4a DW.

With these changes, all of the first 120 captured pressure dimensions
match. The maximum physical WSE difference at the end of warmup is
4.55e-13 ft. On the 72-hour p19 replay, base WSE rows 0 through 118 are
bitwise, including ghosts. The first differing saved WSE is at output
row 119 at the downstream normal-depth boundary. Overall,
1,335,682 of 1,743,258 base WSE values match bitwise. The maximum WSE
difference is 2.4960938 ft with 104 physical wet/dry disagreements.
The 433 pool stages, gate openings and gate flows remain bitwise. Crest
flow matches 352 of 433 samples and differs by at most 0.015625 cfs. The
largest remaining face velocity difference is 11.334108 ft/s at the gate
face. The replay fails L1 and L2. Chippewa p02 retains L1 across all 84
result datasets and all compared nonvolatile attributes.

validation host evidence is `p4b/captures/BE19_swe/r5-grid`,
`p4b/r5-pressure-probe-grid-exact.log`, `p4b/r5-swe-grid-crest.log` and
`p4b/reports/BE19_swe/r5-grid-crest/report.json`.

### Round 5 half-face spillway integration

The DW fix at `4e079fc0e5aadf834e518b2e25b3b38344fad748` splits each
crest span at the mesh face midpoint and accumulates both halves into a
single face transfer in float32. SWE-ELM keeps its existing level-pool
Jacobian expression while applying the split to the flow, wetted area and
slope terms. The one-core MKL run matches all 433 saved spillway discharges,
in addition to pool stage, gate opening and gate discharge. Grid WSE rows
0 through 118 still match. Overall 1,335,570 of 1,743,258 base WSE values
and 2,399,102 of 3,230,613 base velocity values are bitwise. The maximum
WSE error and physical wet/dry count remain 2.4960938 ft and 104. The run
fails L1 and L2. Chippewa p02 passes whole-file L1 again.

validation host evidence is in the `r5-half-crest-port` comparison reports for
both plans. The full p19 and Chippewa replays took 102.509 s and 19.316 s
under load.

### Round 5 normal-depth pressure sweeps

Linux `ComputeCoeffRhsSVBdry` takes normal-depth conveyance from the current
face bath state. Use the mean of beginning-of-step and current physical
stage for that sweep, then evaluate `(R^(2/3) * A) / n` and multiply by the
oriented slope divided by the square root of its magnitude. Apply the
outward discharge times the timestep to the continuity target. Held
Windows inputs reproduce all 23 checked targets of outlet cell 336 around
first wetting. At step 3925 the second sweep raises accepted flow at face
814 from the opening 3.4741858e-5 to 5.7319288e-5 cfs.

The provisional face velocity follows the ordinary momentum equation.
The acceptance path publishes the normal-depth discharge and divides the
narrowed discharge by the narrowed section area for the carried and saved
velocity. `PostProcessBcFlowSVCellFGrad` uses a 1e-6 ft radius cutoff.
The cutoff applies to the reported flow and velocity. Continuity still
uses the wetted section discharge below that cutoff. The held check
matches carried face 814 velocities for every captured step 3921–3932.

The updated full p19 replay matches 170 initial base WSE rows, including
ghosts, and 1,363,230 of 1,743,258 base WSE samples in total. The first
saved difference is at base row 170, physical cell 3209, after spillway
activation. Maximum WSE difference is 2.4961548 ft with 95 physical
wet/dry differences. Base velocity matches 2,452,703 of 3,230,613 samples.
All 433 pool stages, gate openings, gate discharges and spillway
discharges match. Whole-plan L1 and L2 remain open. The Chippewa
SWE-ELM replay retains whole-file L1.

The first 120 captured warmup CSR row pointers and column indices match.
All first 34 systems also match coefficients, RHS and corrections.
During the first spillway window, retained transfers match the
continuity target at receiving cells 3234, 3235 and 3255. The first
growing interior velocity difference is on face 7256, between cells
3234 and 3235. Holding the three native carried spillway velocities
removes that drift and keeps the maximum physical WSE difference below
1.7e-11 ft through native step 5452. Computing those carry velocities
from the structure-adjusted section area remains open.

validation host evidence is `p4b/r5-swe-outlet-exact-clean.log`,
`p4b/reports/BE19_swe/r5-outlet-exact-clean/report.json`,
`p4b/captures/BE19_swe/r5-main`, and the two comparison traces under
`p4b/r5-main-outlet-crest-rust` and `p4b/r5-main-held-crest-carry`.

### Round 5 connection velocity reconstruction

Linux `Q2D_LAT_WSEL_FP` writes the provisional connection velocity,
and `Q2D_LAT_WSEL` can limit it before the next hydraulic step.
Evaluate the rectangular critical depth from the float32 flow per face
width. Divide flow by the critical area and by three for the lower
speed bound. Sample 100 face stages from the table invert toward the
table maximum plus the critical depth. Divide flow by each section
area and test stage plus velocity head for speeds below 100 ft/s.
Keep the minimum energy across the faces in structure order. Each face
uses its own speed bound and any lower-energy sample it contributes.
Apply the resulting limit to the initial velocity. The gate and crest
use separate calls and minimum-energy states.

The one-core Linux 7.0.1 watch trace retained 359 writes across four
connection velocities. Held discharges reproduce all 37 captured limiter
writes in the spillway window and all 433 Windows gate-face velocities
bitwise. The reconstructed connection velocities feed the next SWE
characteristic fit and the saved velocity. The prescribed face momentum
during the pressure sweep remains zero.

The 72-hour one-core MKL candidate matches 1,739,780 of 1,743,258 grid
WSE values and 2,913,407 of 3,230,613 face velocities bitwise. All 178
initial WSE rows match, including ghosts. The first difference is one
float32 step at row 178, cell 3158. The maximum WSE difference is
0.0052490234 ft at row 293, cell 1752, with zero physical wet/dry
disagreements. The 433 pool stages, gate openings, gate and spillway
discharges, gate-face velocities, and crest velocities at faces 7255
and 7260 match. Crest face 7303 differs in 38 saved values by at most
2.861023e-6 ft/s. The first saved velocity difference is a signed zero
at row 28, interior face 1.

The full comparison passes all 136 dataset shape and type checks. It
matches 74 of 136 datasets and has seven differing summary attributes.
L1 and L2 still fail. The whole-model volume error is -53.9317 acre-ft
against -45.2978 acre-ft native. Chippewa p02 retains whole-file L1.

validation host evidence is `p4b/runs/BE19_swe/r5-linux-velocity-writes`,
`p4b/scripts/p4b-r5-limiter-grouped.py`,
`p4b/r5-swe-connection-limit.log` and the `r5-connection-limit`
comparison reports for both plans.

### Round 5 opening partial-grid cap

The one-core Windows selector records a 0.3 cell ratio on both opening
and subsequent sweeps. Linux `PreSolveInner` supplies the same control
field to all branches of `EvaluatePrtGrid`. Use the cap for opening,
full-to-partial and partial-to-smaller selections. Count boundary ghosts
from the outermost selected faces before accepting a candidate.

With the earlier 0.25 opening cap, the first divergent saved selection
was row 28. Native selected 26.693806% of its physical cells, and the
Rust solver switched to the full grid. The 0.3 cap reproduces all 433
base active-cell percentages and removes the signed-zero discrepancies
that started at row 28. The remaining saved velocity differences begin
at row 46, face 5639, with a single float32 step. Native 2D velocity
includes negative zeros, including in the bitwise Chippewa result.

The complete p19 run retains 178 bitwise saved WSE rows, zero physical
wet/dry disagreements and all 433 bitwise pool stages, gate openings,
gate flows, spillway flows and gate-face velocities. Maximum grid
WSE difference is 0.001953125 ft. Maximum base face velocity difference
is 0.14487863 ft/s. The full comparison matches 70 of 136 datasets and
reports seven differing summary attributes. All 136 dataset shapes and
types match. L1 and L2 still fail. The 2D cumulative outlet flow is
192,447.69 acre-ft against 192,456.33 acre-ft native. The rounded
starting and ending volumes, upstream inflow, and 2D internal inflow
all match. Chippewa p02 remains whole-file L1.

A separate 30-minute native capture confirms the first remaining
pressure mismatch at solve 35. The continuity target for cell 3411
differs by 7.28e-12 ft³. The native term for interior face 7391 is
-9392.618197036234 ft³ and Rust produces -9392.618197036232 ft³.
The face area, Manning multiplier, pressure weight and pressure product
match. Held samples through warmup steps five and six verify the
existing known-volume multiplication order. The characteristic
departure term is the next source to trace.

validation host evidence is `p4b/r5-swe-opening-cap.log` and the
`r5-opening-cap` reports for both plans, the selector under
`p4b/captures/BE19_swe/r5-grid`, and the startup capture under
`p4b/captures/BE19_swe/r5-startup-known`.

### Round 5 normal-depth refresh on partial sweeps

At main step 5100, the native p19 solve runs two full sweeps and one
35-cell partial sweep. DSNormalDepth faces 814, 743 and 745 are outside
the final pressure selection. Native still evaluates each face section
at the midpoint of the prior and current receiving-cell stages. Face
814's native lookup changes from 533.0640434055783 ft at the second
sweep to 533.064397432771 ft at the last sweep. The resulting discharge
is 807.3341064453125 cfs in the saved row. Rust previously retained
the preceding full sweep's stage and reported 807.1146 cfs.

Refresh the normal-depth section on every sweep. The active face
selection still governs pressure assembly. Use the refreshed section
area for the resulting normal-depth discharge and carried velocity.

In the outlet-only checkpoint, the largest saved per-face outlet
discharge difference drops to 0.0078125 cfs. The volume error is
-45.2968 acre-ft against -45.2978 acre-ft native. The p19 result
matches 70/136 datasets, with zero wet/dry disagreements. The grid
WSE difference reaches 0.006591797 ft. Chippewa remains whole-file L1.
Dry-face stage reporting and iteration diagnostics still differ.

Evidence is under `p4b/captures/BE19_swe/r5-partial-outlet`,
`p4b/r5-departure-outlet-rust.log` and the two `r5-outlet-refresh`
comparison reports on the validation host.

### Round 5 terminal tangent stencil

At warmup step six, the departure for face 7391 crosses from cell 3411
to gate face 7397 at fraction 0.4902704457862034. Native and Rust use
the same exit velocity and travel fraction. The first differing input
is the terminal entry x velocity. Native uses 2.657146197774532 ft/s
and Rust previously used 2.6571461977745314 ft/s.

The Linux 7.0.1 side-stencil setup accepts determinants of magnitude
at least 1e-10 and keeps coefficients of magnitude above 1e-15. On the
cell 3292 side of face 7391, native keeps the terms of faces 7365 and
7387. Rust previously also applied a residual coefficient of
5.551115123125783e-17 to face 7391. Held native velocities reproduce the
bit difference in the entry x velocity from that residual. The Rust
side fit now applies both native cutoffs before using the sorted row.

Evidence is under `p4b/runs/BE19_swe/r5-linux-departure`,
`p4b/runs/BE19_swe/r5-linux-terminal-retry` and
`p4b/r5-rust-terminal-stencil.log`.

The full one-core MKL checkpoint after both changes matches 76 of 136
p19 datasets and all dataset shapes and types. Five summary attributes
differ. Maximum grid WSE difference is 0.0032348633 ft, with zero wet/dry
disagreements. All 178 initial grid WSE rows and the 433 pool stages,
gate openings, gate discharges, spillway discharges and gate-face
velocities still match. The first face-velocity difference is at base
row 49 on face 3739. The largest face-velocity difference is
0.21504974 ft/s. Maximum saved per-face outlet flow difference is
0.00390625 cfs. Volume error is -45.2966 acre-ft, compared with
-45.2978 acre-ft native. L1 and L2 still fail. Chippewa p02 retains
whole-file L1 across its 84 datasets and compared nonvolatile attributes.

The complete comparisons are in the two `r5-stencil-pack` report
directories and `p4b/r5-swe-stencil-pack.log` on the validation host.

The follow-up trace compares the first 110 MKL pressure systems during
warmup, including each CSR pattern, matrix, right-hand side and correction.
All 110 match bitwise. The accepted water surface in all 3,439 physical
cells also matches bitwise for all 379 warmup steps.

### Round 5 normal-depth ghost stages and connection profiles

For normal depth, the opening sweep uses the previous receiving-cell
stage floored at the face invert. Later sweeps average that old ghost
stage and the current receiving-cell stage. Between sweeps the working
ghost follows the current receiving cell. The accepted ghost is again
floored at the invert. At native solve 2 of combined step 3915, the
previous ghost on face 743 is 530.84375 ft and the current receiving
cell is at 530.1536508732339 ft. The resulting face lookup is
530.4987004366169 ft. Native follows this rule as the outlet wets.

The `Starting Differences` rows on coupled p19 use the profile before
and after the first connection warmup step. This is combined step 360.
The prior profile uses the accepted momentum field. The first-step
profile includes the reconstructed connection velocity. Both result
datasets now match bitwise.

Applying the rounded cumulative crest-area differences from p4a commit
`2c933f8` makes all four flowing connection-face velocity series bitwise.
P19 retains its separate gate and crest limiter state and its previously
matched transfer arithmetic.

The one-core MKL replay matches 72 of 136 result datasets, with five
summary attributes differing. All dataset names, shapes and types
match. The first saved velocity magnitude and WSE differences are at
base row 178. The first velocity bit difference remains a signed zero
at row 49, face 3739. Maximum grid WSE difference is 0.0026855469 ft,
with zero wet/dry disagreements. Maximum face velocity difference is
0.16153145 ft/s. All 433 base active-cell percentages match. One of
4,321 DSS active-cell percentages differs. All 4,321 total iteration
counts match. Normal-depth stages per face differ by at most one
float32 step, and maximum per-face flow difference is 0.0078125 cfs.
L1 and L2 fail. Chippewa retains whole-file L1.

validation host evidence is in `r5-ghost-and-crest` for both plans, the normal-depth
lookup samples in `p4b/captures/BE19_swe/r5-main`, and the starting
profiles in `p4b/captures/BE19_swe/r5-warmup`.

### Round 5 momentum sign and outlet arithmetic

The first saved velocity-bit difference on p19 is at base row 49,
interior face 3739. Both adjacent cells are at 555.09375 ft and the
face area and Manning multiplier are zero. Native and Rust both
reconstruct a negative-zero departure in the last sweep of combined
step 1832. Native takes the right-minus-left stage difference and
multiplies it by negative gravity times the step. That makes the
pressure term negative zero on a level face and retains the departure
sign through multiplication by zero. Rust previously added a positive
zero. Chippewa retains its bitwise velocity series with the native
operation order.

The first remaining normal-depth RHS difference is combined step 5484,
second sweep, cell 303. The matrix, current stage, face area, Manning
multiplier and interior transport are bitwise. The native target is
5292.680934596953 ft³. Rust previously produced 5292.680934596954 ft³.
The native boundary RHS multiplies the signed conveyance by energy
slope, divides by the square root of that slope, then multiplies by the
step. This order reproduces all 342 held outlet continuity targets.
The former precomputed slope quotient reproduces 331.

The signed-zero and outlet-order checkpoint matches the saved
velocities through base row 177. The first grid WSE and velocity
differences occur together at row 178. The step 1832 and outlet
evidence is in validation host `p4b/captures/BE19_swe/r5-wet-transition` and
`p4b/captures/BE19_swe/r5-spillway-onset`.

### Round 5 single-precision pool row

At combined step 5703 the pressure matrix and its interior transport
inputs still match. Four continuity targets differ at connection-fed
cells 3234, 3235, 3255 and 3411. The target at crest-fed cell 3234 is
4.2578125 ft³ low. The DW trace finds the same step and discrepancy.
Its retained pool replay identifies a one-float32-step difference in
the assembly stage from the former float64 storage row.

Use float32 for the storage-area derivative, signed discharge slopes,
pool residual and correction. Widen the correction when accumulating
the pool level. Keep the existing SWE connection geometry and face
ordering. This ports the storage-row arithmetic from p4a `f3c4f31`.

The p19 bundle uses `Default Weir Connectivity` to map opening stations
to mesh perimeter faces. It reads the gate schedule from the `.b19`
sidecar. The Dam's fluxes are evaluated at runtime from the pool stage,
gate properties and crest profile. The SA/2D connection has no bridge
rating family. These bindings agree with the 7.0.2 geometry preprocessor
study on the BaldEagle SA/2D Dam.

The 72-hour one-core MKL run now matches 94 of 136 result datasets and
all dataset names, shapes and types. The first 217 grid WSE rows and
first 190 face velocity rows are bitwise. The first saved WSE difference
is row 217, cell 3336. The first velocity difference is row 190,
face 7320. Maximum grid WSE difference is 0.006652832 ft, with zero
wet/dry disagreements. The largest face velocity difference is
0.34712505 ft/s. Maximum per-face outlet flow difference is
0.00390625 cfs. All 433 pool, gate and spillway samples still match.
The candidate volume error is -45.2959 acre-ft against -45.2978 acre-ft
native. Five summary attributes differ. L1 and L2 fail. Chippewa
retains whole-file L1.

validation host evidence is in the two `r5-pool-f32` reports and
`p4b/r5-swe-pool-f32.log`. The native and Rust pressure evidence
before the pool correction is in `r5-spillway-onset` and
`r5-spillway-slope-rust`. The slope-order correction matches the
first 188 pressure systems across those sampled windows.

### Round 5 sampled diagnostics and connection result variables

The p19 step at DSS row 1707 reaches the pressure solve limit on the
same sweep that the stage correction falls below tolerance. Native
reports -1 in sampled Outer Status and zero in the global iteration
error. The Rust report now preserves both outputs. Applying this cap
rule to global convergence instead changed two Chippewa computation
steps, so the runtime convergence decision drives the global record.

Use the DW connection output rules for three fields. Weight the
reported weir coefficient by ungrouped piece discharge. Interpolate
the reported pool volume in float32 from the upper knot. Test the
wetness of each adjacent tailwater cell in float64 before narrowing
the stages for the point report. The weir and pool result variables
now match bitwise in all three p19 output blocks.

The full p19 result matches 100 of 136 datasets. All dataset shapes
and types match. Five summary attributes differ. Both sampled Outer
Status datasets match bitwise. Grid WSE and velocity differences
are unchanged from the preceding checkpoint. Tailwater point WSE
differs by at most 0.000610352 ft on the base series and 0.00170898 ft
on the DSS hydrograph series. Chippewa p02 remains whole-file L1.

The subsequent native pressure capture under
`p4b/captures/BE19_swe/r5-post-pool` completed its selected pressure
and accepted-state writes, then stalled during result finalization.
The final accepted levels of all 4,026 mesh cells match the complete
native reference at base row 190. The last seven pressure systems
have an incomplete buffered matrix, RHS or correction and are
excluded from comparisons. Both native processes and the capture
driver were stopped and the owned lock was released. The first
sampled solve already differs at combined step 5934. Face 6943
has the same face area and a departure-velocity difference of about
2e-15 ft/s, which contributes to a 1.8e-11 ft³ RHS difference at
cell 3076. The prior state needs a closer comparison to find its source.

The complete p19 and Chippewa results are in the two
`r5-sampled-status` comparison directories on the validation host.
