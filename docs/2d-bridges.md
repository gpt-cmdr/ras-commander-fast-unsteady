# 2D bridges (mode-32 SA/2D bridge openings)

A same-area SA/2D connection with HDF mode `Bridge Opening` (geometry routing type 32) is a
bridge inside one 2D flow area, modeled with the preprocessor's 1D rating-curve family
([HEC-RAS 7.0 2D User's Manual, 2D Bridge with 1D Rating Curves](https://www.hec.usace.army.mil/confluence/rasdocs/r2dum/7.0/development-of-a-2d-or-combined-1d-2d-model/modeling-bridges-inside-2d-flow-areas/2d-bridge-with-1d-rating-curves)).
The route precheck refuses each such bridge under `geometry.2d_bridges`. With
`--allow-unqualified-feature geometry.2d_bridges` the engine runs it and reports the run as
`unqualified`.

## What runs

- One 2D flow area under the HEC-RAS 7.0 rule set, fixed step, a computed start (no restart),
  diffusion wave or SWE-ELM. Every structure of the plan is a mode-32 bridge or a same-mesh
  SA/2D connection of routing type 1 (levees, a gated dam, culverts) that
  [same-mesh connections](same-mesh-connections.md) admits on its own, and there are no storage
  areas. Beside a bridge each such connection needs that route's opt-in
  (`geometry.same_mesh_experimental`) as well as `geometry.2d_bridges`; it is refused where the
  same-mesh route refuses it (for instance SWE-ELM beside a gate group, culvert or weir-equation
  overflow). Several areas, Courant stepping and SWE-LIA are refused. The GPU solvers run the
  bridges-only form ([GPU feature parity](gpu-feature-parity.md)); `gpu-amg-vram` refuses a bridge
  beside a same-mesh connection.
- Each bridge reads its footprint faces (`2DBR Faces`), approach samples (`2DBR US Cells`,
  `2DBR DS Cells`), deck cells (`2DBR Cells`), the ordered centerline from the `Conn  32`
  execution record, and the rating family at `Geometry/Structures/Property Tables/<area>,
  <bridge>` (`IB Curve Number`, `SSN ID` checked against the structure's `SNN ID`). Files of
  HEC-RAS 6.6 and 6.4.1 lack some or all of the `2DBR *` tables; see
  [Files of HEC-RAS 6.6 and 6.4.1](#files-of-hec-ras-66-and-641).
- Before each step (area warm-up, the 20 combined warm-up steps and the run) a drag controller
  per bridge reads the step-start state. The flow is the signed sum of the centerline face flows
  (positive from headwater to tailwater). The two approach stages are volume- and
  interval-weighted averages of the sample cells; the higher is the headwater, the lower the
  tailwater. The controller is reset (drag 1, zero error and rate) while the headwater is below
  the free-flow curve's zero-flow stage. Otherwise the rated headwater is the family lookup's
  value at the flow and tailwater: inside the tailwater range the submerged curves; below the
  lowest submerged curve the two lowest curves extrapolated down, while the flow is below that
  curve's last flow; above the highest the two highest extrapolated; else the free-flow curve.
  The error is rated minus headwater; it is blended half-and-half with the previous error, and
  the PID increment (gains 5, 0.1 and 5, rate smoothing 0.1) times the step is added to the drag.
  A drag below 1 or a flow below 1e-6 cfs resets the controller.
- Every footprint face of an engaged bridge (drag above 1) takes the effective Manning's
  roughness `n sqrt(drag)`: the diffusion-wave conductance is divided by `sqrt(drag)`, and the
  SWE-ELM friction term uses `n sqrt(drag)`.
- The deck cells seed the diffusion-wave step-start active grid. An SWE-ELM bridge plan opens
  each step through the coupled partial-grid entry (no connection transfers).
- Output: `2D Bridges/<area> <bridge>` in the Base and DSS hydrograph blocks, with
  `Cell WS US`, `Cell WS DS`, `Face Flow`, `Headwater Cells`, `Tailwater Cells` and
  `Structure Variables` (Flow, Stage HW, Stage TW, Head loss, Drag Factor, Error HW), and the
  native hard links under `SA 2D Area Conn` and the area's `Bridges` group.

Two qualification knobs, unset by default, replace the controller rules for a comparison run:
`FAST_UNSTEADY_BRIDGE_LOOKUP=max|direct|max-direct` (`direct` is the default; `max` takes the
largest of the free-flow headwater, the tailwater and the in-range submerged headwater) and
`FAST_UNSTEADY_BRIDGE_PID=kp:ki:kd:smoothing:blend`.

## Files of HEC-RAS 6.6 and 6.4.1

Under `--ruleset 7.0` the engine fills in the `2DBR *` tables an older file lacks, with the rules
HEC-RAS 7.0.2 follows, and says so on stderr:

| Written by | Tables in `Geometry/Structures` | Read | Derived |
|---|---|---|---|
| 7.0 | all six | all six | nothing |
| 6.6 | `2DBR US Cells`, `2DBR DS Cells`, `2DBR Cells`, `2DBR Faces` | the three cell tables | the footprint faces |
| 6.4.1 | none | nothing | approach samples, deck cells and footprint faces |

The `2DBR Faces` of HEC-RAS 6.6 are not used: they are another set of faces than those of 7.0.2
(6 against 16 on one narrow deck, 90 against 54 on a skewed one), and the drag acts on them.
`2DBR BU Faces` and `2DBR BD Faces` (deck edges) and the deck chords are not derived, because no
solver reads them. On a deck wider than its cells the edge faces are not the centerline faces.

The inputs are the mesh, the structure's centerline, `Weir Width` (the deck width) and
`Upstream Distance`, and from the bridge's `Conn  32` record in the `.x##` file the
`Mesh Connectivity` lists and the `Connectivity Stationing Maps`. The rules:

- Upstream is right of the centerline.
- An approach section is the centerline moved sideways by half the deck width plus the upstream
  distance. At a bend its segments meet on the inside, and a straight cut joins them on the
  outside. It is cut where it crosses the cell boundaries. HEC-RAS also lists some cells the section
  only touches, with an interval of zero length; these are left out, as they have no weight.
- A deck cell has its center between the deck edges, or touches a centerline face.
- A footprint face lies between two deck cells, or belongs to one and has its face center within
  1.02 half widths of the centerline. The face center is where the line between the two cell
  centers crosses the face, or the middle of the face where that crossing is within about 5% of a
  face end.

The plan is refused, with the bridge and the reason named, when only some other part of the tables
is there, when the `.x##` record or its stationing maps are missing or malformed, when the section
lengths or face stations in the `.x##` file differ from the geometry by more than 0.05 ft (for the
face stations 2% of the half width, if more), and wherever the rules are not established: a section
that leaves the mesh, runs along a face or crosses a cell twice, a centerline that turns by more
than 60 degrees at one point, a cell center on a deck edge, a perimeter face inside the footprint,
a face at the very edge of the footprint, and SI plans.

A cell on both the upstream and the downstream side of a bridge is refused for every file, with the
bridge and all such cells named, and never moved to one side or dropped. HEC-RAS 7.0.2 stops on such
a geometry ("Cell #s found on both the US and DS sides"). How HEC-RAS 6.6 and 6.4.1 compute such a
bridge is not established, and `--ruleset 6.6` refuses every 2D bridge.

A HEC-RAS 6.4.1 file with a land-cover calibration region is still refused for another reason: its
`Land Cover (Manning's n)/Attributes` has no `2D Area Name`.

### Evidence for the derived tables

All on derivatives of the public BaldEagleCrkMulti2D p05/g03 with seven bridges, preprocessed by
official HEC-RAS on Windows through RAS Commander.

- Tables: twelve geometries (deck widths 15 to 300 ft, straight and bent centerlines) preprocessed
  by 7.0.2 give 84 bridges. The derived cells, footprint faces and centerlines equal the stored
  tables, and the stations agree within 3.3e-9 ft. HEC-RAS lists 66 more cells with a zero-length
  interval. (`derived_layouts_match_the_native_tables`)
- Other versions: two of the geometries preprocessed by 6.4.1 and by 6.6 give the layout of 7.0.2 on
  all 28 bridges. (`older_geometries_give_the_native_layout`)
- Solves: 72 h of diffusion wave at 5 s on the bridges alone (as `dwbr` below, with this engine's
  faer build), each compared with the solve on the complete 7.0.2 file by `harness/compare.py`. These
  compare the engine with itself, not with HEC-RAS.

| File | Largest water-surface difference | Remarks |
|---|---|---|
| 7.0.2, all six tables removed | 0 | every series bitwise, except that the cell lists of `2D Bridges` leave out the cells the sections only touch |
| 6.6 | 0 | every series bitwise, except for the order of the cells in some `2D Bridges` lists; the file's 1D placeholder groups (`GeomPreprocess`, `Cross Sections`) are those of 7.0.2, because HEC-RAS 6.6 stopped on this derivative before it kept them |
| 6.4.1 | 0.0066 ft | flows within 8e-5 relative; the rating family of one bridge differs between the versions; the land-cover table is that of 7.0.2 |
| 7.0.2 with the `2DBR Faces` of 6.6 | 0.33 ft | why the engine does not use them |

## Evidence

BaldEagleCrkMulti2D p05/g03/u02 derivatives, HEC-RAS 7.0.2 Linux (Wine executor SIF) on one
core through RAS Commander (`RasExecutionRequest`, preprocess `rebuild`), graded with
`harness/compare.py` against the release build (oneMKL):

| Fixture | Change from stock | Equation | Result |
|---|---|---|---|
| `dwbr` | four mode-1 connections removed, two active breach records off, one core | DW | L2: 114/236 bitwise, WSE within 0.00055 ft (100% of cells within 0.01 ft), flows within 3.6e-7 relative, volume gap 2.0e-4 acre-ft (1.1e-7 %), no wet/dry disagreement; bridge drag within 3e-4 of native (peak 53.6) |
| `swebr` | as `dwbr` | SWE-ELM | Not at parity: 98/236 bitwise; 99.976% of cells within 0.01 ft, six cells above it at one wetting front (rows 280 to 282, max 1.76 ft at cell 11065, about 19,000 ft from the nearest bridge deck); flows within 6.4e-5 relative; volume gap 3.1e-3 acre-ft (1.6e-6 %). Bridge rows: stages within 0.008 ft, drag within 0.19 (peak 43), Error HW within 0.007 ft |

Native drag and error rows (4,321 one-minute rows per bridge) establish the reset rule (no live
controller below the zero-flow stage on any of the seven bridges, DW or SWE-ELM) and the direct
lookup (the first engagement of Highway 120, Highway 150 Lowe and Railroad Bridge occurs with
the tailwater below the lowest submerged curve). With the previous maximum rule the `dwbr` grade
was 0.136 ft WSE (Highway 120 engaging one minute late).

On SWE-ELM the controller engages a little faster than native with the diffusion-wave gains
(Highway 120's first live row: drag 1.228 against 1.193). Rate smoothing 0.01, or gains of 1,
fit no better over the seven bridges, so the SWE-ELM gains and update timing stay unestablished.
Two SWE-ELM writer rules came from this fixture. With opted-in 2D bridges, a dry imposed-flow
face's ghost cell is floored at the face invert, as normal-depth faces already were (Upstream
Inflow ghost cells 26145 and 26175 to 26177 were 0.8 to 12.3 ft low). Without bridges the ghost
keeps the boundary cell's stage: on Kalamazoo p52 (SWE-ELM, no bridges) the floor took the grade
against HEC-RAS 7.0.2 from 0.0251 ft to 0.0325 ft WSE (77 to 65 of 126 datasets bitwise), so it
is not applied there. On every SWE-ELM plan, after a combined warm-up the first row reports the
imposed inflow (499.99997 cfs), as the diffusion-wave writer does.

## Stock p05

Stock p05 (and `swenb`, the stock geometry with the breach records off) still refuses: the
three levees are weir-equation overflow connections (`Use 2D for Overflow = 0`) and Sayers Dam
is a gated connection with 2D overflow, all under SWE-ELM, which `geometry.same_mesh_connection`
covers only with mesh overflow and without gates. The stock plan also carries active breach
records for a `Dam` that g03 lacks and for a 1D station (Lock Haven 81454) outside it.

On diffusion wave the full structure set runs. `dwnb` is the stock g03 geometry (7 bridges, 3
weir-equation levees, gated Sayers Dam with mesh overflow) with the breach records off and the
equation set switched to diffusion wave; `dwweq` also switches Sayers Dam to an ungated
weir-equation connection. Both have their own one-core HEC-RAS 7.0.2 reference; the grades are
in [same-mesh connections](same-mesh-connections.md#weir-equation-overflow).
