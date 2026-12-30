# Early check of a plan HEC-RAS has not prepared

`capabilities` assesses a plan in full, but it needs the files HEC-RAS writes when it prepares the plan (`.p##.tmp.hdf`,
`.b##`, `.x##`). Preparing a large 2D plan can take hours, and the answer may then be that no solver runs it.

`early-check` looks for that before the preparation, in a fraction of a second:

```text
fast-unsteady early-check Model.p01 [--ruleset 6.6|7.0]
```

It reads the text of the plan and of its flow file, and the geometry HDF that RAS Mapper keeps beside the geometry
(`Model.g01.hdf`). It writes nothing. `--ruleset` names the release that will prepare the plan. Without it, that is the
release the plan was saved in, or HEC-RAS 6.6 for an older plan.

## What it can say

| `verdict` | Exit code | Meaning |
|---|---|---|
| `refused` | 3 | No solver runs this plan as it is, whatever is opted in to. `refusals` names each reason, with the keys of [known gaps](known-gaps.md). |
| `nothing_found` | 0 | Nothing was found. **This does not say that the plan can run**: only `capabilities` on the prepared plan does. |
| none | 2 | The file is not a HEC-RAS plan, or cannot be read. |

The check is one-sided. What only the preparation settles counts in the plan's favour, and a refusal that an opt-in
waives is not reported.

## What it checks

It applies the rules of the full check to a geometry with 2D flow areas:

- [connections inside one 2D area](same-mesh-connections.md): the equation set, the weir (equation, crest shape and head
  reference), and the gate law and its options;
- equation sets that differ between the areas;
- [infiltration and impervious layers](2d-infiltration.md): the method, the number of areas and the equation set, with or
  without rain.

It does not check culvert barrels, gate openings, breaches, boundary conditions, initial conditions, or plans with 1D
reaches only, which HEC-RAS prepares quickly.

## The report

```json
{
  "schema": "fast-unsteady-early-check/v1",
  "plan": "Model.p01",
  "verdict": "refused",
  "ruleset": "hecras_6_6",
  "refusals": [
    {
      "key": "geometry.same_mesh_connection",
      "detail": "Dam (same-mesh in Area): non-sluice gate (method 1, head reference 0)",
      "support": "refused"
    }
  ],
  "not_checked": [],
  "geometry_hdf": "Model.g01.hdf",
  "geometry_edited_since": false
}
```

`not_checked` says in words what could not be looked at, such as a geometry without its HDF. `geometry_edited_since` is
true when the geometry's text is newer than its HDF. The HDF may then not show the geometry as it is, and RAS Mapper
writes it anew when the geometry is opened there.

## How it was tested

Both checks were run on 287 plan files that HEC-RAS had prepared (HEC's examples, eBFE models and engineering studies),
under both rule sets. The full check had an answer in 366 cases. The early check refused 44 of them, and the full check
refused each of those with the same key.
