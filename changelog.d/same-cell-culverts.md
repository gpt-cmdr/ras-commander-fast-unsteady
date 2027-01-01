### Same-cell culverts and connection diagnostics

- The experimental same-mesh route accepts barrel ends on either side of the connection
  under the 6.6 and 7.0 rules. A barrel with both ends in one cell carries no water.
  The solve names it in stderr and the JSON warnings. Crossing barrels and weir flow continue.
- `capabilities` and `solve` report failing same-mesh connections and culvert groups together.
  Cells beyond both sides and inverts below the bed still stop the run before output.
  See [culvert groups](docs/same-mesh-connections.md#culvert-groups).
