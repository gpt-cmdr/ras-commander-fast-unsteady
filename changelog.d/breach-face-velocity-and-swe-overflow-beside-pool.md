### Breach-face velocity of storage-to-2D and two-mesh breaches (opt-in `plan.breach`)

- A flowing pipe now adds its flow but not its area to the face it discharges to, on storage-to-2D
  and two-mesh connections, as HEC-RAS 7.0.2 does. The face then reports the critical-section
  velocity of that flow. On derived BaldEagle p04 the dam's breach face read 24.8 against
  31.3 ft/s and now matches within 0.0031 ft/s.
- On the head-water side of a two-mesh breach, a face that holds gates now reports the segment flow
  over the area of the open breach and crest pieces on it, without the gate area, once the breach
  flows there. It reported zero before. On derived BaldEagle p18 that face read 0 against 21.7 ft/s
  and now matches within 0.01 ft/s on every output row. Water surface and flow are unchanged.

### SWE-ELM: mesh-overflow connections beside a storage-area connection (opt-in)

- A fixed-step SWE-ELM plan may now hold one storage-to-2D connection beside same-mesh connections
  that overflow through the mesh, under `geometry.same_mesh_experimental`; such plans were refused
  with "same-mesh connections are admitted in 2D-only plans". The storage-to-2D breach of such a
  plan runs under `plan.breach`. BaldEagleDamBrk p01 with its breaches off follows HEC-RAS 7.0.2
  within 0.0043 ft for 17.7 hours and then stops, because a submerged storage crest is not computed
  on SWE-ELM. A same-mesh breach on SWE-ELM stays refused, so stock p01 is still refused.
- The SWE-ELM check for connection momentum transfer (`Use Velocity into 2D`) read only plans with
  one structure and refused every other plan with a storage-area connection. It now refuses only a
  plan where a structure turns the option on.

### Merge of the 2D breach route with the shared breach model

- The 2D breach route now reads its records through the shared breach model of the 1D route
  (growth of the opening, piping law, crest cut), with the GAP-15 forms of the same-mesh and
  two-mesh breaches unchanged.
