# Storage-to-2D breach diagnostic

`--allow-unqualified-feature plan.breach` explicitly enables a qualification run for one level-pool connection using the fixed-step 7.0 diffusion-wave solver. The boundary sidecar must contain one user-entered piping breach with a water-surface trigger, the default growth ratio and a linear progression table. The record must bind to the connection's hydraulic node and agree with the authored HDF identity when it is available.

The solver carries trigger and pipe-collapse state with the accepted hydraulic step. It adds the transfer to pool outflow and distributes it along intersected 2D perimeter faces. During active breach flow it rebuilds the pool and connection assembly if the elevation correction reaches the configured storage-area tolerance. The experimental iteration requires a 1D theta of 1. The result writes `Breaching Variables` on the three fixed output clocks. After collapse, the weir series includes the open breach's effective head and flow-weighted submergence.

As for every storage-to-2D pool run, breach or not, the plan's `Error Percent` adds positive net pool release to the starting mesh volume and external inflow. The release comes from the reported `SA Starting` and `SA Final` volumes. The acre-foot error uses the system balance. For a run without a breach this rule is an assumption until a HEC-RAS result covers it.

This is an experimental route. The BaldEagle p19 active-breach comparison must establish native equivalence before default admission. Same-mesh and two-mesh breaches, SWE-ELM, overtopping failures, alternate trigger and progression controls, and dynamic lowering of mesh property tables still require native qualification.
