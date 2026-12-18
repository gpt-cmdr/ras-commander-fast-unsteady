# Finite difference with multiple diffusion-wave areas

BaldEagleCrkMulti2D p13 combines one finite-difference reach and three storage pools with
three diffusion-wave areas. Six lateral weirs join the reach to the meshes, five join the
reach to pools, and LockhavenTo190 drains a mesh to a pool. The reference uses HEC-RAS
7.0.2 at one core, a fixed 30 s step, and zero additional 1D/2D iterations.

Run `fast-unsteady capabilities <PLAN_HDF>` to check the bundle. For the matching
topology, `geometry.coupled_2d_multiple_areas` identifies the pending mixed route.
The refusal applies to stock p13 and its breach-disabled counterpart. Stock p13
also reports `plan.breach` for two active river-structure breaches. A solve
refuses before creating a result. The generic `geometry.2d_multiple_areas` key
covers other unsupported multi-area layouts.

The guard checks the named mesh and storage endpoints, a single externally
bounded FD reach, and the fixed-step DW controls. Detailed validation of
structure operators, skyline rows, receiver faces and startup stages belongs
to the model readers. Qualification needs the connection transfer and its
two local balances, all three meshes, the combined external water balance,
and both active breaches on the stock model.
