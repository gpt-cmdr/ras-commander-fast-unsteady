# Breach records in pre-solve bundles

HEC-RAS can write stale breach names into `Plan Data/Breach Data/Names`. The
bundle reader checks each name against `Geometry/Structures/Attributes`. It
matches connections by name and inline and lateral structures by type, river,
reach and river station. A name marked `UnknownType` or a structure absent from
the plan's geometry is phantom. The `.b##` sidecar's `Breach Data` count
indicates whether the preprocessor activated any breaches. A geometry match
with a zero count is inactive. Disabled plan cards that the preprocessor
omits from `Names` have no bundle record to report.

The capability and solve reports list each ignored record under
`plan.breach_ignored`. The engine refuses active or unresolved breach data
under `plan.breach`, except for the [2D form that runs by
default](2d-breach.md#breaches-that-run-by-default) (which admits both equal
and unequal non-negative left and right side slopes). These details appear in
the JSON reports. The solver
writes the native HDF layout. With `--allow-unqualified-feature plan.breach` a
1D finite-difference plan reports its active breaches as supported and marks
the run unqualified; the model reader still refuses the
[forms it does not implement](2d-breach.md#1d-inline-and-lateral-structures). The coupled
diffusion-wave route does the same for a breach of a
[lateral weir into its 2D area](2d-breach.md#lateral-weirs-into-a-2d-area).

## Stock Bald Eagle p18

The stock HEC-RAS 7.0.2 p18 bundle carries
`UnknownType|Bald Eagle Cr.|Lock Haven|81454`. The retained one-core native
stock run and its breach-disabled counterpart match at L1 across all 202
result datasets and all 39 nonvolatile Summary attributes.

On a Windows test host, fast-unsteady solved the paired stock one-core bundle using
`--require-intel-libm --solver mkl` and one worker. The whole-file comparison
with the one-core native stock result is L1. All 202 result datasets are
bitwise identical and all 39 nonvolatile Summary attributes match.
The pre-solve bundle declares one core for each of the two meshes
([1, 1]), and both output files record one core in
`Maximum number of cores`. The reports list the phantom, and the retained
breach datasets in the candidate HDF match the native layout and bytes.

The earlier matrix bundle declares eight cores. Its candidate matched all
202 result datasets and 38 of 39 nonvolatile Summary attributes against the
one-core reference. The remaining core-count attribute accounts for that
comparison's L2 verdict. The two stock bundles carry the same phantom and
match across all 157 input datasets.
