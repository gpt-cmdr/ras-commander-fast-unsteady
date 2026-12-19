### 2D restart: curve-number loss state and the saved next step are decoded

The DW restart reader now reads the form a native 7.0.2 file takes for a plan with a
curve-number infiltration layer: the mesh state followed by two per-cell loss records instead
of the plain footer. It returns, per physical cell, the infiltration rate of the last step, the
infiltrated depth, excess and rainfall since the last reset, the dry-period time, the surface
excess rate and the running excess total (the second record is kept whole, including two values
that are not identified). It also returns the step recorded after the save time. HEC-RAS 7.0.2 does not continue with
that step: a restarted Courant run starts its ladder at the starting step. Every marker and
both cell counts are checked; a file that fits both forms refuses as ambiguous. A run started
from such a file restores the curve-number state into the area's loss model, and a file whose
loss state does not match the plan's infiltration layer refuses. Restarts of plans with
infiltration stay refused (`ic.restart_file`) until a restarted curve-number storm is graded
against native.
