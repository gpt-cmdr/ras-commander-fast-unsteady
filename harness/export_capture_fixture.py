"""Export native PARDISO-captured 1D FD systems of JH p04 (our own run) as a JSON unit-test oracle.

For each of the first captured calls: the state the native assembly ran at (rebuilt from the
initial backwater stages and the native solution vectors: iteration 0 replaces the change
arrays, later iterations add f32(0.7) x, a new step adds the changes to the old state), the
matrix in dense form, the right-hand side and native's PARDISO solution. Values are float32 bit
patterns (u32) so nothing is lost in JSON.

usage: python harness/export_capture_fixture.py CAPTURE_DIR NATIVE_P04_HDF OUT_JSON
The call -> (step, iteration) map is the first warm-up steps of JH p04 (computational log).
"""
import glob
import json
import sys

import h5py
import numpy as np

F = np.float32
cap, native, out = sys.argv[1:4]
ia = np.fromfile(glob.glob(cap + r"\patterns\*.ia.i32")[0], dtype=np.int32)
ja = np.fromfile(glob.glob(cap + r"\patterns\*.ja.i32")[0], dtype=np.int32)
n = len(ia) - 1
plan = [(1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1)]
with h5py.File(native, "r") as h:
    z0 = h["Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections/"
           "Starting Differences WSE"][0].astype(F)
    q0 = h["Results/Unsteady/Output/Output Blocks/Base Output/Summary Output/Cross Sections/"
           "Starting Differences Q"][0].astype(F)
nodes = len(z0)
zold, qold = z0.copy(), q0.copy()
dz, dq = np.zeros(nodes, F), np.zeros(nodes, F)
calls = []
prev = 1
bits = lambda v: [int(x) for x in np.asarray(v, F).view(np.uint32)]
for k, (step, it) in enumerate(plan):
    if step != prev:
        zold, qold = zold + dz, qold + dq
        dz[:], dq[:] = 0, 0
        prev = step
    fn = sorted(glob.glob(cap + r"\fd1d_*\k%07d_*.a.f32" % k))[0]
    a = np.fromfile(fn, F)
    b = np.fromfile(fn.replace(".a.", ".b."), F)
    x = np.fromfile(fn.replace(".a.", ".x."), F)
    dense = np.zeros((n, n), F)
    for i in range(n):
        for p in range(ia[i] - 1, ia[i + 1] - 1):
            dense[i, ja[p] - 1] = a[p]
    calls.append({"call": k, "step": step, "iteration": it,
                  "zold": bits(zold), "qold": bits(qold), "dzc": bits(dz), "dqc": bits(dq),
                  "a_dense": bits(dense.ravel()), "b": bits(b), "x_pardiso": bits(x)})
    if it == 0:
        dz, dq = x[1::2].copy(), x[0::2].copy()
    else:
        dz = dz + F(0.7) * x[1::2]
        dq = dq + F(0.7) * x[0::2]
json.dump({"schema": "fast-unsteady-capture-fixture/v1", "plan": "JunctionHydraulics p04",
           "n": n, "nodes": nodes, "dt_s": 300.0, "theta": 1.0, "t_bc_s": 0.0,
           "source": "native RasUnsteady 7.0.2 PARDISO (UNET Pardiso=-1) systems, our own run",
           "calls": calls}, open(out, "w"))
print(f"wrote {len(calls)} calls to {out}")
