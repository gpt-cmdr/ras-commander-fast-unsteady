"""Compare a result in SI units with a result of the same plan computed in US Customary units.

Usage: python -I harness/si_us_result_compare.py SI_RESULT.hdf US_RESULT.hdf [--tol 0.003]
           [--label TEXT]

The US Customary result is the run of the plan's US Customary view (harness/si_us_view.py). Its
water surface is converted as HEC-RAS writes an SI result, binary32 feet times binary32 0.3048,
so two runs of the same computation compare equal to the bit (docs/si-units.md).

Prints, for the base-output water surface of the physical cells of the first 2D area (the
`Cell Count` of the area, as harness/compare.py counts them): the cell-times equal to the bit,
the largest difference, the cells that ever differ by more than the tolerance and the 99.99th
percentile of the per-cell maximum. Exit code 0 when no cell exceeds the tolerance, 1 otherwise,
2 when the two results do not hold the same series.
"""

from __future__ import annotations

import argparse
import sys

import h5py
import numpy as np

SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas"
METRES_PER_FOOT = np.float32(0.3048)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("si")
    parser.add_argument("us")
    parser.add_argument("--tol", type=float, default=0.003, help="metres")
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    with h5py.File(args.si, "r") as h:
        area = next(iter(h[SERIES].keys()))
        si = h[f"{SERIES}/{area}/Water Surface"][:]
        cells = si.shape[1]
        for row in h["Geometry/2D Flow Areas/Attributes"][()]:
            if row["Name"].decode().rstrip("\x00 ") == area:
                cells = int(row["Cell Count"])
    with h5py.File(args.us, "r") as h:
        us = h[f"{SERIES}/{area}/Water Surface"][:]
    if si.shape != us.shape:
        print(f"shapes differ: {si.shape} and {us.shape}", file=sys.stderr)
        return 2
    converted = (us.astype(np.float32) * METRES_PER_FOOT).astype(np.float32)
    real = slice(0, min(cells, si.shape[1]))
    difference = np.abs(converted[:, real].astype(np.float64) - si[:, real].astype(np.float64))
    same = int((converted[:, real] == si[:, real]).sum())
    over = int((difference > args.tol).any(axis=0).sum())
    print(
        f"{args.label}: {difference.shape[1]} cells x {difference.shape[0]} times; bitwise equal "
        f"cell-times {same} of {difference.size} ({100.0 * same / difference.size:.4f} %); "
        f"max |dWSE| {difference.max():.6g} m; cells ever over {args.tol} m: {over}; "
        f"p99.99 of per-cell max {np.quantile(difference.max(axis=0), 0.9999):.3g} m"
    )
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
