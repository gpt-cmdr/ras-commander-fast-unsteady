"""Write the US Customary view of an SI plan HDF as a plan HEC-RAS can run in US Customary units.

Usage: python -I harness/si_us_view.py SI_PLAN.tmp.hdf US_PLAN.tmp.hdf [--only PREFIX]...
           [--keep-label]

fast-unsteady solves an SI plan by presenting it to its engine in US Customary units
(`fast_unsteady_bundle::units`, docs/si-units.md): every stored value is converted in binary64
and, for a binary32 dataset, narrowed to binary32. This tool writes that view into a copy of the
plan and labels the copy US Customary, so that native HEC-RAS can run the plan the engine
computes. The native run of the copy and the native run of the SI plan then differ only by what
HEC-RAS does differently for an SI plan.

HEC-RAS takes the unit system of a run from the geometry sidecar, not from the plan HDF: for the
native run of the copy, set the fourth logical flag on line 7 of the `.xGG` file to `F` and the
unit line of the `.prj` file to `English Units`.

Every float dataset under the groups the 2D solver reads must be classified here; an unknown
one stops the tool. The 1D template tables every HEC-RAS plan HDF carries are left alone.
`--only PREFIX` converts only the objects under PREFIX and `--keep-label` leaves the unit labels
alone; both are for bisecting a difference.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys

import h5py
import numpy as np

FEET_PER_METRE = 3.28084
MILLIMETRES_PER_INCH = 25.4
SAME, LENGTH, AREA, VOLUME, DEPTH = "same", "length", "area", "volume", "depth"


def to_us(kind: str, values) -> np.ndarray:
    """SI values in US Customary units, in binary64 (`Quantity::to_us`)."""
    v = np.asarray(values, dtype=np.float64)
    if kind == SAME:
        return v
    if kind == LENGTH:
        return v * FEET_PER_METRE
    if kind == AREA:
        return v * (FEET_PER_METRE * FEET_PER_METRE)
    if kind == VOLUME:
        return v * (FEET_PER_METRE * FEET_PER_METRE * FEET_PER_METRE)
    if kind == DEPTH:
        return v / MILLIMETRES_PER_INCH
    raise ValueError(kind)


def convert(kind: str, values) -> np.ndarray:
    """The binary64 conversion, narrowed back to the stored type."""
    values = np.asarray(values)
    if kind == SAME:
        return values
    return to_us(kind, values).astype(values.dtype)


# Datasets of one 2D flow area, by their path below the area group.
AREA_LEAF = {
    "Cells Center Coordinate": [LENGTH],
    "FacePoints Coordinate": [LENGTH],
    "Perimeter": [LENGTH],
    "Faces Perimeter Values": [LENGTH],
    "Cells Minimum Elevation": [LENGTH],
    "Faces Minimum Elevation": [LENGTH],
    "FacePoints Elevation": [LENGTH],
    "Faces Low Elevation Centroid": [LENGTH],
    "Cells Surface Area": [AREA],
    "Cells Center Manning's n": [SAME],
    "Cells Volume Elevation Values": [LENGTH, VOLUME],
    "Faces Area Elevation Values": [LENGTH, AREA, LENGTH, SAME],
    "Faces NormalUnitVector and Length": [SAME, SAME, LENGTH],
    "Faces Profile Values": [LENGTH],
    "Infiltration/Curve Number": [SAME],
    "Infiltration/Abstraction Ratio": [SAME],
    "Infiltration/Minimum Infiltration Rate": [DEPTH],
    "Percent Impervious/Percent Impervious": [SAME],
}
OTHER = {
    "Geometry/2D Flow Areas/Cell Points": [LENGTH],
    "Geometry/2D Flow Areas/Polygon Points": [LENGTH],
    "Geometry/2D Flow Area Break Lines/Polyline Points": [LENGTH],
    "Geometry/2D Flow Area Refinement Regions/Polygon Points": [LENGTH],
    "Geometry/Boundary Condition Lines/Polyline Points": [LENGTH],
    "Geometry/Reference Lines/Polyline Points": [LENGTH],
    "Geometry/Reference Lines/Terrain Profiles Values": [LENGTH],
    "Event Conditions/Meteorology/Precipitation/Values": [DEPTH],
    "Event Conditions/Meteorology/Precipitation/Imported Raster Data/Values": [DEPTH],
    "Event Conditions/Meteorology/Precipitation/Imported Raster Data/Values (Vertical)": [DEPTH],
}
BOUNDARY = {
    "Flow Hydrographs": [SAME, VOLUME],
    "Stage Hydrographs": [SAME, LENGTH],
    "Normal Depths": [SAME],
}
# Float members of compound datasets; a member not named here is the same in both systems.
COMPOUND = {
    ("Geometry/2D Flow Areas/Attributes", "Cell Vol Tol"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Face Profile Tol"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Face Area Tol"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Laminar Depth"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Spacing dx"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Spacing dy"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Shift dx"): LENGTH,
    ("Geometry/2D Flow Areas/Attributes", "Shift dy"): LENGTH,
    ("Geometry/2D Flow Area Break Lines/Attributes", "Cell Spacing Near"): LENGTH,
    ("Geometry/2D Flow Area Break Lines/Attributes", "Cell Spacing Far"): LENGTH,
    ("Geometry/2D Flow Area Refinement Regions/Attributes", "Spacing dx"): LENGTH,
    ("Geometry/2D Flow Area Refinement Regions/Attributes", "Spacing dy"): LENGTH,
    ("Geometry/2D Flow Area Refinement Regions/Attributes", "Shift dx"): LENGTH,
    ("Geometry/2D Flow Area Refinement Regions/Attributes", "Shift dy"): LENGTH,
    ("Geometry/2D Flow Area Refinement Regions/Attributes", "Perimeter Spacing"): LENGTH,
    ("Geometry/2D Flow Area Refinement Regions/Attributes", "Far Spacing"): LENGTH,
    ("Geometry/Boundary Condition Lines/Attributes", "Length"): LENGTH,
    ("Geometry/Boundary Condition Lines/External Faces", "Station Start"): LENGTH,
    ("Geometry/Boundary Condition Lines/External Faces", "Station End"): LENGTH,
    ("Geometry/Boundary Condition Lines/Internal Cells", "Station Start"): LENGTH,
    ("Geometry/Boundary Condition Lines/Internal Cells", "Station End"): LENGTH,
    ("Geometry/Reference Lines/Attributes", "Length"): LENGTH,
    ("Geometry/Reference Lines/Internal Faces", "Station Start"): LENGTH,
    ("Geometry/Reference Lines/Internal Faces", "Station End"): LENGTH,
    ("Geometry/Reference Lines/Internal Cells", "Station Start"): LENGTH,
    ("Geometry/Reference Lines/Internal Cells", "Station End"): LENGTH,
}
PLAN_LENGTH = {
    "2D Water Surface Tolerance",
    "2D Volume Tolerance",
    "2D WS Max Tolerance",
    "2D WS RMS Tolerance",
    "2D WS Stalling Tolerance",
    "1D Water Surface Elevation Tolerance",
    "1D Storage Area Elevation Tolerance",
    "1D Maximum Water Surface Error To Abort",
    "1D-2D Water Surface Tolerance",
}
AREA_ATTR = {
    "Cell Average Size": AREA,
    "Cell Maximum Size": AREA,
    "Cell Minimum Size": AREA,
    "Cell Volume Tolerance": LENGTH,
    "Face Area Elevation Tolerance": LENGTH,
    "Face Profile Tolerance": LENGTH,
    "Laminar Depth": LENGTH,
    "Extents": LENGTH,
}
# Left as stored: the 1D template tables and the structure tables of a 2D-only plan.
IGNORED = (
    "Geometry/Cross Sections/",
    "Geometry/GeomPreprocess/",
    "Geometry/River ",
    "Geometry/Structures/",
)
SAME_ANYWHERE = ("Cell Weights", "Face Weights")
UNIT_TEXT = {"m": "ft", "m^2": "ft^2", "m^3": "ft^3", "mm": "in", "m/s": "ft/s", "m^3/s": "cfs"}


def columns_of(name: str) -> list[str] | None:
    """The quantity of each column of the float dataset `name`, or None when it is unknown."""
    if name in OTHER:
        return OTHER[name]
    m = re.match(r"Geometry/2D Flow Areas/[^/]+/(.+)$", name)
    if m and m.group(1) in AREA_LEAF:
        return AREA_LEAF[m.group(1)]
    m = re.match(r"Event Conditions/Unsteady/Boundary Conditions/([^/]+)/", name)
    if m:
        return BOUNDARY.get(m.group(1))
    if name.rsplit("/", 1)[-1] in SAME_ANYWHERE:
        return [SAME]
    return None


def set_text(obj, key: str, texts: list[str], shape: tuple[int, ...]) -> None:
    """Write a text attribute as HEC-RAS does: fixed length, null terminated, as long as the text.

    The native reader expects that type; h5py's own string attributes are null padded.
    """
    width = max(len(t) for t in texts)
    tid = h5py.h5t.C_S1.copy()
    tid.set_size(width)
    tid.set_strpad(h5py.h5t.STR_NULLTERM)
    space = h5py.h5s.create(h5py.h5s.SCALAR) if shape == () else h5py.h5s.create_simple(shape)
    if key in obj.attrs:
        del obj.attrs[key]
    attr = h5py.h5a.create(obj.id, key.encode(), tid, space)
    attr.write(np.array([t.encode() for t in texts], dtype=f"S{width}").reshape(shape), mtype=tid)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("dest")
    parser.add_argument("--only", action="append", default=[], metavar="PREFIX")
    parser.add_argument("--keep-label", action="store_true")
    args = parser.parse_args()

    def wanted(name: str) -> bool:
        return not args.only or any(name.startswith(prefix) for prefix in args.only)

    shutil.copyfile(args.source, args.dest)
    counts = {"datasets": 0, "members": 0, "attributes": 0}
    unknown: list[str] = []
    with h5py.File(args.dest, "r+") as h:
        if h.attrs["Units System"] not in (b"SI Units", "SI Units"):
            raise SystemExit(f"{args.source}: not an SI plan ({h.attrs['Units System']!r})")

        def visit(name, obj):
            if not isinstance(obj, h5py.Dataset) or name.startswith("Results/"):
                return
            if any(name.startswith(p) for p in IGNORED) or not wanted(name):
                return
            dt = obj.dtype
            if dt.kind == "f":
                cols = columns_of(name)
                if cols is None:
                    unknown.append(name)
                    return
                if all(c == SAME for c in cols):
                    return
                data = obj[()]
                if len(cols) == 1:
                    data = convert(cols[0], data)
                else:
                    if data.ndim != 2 or data.shape[1] != len(cols):
                        raise SystemExit(f"{name}: shape {data.shape} for {len(cols)} columns")
                    for k, kind in enumerate(cols):
                        data[:, k] = convert(kind, data[:, k])
                obj[...] = data
                counts["datasets"] += 1
            elif dt.kind == "V":
                # One float member at a time: writing a whole row back would pass its text
                # members through h5py, which cuts a full-width null-terminated string short
                # (`External` becomes `Externa`, and HEC-RAS stops on the boundary type).
                for member in dt.names:
                    if dt[member].kind != "f":
                        continue
                    kind = COMPOUND.get((name, member), SAME)
                    if kind != SAME:
                        obj[member] = convert(kind, obj[member])
                        counts["members"] += 1

        h.visititems(visit)
        if unknown:
            raise SystemExit("unclassified float datasets:\n  " + "\n  ".join(unknown))

        def set_attr(obj, key, value):
            obj.attrs.modify(key, np.asarray(value, dtype=np.asarray(obj.attrs[key]).dtype))
            counts["attributes"] += 1

        plan = h["Plan Data/Plan Parameters"]
        if wanted("Plan Data/Plan Parameters"):
            for key in list(plan.attrs):
                value = plan.attrs[key]
                if key in PLAN_LENGTH and np.asarray(value).dtype.kind == "f":
                    set_attr(plan, key, convert(LENGTH, value))
                elif key == "1D-2D Minimum Flow Tolerance":
                    set_attr(plan, key, convert(VOLUME, value))
        for area in h["Geometry/2D Flow Areas"].values():
            if isinstance(area, h5py.Group) and wanted(area.name.lstrip("/") + "/"):
                for key, kind in AREA_ATTR.items():
                    if key in area.attrs:
                        set_attr(area, key, convert(kind, area.attrs[key]))
        if "Extents" in h["Geometry"].attrs and wanted("Geometry/2D Flow Areas/"):
            set_attr(h["Geometry"], "Extents", convert(LENGTH, h["Geometry"].attrs["Extents"]))

        def relabel(_name, obj):
            for key in ("Units", "Unit"):
                if key not in obj.attrs:
                    continue
                value = obj.attrs[key]
                if isinstance(value, bytes):
                    if value.decode() in UNIT_TEXT:
                        set_text(obj, key, [UNIT_TEXT[value.decode()]], ())
                elif isinstance(value, np.ndarray) and value.dtype.kind == "S":
                    old = [v.decode() for v in value.ravel()]
                    new = [UNIT_TEXT.get(text, text) for text in old]
                    if new != old:
                        set_text(obj, key, new, value.shape)

        if not args.keep_label:
            relabel("", h)
            h.visititems(relabel)
            set_text(h, "Units System", ["US Customary"], ())
    label = "SI Units (label kept)" if args.keep_label else "US Customary"
    print(
        f"{args.dest}: {counts['datasets']} datasets, {counts['members']} compound members and "
        f"{counts['attributes']} attributes converted; units system {label}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
