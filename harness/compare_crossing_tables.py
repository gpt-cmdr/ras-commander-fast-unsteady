"""Compare the stored curves in native and candidate 1D crossing families."""

import argparse
import json
from pathlib import Path

import h5py


TABLES = "Geometry/Structures/Property Tables"


def layout(dataset):
    return (dataset.id.get_type().encode(), dataset.shape, dataset.maxshape,
            dataset.id.get_create_plist().get_layout(), dataset.chunks,
            dataset.compression, dataset.compression_opts, dataset.shuffle,
            dataset.fletcher32, dataset.scaleoffset)


def attribute(group, name):
    if name not in group.attrs:
        return None
    identifier = group.attrs.get_id(name)
    value = group.attrs[name]
    return (identifier.get_type().encode(), identifier.shape,
            value if isinstance(value, (bytes, str)) else value.tobytes())


def curves(info, values):
    if info.ndim != 2 or info.shape[1] != 2 or info.dtype.kind != "i" or info.dtype.itemsize != 4:
        raise ValueError("Info must contain int32 offsets and counts")
    if (values.ndim != 2 or values.shape[1] != 2
            or values.dtype.kind != "f" or values.dtype.itemsize != 4):
        raise ValueError("Values must contain float32 discharge and headwater columns")
    offset = 0
    for start, count in info.tolist():
        if start != offset or count < 1 or start + count > len(values):
            raise ValueError(f"Invalid curve range ({start}, {count}) at offset {offset}")
        offset = start + count
        yield values[start:offset]
    if offset != len(values):
        raise ValueError(f"{len(values) - offset} Values rows follow the final curve")


def compare_family(native, candidate):
    dataset_differences = sorted(set(native) ^ set(candidate))
    if any(name not in group for group in (native, candidate) for name in ("Info", "Values")):
        return dict(bitwise=False, dataset_differences=dataset_differences,
                    error="A family is missing Info or Values")
    layout_differences = [name for name in ("Info", "Values")
                          if layout(native[name]) != layout(candidate[name])]
    attribute_differences = [name for name in sorted(set(native.attrs) | set(candidate.attrs))
                             if attribute(native, name) != attribute(candidate, name)]
    native_info, native_values = native["Info"][...], native["Values"][...]
    rust_info, rust_values = candidate["Info"][...], candidate["Values"][...]
    native_curves = list(curves(native_info, native_values))
    rust_curves = list(curves(rust_info, rust_values))
    failures = []
    for index in range(max(len(native_curves), len(rust_curves))):
        a = native_curves[index] if index < len(native_curves) else None
        b = rust_curves[index] if index < len(rust_curves) else None
        if a is None or b is None or a.shape != b.shape:
            failures.append(dict(curve=index, native_rows=len(a) if a is not None else 0,
                                 candidate_rows=len(b) if b is not None else 0))
            continue
        info_exact = native_info[index].tobytes() == rust_info[index].tobytes()
        columns = [a[:, col].tobytes() == b[:, col].tobytes() for col in range(2)]
        if not (info_exact and all(columns)):
            failures.append(dict(curve=index, info_bitwise=info_exact,
                                 discharge_bitwise=columns[0], headwater_bitwise=columns[1]))
    return dict(
        bitwise=not any((dataset_differences, layout_differences, attribute_differences, failures)),
        native_curves=len(native_curves), candidate_curves=len(rust_curves),
        curve_differences=failures, attribute_differences=attribute_differences,
        layout_differences=layout_differences, dataset_differences=dataset_differences,
    )


def compare_crossing_tables(native_path, candidate_path):
    with h5py.File(native_path) as a, h5py.File(candidate_path) as b:
        native = a.get(TABLES, {})
        candidate = b.get(TABLES, {})
        if any(not isinstance(group, (dict, h5py.Group)) for group in (native, candidate)):
            return dict(bitwise=False, error=f"{TABLES} must be a group")
        missing = sorted(set(native) - set(candidate))
        extra = sorted(set(candidate) - set(native))
        families = {}
        for name in sorted(set(native) & set(candidate)):
            try:
                families[name] = compare_family(native[name], candidate[name])
            except (AttributeError, TypeError, ValueError) as error:
                families[name] = dict(bitwise=False, error=str(error))
    return dict(bitwise=not missing and not extra and all(row["bitwise"] for row in families.values()),
                missing=missing, extra=extra, families=families)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    report = compare_crossing_tables(args.native, args.candidate)
    print(json.dumps(report, indent=2))
    return int(not report["bitwise"])


if __name__ == "__main__":
    raise SystemExit(main())
