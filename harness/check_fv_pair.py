"""Solve and compare both one-core P3 reference plans on faer and MKL.

Every solve runs with --require-intel-libm: set FAST_UNSTEADY_INTEL_LIBM (docs/libm.md).
"""

import argparse
import json
from pathlib import Path
import subprocess

import h5py

from compare import ROOT, compare, markdown


ITERATION_ERROR = f"{ROOT}/Output/Output Blocks/Computation Block/Global/1D Iteration Error"
# Zero-based indices and the native and candidate float32 encodings.
KNOWN_JH_ERROR = {
    "faer": ((864, 0), 0x34D000DA, 0x34D000DC),
    "mkl": ((861, 0), 0x36AD4385, 0x36AD4386),
}


def passes(report, case, backend, allow_known_jh_diagnostic, native, candidate):
    if not report["counts"]["baseline_datasets"] or report["counts"]["extra_in_candidate"]:
        return False
    if report["verdict"] == "L1":
        return True
    if not allow_known_jh_diagnostic or case != "jh" or report["verdict"] != "L2":
        return False
    differences = [row for row in report["datasets"] if not row["bitwise"]]
    if len(differences) != 1 or any(
        not row["bitwise"] and not row["volatile"] for row in report["summary_attrs"]
    ):
        return False
    difference, = differences
    index, native_bits, candidate_bits = KNOWN_JH_ERROR[backend]
    if (
        difference["path"] != ITERATION_ERROR
        or difference["status"] != "numeric"
        or difference["n_diff"] != 1
        or difference.get("first_diff_row") != index[0]
        or difference["dtype_a"] != "float32"
    ):
        return False
    with h5py.File(native) as baseline, h5py.File(candidate) as result:
        expected = baseline[ITERATION_ERROR][()].view("<u4")
        actual = result[ITERATION_ERROR][()].view("<u4")
    if expected[index] != native_bits or actual[index] != candidate_bits:
        return False
    actual[index] = native_bits
    return actual.tobytes() == expected.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("faer-bin", "mkl-bin", "jh-bundle", "jh-native", "out-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--3r-bundle", dest="three_reach_bundle", type=Path, required=True)
    parser.add_argument("--3r-native", dest="three_reach_native", type=Path, required=True)
    parser.add_argument(
        "--allow-known-jh-diagnostic",
        action="store_true",
        help="accept the recorded single-value JunctionHydraulics L2 difference",
    )
    parser.add_argument("--mixed-bundle", type=Path)
    parser.add_argument("--mixed-native", type=Path)
    args = parser.parse_args()
    if bool(args.mixed_bundle) != bool(args.mixed_native):
        parser.error("--mixed-bundle and --mixed-native must be supplied together")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    passed = True
    backends = (("faer", args.faer_bin), ("mkl", args.mkl_bin))
    cases = [
        ("jh", args.jh_bundle, args.jh_native, backends),
        ("3r", args.three_reach_bundle, args.three_reach_native, backends),
    ]
    if args.mixed_bundle:
        cases.append(("mixed", args.mixed_bundle, args.mixed_native, (("mkl", args.mkl_bin),)))
    for case, bundle, native, executables in cases:
        for backend, executable in executables:
            label = f"{case}-{backend}"
            report_dir = args.out_dir / label
            report_dir.mkdir()
            candidate = report_dir / "candidate.hdf"
            result = subprocess.run(
                [
                    executable.resolve(), "solve", bundle, "--out", candidate,
                    "--fv-backend", backend, "--require-intel-libm",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            (report_dir / "solve-stdout.txt").write_text(result.stdout, encoding="utf-8")
            (report_dir / "solve-stderr.txt").write_text(result.stderr, encoding="utf-8")
            # Exit 4 is "completed with omitted outputs" (docs/omitted-outputs.md): results exist.
            if result.returncode not in (0, 4):
                print(f"{label} solve failed with exit code {result.returncode}; see {report_dir}")
                passed = False
                continue
            report = compare(native, candidate, 0.01, 1e-3, 1e-3)
            accepted = passes(
                report, case, backend, args.allow_known_jh_diagnostic, native, candidate
            )
            (report_dir / "report.json").write_text(
                json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8"
            )
            (report_dir / "report.md").write_text(
                markdown(report, label, "bitwise"), encoding="utf-8"
            )
            print(f"{label} {report['verdict']} {'pass' if accepted else 'fail'} {report_dir}")
            passed &= accepted
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
