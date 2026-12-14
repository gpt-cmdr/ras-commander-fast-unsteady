"""Score the 12 Chippewa rain/Courant reports written by regress_rain12.ps1."""

import argparse
import json
from pathlib import Path

CASES = (
    "66_adapt_norain",
    "66_adapt_rain",
    "66_fixed_norain",
    "66_fixed_rain",
    "702_adapt_norain",
    "702_adapt_rain",
    "702_b1m_o10",
    "702_b20s",
    "702_b20s_o1m",
    "702_b2m_c4",
    "702_fixed_norain",
    "702_fixed_rain",
)


def check_case(root: Path, case: str) -> bool:
    path = root / case / "report.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["schema"] != "fast-unsteady-parity/v1" or report["label"] != case:
            raise ValueError("unexpected report schema or case label")

        counts = report["counts"]
        baseline = counts["baseline_datasets"]
        candidate = counts["candidate_datasets"]
        bitwise = counts["bitwise"]
        missing = counts["missing_in_candidate"]
        extra = counts["extra_in_candidate"]
        verdict = report["verdict"]
        valid_l1 = (
            verdict == "L1"
            and report["l1"]["pass"] is True
            and all(type(count) is int for count in (baseline, candidate, bitwise, missing, extra))
            and baseline > 0
            and candidate == bitwise == baseline
            and missing == extra == 0
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"{case} invalid report ({error})")
        return False

    status = verdict if verdict != "L1" or valid_l1 else "invalid L1"
    print(f"{case} {status} {bitwise}/{baseline} missing={missing} extra={extra}")
    return valid_l1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, help="run folder containing one report directory per case")
    args = parser.parse_args()
    passed = sum(check_case(args.reports, case) for case in CASES)
    print(f"rain/Courant {passed}/{len(CASES)} L1")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
