"""Reading one `fast-unsteady capabilities` report, shared by the sweep runner and the diff.

Exit codes of the command: 0 admitted; 4 admitted, with requested outputs that the engine does not
write; 3 refused; 2 invalid bundle; anything else is an error. Exits 0, 3 and 4 print a full report.
"""

import json

# Exit codes that print a full report on stdout.
REPORT_EXITS = (0, 3, 4)

# Admission classes that mean the plan is admitted.
ADMITTED = ("admitted", "admitted-omitted-outputs")


def admission(exit_code):
    """The admission class of one exit code, given as a number or as the shard CSV's text."""
    return {
        "0": "admitted",
        "4": "admitted-omitted-outputs",
        "3": "refused",
        "2": "invalid-bundle",
    }.get(str(exit_code), f"error:{exit_code}")


def is_refused(feature):
    support = feature.get("support")
    if support == "refused":
        return True
    if isinstance(support, dict):
        return "refused" in support or "Refused" in support or "planned" in support
    return False


def feature_key(feature):
    # Some refusals carry `feature` instead of `key`.
    return feature.get("key") or feature.get("feature") or "?"


def report_columns(report):
    """The shard CSV columns read from a parsed report."""
    features = report.get("features", [])
    refused = sorted({feature_key(f) for f in features if is_refused(f)})
    ruleset = report.get("ruleset")
    return {
        "verdict": report.get("verdict", ""),
        "ruleset": json.dumps(ruleset) if ruleset is not None else "",
        "n_features": len(features),
        "n_refusals": len(refused),
        "refusal_keys": "|".join(refused),
        "only_key": refused[0] if len(refused) == 1 else "",
        "unqualified_used": "|".join(report.get("unqualified_features_used", [])),
        "supported_keys": "|".join(sorted({feature_key(f) for f in features if not is_refused(f)})),
    }


def omitted_families(report):
    """The families of requested outputs that the report says are not written."""
    entries = (report.get("omitted_outputs") or {}).get("entries", [])
    return sorted({entry.get("family", "?") for entry in entries})
