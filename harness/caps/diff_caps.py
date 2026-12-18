"""Per-unit diff of two `fast-unsteady capabilities` sweeps (base and candidate), with a check of
the units behind the credited ledger rows.

usage: python3 -I diff_caps.py <units.csv> <ledger.md> <base_dir> <cand_dir> <label> <out_dir> [<per-plan.csv>]

<base_dir> and <cand_dir> hold shard-*.csv and cap/<unit_id>.json as written by cap_run.py. The
optional per-plan CSV (columns unit_id, exit, refusal_keys, verdict) cross-checks the base sweep
against an earlier one. Written under <out_dir>:

  diff-<label>-per-bundle.csv   one row per unit
  diff-<label>-changes.csv      the units whose admission, verdict, refusal keys or feature table differ
  diff-<label>-flips.csv        the units whose admission differs
  diff-<label>-credited.csv     ledger rows credited L1 or L2, the units that match them and their diff
  diff-<label>-summary.json

Admission: exit 0 admitted, 4 admitted-omitted-outputs, 3 refused, 2 invalid-bundle. A sweep made by
a runner that did not read exit 4 has empty report columns on those units; they are filled here from
the stored report, so an old sweep can be summarised again without rerunning it.
The feature table is compared as the sorted list of (key, support, detail); `detail_only` marks a
change confined to a detail string.
"""

import csv
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caps_report import ADMITTED, admission, feature_key, omitted_families, report_columns  # noqa: E402

COLS = ["unit_id", "corpus_class", "kind", "two_d", "proj", "plan", "base_exit", "cand_exit",
        "base_admission", "cand_admission", "base_verdict", "cand_verdict", "admission_change",
        "refusal_keys_base", "refusal_keys_cand", "keys_added", "keys_removed", "supported_added",
        "supported_removed", "feature_table", "raw_json_identical", "feature_changes", "plan_path"]
CREDITED_COLS = ["table", "ledger_project", "ledger_plan", "c1", "c2", "n_units", "unit_ids",
                 "admission_changes", "keys_changed", "coverage"]


def read_report(sweep_dir, unit_id):
    """The stored stdout of one unit and its parsed form; (None, None) when nothing was stored."""
    path = Path(sweep_dir) / "cap" / f"{unit_id}.json"
    if not path.exists() or path.stat().st_size == 0:
        return None, None
    raw = path.read_bytes()
    try:
        return raw, json.loads(raw)
    except ValueError:
        return raw, None


def load(sweep_dir):
    rows = {}
    for shard in sorted(glob.glob(f"{sweep_dir}/shard-*.csv")):
        with open(shard, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["exit"] == "4":
                    _, report = read_report(sweep_dir, row["unit_id"])
                    if report is None:
                        raise SystemExit(f"{sweep_dir}: exit 4 unit {row['unit_id']} has no report")
                    row.update({k: str(v) for k, v in report_columns(report).items()})
                    row["omitted"] = "|".join(omitted_families(report))
                rows[row["unit_id"]] = row
    return rows


def feature_table_of(sweep_dir, unit_id):
    raw, report = read_report(sweep_dir, unit_id)
    if report is None:
        return raw, None
    table = []
    for f in report.get("features", []):
        support = f.get("support")
        support = support if isinstance(support, str) else json.dumps(support, sort_keys=True)
        table.append((feature_key(f), support, f.get("detail", "")))
    return raw, sorted(table)


def corpus_class(unit):
    tag, path = unit.get("corpus_primary", ""), unit["plan_path"]
    if tag == "fucover":
        return "stock-7.0.2"
    if tag.startswith("regional"):
        return "regional"
    if tag == "oracle":
        if "/oracles/corpus-sciencebase/" in path:
            return "oracle-sciencebase-bundles"
        if "/oracles/baselines/" in path and "/_variants/" not in path:
            return "oracle-baseline"
        return "oracle-derived"
    return tag


def split(cell):
    return set(filter(None, cell.split("|")))


def diff_unit(unit_id, unit, b, c, base_dir, cand_dir):
    row = {k: unit.get(k, "") for k in ("unit_id", "kind", "two_d", "proj", "plan", "plan_path")}
    row["corpus_class"] = corpus_class(unit)
    if b is None or c is None:
        row.update(admission_change="missing-result",
                   base_admission="" if b is None else admission(b["exit"]),
                   cand_admission="" if c is None else admission(c["exit"]))
        return row
    row.update(base_exit=b["exit"], cand_exit=c["exit"], base_admission=admission(b["exit"]),
               cand_admission=admission(c["exit"]), base_verdict=b["verdict"],
               cand_verdict=c["verdict"], refusal_keys_base=b["refusal_keys"],
               refusal_keys_cand=c["refusal_keys"])
    rb, rc = split(b["refusal_keys"]), split(c["refusal_keys"])
    sb, sc = split(b["supported_keys"]), split(c["supported_keys"])
    row.update(keys_added="|".join(sorted(rc - rb)), keys_removed="|".join(sorted(rb - rc)),
               supported_added="|".join(sorted(sc - sb)), supported_removed="|".join(sorted(sb - sc)))
    raw_b, fb = feature_table_of(base_dir, unit_id)
    raw_c, fc = feature_table_of(cand_dir, unit_id)
    row["raw_json_identical"] = str(raw_b == raw_c)
    if fb is None or fc is None:
        row["feature_table"] = "n/a" if fb == fc else "one-side-missing"
    elif fb == fc:
        row["feature_table"] = "identical"
    else:
        only_b = [f for f in fb if f not in fc]
        only_c = [f for f in fc if f not in fb]
        same_keys = sorted((f[0], f[1]) for f in only_b) == sorted((f[0], f[1]) for f in only_c)
        row["feature_table"] = "detail_only" if same_keys else "changed"
        row["feature_changes"] = json.dumps({"base_only": only_b, "cand_only": only_c})
    row["admission_change"] = (
        "same" if row["base_admission"] == row["cand_admission"]
        else f"{row['base_admission']} -> {row['cand_admission']}")
    return row


def credited_rows(ledger_md):
    """(table, project, plan, c1, c2) of the ledger rows whose (c1) or (c2) cell starts with L1 or L2."""
    section = None
    out = []
    with open(ledger_md, encoding="utf-8") as ledger:
        for line in ledger:
            if line.startswith("## "):
                section = line[3:].strip()
                continue
            if not line.startswith("|") or line.startswith(("|---", "| #", "| Variant")):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if section and section.startswith("HEC-RAS 7.0 example corpus") and len(cells) >= 13:
                table, proj, plan, c1, c2 = "1d-stock", cells[1], cells[2], cells[10], cells[11]
            elif section and section.startswith("ScienceBase") and len(cells) >= 9:
                table, proj, plan, c1, c2 = "sciencebase", cells[1], cells[2], cells[6], cells[7]
            else:
                continue
            if re.match(r"L[12]\b", c1) or re.match(r"L[12]\b", c2):
                out.append((table, proj, plan, c1, c2))
    return out


def norm(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def match_credited(credited, rows, units):
    by_project_plan = {}
    for row in rows:
        unit = units[row["unit_id"]]
        plan = unit["plan"]
        plan = re.sub(r"^p", "", plan).zfill(2) if plan.isdigit() else norm(plan)
        by_project_plan.setdefault((norm(unit["proj"]), plan), []).append(row)
    out = []
    for table, proj, plan, c1, c2 in credited:
        hit = list(by_project_plan.get((norm(proj), re.sub(r"^p", "", plan.lower())), []))
        if not hit and table == "sciencebase":
            # These units take proj and plan from the HDF file name, so also look in the path.
            hit = [r for r in rows
                   if re.search(rf"[./_]{re.escape(plan)}[./_]", r["plan_path"]) or f"{plan}.p" in r["plan_path"]]
        changes = sorted({r["admission_change"] for r in hit})
        keys = sorted({(r.get("keys_added", ""), r.get("keys_removed", "")) for r in hit} - {("", "")})
        out.append(dict(table=table, ledger_project=proj, ledger_plan=plan, c1=c1[:60], c2=c2[:60],
                        n_units=len(hit), unit_ids=";".join(r["unit_id"] for r in hit),
                        admission_changes="|".join(changes), keys_changed=json.dumps(keys),
                        coverage="in-sweep" if hit else "NOT-IN-SWEEP"))
    return out


def crosscheck(path, base):
    with open(path, newline="", encoding="utf-8") as f:
        earlier = {r["unit_id"]: r for r in csv.DictReader(f)}
    compared = same = 0
    different = []
    for unit_id, b in base.items():
        e = earlier.get(unit_id)
        if e is None or not e["exit"]:
            continue
        compared += 1
        if (e["exit"], e["refusal_keys"], e["verdict"]) == (b["exit"], b["refusal_keys"], b["verdict"]):
            same += 1
        else:
            different.append(dict(unit_id=unit_id, earlier_exit=e["exit"], earlier_keys=e["refusal_keys"],
                                  base_exit=b["exit"], base_keys=b["refusal_keys"]))
    return dict(compared=compared, identical=same, n_different=len(different), different=different[:20])


def family_counts(sweep):
    return dict(sorted(Counter(row["omitted"] for row in sweep.values() if "omitted" in row).items()))


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, cols)
        writer.writeheader()
        writer.writerows(rows)


def main(argv):
    units_csv, ledger_md, base_dir, cand_dir, label, out_dir = argv[1:7]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(units_csv, newline="", encoding="utf-8") as f:
        units = {r["unit_id"]: r for r in csv.DictReader(f)}
    base, cand = load(base_dir), load(cand_dir)
    rows = [diff_unit(uid, unit, base.get(uid), cand.get(uid), base_dir, cand_dir)
            for uid, unit in units.items()]
    rows.sort(key=lambda r: (r["corpus_class"], r.get("plan_path", "")))
    changed = [r for r in rows
               if r["admission_change"] != "same" or r.get("keys_added") or r.get("keys_removed")
               or r.get("supported_added") or r.get("supported_removed")
               or r.get("feature_table") not in ("identical", "n/a", None)
               or r.get("base_verdict") != r.get("cand_verdict")]
    flips = [r for r in rows if r["admission_change"] != "same"]
    write_csv(out / f"diff-{label}-per-bundle.csv", COLS, rows)
    write_csv(out / f"diff-{label}-changes.csv", COLS, changed)
    write_csv(out / f"diff-{label}-flips.csv", COLS, flips)
    cred = match_credited(credited_rows(ledger_md), rows, units)
    write_csv(out / f"diff-{label}-credited.csv", CREDITED_COLS, cred)

    base_by = Counter(r.get("base_admission") for r in rows)
    cand_by = Counter(r.get("cand_admission") for r in rows)
    summary = dict(
        label=label, units=len(units), base_results=len(base), cand_results=len(cand),
        missing_results=[r["unit_id"] for r in rows if r["admission_change"] == "missing-result"],
        base_by_admission=dict(base_by), cand_by_admission=dict(cand_by),
        base_admitted_total=sum(base_by[a] for a in ADMITTED),
        cand_admitted_total=sum(cand_by[a] for a in ADMITTED),
        base_omitted_families=family_counts(base), cand_omitted_families=family_counts(cand),
        admission_changes=dict(Counter(r["admission_change"] for r in rows
                                       if r["admission_change"] != "same")),
        units_changed=len(changed),
        raw_json_identical=sum(1 for r in rows if r.get("raw_json_identical") == "True"),
        feature_table=dict(Counter(r.get("feature_table") for r in rows)),
        credited_rows=len(cred),
        credited_in_sweep=sum(1 for r in cred if r["coverage"] == "in-sweep"),
        credited_not_in_sweep=[f"{r['ledger_project']} {r['ledger_plan']}"
                               for r in cred if r["coverage"] != "in-sweep"],
        credited_with_change=[f"{r['ledger_project']} {r['ledger_plan']}" for r in cred
                              if r["admission_changes"] not in ("same", "") or r["keys_changed"] != "[]"],
        admitted_on_base_not_admitted_on_cand=[
            r["unit_id"] for r in rows
            if r.get("base_admission") in ADMITTED and r.get("cand_admission") not in ADMITTED],
        crosscheck=crosscheck(argv[7], base) if len(argv) > 7 else None,
    )
    (out / f"diff-{label}-summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv)
