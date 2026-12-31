#!/usr/bin/env python3
"""Reproducible public benchmark runner for ras-commander-fast-unsteady.

Mirrors the structure, load-guard semantics, correctness grading, and strict Output & Privacy
contract of ras-commander-fast-dss/benchmarks/bench_public.py.

Usage::

    python benchmarks/bench_public.py --quick --corpus-dir ./work/corpus \\
        --fast-unsteady /path/to/fast-unsteady --out ./bench_public_results
    python benchmarks/bench_public.py --corpus-dir ./work/corpus \\
        --solvers faer,mkl --reps 3 --max-cpu 15 --out ./bench_public_results

Output & Privacy Contract:
  * ``bench_public.json``, ``bench_public.md``, and console output NEVER contain exception text,
    stack traces, local workstation paths, usernames, hostnames, or OS-reported CPU model prose
    (``machine.cpu_model`` is always ``"not recorded"``).
  * Failures are published only as structured, allowlisted category messages + validated exception
    class names.
  * Raw error text, tracebacks, and OS-reported CPU model go ONLY to optional ``--diagnostics FILE``
    (stamped ``NOT FOR PUBLISHING``).
  * Usage errors print a fixed message without echoing rejected arguments (exit status 2).

Exit codes:
  * 0 — Every attempted case passed.
  * 2 — Usage error.
  * 3 — At least one parity or output mismatch.
  * 4 — At least one solver/worker error or run-level failure.
  * 5 — Load guard refused to time (busy host or unmeasurable CPU load).

Never invokes Ras.exe, RasUnsteady.exe, or ras.exe directly.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parent.parent
MANIFEST_PATH = SCRIPT.parent / "corpus_manifest.json"
COMPARE_SCRIPT = REPO / "harness" / "compare.py"

SOLVERS = ("faer", "mkl", "gpu", "ras2025-explicit")
QUICK_CASES = ("chip-dw-p02", "be-dw-p06", "be-swe-p19", "mun-swe-1s-12h", "tuo-swe-1s-12h", "kz-dw-10s-6h")

# ============================================================================ published text
# Nothing published (JSON, Markdown, console) ever contains exception text or OS CPU prose.

FAILURE_TEXT = {
    "solver_exception": "the solver worker raised an exception during the case",
    "timeout": "the worker timed out and was stopped",
    "launch_error": "the worker process could not start",
    "no_result": "the worker exited without writing a result",
    "nonzero_exit": "the worker exited with a nonzero status",
    "refused": "the solver refused the plan before writing output",
    "compare_failed": "parity comparison against baseline failed",
    "binary_missing": "the fast-unsteady executable could not be found or run",
    "internal_error": "the benchmark script raised an unexpected exception",
}

_CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_PEP440_PUBLIC = re.compile(
    r"(?:[0-9]+!)?[0-9]+(?:\.[0-9]+)*"
    r"(?:[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview|exp)[-_.]?[0-9]*)?"
    r"(?:-[0-9]+|[-_.]?(?:post|rev|r)[-_.]?[0-9]*)?"
    r"(?:[-_.]?dev[-_.]?[0-9]*)?",
    re.IGNORECASE,
)
VERSION_KEYS = ("fast-unsteady", "ras-commander", "numpy", "h5py")
OS_NAMES = ("Windows", "Linux", "Darwin")
ARCH_NAMES = {
    "amd64": "x86_64", "x86_64": "x86_64", "x64": "x86_64",
    "arm64": "arm64", "aarch64": "arm64",
    "x86": "x86", "i386": "x86", "i686": "x86", "armv7l": "arm",
}
PY_IMPLEMENTATIONS = ("CPython", "PyPy")
_RELEASE = re.compile(r"[0-9]{1,6}(?:\.[0-9]{1,6}){0,5}")
CPU_MODEL_NOT_RECORDED = "not recorded"
CPUINFO = Path("/proc/cpuinfo")


def class_name(name) -> str:
    return name if isinstance(name, str) and _CLASS_NAME.fullmatch(name) else "UnrecognizedError"


def version_text(value) -> str:
    if not isinstance(value, str):
        return "unspecified"
    public = value.strip().split("+", 1)[0]
    return public if _PEP440_PUBLIC.fullmatch(public) else "unspecified"


def public_versions(versions) -> dict[str, str]:
    if not isinstance(versions, dict):
        return {}
    return {k: version_text(versions[k]) for k in VERSION_KEYS if k in versions}


def release_text(value) -> str:
    return value if isinstance(value, str) and _RELEASE.fullmatch(value) else "unspecified"


def failure(category: str, error_class: str | None = None, detail: str | None = None) -> dict:
    assert category in FAILURE_TEXT, category
    return {
        "category": category,
        "message": FAILURE_TEXT[category],
        "error_class": class_name(error_class) if error_class else None,
        "detail": detail,
    }


def failure_text(f: dict) -> str:
    return (
        f"{f['message']}"
        + (f" ({f['detail']})" if f.get("detail") else "")
        + (f" [{f['error_class']}]" if f.get("error_class") else "")
    )


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return ""


def _host() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def scrub(text):
    if not isinstance(text, str) or not text:
        return text
    for d in (tempfile.gettempdir(), str(Path.home())):
        for form in {d, d.replace("\\", "/")}:
            if len(form) > 3:
                text = text.replace(form, "<redacted>")
    for word, repl in ((_user(), "<user>"), (_host(), "<host>")):
        if word and len(word) >= 3:
            text = re.sub(r"(?i)(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", repl, text)
    return text


def scrub_tree(obj):
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, list):
        return [scrub_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_tree(v) for k, v in obj.items()}
    return obj


def say(*parts, err: bool = False) -> None:
    print(scrub(" ".join(str(p) for p in parts)), file=sys.stderr if err else sys.stdout, flush=True)


# ============================================================================ machine facts


def _cpu_model_raw(system: str | None = None):
    """OS-reported CPU model, for the local --diagnostics file ONLY (never published)."""
    system = sys.platform if system is None else system
    try:
        if system == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0]
        if system.startswith("linux"):
            for line in CPUINFO.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1]
        if system == "darwin":
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, check=False,
            ).stdout
    except Exception:  # noqa: BLE001
        pass
    try:
        return platform.processor()
    except Exception:  # noqa: BLE001
        return None


def _int_or_none(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def machine() -> dict:
    """Validated machine metadata only; never reads OS-reported CPU model prose."""
    system = platform.system()
    arch = ARCH_NAMES.get(str(platform.machine()).lower(), "other")
    impl = platform.python_implementation()
    v = sys.version_info
    m = {
        "os": system if system in OS_NAMES else "other",
        "os_release": release_text(platform.release()),
        "os_version": release_text(platform.version()),
        "architecture": arch,
        "cpu_model": CPU_MODEL_NOT_RECORDED,
        "logical_cores": _int_or_none(os.cpu_count()),
        "physical_cores": None,
        "python": f"{int(v.major)}.{int(v.minor)}.{int(v.micro)}",
        "python_implementation": impl if impl in PY_IMPLEMENTATIONS else "other",
    }
    try:
        import psutil
        m["physical_cores"] = _int_or_none(psutil.cpu_count(logical=False))
        mem = psutil.virtual_memory().total
        m["memory_gb"] = round(float(mem) / 2**30, 1) if isinstance(mem, (int, float)) else None
    except ImportError:
        pass
    return m


# ============================================================================ load guard


def _cpu_counters():
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return None
            v = [(f.dwHighDateTime << 32) | f.dwLowDateTime for f in (idle, kern, user)]
            return v[0], v[1] + v[2]
        if sys.platform.startswith("linux"):
            f = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
            v = [int(x) for x in f]
            return v[3] + (v[4] if len(v) > 4 else 0), sum(v)
    except (OSError, ValueError, AttributeError):
        return None
    return None


def system_cpu_percent(seconds: float = 2.0) -> float | None:
    try:
        import psutil
        return float(psutil.cpu_percent(interval=seconds))
    except ImportError:
        pass
    a = _cpu_counters()
    if a is None:
        return None
    time.sleep(seconds)
    b = _cpu_counters()
    if b is None:
        return None
    total = b[1] - a[1]
    return round(100.0 * (1.0 - (b[0] - a[0]) / total), 1) if total > 0 else None


class GuardRefused(Exception):
    """Load guard refused to time (host busy or CPU load unmeasurable)."""


class LoadGuard:
    def __init__(self, max_cpu: float | None, max_wait: float, allow_unmeasured: bool = False):
        self.max_cpu = max_cpu
        self.max_wait = max_wait
        self.allow_unmeasured = allow_unmeasured
        self.samples: list[float] = []
        self.applied = max_cpu is not None
        self.note: str | None = None
        if max_cpu is not None and system_cpu_percent(0.2) is None:
            self._unmeasurable()

    def _unmeasurable(self) -> None:
        if not self.allow_unmeasured:
            raise GuardRefused(
                f"--max-cpu {self.max_cpu:g} was requested but system CPU load cannot be measured "
                "here; refusing to time (--allow-unmeasured-load runs without the guard)"
            )
        self.applied = False
        self.note = "CPU load could not be measured; the load guard was NOT applied (--allow-unmeasured-load)"

    def wait_quiet(self) -> float | None:
        if self.max_cpu is None or not self.applied:
            return None
        t0 = time.monotonic()
        while True:
            pct = system_cpu_percent()
            if pct is None:
                self._unmeasurable()
                return None
            self.samples.append(pct)
            if pct <= self.max_cpu:
                return pct
            if time.monotonic() - t0 > self.max_wait:
                raise GuardRefused(
                    f"system CPU stayed above {self.max_cpu:g} % for {self.max_wait:g} s; "
                    "stopped rather than time a busy machine"
                )
            say(f"  machine busy ({pct} % > {self.max_cpu:g} %); waiting")
            time.sleep(8.0)


# ============================================================================ worker & runner


def _probe_binary_version(exe: str) -> str:
    try:
        cp = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, check=False)
        m = re.search(r"([0-9]+\.[0-9]+\.[0-9]+(?:[-_.]?[A-Za-z0-9]+)*)", (cp.stdout or "") + " " + (cp.stderr or ""))
        return version_text(m.group(1)) if m else "unspecified"
    except Exception:  # noqa: BLE001
        return "unspecified"


def worker_main(job_path: str, out_path: str) -> None:
    """Execute one benchmark case (1 warm-up + reps timed runs) in an isolated subprocess."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    res: dict = {
        "versions": {},
        "times_s": [],
        "first_s": None,
        "outputs": [],
        "solver_exit_codes": [],
        "refused": False,
        "parity": None,
        "error": None,
        "error_type": None,
    }
    try:
        exe = job["fast_unsteady"]
        res["versions"]["fast-unsteady"] = _probe_binary_version(exe)
        for pkg in ("numpy", "h5py", "ras-commander"):
            try:
                import importlib.metadata as md
                res["versions"][pkg] = md.version(pkg)
            except Exception:  # noqa: BLE001
                pass

        reps = int(job["reps"])
        solver = job["solver"]
        input_path = Path(job["input_path"])
        out_dir = Path(job["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        threads = int(job.get("threads", 1))

        for k in range(1 + reps):
            out_hdf = out_dir / f"{job['case']}_{solver}_r{k}.hdf"
            if out_hdf.exists():
                out_hdf.unlink()
            cmd = [exe, "solve", str(input_path), "--out", str(out_hdf)]
            if solver == "ras2025-explicit":
                cmd += ["--physics", "ras2025-explicit",
                        "--allow-unqualified-feature", "physics.ras2025_explicit",
                        "--threads", str(threads)]
            else:
                cmd += ["--solver", solver, "--threads", str(threads)]

            t0 = time.perf_counter()
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=float(job["timeout"]), check=False)
            elapsed = time.perf_counter() - t0
            res["solver_exit_codes"].append(cp.returncode)
            if cp.returncode == 3:
                res["refused"] = True
                res["error"] = f"Refused (exit 3): {(cp.stderr or cp.stdout or '')[:400]}"
                res["error_type"] = "PlanRefused"
                break
            if cp.returncode != 0:
                res["error"] = f"Nonzero exit {cp.returncode}: {(cp.stderr or cp.stdout or '')[:400]}"
                res["error_type"] = "SolverExitError"
                break
            res["outputs"].append(str(out_hdf))
            if k == 0:
                res["first_s"] = elapsed
            else:
                res["times_s"].append(elapsed)

        baseline = job.get("baseline_path")
        if baseline and res["outputs"] and not res["error"] and COMPARE_SCRIPT.is_file():
            cmp_dir = out_dir / f"compare_{job['case']}_{solver}"
            cp_cmp = subprocess.run(
                [sys.executable, "-I", str(COMPARE_SCRIPT),
                 "--baseline", str(baseline),
                 "--candidate", res["outputs"][-1],
                 "--out-dir", str(cmp_dir),
                 "--label", job["case"]],
                capture_output=True, text=True, timeout=600, check=False,
            )
            rep_json = cmp_dir / "report.json"
            if rep_json.is_file():
                data = json.loads(rep_json.read_text(encoding="utf-8"))
                res["parity"] = {
                    "level": data.get("level"),
                    "l1_pass": bool(data.get("l1", {}).get("pass")),
                    "l2_pass": bool(data.get("l2", {}).get("pass")),
                    "max_wse_diff_ft": data.get("l2", {}).get("metrics", {}).get("wse_max_abs_diff"),
                }
            else:
                res["error"] = f"compare.py exited {cp_cmp.returncode}: {(cp_cmp.stderr or '')[:300]}"
                res["error_type"] = "CompareError"
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"[:600]
        res["error_type"] = type(exc).__name__

    Path(out_path).write_text(json.dumps(res), encoding="utf-8")


class Runner:
    def __init__(self, args, work: Path, guard: LoadGuard, diagnostics: list[str]):
        self.args = args
        self.work = work
        self.guard = guard
        self.diag = diagnostics
        self.n = 0

    def _launch(self, cmd: list[str], timeout: float):
        """Launch worker subprocess; kept separate for unit-test injection."""
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)

    def run(self, case: str, solver: str, **job) -> dict:
        self.n += 1
        jp = self.work / "jobs" / f"{self.n:04d}.json"
        out_path = self.work / "jobs" / f"{self.n:04d}.out.json"
        jp.parent.mkdir(parents=True, exist_ok=True)
        job.update(case=case, solver=solver, timeout=self.args.timeout)
        jp.write_text(json.dumps(job), encoding="utf-8")
        cpu = self.guard.wait_quiet()
        cmd = [sys.executable, "-I", str(SCRIPT), "--worker", str(jp), str(out_path)]
        where = f"{case}/{solver} (job {self.n:04d})"
        try:
            cp = self._launch(cmd, self.args.timeout + 60.0)
        except subprocess.TimeoutExpired:
            self.diag.append(f"{where}: timed out after {self.args.timeout:g} s")
            res = {"failure": failure("timeout", "TimeoutExpired", f"after {self.args.timeout:g} s")}
        except OSError as e:
            self.diag.append(f"{where}: could not start: {type(e).__name__}: {e}")
            res = {"failure": failure("launch_error", type(e).__name__)}
        else:
            rc = cp.returncode
            try:
                res = json.loads(out_path.read_text(encoding="utf-8"))
                if not isinstance(res, dict):
                    raise ValueError("result is not an object")
            except (OSError, ValueError):
                self.diag.append(f"{where}: exit status {rc}, no result; stderr:\n{cp.stderr or ''}")
                res = {"failure": failure("no_result", None, f"exit status {rc}")}
            else:
                raw = res.pop("error", None)
                cls = res.pop("error_type", None)
                if raw:
                    self.diag.append(f"{where}: {raw}")
                    cat = "refused" if res.get("refused") else "solver_exception"
                    res["failure"] = failure(cat, cls or "UnrecognizedError")
                if rc != 0:
                    self.diag.append(f"{where}: exit status {rc} after writing result; stderr:\n{cp.stderr or ''}")
                    if not res.get("failure"):
                        res["failure"] = failure("nonzero_exit", None, f"exit status {rc}")
            res["exit_status"] = rc
        res["cpu_before_pct"] = cpu
        return res


class Report:
    def __init__(self):
        self.rows: list[dict] = []
        self.fatal: list[dict] = []
        self.tool_versions: dict[str, dict[str, str]] = {}

    def add(self, **row) -> dict:
        row.setdefault("status", "pass")
        row.setdefault("problems", [])
        self.rows.append(row)
        return row

    def fail(self, row: dict, status: str, problem: str) -> None:
        if status == "error" or row["status"] != "error":
            row["status"] = status
        row["problems"].append(problem)

    def error(self, row: dict, f: dict) -> None:
        row.setdefault("failures", []).append(f)
        self.fail(row, "error", failure_text(f))

    def counts(self) -> dict[str, int]:
        c = {"pass": 0, "mismatch": 0, "error": 0, "skip": 0}
        for r in self.rows:
            c[r["status"]] += 1
        return c


def fmt_s(v: float | None) -> str:
    if v is None:
        return "-"
    if v >= 10:
        return f"{v:.1f} s"
    if v >= 1:
        return f"{v:.2f} s"
    if v >= 0.01:
        return f"{v:.3f} s"
    return f"{v * 1000:.2f} ms"


def markdown(rep: dict) -> str:
    out = ["# ras-commander-fast-unsteady public benchmark", ""]
    o = rep["outcome"]
    if o["verified_all"]:
        out.append(f"**Correctness:** all {o['pass']} attempted case(s) passed.")
    else:
        out.append(
            f"**RUN FAILED (exit status {o['exit_status']}):** "
            f"{o['pass']} pass, {o['mismatch']} mismatch, {o['error']} error, "
            f"{o['skip']} skip, {len(o['fatal'])} fatal."
        )
    out.append("")
    m = rep["machine"]
    out.append(
        f"**Machine:** {m['os']} {m['os_release']} ({m['architecture']}, "
        f"{m['logical_cores']} logical cores, cpu_model={m['cpu_model']}, Python {m['python']})"
    )
    lg = rep["load_guard"]
    if lg["max_cpu_pct"] is not None:
        out.append(
            f"**Load guard:** max CPU {lg['max_cpu_pct']}% — "
            + ("applied" if lg["applied"] else "NOT applied")
        )
    for note in rep.get("notes", []):
        out.append(f"- Note: {note}")
    out.append("")
    if rep["rows"]:
        out.append("| Case | Cells | Solver | Warm median | First run | Parity | Status |")
        out.append("|---|---:|---|---:|---:|---|---|")
        for r in rep["rows"]:
            parity = (r.get("parity") or {}).get("level") or "-"
            out.append(
                f"| {r['case']} | {r.get('cells') or 0:,} | {r['solver']} | "
                f"{fmt_s(r.get('warm_median_s'))} | {fmt_s(r.get('first_run_s'))} | "
                f"{parity} | {r['status'].upper()} |"
            )
        out.append("")
    return "\n".join(out) + "\n"


class _Parser(argparse.ArgumentParser):
    """Argument parser whose usage errors never echo rejected user input."""

    def error(self, message):
        opts = [o for a in self._actions for o in a.option_strings if o.startswith("--")]
        m = re.match(r"argument (--[a-z-]+)", message or "")
        name = m.group(1) if m and m.group(1) in opts else None
        usage_exit(f"invalid value for {name}; see --help" if name else "invalid command line; see --help")


def usage_exit(text: str) -> None:
    print(f"bench_public.py: error: {text}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def _discover_cases(corpus_dir: Path, manifest: dict, wanted_cases: list[str] | None, quick: bool) -> list[dict]:
    plans = []
    for key in ("bucket_a_models", "bucket_b_models"):
        for m in manifest.get(key, []):
            for p in m.get("plans", []):
                plans.append({
                    "case": p["case"],
                    "model_id": m["id"],
                    "cells": m["cells"],
                    "plan_file": p["plan_file"],
                    "physics": p["physics"],
                    "sha256": p["sha256"],
                })
    if wanted_cases is not None:
        plans = [p for p in plans if p["case"] in wanted_cases]
    elif quick:
        plans = [p for p in plans if p["case"] in QUICK_CASES]

    by_name: dict[str, Path] = {}
    if corpus_dir.is_dir():
        for f in sorted(corpus_dir.rglob("*")):
            if f.is_file() and (f.name.endswith(".tmp.hdf") or f.name.endswith(".r2r.h5")):
                by_name.setdefault(f.name, f)
    for p in plans:
        p["input_path"] = by_name.get(p["plan_file"])
    return plans


def main(argv: list[str] | None = None) -> int:
    ap = _Parser(description="Reproducible public benchmark runner for ras-commander-fast-unsteady.")
    ap.add_argument("--quick", action="store_true", help="small public corpus tier (CI / laptop smoke)")
    ap.add_argument("--corpus-dir", default=".", help="folder containing prepared pre-solve benchmark bundles")
    ap.add_argument("--baseline-dir", default=None, help="optional folder of native HEC-RAS baseline HDF outputs")
    ap.add_argument("--fast-unsteady", default=None, help="path to fast-unsteady executable (default: PATH lookup)")
    ap.add_argument("--solvers", default="faer", help="comma-separated subset of faer,mkl,gpu,ras2025-explicit")
    ap.add_argument("--cases", default=None, help="comma-separated case IDs from corpus_manifest.json")
    ap.add_argument("--reps", type=int, default=None, help="timed repetitions after 1 warm-up (default 3; --quick 1)")
    ap.add_argument("--threads", type=int, default=1, help="worker threads (default 1)")
    ap.add_argument("--out", default="bench_public_results", help="folder for bench_public.json and bench_public.md")
    ap.add_argument("--max-cpu", type=float, default=None, metavar="PCT",
                    help="wait before each timed case until system CPU is at most PCT")
    ap.add_argument("--max-wait", type=float, default=1800.0, help="seconds to wait for a quiet machine")
    ap.add_argument("--allow-unmeasured-load", action="store_true",
                    help="with --max-cpu, run anyway if CPU load cannot be measured")
    ap.add_argument("--timeout", type=float, default=3600.0, help="per-case worker timeout, seconds")
    ap.add_argument("--diagnostics", default=None, metavar="FILE",
                    help="write raw error text and OS CPU model to FILE: local only, NOT FOR PUBLISHING")
    ap.add_argument("--keep", action="store_true", help="keep the temporary working folder")
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.worker:
        worker_main(*a.worker)
        return 0

    solvers = [x.strip() for x in a.solvers.split(",") if x.strip()]
    if not solvers or any(s not in SOLVERS for s in solvers):
        usage_exit("invalid value for --solvers; see --help")
    if a.reps is not None and a.reps < 1:
        usage_exit("invalid value for --reps; see --help")
    if a.threads < 1:
        usage_exit("invalid value for --threads; see --help")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_case_ids = {
        p["case"]
        for key in ("bucket_a_models", "bucket_b_models")
        for m in manifest.get(key, [])
        for p in m.get("plans", [])
    }
    wanted_cases = None
    if a.cases is not None:
        wanted_cases = [x.strip() for x in a.cases.split(",") if x.strip()]
        if not wanted_cases or any(c not in all_case_ids for c in wanted_cases):
            usage_exit("invalid value for --cases; see --help")

    reps = a.reps if a.reps is not None else (1 if a.quick else 3)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = Report()
    diagnostics: list[str] = []
    notes: list[str] = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    guard = None
    work = None
    exit_code = 0

    try:
        guard = LoadGuard(a.max_cpu, a.max_wait, a.allow_unmeasured_load)
        exe = a.fast_unsteady or shutil.which("fast-unsteady")
        if not exe:
            f = failure("binary_missing")
            rep.fatal.append({"status": "error", "category": f["category"], "problem": failure_text(f)})
            exit_code = 4
        else:
            work = Path(tempfile.mkdtemp(prefix="fu_bench_"))
            runner = Runner(a, work, guard, diagnostics)
            cases = _discover_cases(Path(a.corpus_dir), manifest, wanted_cases, a.quick)
            baseline_dir = Path(a.baseline_dir) if a.baseline_dir else None
            for c in cases:
                for solver in solvers:
                    is_r25 = c["plan_file"].endswith(".r2r.h5")
                    if is_r25 and solver != "ras2025-explicit":
                        rep.add(case=c["case"], cells=c["cells"], solver=solver, dataset=c["plan_file"],
                                status="skip", problems=["Mode 2b .r2r.h5 requires --solvers ras2025-explicit"])
                        continue
                    if not is_r25 and solver == "ras2025-explicit":
                        rep.add(case=c["case"], cells=c["cells"], solver=solver, dataset=c["plan_file"],
                                status="skip", problems=["ras2025-explicit runs .r2r.h5 inputs only"])
                        continue
                    if c["input_path"] is None:
                        rep.add(case=c["case"], cells=c["cells"], solver=solver, dataset=c["plan_file"],
                                status="skip", problems=["input bundle not present in --corpus-dir"])
                        continue

                    baseline_path = None
                    if baseline_dir and baseline_dir.is_dir():
                        cand = baseline_dir / f"{c['case']}.hdf"
                        if cand.is_file():
                            baseline_path = str(cand)

                    res = runner.run(
                        c["case"], solver,
                        fast_unsteady=str(exe),
                        input_path=str(c["input_path"]),
                        out_dir=str(work / "out"),
                        reps=reps,
                        threads=a.threads,
                        baseline_path=baseline_path,
                    )
                    row = rep.add(
                        case=c["case"],
                        cells=c["cells"],
                        solver=solver,
                        dataset=c["plan_file"],
                        warm_median_s=statistics.median(res["times_s"]) if res.get("times_s") else None,
                        warm_min_s=min(res["times_s"]) if res.get("times_s") else None,
                        first_run_s=res.get("first_s"),
                        reps=len(res.get("times_s") or []),
                        cpu_before_pct=res.get("cpu_before_pct"),
                        parity=res.get("parity"),
                    )
                    if res.get("versions"):
                        rep.tool_versions["fast-unsteady"] = public_versions(res["versions"])
                    if res.get("failure"):
                        rep.error(row, res["failure"])
                    elif res.get("parity") and not (res["parity"].get("l1_pass") or res["parity"].get("l2_pass")):
                        rep.fail(row, "mismatch", f"parity level {res['parity'].get('level')} did not reach L2")
                    say(f"  {row['case']:<24} {row['solver']:<16} {fmt_s(row.get('warm_median_s')):>10}  {row['status'].upper()}")
    except GuardRefused as e:
        rep.fatal.append({"status": "refused", "category": "load_guard", "problem": str(e)})
        exit_code = 5
    except Exception as e:  # noqa: BLE001
        import traceback
        diagnostics.append(f"fatal: {traceback.format_exc()}")
        f = failure("internal_error", type(e).__name__)
        rep.fatal.append({"status": "error", "category": f["category"],
                          "error_class": f["error_class"], "problem": failure_text(f)})
    finally:
        if work is not None:
            if a.keep:
                say(f"kept temporary folder {work.name}")
            else:
                shutil.rmtree(work, ignore_errors=True)
        if guard is not None and guard.note:
            notes.append(guard.note)
        counts = rep.counts()
        if exit_code == 0:
            if counts["error"] or rep.fatal:
                exit_code = 4
            elif counts["mismatch"]:
                exit_code = 3
        report = {
            "schema": 2,
            "started": started,
            "sizes": "quick" if a.quick else "full",
            "reps": reps,
            "outcome": {
                "exit_status": exit_code,
                **counts,
                "fatal": rep.fatal,
                "verified_all": exit_code == 0 and counts["pass"] > 0,
            },
            "machine": machine(),
            "tools": rep.tool_versions,
            "load_guard": {
                "max_cpu_pct": a.max_cpu,
                "applied": bool(guard and guard.applied),
                "samples_pct": guard.samples if guard else [],
                "note": guard.note if guard else None,
            },
            "notes": notes,
            "rows": rep.rows,
        }
        report = scrub_tree(report)
        (out / "bench_public.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        (out / "bench_public.md").write_text(markdown(report), encoding="utf-8")
        if a.diagnostics:
            try:
                diagnostics.append(f"cpu model as reported by the OS: {_cpu_model_raw()!r}")
            except Exception as e:  # noqa: BLE001
                diagnostics.append(f"cpu model could not be read: {type(e).__name__}")
            Path(a.diagnostics).write_text(
                "Raw diagnostics of a bench_public.py run. NOT FOR PUBLISHING: may contain paths, "
                "user and host names.\n\n" + "\n".join(diagnostics) + "\n",
                encoding="utf-8",
            )
        say("report written to the --out directory (bench_public.json, bench_public.md)")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
