"""Compare a native hot start to fast-unsteady over a caller-selected window.

Run manually through the native queue on a Windows HEC-RAS host whose local work
root is named by FAST_UNSTEADY_NATIVE_WORK_ROOT. Use a public project with external inputs resolved, and choose times aligned to
the computation and output intervals.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread


MIN_FREE_BYTES = 15_000_000_000
MIN_NATIVE_TIMEOUT = 3 * 60 * 60
NATIVE_WORK_ROOT_ENV = "FAST_UNSTEADY_NATIVE_WORK_ROOT"
HEARTBEAT_SECONDS = 30


def model_time(value: str) -> datetime:
    date = datetime.fromisoformat(value)
    if date.tzinfo is not None or date.second or date.microsecond:
        raise argparse.ArgumentTypeError("use local model time at minute precision")
    return date


def file_evidence(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return {"path": str(path), "bytes": stream.tell(), "sha256": digest.hexdigest()}


def validate_native_host(run_dir: Path) -> Path:
    host = socket.gethostname().casefold()
    configured = os.environ.get(NATIVE_WORK_ROOT_ENV)
    work_root = Path(configured) if configured else None
    if os.name != "nt" or work_root is None:
        raise RuntimeError(
            f"native restart captures need a Windows HEC-RAS host with {NATIVE_WORK_ROOT_ENV} "
            f"set, got {host}"
        )
    drive = work_root.anchor
    if run_dir == Path(drive) or not run_dir.is_relative_to(Path(drive)):
        raise RuntimeError(f"work directory must be on the local {drive} drive")
    free = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "[System.IO.DriveInfo]::GetDrives() | Where-Object { "
         f"$_.Name -eq '{drive}' -and $_.DriveType -eq 'Fixed' }} | "
         "Select-Object -ExpandProperty AvailableFreeSpace"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not free.isdecimal():
        raise RuntimeError(f"{drive} must be a fixed local drive")
    if int(free) < MIN_FREE_BYTES:
        raise RuntimeError(f"{drive} has less than 15 GB free")
    queue = work_root / "native-queue.ps1"
    if not queue.is_file():
        raise RuntimeError(f"native queue helper is unavailable: {queue}")
    return queue


def queue_command(queue: Path, *args: str) -> str:
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(queue), *args],
        check=True, stdout=subprocess.PIPE, text=True,
    ).stdout.strip()


def refresh_heartbeat(path: Path, finished: Event) -> None:
    while not finished.wait(HEARTBEAT_SECONDS):
        os.utime(path)


@contextmanager
def native_slot(queue: Path, run_dir: Path, stage: str, ledger: dict):
    task = f"{ledger['plan']} {ledger['feature']} {stage}"
    with TemporaryDirectory(prefix="native-queue-", dir=run_dir) as directory:
        heartbeat = Path(directory) / "heartbeat"
        heartbeat.touch()
        finished = Event()
        updater = Thread(target=refresh_heartbeat, args=(heartbeat, finished))
        updater.start()
        try:
            ticket = queue_command(
                queue, "enqueue", "-Owner", "restart-window", "-Task", task,
                "-Engine", "fast-unsteady", "-OwnerPid", str(os.getpid()),
                "-HeartbeatFile", str(heartbeat),
            )
            receipt = {"id": ticket, "enqueued_utc": datetime.now(timezone.utc).isoformat()}
            ledger["provenance"].setdefault("native_tickets", {})[stage] = receipt
            granted = False
            try:
                queue_command(queue, "wait-turn", "-Ticket", ticket)
                granted = True
                receipt["granted_utc"] = datetime.now(timezone.utc).isoformat()
                yield
            finally:
                action = "release" if granted else "cancel"
                try:
                    queue_command(queue, action, "-Ticket", ticket)
                except subprocess.CalledProcessError:
                    if granted:
                        raise
                    # An interrupted wait can acquire the slot before Python sees its reply.
                    queue_command(queue, "release", "-Ticket", ticket)
                    action = "release"
                receipt["released_utc" if action == "release" else "cancelled_utc"] = (
                    datetime.now(timezone.utc).isoformat()
                )
        finally:
            finished.set()
            updater.join()


def prepare(source: Path, destination: Path, plan: str, version: str):
    from ras_commander import RasPrj, RasUtils, init_ras_project

    shutil.copytree(source.parent, destination, ignore=RasUtils.ignore_windows_reserved)
    project = destination / source.name
    ras = init_ras_project(project, version, ras_object=RasPrj(), hide_intro=True)
    ras.set_current_plan(plan)

    # The HEC-RAS launcher can select a different registered plan in a multi-plan project.
    def keep_plan(lines):
        return [
            line for line in lines
            if line.split("=", 1)[0].strip() != "Plan File"
            or line.split("=", 1)[1].strip() == f"p{plan}"
        ]

    RasUtils.update_file(project, keep_plan)
    ras = init_ras_project(project, version, ras_object=RasPrj(), hide_intro=True)
    rows = ras.plan_df
    if list(rows["plan_number"]) != [plan]:
        raise RuntimeError(f"expected a project containing only p{plan}")
    row = rows.iloc[0]
    flow = Path(row["Flow Path"])
    if not flow.is_file() or not flow.suffix.lower().startswith(".u"):
        raise RuntimeError(f"p{plan} requires an unsteady-flow input")
    if not flow.resolve().is_relative_to(destination):
        raise RuntimeError(f"unsteady flow file is outside the run copy: {flow}")
    return ras, flow


def compute(ras, plan: str, run_dir: Path, timeout: int, ledger: dict,
            queue: Path, stage: str) -> Path:
    from ras_commander import RasCmdr, RasPlan
    from ras_commander.hdf import HdfResultsPlan

    stale = RasPlan.get_results_path(plan, ras_object=ras)
    if stale is not None:
        stale = Path(stale).resolve()
        if not stale.is_relative_to(run_dir):
            raise RuntimeError(f"results path is outside the run copy: {stale}")
        stale.unlink()
    with native_slot(queue, run_dir, stage, ledger):
        result = RasCmdr.compute_plan(
            plan, ras_object=ras, num_cores=1, force_rerun=True, verify=True, max_runtime=timeout
        )
    details = getattr(result, "execution_details", None) or {}
    ledger["provenance"].setdefault("native_processes", {})[run_dir.name] = {
        key: details[key] for key in (
            "launcher_pid", "launcher_create_time", "launcher_returncode",
            "failure_stage", "max_runtime_seconds",
        ) if key in details
    }
    print(f"Native {run_dir.name} launcher PID: {details.get('launcher_pid')}", flush=True)
    path = RasPlan.get_results_path(plan, ras_object=ras)
    if path is not None:
        path = Path(path)
        messages = str(HdfResultsPlan.get_compute_messages(path))
        (run_dir / "restart-window-compute-messages.txt").write_text(messages, encoding="utf-8")
    if not result or path is None:
        raise RuntimeError(f"native compute p{plan} failed: {getattr(result, 'error', None)}")
    return path


def bind_relative_boundary_times(flow: Path, start: datetime) -> int:
    """Keep simulation-relative inline records on the seed run's clock."""
    from ras_commander import RasUnsteady, RasUtils

    fixed_start = RasUnsteady._format_fixed_start_datetime(start)
    changed = 0

    def update(lines):
        nonlocal changed
        for block in RasUnsteady._find_boundary_blocks(lines):
            start_idx, end_idx = block["start_idx"], block["end_idx"]
            fields = {}
            for index in range(start_idx + 1, end_idx):
                key, sep, value = lines[index].partition("=")
                if sep:
                    fields[key.strip()] = (index, value.strip())
            if fields.get("Use DSS", (None, ""))[1].lower() != "false":
                continue
            index, value = fields.get("Use Fixed Start Time", (None, ""))
            if value.lower() != "false":
                continue
            date_line = fields.get("Fixed Start Date/Time")
            if date_line is None:
                raise ValueError(f"relative boundary has no fixed-start date field in {flow.name}")
            lines[index] = "Use Fixed Start Time=True\n"
            lines[date_line[0]] = f"Fixed Start Date/Time={fixed_start}\n"
            changed += 1
        return lines

    RasUtils.update_file(flow, update)
    return changed


def native_runs(args, run_dir: Path, ledger: dict, queue: Path) -> Path:
    from ras_commander import RasPlan, RasPreprocess, RasPrj, RasUnsteady, RasUtils, init_ras_project

    plan = args.plan
    seed_dir = run_dir / "seed"
    ledger["step"] = "native_seed"
    seed, seed_flow = prepare(args.project, seed_dir, plan, args.version)
    native_exe = Path(seed.ras_exe_path)
    if native_exe.is_file():
        ledger["provenance"]["native_executable"] = file_evidence(native_exe)
    RasPlan.set_num_cores(plan, 1, ras_object=seed)
    RasPlan.update_simulation_date(plan, args.seed_start, args.time, ras_object=seed)
    RasUnsteady.set_restart_settings(seed_flow, False, ras_object=seed)
    if not RasPlan.set_restart_output_settings(
        plan, save_datetime=args.time, write_at_sim_end=True, ras_object=seed
    ):
        raise RuntimeError("could not set restart output")
    settings = RasPlan.get_restart_output_settings(plan, ras_object=seed)
    name = settings["expected_filename"]
    if not settings["enabled"] or not name:
        raise RuntimeError("could not read back the requested restart output")
    restart = seed_dir / name
    restart.unlink(missing_ok=True)  # Remove a pre-existing copy from the public model extract.
    seed_result = compute(seed, plan, seed_dir, args.native_timeout, ledger, queue, "seed")
    if not restart.is_file() or not restart.stat().st_size:
        raise RuntimeError(f"native compute did not write {name}")
    ledger["provenance"]["restart"] = file_evidence(restart)
    ledger["provenance"]["seed_plan"] = file_evidence(Path(seed.plan_df.iloc[0]["full_path"]))
    ledger["provenance"]["seed_result"] = file_evidence(seed_result)

    ledger["step"] = "native_restart"
    native_dir = run_dir / "native"
    native, native_flow = prepare(args.project, native_dir, plan, args.version)
    RasPlan.set_num_cores(plan, 1, ras_object=native)
    RasPlan.update_simulation_date(plan, args.time, args.end, ras_object=native)
    RasPlan.set_restart_output_settings(plan, enabled=False, ras_object=native)
    ledger["provenance"]["inline_boundaries_anchored_to_seed"] = bind_relative_boundary_times(
        native_flow, args.seed_start
    )
    if stage := getattr(RasUnsteady, "stage_restart_file", None):
        staged = stage(native_flow, restart, ras_object=native)
    else:
        staged = native_flow.with_name(restart.name)
        if staged.exists():
            if file_evidence(staged)["sha256"] != ledger["provenance"]["restart"]["sha256"]:
                raise FileExistsError(f"a different restart file already occupies {staged}")
        else:
            shutil.copy2(restart, staged)
        RasUnsteady.set_restart_settings(native_flow, True, restart.name, ras_object=native)
    if file_evidence(staged)["sha256"] != ledger["provenance"]["restart"]["sha256"]:
        raise RuntimeError("staged restart digest differs from the native output")
    settings = RasUnsteady.get_restart_settings(native_flow, ras_object=native)
    if not settings["use_restart"] or settings["restart_filename"] != restart.name:
        raise RuntimeError("native restart selection did not read back")
    ledger["provenance"]["restart_plan"] = file_evidence(Path(native.plan_df.iloc[0]["full_path"]))
    ledger["provenance"]["restart_flow"] = file_evidence(native_flow)
    # Capture the same configured plan before the native compute can rewrite any files.
    bundle_dir = run_dir / "bundle"
    shutil.copytree(native_dir, bundle_dir, ignore=RasUtils.ignore_windows_reserved)
    baseline = compute(native, plan, native_dir, args.native_timeout, ledger, queue, "resume")
    ledger["provenance"]["native_result"] = file_evidence(baseline)

    ledger["step"] = "bundle"
    bundle_project = init_ras_project(
        bundle_dir / args.project.name, args.version, ras_object=RasPrj(), hide_intro=True
    )
    with native_slot(queue, run_dir, "preprocess", ledger):
        bundle = RasPreprocess.preprocess_plan(
            plan, ras_object=bundle_project, max_wait=args.native_timeout,
            require_linux_solver_ready=False,
        )
    if not bundle:
        raise RuntimeError(f"restart preprocessing failed: {bundle.error}")
    tmp_hdf = Path(bundle.tmp_hdf_path)
    for file in (tmp_hdf, bundle.b_file_path, bundle.x_file_path, tmp_hdf.with_name(restart.name)):
        path = Path(file)
        ledger["provenance"].setdefault("bundle", {})[path.name] = file_evidence(path)
    return tmp_hdf


def run_candidate(args, bundle: Path, run_dir: Path, ledger: dict) -> int:
    ledger["step"] = "fast_unsteady"
    baseline = ledger["provenance"]["native_result"]["path"]
    candidate = run_dir / "candidate.hdf"
    cmd = [
        str(args.fast_unsteady), "solve", str(bundle), "--out", str(candidate),
        "--solver", "mkl", "--require-intel-libm",
    ]
    for key in args.allow_unqualified_feature:
        cmd.extend(["--allow-unqualified-feature", key])
    with (run_dir / "candidate.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.solve_timeout)
    # Exit 4 is "completed with omitted outputs" (docs/omitted-outputs.md): results exist.
    if result.returncode not in (0, 4):
        detail = (run_dir / "candidate.log").read_text(encoding="utf-8", errors="replace").strip()
        ledger.update(outcome="solver_exit", solver_exit=result.returncode, first_difference=detail)
        return 1
    ledger["provenance"]["candidate_result"] = file_evidence(candidate)
    ledger["step"] = "compare"
    report_dir = run_dir / "comparison"
    subprocess.run(
        [sys.executable, "-I", str(Path(__file__).with_name("compare.py")),
         "--baseline", baseline, "--candidate", str(candidate), "--out-dir", str(report_dir)],
        check=True,
    )
    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    first = next((row for row in report["datasets"] if not row.get("bitwise")), None)
    if first is None and report["l1"]["reasons"]:
        first = report["l1"]["reasons"][0]
    ledger.update(
        step="complete", outcome=report["verdict"], first_difference=first,
        levels={"L1": report["l1"]["pass"], "L2": report["l2"]["pass"]},
        counts=report["counts"], comparison=str(report_dir / "report.json"),
    )
    return 0 if report["l1"]["pass"] or (args.require == "L2" and report["l2"]["pass"]) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path, help="Entry .prj of a public example")
    parser.add_argument("--plan", required=True, help="Two-digit plan number")
    parser.add_argument("--feature", required=True)
    parser.add_argument("--seed-start", required=True, type=model_time)
    parser.add_argument("--time", required=True, type=model_time, help="Save and restart timestamp T")
    parser.add_argument("--end", required=True, type=model_time)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fast-unsteady", type=Path, help="Built release executable")
    action.add_argument("--capture-only", action="store_true", help="Save native evidence for replay")
    parser.add_argument("--version", choices=["7.0.2"], default="7.0.2")
    parser.add_argument("--work-dir", type=Path, required=True, help="New directory on the local work drive")
    parser.add_argument("--native-timeout", type=int, default=MIN_NATIVE_TIMEOUT)
    parser.add_argument("--solve-timeout", type=int, default=300)
    parser.add_argument("--require", choices=["L1", "L2"], default="L1")
    parser.add_argument("--allow-unqualified-feature", action="append", default=[], metavar="KEY")
    args = parser.parse_args()
    if args.native_timeout < MIN_NATIVE_TIMEOUT:
        parser.error("each native stage requires a timeout of at least 10800 seconds")
    if not args.seed_start < args.time < args.end:
        parser.error("require seed-start < time < end")
    if len(args.plan) != 2 or not args.plan.isascii() or not args.plan.isdecimal():
        parser.error("--plan must be a two-digit plan number")
    args.project = args.project.resolve(strict=True)
    if args.fast_unsteady:
        args.fast_unsteady = args.fast_unsteady.resolve(strict=True)
    work_dir = args.work_dir.resolve()
    if args.project.suffix.lower() != ".prj" or not args.project.is_file():
        parser.error("--project must be an existing HEC-RAS .prj")
    if args.fast_unsteady and not args.fast_unsteady.is_file():
        parser.error("--fast-unsteady must be an existing executable file")
    if work_dir.is_relative_to(args.project.parent):
        parser.error("--work-dir must be outside the input project")
    queue = validate_native_host(work_dir)
    ledger_dir = Path(__file__).resolve().parents[1] / "equivalence" / "restart-runs"
    ledger_path = ledger_dir / f"{work_dir.name}.json"
    ledger = {
        "plan": f"p{args.plan}", "feature": args.feature, "T": args.time.isoformat(),
        "window": [args.time.isoformat(), args.end.isoformat()],
        "seed_start": args.seed_start.isoformat(), "started_utc": datetime.now(timezone.utc).isoformat(),
        "levels": {"L1": None, "L2": None}, "first_difference": None, "step": "preflight",
        "provenance": {
            "hec_ras": args.version, "native_cores": 1,
            "source_project": file_evidence(args.project),
            "harness_pid": os.getpid(), "native_host": socket.gethostname(),
            "native_queue": str(queue),
            "allow_unqualified_feature": args.allow_unqualified_feature,
        },
    }
    if args.fast_unsteady:
        ledger["provenance"]["fast_unsteady"] = file_evidence(args.fast_unsteady)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("x", encoding="utf-8") as evidence:
        try:
            work_dir.mkdir(parents=True)
            import ras_commander

            ledger["provenance"]["ras_commander"] = ras_commander.__version__
            bundle = native_runs(args, work_dir, ledger, queue)
            if args.capture_only:
                ledger.update(outcome="captured", step="complete")
                return 0
            return run_candidate(args, bundle, work_dir, ledger)
        except Exception as error:
            ledger.update(outcome="error", first_difference=f"{type(error).__name__}: {error}")
            print(ledger["first_difference"], file=sys.stderr)
            return 1
        finally:
            json.dump(ledger, evidence, indent=2)
            evidence.write("\n")
            print(f"Ledger: {ledger_path}")


if __name__ == "__main__":
    sys.exit(main())
