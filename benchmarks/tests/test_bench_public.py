"""Tests for benchmarks/bench_public.py: privacy contract, load guard, failure paths, parity grading."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "bench_public.py"

LEAKS = [
    r"Z:\example-install\person\native.dll",
    "/home/alice/venv/lib/libfu.so",
    r"\\fileserver\share\bob\model.hdf",
    "/secret",
    "/home/Example User/lib/native.so",
    "/HOME/OTHERUSER/PRIVATE/BUILD/LIB/NATIVE/",
]
PROSE = ["Client Private Project", "0.7.0+PRIVATE_CLIENT"]
LEAK_WORDS = [
    "PRIVATE_CLIENT", "Client Private", "example-install", "person", "alice",
    "fileserver", "bob", "secret", "Example User", "OTHERUSER", "PRIVATE",
    "native.so", "native.dll", "libfu",
]
CPU_PROSE = ["Client Private Project", "Riverside Levee Board"]


def load():
    spec = importlib.util.spec_from_file_location("fu_bench_public_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_reports(out: Path):
    text = (out / "bench_public.json").read_text(encoding="utf-8")
    md = (out / "bench_public.md").read_text(encoding="utf-8")
    return json.loads(text), text, md


def _make_fake_corpus(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "Chippewa_2D.p02.tmp.hdf").write_bytes(b"placeholder")
    fake_exe = tmp_path / "fast-unsteady.exe"
    fake_exe.write_bytes(b"")
    return corpus, fake_exe


def _patch_launch(mod, handler):
    def launch(self, cmd, timeout):
        job_path, out_path = Path(cmd[-2]), Path(cmd[-1])
        job = json.loads(job_path.read_text(encoding="utf-8"))
        return handler(job, out_path)

    mod.Runner._launch = launch


def _ok_result(parity=None):
    return {
        "versions": {"fast-unsteady": "0.7.0", "numpy": "2.3.5"},
        "times_s": [0.42],
        "first_s": 0.51,
        "outputs": ["fake.hdf"],
        "solver_exit_codes": [0, 0],
        "refused": False,
        "parity": parity or {"level": "L1", "l1_pass": True, "l2_pass": True, "max_wse_diff_ft": 0.0},
        "error": None,
        "error_type": None,
    }


def test_quick_pass_and_no_path_leaks(tmp_path, capsys):
    mod = load()
    corpus, fake_exe = _make_fake_corpus(tmp_path)

    def handler(job, out_path):
        out_path.write_text(json.dumps(_ok_result()), encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0, stdout="", stderr="")

    _patch_launch(mod, handler)
    out = tmp_path / "PRIVATE_CLIENT_OUT"
    code = mod.main([
        "--quick", "--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
        "--cases", "chip-dw-p02", "--solvers", "faer", "--reps", "1", "--out", str(out),
    ])
    cap = capsys.readouterr()
    assert code == 0
    rep, text, md = read_reports(out)
    assert rep["outcome"]["verified_all"] is True
    assert rep["outcome"]["pass"] == 1
    assert rep["machine"]["cpu_model"] == "not recorded"
    assert rep["tools"]["fast-unsteady"]["fast-unsteady"] == "0.7.0"
    combined = text + md + cap.out + cap.err
    assert "PRIVATE_CLIENT_OUT" not in combined
    for d in (tmp_path, Path(tempfile.gettempdir()), Path.home()):
        for form in (str(d), str(d).replace("\\", "/"), str(d).replace("\\", "\\\\")):
            assert form not in combined


def test_worker_error_publishes_no_exception_text(tmp_path, capsys):
    mod = load()
    corpus, fake_exe = _make_fake_corpus(tmp_path)

    def handler(job, out_path):
        res = _ok_result()
        res["error"] = "OSError: failed at " + " and ".join(LEAKS)
        res["error_type"] = LEAKS[3]
        res["versions"] = {"fast-unsteady": PROSE[0], "numpy": PROSE[1], LEAKS[0]: "9.9"}
        out_path.write_text(json.dumps(res), encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0, stdout="", stderr="")

    _patch_launch(mod, handler)
    out, diag = tmp_path / "res", tmp_path / "diag.txt"
    code = mod.main([
        "--quick", "--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
        "--cases", "chip-dw-p02", "--solvers", "faer", "--out", str(out), "--diagnostics", str(diag),
    ])
    cap = capsys.readouterr()
    assert code == 4
    rep, text, md = read_reports(out)
    assert rep["outcome"]["verified_all"] is False and rep["outcome"]["error"] == 1
    (row,) = rep["rows"]
    assert row["status"] == "error"
    assert row["failures"][0]["error_class"] == "UnrecognizedError"
    assert rep["tools"]["fast-unsteady"] == {"fast-unsteady": "unspecified", "numpy": "0.7.0"}
    combined = text + md + cap.out + cap.err
    for w in LEAKS + LEAK_WORDS + PROSE:
        assert w not in combined, w
    raw = diag.read_text(encoding="utf-8")
    assert "NOT FOR PUBLISHING" in raw and LEAKS[3] in raw


def test_nonzero_exit_and_timeout_and_parity_mismatch(tmp_path):
    mod = load()
    corpus, fake_exe = _make_fake_corpus(tmp_path)

    # 1) Nonzero exit after result
    def h_nonzero(job, out_path):
        out_path.write_text(json.dumps(_ok_result()), encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 9, stdout="", stderr="crash")

    _patch_launch(mod, h_nonzero)
    out1 = tmp_path / "r1"
    assert mod.main(["--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
                     "--cases", "chip-dw-p02", "--out", str(out1)]) == 4
    rep1, _, _ = read_reports(out1)
    assert rep1["rows"][0]["failures"][0]["category"] == "nonzero_exit"

    # 2) Timeout
    def h_timeout(job, out_path):
        raise subprocess.TimeoutExpired(cmd="worker", timeout=5)

    _patch_launch(mod, h_timeout)
    out2 = tmp_path / "r2"
    assert mod.main(["--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
                     "--cases", "chip-dw-p02", "--timeout", "5", "--out", str(out2)]) == 4
    rep2, _, _ = read_reports(out2)
    assert rep2["rows"][0]["failures"][0]["category"] == "timeout"

    # 3) Parity mismatch -> exit 3
    def h_mismatch(job, out_path):
        out_path.write_text(json.dumps(_ok_result(parity={"level": "L3", "l1_pass": False, "l2_pass": False})),
                            encoding="utf-8")
        return subprocess.CompletedProcess(["worker"], 0, stdout="", stderr="")

    _patch_launch(mod, h_mismatch)
    out3 = tmp_path / "r3"
    assert mod.main(["--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
                     "--cases", "chip-dw-p02", "--out", str(out3)]) == 3
    rep3, _, md3 = read_reports(out3)
    assert rep3["rows"][0]["status"] == "mismatch" and "RUN FAILED" in md3


def test_load_guard_refuses_when_unmeasurable(tmp_path):
    mod = load()
    corpus, fake_exe = _make_fake_corpus(tmp_path)
    mod.system_cpu_percent = lambda seconds=2.0: None
    _patch_launch(mod, lambda j, o: (o.write_text(json.dumps(_ok_result())), subprocess.CompletedProcess([], 0))[1])

    out1 = tmp_path / "refused"
    assert mod.main(["--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
                     "--cases", "chip-dw-p02", "--max-cpu", "20", "--out", str(out1)]) == 5
    rep1, _, _ = read_reports(out1)
    assert rep1["outcome"]["fatal"][0]["status"] == "refused"

    out2 = tmp_path / "allowed"
    assert mod.main(["--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
                     "--cases", "chip-dw-p02", "--max-cpu", "20", "--allow-unmeasured-load",
                     "--out", str(out2)]) == 0
    rep2, _, md2 = read_reports(out2)
    assert rep2["load_guard"]["applied"] is False and "NOT applied" in md2


def test_report_without_diagnostics_never_reads_cpu_model(tmp_path, monkeypatch):
    mod = load()
    corpus, fake_exe = _make_fake_corpus(tmp_path)
    calls = []
    monkeypatch.setattr(mod, "_cpu_model_raw", lambda *a: calls.append(a) or CPU_PROSE[0])
    _patch_launch(mod, lambda j, o: (o.write_text(json.dumps(_ok_result())), subprocess.CompletedProcess([], 0))[1])
    out = tmp_path / "res"
    assert mod.main(["--corpus-dir", str(corpus), "--fast-unsteady", str(fake_exe),
                     "--cases", "chip-dw-p02", "--out", str(out)]) == 0
    assert calls == []
    rep, text, md = read_reports(out)
    assert rep["machine"]["cpu_model"] == "not recorded"
    assert CPU_PROSE[0] not in text + md


@pytest.mark.parametrize("args", [
    ["--solvers", "/secret"],
    ["--cases", "PRIVATE_CLIENT"],
    ["--reps", "PRIVATE_CLIENT"],
    ["--threads", "0"],
])
def test_usage_errors_never_echo_user_input(args):
    cp = subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True, timeout=60,
                        check=False)
    assert cp.returncode == 2
    assert cp.stderr.startswith("bench_public.py: error: ")
    for w in ("secret", "PRIVATE_CLIENT"):
        assert w not in cp.stdout + cp.stderr
