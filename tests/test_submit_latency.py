"""Submit-to-training latency log: the recorder, and each platform's hook (local scheduler, Kaggle adapter, IMS adapter)."""
import json
import os
import sys
import time
from argparse import Namespace
from types import SimpleNamespace

import pytest

from tests.acceptance.conftest import REPO, _load_module

sys.path.insert(0, str(REPO / "platforms"))
import submit_latency  # noqa: E402


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "metrics" / "submit_latency.jsonl"
    monkeypatch.setenv("MOLGAP_SUBMIT_LATENCY", str(path))
    return path


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_record_then_mark_started_fills_the_open_row_once(log):
    t0 = time.time() - 600
    submit_latency.record("kaggle", "experiments/a", command_at=t0)
    submit_latency.record("kaggle", "experiments/b", command_at=t0)
    assert submit_latency.mark_started("kaggle", "experiments/a", started_at=t0 + 90, source="status_query")
    assert not submit_latency.mark_started("kaggle", "experiments/a", started_at=t0 + 500)  # already filled: the first sign of training stays
    a, b = rows(log)
    assert (a["platform"], a["experiment"], a["start_source"]) == ("kaggle", "experiments/a", "status_query")
    assert a["latency_s"] == pytest.approx(90, abs=1.1)  # timestamps are whole seconds
    assert b["started_at"] is None and b["latency_s"] is None
    assert set(a) >= {"platform", "experiment", "command_at", "started_at"}


def test_logging_failure_never_stops_a_submit(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("MOLGAP_SUBMIT_LATENCY", str(blocker / "sub" / "log.jsonl"))  # parent is a file: mkdir fails
    assert submit_latency.record("ims", "experiments/x") is None
    assert submit_latency.mark_started("ims", "experiments/x") is False


def test_local_scheduler_records_submit_and_start_when_a_job_starts(tmp_path, monkeypatch, log):
    monkeypatch.setenv("MOLGAP_SCHED_DIR", str(tmp_path / "sched"))
    (tmp_path / "sched" / "jobs").mkdir(parents=True)
    sched = _load_module("local_sched_latency", REPO / "platforms/local/local_sched.py")
    job = sched.new_job(Namespace(label="lat-job", cwd=str(tmp_path), env=[], gpu=False, gpu_mib=None, cpus=1, ram_gb=0.1, priority=5, after=[],
                                  not_before=None, max_wall_min=None, retries=0, est_min=1, resume_cmd=None, resume_ckpt=None), ["python", "x.py"])
    job["submitted"] = time.time() - 30
    sched.put(sched.jp(job["id"]), job)
    monkeypatch.setattr(sched.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(sched.psutil, "virtual_memory", lambda: SimpleNamespace(total=64 * 2**30, available=64 * 2**30))
    sched.admit([job], [], time.time())
    (row,) = rows(log)
    assert (row["platform"], row["experiment"], row["start_source"]) == ("local", "lat-job", "scheduler")
    assert 29 <= row["latency_s"] <= 40


def _ims(monkeypatch, tmp_path, stdout=""):
    ims = _load_module("ims_adapter_latency", REPO / "platforms/ims/adapter.py")
    script = tmp_path / "submit_from_windows.py"
    script.write_text("{}", encoding="utf-8")  # stands for the bound run spec too
    monkeypatch.setattr(ims, "_ims_submit_script", lambda repo: script)
    monkeypatch.setattr(ims, "_bound_ims_spec", lambda *a, **k: script)
    monkeypatch.setattr(ims.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""))
    return ims


def test_ims_adapter_records_submit_then_fills_start_from_remote_status(tmp_path, monkeypatch, log, capsys):
    if not (REPO / "platforms/ims/adapter.py").is_file():
        pytest.skip("IMS adapter is absent from this isolated checkout")
    args = Namespace(execute=True, repo_root=tmp_path, remote=True, retrieved_root=None)
    spec = {"logical_run_id": "run1", "contract": {"submit": {"ims_spec": "experiments/a/run.json", "run_id": "run1"}}}
    ims = _ims(monkeypatch, tmp_path)
    assert ims._cmd_submit(args, "experiments/a", tmp_path, spec, ["a1"]) == 0
    assert rows(log)[0]["started_at"] is None
    ims = _ims(monkeypatch, tmp_path, stdout=json.dumps({"status": "RUNNING"}))
    assert ims._cmd_status(args, "experiments/a", tmp_path, spec, ["a1"]) == 0
    (row,) = rows(log)
    assert row["platform"] == "ims" and row["started_at"] and row["start_source"] == "status_query"


def test_kaggle_adapter_records_submit_then_fills_start_from_remote_status(tmp_path, monkeypatch, log, capsys):
    if not (REPO / "platforms/kaggle/adapter.py").is_file():
        pytest.skip("Kaggle adapter is absent from this isolated checkout")
    kg = _load_module("kaggle_adapter_latency", REPO / "platforms/kaggle/adapter.py")
    spec = {"logical_run_id": "r", "contract": {"submit": {"owner": "o", "slug": "s", "pair": "experiments/a/pair.json"}}}
    args = Namespace(execute=True, allow_idle_gpu=False, resume=False, repo_root=tmp_path, remote=True, retrieved_root=None)
    (tmp_path / "experiments" / "a").mkdir(parents=True); (tmp_path / "experiments/a/pair.json").write_text("{}")  # a committed pair file
    monkeypatch.setattr(kg, "_run_json", lambda command: (SimpleNamespace(returncode=0), {"status": "SUBMITTED", "kernel": "o/s"}))
    monkeypatch.setattr(kg, "_check_pair", lambda path, args, cpu: ("o/s", ["a1", "a2"]))
    monkeypatch.setattr(kg.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert kg._cmd_submit(args, "experiments/a", tmp_path, spec, ["a1", "a2"]) == 0
    assert rows(log)[0]["started_at"] is None
    monkeypatch.setattr(kg.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout=json.dumps({"status": "RUNNING"}), stderr=""))
    assert kg._cmd_status(args, "experiments/a", tmp_path, spec, ["a1", "a2"]) == 0
    (row,) = rows(log)
    assert row["platform"] == "kaggle" and row["started_at"]
