"""The local adapter queues work in the scheduler; a dry-run touches neither the real queue nor any process."""
import json
import subprocess
import sys
from pathlib import Path

from tests.acceptance.conftest import REPO, make_fixture

REAL_QUEUE = Path("D:/molgap-artifacts/sched")
EXP = "pcqm_c1_capacity_500k_local_20261214"


def _submit(repo, *flags):
    cmd = [sys.executable, str(REPO / "platforms/local/adapter.py"), "submit", "--experiment", f"experiments/{EXP}", "--repo-root", str(repo), *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    return proc.returncode, json.loads(proc.stdout.strip().splitlines()[-1])


def test_dry_run_writes_only_a_temp_job_and_starts_nothing(tmp_path):
    repo = make_fixture(tmp_path, EXP)
    before = REAL_QUEUE.stat().st_mtime if REAL_QUEUE.exists() else None
    jobs_before = sorted(p.name for p in (REAL_QUEUE / "jobs").glob("*")) if REAL_QUEUE.exists() else None
    code, out = _submit(repo, "--allow-idle-gpu")
    assert code == 0 and out["state"] == "DRY_RUN"
    job = json.loads(Path(out["artifact"]).read_text(encoding="utf-8"))
    assert job["label"] == EXP and job["gpu"] is True and job["cmd"][1:2] == [f"experiments/{EXP}/train_chain.py"] and job["state"] == "QUEUED"
    assert not Path(out["artifact"]).resolve().is_relative_to(REAL_QUEUE)
    assert (REAL_QUEUE.stat().st_mtime if REAL_QUEUE.exists() else None) == before
    assert (sorted(p.name for p in (REAL_QUEUE / "jobs").glob("*")) if REAL_QUEUE.exists() else None) == jobs_before


def test_resume_needs_a_paused_arm_and_carries_a_resume_command(tmp_path):
    code, out = _submit(make_fixture(tmp_path / "a", EXP), "--resume")
    assert code == 1 and out["state"] == "BLOCKED" and "no paused arm" in out["next"]
    code, out = _submit(make_fixture(tmp_path / "b", EXP, "c1_control"), "--resume")
    assert code == 0 and json.loads(Path(out["artifact"]).read_text(encoding="utf-8"))["resume"]["cmd"]


def test_the_run_root_is_outside_the_checkout():
    import importlib.util
    sys.path.insert(0, str(REPO / "platforms"))
    mod = importlib.util.spec_from_file_location("local_adapter_root", REPO / "platforms/local/adapter.py"); m = importlib.util.module_from_spec(mod); mod.loader.exec_module(m)
    root = m._run_root({"logical_run_id": "r1", "attempt_id": "v2"})
    assert root.as_posix().endswith("runs/r1/v2") and REPO.resolve() not in root.resolve().parents
