"""platforms/modal/adapter.py and worker.py with a local fake bridge."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_modal_job_lifecycle_with_local_fake_bridge(tmp_path, capsys, monkeypatch):
    """Submit, pause, refuse a second submit, resume, retrieve and reject a damaged file; a local folder stands in for the Volume."""
    root = REPO_ROOT
    load = lambda name: (spec := importlib.util.spec_from_file_location(f"modal_{name}", root / f"platforms/modal/{name}.py"),
                         module := importlib.util.module_from_spec(spec), spec.loader.exec_module(module), module)[-1]
    adapter, worker = load("adapter"), load("worker")
    repo, volume, calls = tmp_path / "repo", tmp_path / "volume", {}
    exp = repo / "experiments/q"
    for folder in (exp, repo / "src", repo / "platforms/modal"): folder.mkdir(parents=True)
    (repo / "src/keep.txt").write_text("x")
    shutil.copy2(root / "platforms/cpu_test_job.py", repo / "platforms/cpu_test_job.py")
    shutil.copy2(root / "platforms/modal/worker.py", repo / "platforms/modal/worker.py")
    args = ["--out", "{arm_out}", "--steps", "200", "--step-seconds", "0.01", "--pause-after-seconds", "1", "--wall-seconds", "{wall_seconds}"]
    (exp / "arm.json").write_text(json.dumps({"entry": "platforms/cpu_test_job.py", "args": args}))
    (exp / "experiment.json").write_text(json.dumps({"logical_run_id": "q", "arms": [{"arm_id": "a"}], "modal": {"lanes": {"a": "experiments/q/arm.json"}}}))
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a], check=True, capture_output=True)
    git("init", "-q"), git("add", "-A"), git("commit", "-qm", "x")
    lost = []

    def bridge(op, p, account):
        assert account == "molgap"
        if op == "submit":
            if lost: return {"ok": False, "error": "connection dropped"}
            source = tmp_path / f"source{len(calls)}"
            with tarfile.open(p["source_tar"]) as archive: archive.extractall(source)
            job_dir = volume / p["job"]["job_id"]
            calls[f"fc-{len(calls)}"] = worker.run_job(job_dir, source, volume, p["job"])
            return {"ok": True, "call_id": f"fc-{len(calls) - 1}", "worst_usd": 0.0}
        job_dir = volume / p["job_id"]
        if op == "status":
            return {"ok": True, "pending": False, "result": calls[p["call_id"]], "manifest": json.loads((job_dir / "modal_files.json").read_text())}
        target = Path(p["staging"])
        shutil.copytree(job_dir / "out", target)
        shutil.copy2(job_dir / "modal_files.json", target / "modal_files.json")
        return {"ok": True}

    (tmp_path / "platform.json").write_text('{"accounts": {"molgap": {"monthly_cap_usd": 5}}}')
    monkeypatch.setattr(adapter, "_bridge", bridge)
    monkeypatch.setattr(adapter, "HERE", tmp_path)
    monkeypatch.setitem(sys.modules, "worker", worker)
    monkeypatch.setenv("MOLGAP_ARTIFACT_ROOT", str(tmp_path / "artifacts"))

    def run(verb, *extra):
        adapter.main([verb, "--experiment", "experiments/q", "--repo-root", str(repo), *extra])
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    first = run("submit", "--execute"); assert first["state"] == "SUBMITTED", first
    assert run("submit", "--execute")["state"] == "BLOCKED" and len(calls) == 1
    assert run("status", "--remote")["state"] == "PAUSED"
    assert run("submit", "--execute", "--resume")["state"] == "SUBMITTED"
    assert run("status", "--remote")["state"] == "COMPLETE"
    assert run("submit", "--execute", "--resume")["state"] == "BLOCKED"
    assert run("retrieve", "--destination", str(tmp_path / "got"), "--execute")["state"] == "RETRIEVED"
    straight = tmp_path / "straight"
    subprocess.run([sys.executable, str(root / "platforms/cpu_test_job.py"), "--out", str(straight), "--steps", "200", "--step-seconds", "0"], check=True)
    assert (tmp_path / "got/a/selected_model.pt").read_bytes() == (straight / "selected_model.pt").read_bytes()
    (volume / "q.a/out/selected_model.pt").write_bytes(b"damaged")
    assert run("retrieve", "--destination", str(tmp_path / "bad"), "--execute")["state"] == "BLOCKED" and not (tmp_path / "bad").exists()
    next((tmp_path / "artifacts/modal_receipts").glob("*.json")).unlink()
    lost.append(True)
    assert run("submit", "--execute")["state"] == "SUBMIT_UNKNOWN"
    assert run("submit", "--execute")["state"] == "BLOCKED"


def test_modal_worker_refuses_changed_checkpoint_and_used_up_launch(tmp_path):
    root = REPO_ROOT
    spec = importlib.util.spec_from_file_location("modal_worker_alone", root / "platforms/modal/worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    job = {"job_id": "j", "launch_id": "first", "source_commit": "0", "timeout_s": 600, "max_attempts": 1, "datasets": {}, "env": {},
           "entry": "platforms/cpu_test_job.py", "pythonpath": [], "required_files": ["last_checkpoint.pt"],
           "args": ["--out", "{arm_out}", "--steps", "40", "--step-seconds", "0.05", "--pause-after-seconds", "0.3"]}
    assert worker.run_job(tmp_path, root, tmp_path, job)["state"] == "PAUSED"
    assert "used up" in worker.run_job(tmp_path, root, tmp_path, job)["reason"]
    (tmp_path / "out/last_checkpoint.pt").write_bytes(b"changed")
    assert "differ" in worker.run_job(tmp_path, root, tmp_path, {**job, "launch_id": "second", "resume": True})["reason"]
