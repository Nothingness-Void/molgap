import importlib.util
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "platforms/ims/v4_submit/launcher.py"
SPEC = importlib.util.spec_from_file_location("ims_v4_launcher", MODULE_PATH)
launcher = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(launcher)
SUBMIT_PATH = ROOT / "platforms/ims/v4_submit/submit_from_windows.py"
SUBMIT_SPEC = importlib.util.spec_from_file_location("ims_v4_submit", SUBMIT_PATH)
submit = importlib.util.module_from_spec(SUBMIT_SPEC)
assert SUBMIT_SPEC.loader is not None
SUBMIT_SPEC.loader.exec_module(submit)
DASHBOARD_SPEC = importlib.util.spec_from_file_location("ims_dashboard", ROOT / "platforms/ims/check_queue.py")
dashboard = importlib.util.module_from_spec(DASHBOARD_SPEC)
DASHBOARD_SPEC.loader.exec_module(dashboard)


def valid_spec():
    return {
        "format": "molgap-ims-v4-run-v1",
        "run_id": "gptrans-t-100k-v4-s42",
        "model_id": "gptrans-t",
        "dataset_id": "ogb-train-100k",
        "runtime_id": "ims-a100-torch271-v1",
        "source": {"commit": "a" * 40, "archive_sha256": "b" * 64},
        "contract": {
            "path": "experiments/model/training_contract.json",
            "sha256": "c" * 64,
            "physical_batch_per_device": 128,
            "precision": "fp32",
            "tf32": False,
            "tail_batch_policy": "drop_last",
        },
        "resources": {
            "queue": "H",
            "ncpus": 8,
            "ompthreads": 4,
            "ngpus": 1,
            "preflight_walltime": "00:45:00",
            "train_walltime": "08:00:00",
        },
        "stages": {
            name: {
                "entrypoint": "experiments/model/run.py",
                "args": [name, "--root", "{dataset_root}"],
                "required_outputs": [f"{name}/complete.json"],
            }
            for name in ("preflight", "train")
        },
        "sealed_roles": {
            "official_validation_read": False,
            "test_dev_read": False,
            "test_challenge_read": False,
        },
    }


DATASETS = {"datasets": {"ogb-train-100k": {}}}
RUNTIMES = {"runtimes": {"ims-a100-torch271-v1": {"queue": "H"}}}


def test_v4_spec_accepts_frozen_contract():
    launcher.validate_spec(valid_spec(), DATASETS, RUNTIMES)


@pytest.mark.parametrize(
    ("field", "value"),
    [("physical_batch_per_device", 96), ("precision", "amp"), ("tf32", True), ("tail_batch_policy", "keep")],
)
def test_v4_spec_rejects_contract_drift(field, value):
    spec = valid_spec()
    spec["contract"][field] = value
    with pytest.raises(RuntimeError):
        launcher.validate_spec(spec, DATASETS, RUNTIMES)


def test_authorized_boundary_is_the_ims_user_directory():
    assert launcher.BOUNDARY.as_posix() == "/lustre/home/users/sm2/chou"
    with pytest.raises(RuntimeError, match="escapes authorized root"):
        launcher.require_below(launcher.BOUNDARY.parent / "other", launcher.BOUNDARY)


def test_v4_spec_rejects_sealed_role_and_path_escape():
    spec = valid_spec()
    spec["sealed_roles"]["test_dev_read"] = True
    with pytest.raises(RuntimeError):
        launcher.validate_spec(spec, DATASETS, RUNTIMES)
    spec = valid_spec()
    spec["stages"]["train"]["entrypoint"] = "../outside.py"
    with pytest.raises(RuntimeError):
        launcher.validate_spec(spec, DATASETS, RUNTIMES)


def test_job_id_parser_and_walltime():
    assert launcher.parse_job_id("1484401.ccpbs1") == "1484401.ccpbs1"
    assert launcher.walltime_seconds("08:00:00") == 28800


def test_maintenance_guard_rejects_preceding_sunday():
    sunday = datetime(2026, 10, 4, 10, tzinfo=ZoneInfo("Asia/Tokyo"))
    with pytest.raises(RuntimeError):
        launcher.maintenance_guard(3600, now=sunday)


def test_expand_args_rejects_unknown_placeholder():
    with pytest.raises(RuntimeError):
        launcher.expand_args(["{unknown}"], {})


def test_safe_extract_rejects_path_escape(tmp_path):
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        member = tarfile.TarInfo("../outside.py")
        member.size = 1
        handle.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(RuntimeError):
        launcher.safe_extract(archive, tmp_path / "code")


@pytest.mark.parametrize("lost_stage,failure", [(None, None), ("preflight", "timeout"),
    ("training", "timeout"), ("preflight", "parse"), ("training", "parse")],
    ids=["observed", "preflight-unknown", "training-unknown", "preflight-unparseable", "training-unparseable"])
def test_windows_packager_fills_source_and_contract_hashes(tmp_path, monkeypatch, capsys, lost_stage, failure):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "experiments/model").mkdir(parents=True)
    contract = repo / "experiments/model/training_contract.json"
    contract.write_text('{"physical_batch_per_device": 128}\n', encoding="utf-8")
    (repo / "experiments/model/run.py").write_text("print('ok')\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=repo, check=True)
    run_spec = valid_spec()
    template = tmp_path / "spec.json"
    template.write_text(json.dumps(run_spec), encoding="utf-8")
    boundary = tmp_path / "boundary"
    infrastructure = boundary / "infrastructure"
    output = infrastructure / "inbox/fixture"
    packaged = submit.package(repo, template, output)
    assert packaged["source"]["commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    assert packaged["source"]["archive_sha256"] == submit.sha256_file(
        output / "source.tar.gz"
    )
    assert packaged["contract"]["sha256"] == hashlib.sha256(
        contract.read_bytes()
    ).hexdigest()
    assert submit.reusable(None, output) == packaged
    changed = json.loads(template.read_text(encoding="utf-8"))
    changed["resources"]["train_walltime"] = "00:42:00"
    template.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen payload"):
        submit.reusable(template, output)
    # Extend the same committed payload through the real registry, archive,
    # extraction, contract and PBS owners. Only scheduler/clock/platform paths
    # are substituted; no worker, data or accelerator is invoked.
    fixed = boundary / "fixed"
    acceptance, manifest = fixed / "acceptance.json", fixed / "manifest.json"
    launcher.atomic_json(acceptance, {"status": "accepted", "verify_content": True})
    launcher.atomic_json(manifest, {"status": "complete", "identity": {"name": "ogb-train-100k"},
        "official_validation_role_read": False, "test_dev_role_read": False,
        "test_challenge_role_read": False})
    launcher.atomic_json(infrastructure / "dataset_registry.json", {
        "boundary": str(boundary), "fixed_root": str(fixed),
        "acceptance": {"path": "acceptance.json", "sha256": launcher.sha256_file(acceptance)},
        "datasets": {"ogb-train-100k": {"manifest": "manifest.json", "manifest_sha256": launcher.sha256_file(manifest)}}})
    launcher.atomic_json(infrastructure / "runtime_registry.json", {"runtimes": {
        "ims-a100-torch271-v1": {"queue": "H", "python": "synthetic-python", "pythonpath": []}}})
    monkeypatch.setattr(launcher, "BOUNDARY", boundary)
    guard = launcher.maintenance_guard
    monkeypatch.setattr(launcher, "maintenance_guard", lambda seconds: guard(seconds,
        now=datetime(2026, 10, 22, 12, tzinfo=ZoneInfo("Asia/Tokyo"))))
    run_root = infrastructure / "runs" / run_spec["run_id"]
    journal = run_root / "submission.json"
    calls = []
    def scheduler(command, **kwargs):
        stage = "preflight" if command[-1].endswith("preflight.pbs") else "training"
        state = launcher.load_json(journal)
        if state["status"] == "resume_submitting":
            calls.append("resume")
            launcher.atomic_json(run_root / "output/train/stage_status.json", {"status": "complete"})
            return subprocess.CompletedProcess(command, 0, stdout="102.ccpbs1", stderr="")
        assert state["status"] == stage + "_submitting"
        assert command[0] == "jsub" and kwargs == dict(check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
        calls.append(stage)
        if stage == "training":
            assert state["preflight_job"] == "100.ccpbs1"
            assert "depend=afterok:100.ccpbs1" in command
        if stage == lost_stage and failure == "timeout":
            raise subprocess.TimeoutExpired(command, 10)
        result = "100.ccpbs1" if stage == "preflight" else "101.ccpbs1"
        if stage == lost_stage and failure == "parse":
            result = "unparseable synthetic response"
        return subprocess.CompletedProcess(command, 0, stdout=result, stderr="")
    monkeypatch.setattr(launcher.subprocess, "run", scheduler)
    if lost_stage:
        expected_error = subprocess.TimeoutExpired if failure == "timeout" else RuntimeError
        with pytest.raises(expected_error):
            launcher.submit_run(output, infrastructure)
        state = launcher.load_json(journal)
        assert state["status"] == lost_stage + "_unknown"
        assert state["error_type"] == expected_error.__name__
        assert "training_job" not in state
        if lost_stage == "preflight":
            assert "preflight_job" not in state
        else:
            assert state["preflight_job"] == "100.ccpbs1"
    else:
        state = launcher.submit_run(output, infrastructure)
        assert state["status"] == "submitted"
        assert state["preflight_job"] == "100.ccpbs1" and state["training_job"] == "101.ccpbs1"
        assert state["dependency"] == "afterok:100.ccpbs1"
    retained = journal.read_bytes()
    previous_calls = list(calls)
    if lost_stage:
        with pytest.raises(FileExistsError, match="requires reconciliation"):
            launcher.submit_run(output, infrastructure)
    else:
        assert launcher.submit_run(output, infrastructure) == state
    assert calls == previous_calls
    assert journal.read_bytes() == retained
    assert (run_root / "source.tar.gz").read_bytes() == (output / "source.tar.gz").read_bytes()
    assert launcher.load_json(run_root / "staging_manifest.json")["status"] == "complete"
    launcher.atomic_json(run_root / "output/preflight/stage_status.json", {"status": "complete"})
    launcher.atomic_json(run_root / "output/train/stage_status.json", {"status": "paused"})
    if lost_stage:
        with pytest.raises(RuntimeError, match="bound submission"):
            launcher.submit_run(output, infrastructure, resume=True)
        assert calls == previous_calls
    else:
        assert launcher.submit_run(output, infrastructure) == state
        assert calls == previous_calls
        assert launcher.submit_run(output, infrastructure, resume=True)["resume_jobs"] == ["102.ccpbs1"]
        assert launcher.inspect_run(run_root, packaged)["stages"]["train"]["status"] == "complete"
        with pytest.raises(RuntimeError, match="exact paused run"):
            launcher.submit_run(output, infrastructure, resume=True)
        assert calls == previous_calls + ["resume"]
        monkeypatch.setattr(launcher, "INFRA_ROOT", infrastructure)
        monkeypatch.setattr(sys, "argv", ["submit", "--payload", str(output), "--key", "unused"])

        def transport(command, **kwargs):
            assert command[0] == "ssh" and kwargs["input"] == SUBMIT_PATH.with_name("launcher.py").read_bytes()
            monkeypatch.setattr(sys, "argv", ["launcher", *command[-1].split(" - ", 1)[1].split()])
            launcher.main()
            observed = capsys.readouterr().out.encode()
            return subprocess.CompletedProcess(command, 0, stdout=observed)

        monkeypatch.setattr(submit.subprocess, "run", transport)
        submit.main()
        assert json.loads(capsys.readouterr().out)["resume_jobs"] == ["102.ccpbs1"]
        destination = tmp_path / "retrieved"
        with pytest.raises(ValueError, match="worker digest"):
            submit.retrieve_declared(packaged, launcher.inspect_run(run_root, packaged), ["scp"], "ims", destination)
        monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
        for stage in launcher.stage_names(packaged):
            launcher.atomic_json(run_root / "output" / stage / "complete.json", {"stage": stage})
            launcher.worker(run_root, stage)
        observed = launcher.inspect_run(run_root, packaged)
        def copy_output(command):
            relative = command[-2].split("/output/", 1)[1]
            Path(command[-1]).write_bytes((run_root / "output" / relative).read_bytes())
        monkeypatch.setattr(submit, "run", lambda command: Path(command[-1]).write_bytes(b"wrong"))
        with pytest.raises(ValueError, match="differs from worker hash"):
            submit.retrieve_declared(packaged, observed, ["scp"], "ims", destination)
        assert not destination.exists()
        monkeypatch.setattr(submit, "run", copy_output)
        submit.retrieve_declared(packaged, observed, ["scp"], "ims", destination)
        monkeypatch.setattr(submit, "run", lambda command: pytest.fail("Retrieval must reuse verified bytes"))
        submit.retrieve_declared(packaged, observed, ["scp"], "ims", destination)
        assert json.loads((destination / "retrieval.json").read_bytes())["observation"] == observed


@pytest.mark.parametrize("assigned,index,selected", [("4,7", 1, "7"), ("GPU-fixture", 0, "GPU-fixture")])
def test_family_bridge_uses_only_scheduler_assigned_device(monkeypatch, assigned, index, selected):
    from molgap import experiment_training_worker
    spec = importlib.util.spec_from_file_location("ims_family_bridge", ROOT / "platforms/ims/run_family_training.py")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", assigned)
    calls = []
    monkeypatch.setattr(experiment_training_worker, "main", lambda argv: calls.append(argv) or "fixture")
    assert bridge.main(["--device", str(index), "--prepared", "synthetic.json"]) == "fixture"
    assert calls == [["--prepared", "synthetic.json"]]
    import os
    assert os.environ["CUDA_VISIBLE_DEVICES"] == selected


@pytest.mark.parametrize("assigned,index", [("", 0), ("4,7", 2), ("4", -1),
    ("4,,7", 1), ("4,", 1), ("4, 7", 1)])
def test_family_bridge_rejects_unassigned_device_without_dispatch(monkeypatch, assigned, index):
    from molgap import experiment_training_worker
    spec = importlib.util.spec_from_file_location("ims_family_bridge_reject", ROOT / "platforms/ims/run_family_training.py")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", assigned)
    monkeypatch.setattr(experiment_training_worker, "main", lambda argv: pytest.fail("must not dispatch"))
    with pytest.raises(ValueError, match="scheduler"):
        bridge.main(["--device", str(index)])


def test_dashboard_snapshot_workflow(tmp_path, monkeypatch):
    """Real parsers, atomic files and HTTP; only SSH is replaced."""
    import concurrent.futures
    import threading
    import time
    import urllib.request
    sections = {
        "JOBINFO_C": "Job Status at 2026-11-24 12:00:00\nH 123 model Run 16 sm2/ew6 1:00 node-secret",
        "JOBINFO_M": "gpu 123 model Run 16+1 sm2/ew6 100 200",
        "JOBINFO_W": 'Job Status at 2026-11-24 12:00:00\nH 123 model Run "/lustre/home/users/sm2/chou/molgap-v4-submit/runs/example"',
        "JOBINFO_S": "Job Status at 2026-11-24 12:00:00\nUser/Group Stat:\nuser(sm2) group(ew6)\nGPUs | 1/0/0/6 | 1/0/0/6\nQueue Status (H)\nJobs within a week\ngpu | 2 | 32(2) | 3 | 48(3)",
        "SHOWLIM_C": "CPU resource information: Group=ew6\nTOTAL 1000 100 50 50",
        "CHOU_RUNS": '{"runs": [{"training_job": "123", "items": {"a": {"status": "NOT_STARTED"}, "b": {"status": "SKIPPED_FOR_TIME"}}}]}',
    }
    calls = []
    def ssh(*args, **kwargs):
        calls.append(kwargs)
        assert 0 < kwargs["timeout"] <= 45
        out = "\n".join(f"===__SEC_{k}__===\n{v}\n===__RC_{k}__0===" for k,v in sections.items())
        return subprocess.CompletedProcess(args, 0, out.encode(), b"")
    monkeypatch.setattr(dashboard.subprocess, "run", ssh)
    conn = dict(host="offline", port=22, user="sm2", key_path=tmp_path / "unused", remote_root=dashboard.REMOTE_BOUNDARY)
    path = tmp_path / "status.json"
    reader = dashboard.SnapshotState(path)
    assert not reader.get()["available"]
    assert dashboard.collect_once(path, **conn)
    result = reader.get()
    assert result["summary"]["gpu_within_week"]["jobs_waiting"] == 3
    assert result["jobs"][0]["job_id"] == "123" and not result["stale"]
    assert [i["status"] for i in result["chou_runs"][0]["items"]] == ["NOT_STARTED", "SKIPPED_FOR_TIME"]
    assert not any(secret in path.read_text() for secret in ["node-secret", "sm2", "ew6", "/lustre", "raw", "workdir"])
    server = dashboard.ThreadingHTTPServer(("127.0.0.1", 0), dashboard.make_handler(reader))
    worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/status?refresh=1"
        before = len(calls)
        def get(_):
            with urllib.request.urlopen(url) as response:
                return json.load(response)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            assert all(r["jobs"] for r in pool.map(get, range(16)))
        assert len(calls) == before
    finally:
        server.shutdown(); server.server_close(); worker.join()
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("ssh", 45)
    monkeypatch.setattr(dashboard.subprocess, "run", timeout)
    assert not dashboard.collect_once(tmp_path / "never.json", **conn)
    assert not dashboard.SnapshotState(tmp_path / "never.json").get()["available"]
    assert not dashboard.collect_once(path, **conn)
    assert reader.get()["stale"] and reader.get()["failure"] == "ssh_timeout"
    assert reader.get()["jobs"] == result["jobs"]
    monkeypatch.setattr(dashboard.subprocess, "run", ssh)
    monitor = dashboard.MonitorState(**conn, min_interval=15)
    good = monitor.get()
    sections["CHOU_RUNS"] = "bad json"
    assert not dashboard.collect_once(path, **conn)
    assert reader.get()["failure"] == "parse"
    monitor._last_fetch -= monitor.min_interval
    stale = monitor.get(force=True)
    assert stale["stale"] and stale["fetched_at_epoch"] == good["fetched_at_epoch"]
    local = dashboard.MonitorState(**conn, min_interval=15).get()
    assert local["jobs"][0]["job_id"] == "123" and "CHOU_RUNS" in local["error"]
    assert "123" in dashboard.render_terminal(local)
    sections["CHOU_RUNS"] = '{"runs": []}'
    original = ssh
    def partial(*args, **kwargs):
        proc = original(*args, **kwargs)
        proc.stdout = proc.stdout.replace(b"__RC_JOBINFO_M__0", b"__RC_JOBINFO_M__1")
        return proc
    monkeypatch.setattr(dashboard.subprocess, "run", partial)
    assert not dashboard.collect_once(path, **conn)
    assert reader.get()["failure"] == "partial" and reader.get()["jobs"]
    monkeypatch.setattr(dashboard.subprocess, "run", ssh)
    for name in ("JOBINFO_C", "JOBINFO_M", "JOBINFO_W"):
        sections[name] = "Queue  Job ID  Name  Status\n-----\nJob Status at 2026-11-24 12:00:00"
    assert dashboard.collect_once(path, **conn)
    assert reader.get()["available"] and reader.get()["jobs"] == []
    envelope = json.loads(path.read_text()); envelope["snapshot"]["fetched_at_epoch"] = time.time() - 300
    dashboard.atomic_snapshot(path, envelope)
    assert reader.get()["stale"]
    path.write_text("broken")
    assert reader.get()["failure"] == "snapshot_unreadable" and not reader.get()["available"]
    before = len(calls)
    with pytest.raises(ValueError):
        dashboard.fetch_snapshot(**{**conn, "remote_root": dashboard.REMOTE_BOUNDARY + "-other"})
    assert len(calls) == before
    sections["JOBINFO_C"] += "\nH 123 example Run 16 sm2/ew6 1:00 node-name"
    full_path = tmp_path / "full.json"
    assert dashboard.collect_once(full_path, full=True, **conn)
    reader = dashboard.SnapshotState(full_path, full=True)
    before = len(calls)
    result = reader.get(force=True)
    assert result["jobs"][0]["name"] == "example"
    assert "node-name" in result["raw"]["jobinfo_c"]
    assert len(calls) == before
    monkeypatch.setattr(dashboard.subprocess, "run", timeout)
    assert not dashboard.collect_once(full_path, full=True, **conn)
    assert reader.get()["stale"] and reader.get()["jobs"] == result["jobs"]

    monkeypatch.setattr(dashboard.subprocess, "run", ssh)
    (tmp_path / "test-key").touch()
    profile_file = tmp_path / "profile.json"
    folder = "/lustre/home/users/team/account-a"
    profile_file.write_text(json.dumps({"user": "team", "remote_root": folder, "key": "test-key"}))
    profile = dashboard.load_profile(profile_file)
    assert profile.pop("interval") == 90 and profile["key_path"] == tmp_path / "test-key"
    sections["JOBINFO_W"] += f"\nH 123 mine Run {folder}/run\nH 456 sibling Que {folder}-other/run"
    personal = dashboard.fetch_snapshot(**profile)
    assert [job["job_id"] for job in personal["jobs"]] == ["123"]
    assert "jobinfo_w" not in personal["raw"] and personal["points"]["group"]
    assert f'"{folder}"|"{folder}"/*'.encode() in calls[-1]["input"]
    slim = dashboard.compact_snapshot({**result, "chou_runs": [{"job_id": "123", "items": [{"status": "RUNNING", "last_log": {"epoch": 5, "val_mae": 0.082}}]}]})  # --json default; --full-snapshot prints full
    assert slim["compact"] and "raw" not in slim and slim["summary"] == result["summary"] and len(json.dumps(slim)) < 8192
    assert slim["jobs"] == [j for j in result["jobs"] if j["is_chou"]] and "queue_wait_history" not in slim
    assert slim["chou_runs"][0]["items"][0]["last_log"] == {"epoch": 5, "val_mae": 0.082}
    with pytest.raises(ValueError):
        dashboard.fetch_snapshot(**{**profile, "remote_root": "/lustre/home/users/other/run"})


@pytest.mark.parametrize(("recovers", "bad_status", "reason"), [
    (True, None, None),
    (False, None, "cache unavailable"),
    (False, "", "empty output"),
    (False, "No jobs found.", "missing usage statistics rows"),
    (False, "User/Group Stat:\nNJob | broken/0/0/- | 0/0/0/6", "invalid statistics row"),
])
def test_dashboard_cached_jobinfo_refresh(tmp_path, monkeypatch, recovers, bad_status, reason):
    cached = {
        "JOBINFO_M": "Queue Job ID Name Status CPUs User/Grp Used.Mem/MB Lim.Mem/MB",
        "JOBINFO_W": "No jobs found.",
        "JOBINFO_S": "User/Group Stat:\nNJob | 0/0/0/- | 0/0/0/6\nQueue Status (H):\n"
                     "week jobs\ngpu | 2 | 32(2) | 0 | 0(0)\nlong jobs\ngpu | 1 | 16(1) | 0 | 0(0)",
    }
    warning = "jobinfo: cache unavailable: /private/cache-path"
    bad_cache = dict.fromkeys(cached, "" if bad_status == "" else warning)
    if bad_status is not None:
        bad_cache["JOBINFO_S"] = bad_status
    base = {"JOBINFO_C": "", "SHOWLIM_C": "CPU resource information: Group=ew6\nTOTAL 1000 0 0 0",
            "CHOU_RUNS": '{"runs": []}'}
    calls = []

    def ssh(args, *, input, **kwargs):
        calls.append(input)
        sections = {**base, **bad_cache} if b"CHOU_RUNS" in input else cached if recovers else bad_cache
        out = "\n".join(f"===__SEC_{k}__===\n{v}\n===__RC_{k}__0===" for k, v in sections.items())
        return subprocess.CompletedProcess(args, 0, out.encode(), b"")

    monkeypatch.setattr(dashboard.subprocess, "run", ssh)
    conn = dict(host="offline", port=22, user="sm2", key_path=tmp_path / "unused", remote_root=dashboard.REMOTE_BOUNDARY)
    snapshot = dashboard.MonitorState(**conn, min_interval=15).get()
    assert len(calls) == 2 and all(command in calls[1] for command in (b"jobinfo -m", b"jobinfo -w", b"jobinfo -s"))
    assert all(command not in calls[1] for command in (b"jobinfo -c", b"showlim -c", b"CHOU_RUNS"))
    assert snapshot["stale"] is not recovers and snapshot["points"]["group"]["limit"] == 1000
    if recovers:
        assert snapshot["error"] is None and snapshot["jobs"] == []
        assert snapshot["summary"]["gpu_within_week"]["jobs_waiting"] == 0
        assert snapshot["summary"]["gpu_over_week"]["free_gpus"] == 1
    else:
        assert snapshot["error"].startswith("parse:JOBINFO_M,JOBINFO_W,JOBINFO_S")
        assert reason in snapshot["error"] and "/private" not in snapshot["error"]
        assert snapshot["summary"]["gpu_within_week"] is None and snapshot["summary"]["sm2_total_jobs"] is None
        path = tmp_path / "failed.json"
        assert not dashboard.collect_once(path, **conn)
        assert dashboard.SnapshotState(path).get()["failure"] == "parse"
        assert "/private" not in path.read_text()


def test_dashboard_empty_live_queue_keeps_cached_jobs(tmp_path, monkeypatch):
    sections = {
        "JOBINFO_C": "",
        "JOBINFO_M": "Queue Job ID Name Status CPUs User/Grp Used.Mem/MB Lim.Mem/MB\ngpu 123 model Run 16+1 sm2/ew6 100 200",
        "JOBINFO_W": "No jobs found.",
        "JOBINFO_S": "User/Group Stat:\nNJob | 0/0/0/- | 0/0/0/6\nQueue Status (H):\nweek jobs\ngpu | 2 | 32(2) | 0 | 0(0)",
        "SHOWLIM_C": "CPU resource information: Group=ew6\nTOTAL 1000 0 0 0",
        "CHOU_RUNS": '{"runs": []}',
    }
    out = "\n".join(f"===__SEC_{k}__===\n{v}\n===__RC_{k}__0===" for k, v in sections.items())
    monkeypatch.setattr(dashboard.subprocess, "run", lambda args, **kw: subprocess.CompletedProcess(args, 0, out.encode(), b""))
    snapshot = dashboard.fetch_snapshot(host="offline", port=22, user="sm2", key_path=tmp_path / "unused",
                                        remote_root=dashboard.REMOTE_BOUNDARY)
    assert [job["job_id"] for job in snapshot["jobs"]] == ["123"] and not snapshot["v4_runs_current"]
    assert "jobinfo -c is empty" in snapshot["notes"][0]
    assert dashboard._jobinfo_issue("JOBINFO_M", "gpu 123 model Run 16+1 sm2/ew6 100 200\nconnection failed")
    assert dashboard._jobinfo_issue("JOBINFO_M", "<html>502 Bad Gateway</html>")


def test_ims_run_gone_from_the_queue_is_unknown_not_cancelled():
    """N3: a run that left the live queue is not provably cancelled."""
    run = {"run_id": "r", "training_job": "123.host", "mtime_utc": 1.0, "serial_order": ["i1"],
           "items": {"i1": {"status": "RUNNING"}}, "stage_train_status": "running"}
    out = dashboard._enrich_chou_runs([run], [], live_queue=True, now_epoch=10_000.0)[0]
    assert out["items"][0]["status"] == "UNKNOWN" and out["stage_train_status"] == "unknown"
    live = dashboard._enrich_chou_runs([run], [{"job_id": "123"}], live_queue=True, now_epoch=10_000.0)[0]
    assert live["items"][0]["status"] == "RUNNING"


# --- CPU test runtime (no GPU, no dataset) and the amp-fp16 execution policy ---

def cpu_spec():
    spec = valid_spec()
    spec.update(dataset_id="none", runtime_id=launcher.CPU_RUNTIME_ID, cpu_test=True)
    spec["contract"] = {"path": "p.md", "sha256": "c" * 64, "tail_batch_policy": "drop_last"}
    spec["resources"] = {"queue": "H", "ncpus": 1, "ompthreads": 1, "ngpus": 0, "preflight_walltime": "00:05:00", "train_walltime": "00:20:00"}
    for stage in spec["stages"].values():
        stage["entrypoint"] = "platforms/cpu_test_job.py"
    return spec


CPU_RUNTIMES = launcher.with_builtin_runtimes({"runtimes": {"ims-a100-torch271-v1": {"queue": "H"}}})


def test_cpu_runtime_validates_and_pbs_has_no_ngpus():
    spec = cpu_spec()
    launcher.validate_spec(spec, DATASETS, CPU_RUNTIMES)
    pbs = launcher.render_pbs(Path("/lustre/home/users/sm2/chou/x"), "train", spec, CPU_RUNTIMES["runtimes"][launcher.CPU_RUNTIME_ID])
    assert "ngpus" not in pbs and "select=1:ncpus=1:mpiprocs=1:ompthreads=1\n" in pbs
    assert "ngpus=1" in launcher.render_pbs(Path("/x"), "train", valid_spec(), RUNTIMES["runtimes"]["ims-a100-torch271-v1"] | {"python": "p"})


@pytest.mark.parametrize("edit", [
    lambda s: s["resources"].update(ngpus=1), lambda s: s["resources"].update(ncpus=8),
    lambda s: s["resources"].update(train_walltime="02:00:00"), lambda s: s.update(dataset_id="ogb-train-100k"),
    lambda s: s.update(mode="serial_chain"), lambda s: s["contract"].update(execution_policy="fast_amp_nondeterministic"),
    lambda s: s["stages"]["train"].update(entrypoint="platforms/ims/fast_recipe_run.py"),
])
def test_cpu_runtime_limits(edit):
    spec = cpu_spec()
    edit(spec)
    with pytest.raises(RuntimeError):
        launcher.validate_spec(spec, DATASETS, CPU_RUNTIMES)


def test_gpu_runtime_still_refuses_no_dataset_and_zero_gpus():
    for edit in (lambda s: s.update(dataset_id="none"), lambda s: s["resources"].update(ngpus=0)):
        spec = valid_spec()
        edit(spec)
        with pytest.raises(RuntimeError):
            launcher.validate_spec(spec, DATASETS, RUNTIMES)


def test_real_fast_engine_specs_pass_amp_fp16_and_bad_precision_fails():
    runtimes = {"runtimes": {"ims-a100-torch271-v1": {"queue": "H"}}}
    datasets = {"datasets": {"ogb-train-500k-scnet-v1": {}}}
    for name in ("pcqm_fast_engine_500k_ims_20261125", "pcqm_fast_engine_200ep_ims_20261126"):
        spec = json.loads((ROOT / "experiments" / name / "run_spec.json").read_text(encoding="utf-8"))
        spec["source"] = {"commit": "a" * 40, "archive_sha256": "b" * 64}
        spec["contract"]["sha256"] = "c" * 64
        launcher.validate_spec(spec, datasets, runtimes)
        for field, value in (("precision", "fp16"), ("tf32", True), ("execution_policy", "other")):
            bad = json.loads(json.dumps(spec))
            bad["contract"][field] = value
            with pytest.raises(RuntimeError):
                launcher.validate_spec(bad, datasets, runtimes)
        with pytest.raises(RuntimeError, match="fast_recipe_run"):  # this tree has no fast worker, so staging must refuse
            launcher.require_policy_worker(spec, ROOT)
    plain = valid_spec()
    plain["contract"]["precision"] = "amp-fp16"  # amp-fp16 without the named policy and chain mode stays refused
    with pytest.raises(RuntimeError):
        launcher.validate_spec(plain, DATASETS, RUNTIMES)


def test_cpu_job_local_rehearsal_submit_pause_resume_complete(tmp_path, monkeypatch, capsys):
    """The whole IMS route on this machine: stage, submit (fake jsub), preflight, train pauses (exit 2), resume, train completes, worker hashes."""
    infra = tmp_path / "chou" / "molgap-v4-submit"
    (infra / "inbox" / "r1").mkdir(parents=True)
    for name in ("dataset_registry.json", "runtime_registry.json"):
        (infra / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(launcher, "BOUNDARY", tmp_path / "chou")
    monkeypatch.setattr(launcher, "INFRA_ROOT", infra)
    runtime = dict(launcher.CPU_RUNTIME, python=sys.executable)
    monkeypatch.setattr(launcher, "validate_registries", lambda base: ({"fixed_root": str(tmp_path)}, {"runtimes": {launcher.CPU_RUNTIME_ID: runtime}}))
    monkeypatch.setattr(launcher, "maintenance_guard", lambda *a, **k: None)
    src = tmp_path / "src"
    for rel in ("platforms/cpu_test_job.py", "experiments/infra_cpu_test_ims_20261217/protocol.md"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes((ROOT / rel).read_bytes())
    inbox = infra / "inbox" / "r1"
    archive = inbox / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(src / "platforms", arcname="platforms")
        handle.add(src / "experiments", arcname="experiments")
    spec = json.loads((ROOT / "experiments/infra_cpu_test_ims_20261217/run_spec.json").read_text(encoding="utf-8"))
    spec["source"] = {"commit": "a" * 40, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
    spec["contract"]["sha256"] = hashlib.sha256((ROOT / spec["contract"]["path"]).read_bytes()).hexdigest()
    spec["stages"]["train"]["args"][spec["stages"]["train"]["args"].index("--step-seconds") + 1] = "0.01"
    spec["stages"]["train"]["args"][spec["stages"]["train"]["args"].index("--pause-after-seconds") + 1] = "0.5"
    (inbox / "run_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    real_run, jobs = subprocess.run, []

    def fake_run(command, *a, **k):
        if command[0] == "jsub":
            jobs.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=f"{len(jobs)}.ccpbs1\n", stderr="")
        return real_run(command, *a, **k)

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    submission = launcher.submit_run(inbox, infra)
    assert submission["status"] == "submitted" and "-W" in jobs[1] and not any("ngpus" in c for c in jobs[0])
    run_root = infra / "runs" / spec["run_id"]
    assert "ngpus" not in (run_root / "train.pbs").read_text(encoding="utf-8")
    launcher.worker(run_root, "preflight")
    with pytest.raises(SystemExit) as paused:
        launcher.worker(run_root, "train")
    assert paused.value.code == launcher.PAUSED_EXIT
    state = launcher.inspect_run(run_root, spec)
    assert {k: v["status"] for k, v in state["stages"].items()} == {"preflight": "complete", "train": "paused"}
    assert (run_root / "output/training/pause_receipt.json").is_file()
    resumed = launcher.submit_run(inbox, infra, resume=True)
    assert len(resumed["resume_jobs"]) == 1 and len(jobs) == 3
    launcher.worker(run_root, "train")
    final = launcher.inspect_run(run_root, spec)
    assert final["stages"]["train"]["status"] == "complete" and set(final["stages"]["train"]["outputs_sha256"]) == {"training/completion.json"}
    done = json.loads((run_root / "output/training/completion.json").read_text(encoding="utf-8"))
    assert done["status"] == "COMPLETE" and done["steps"] == 300
    print(json.dumps({"jobs": [" ".join(c) for c in jobs], "preflight": final["stages"]["preflight"]["status"], "train": final["stages"]["train"], "completion": done}, indent=1))


def test_ims_archive_missing_a_project_module_is_refused(tmp_path: Path, monkeypatch) -> None:
    sys.path.insert(0, str(ROOT / "platforms" / "ims" / "v4_submit"))
    try:
        import submit_from_windows as ims
    finally:
        sys.path.pop(0)
    repo = tmp_path / "repo"
    for rel, text in {"src/molgap/__init__.py": "", "exp/run.py": "import hidden_helper\n", "exp/hidden_helper.py": "X = 1\n", "exp/contract.json": "{}", ".gitignore": "hidden_helper.py\n"}.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    for step in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *step], check=True, capture_output=True)
    template = tmp_path / "spec.json"
    template.write_text('{"run_id": "probe-run", "contract": {"path": "exp/contract.json"}, "stages": {"train": {"entrypoint": "exp/run.py"}}}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="hidden_helper"):
        ims.package(repo, template, tmp_path / "payload")  # git archive leaves out what .gitignore hides, and the entry needs it
    assert not (tmp_path / "payload").exists()  # a rejected payload is not left to be reused
    (repo / ".gitignore").write_text("", encoding="utf-8")
    for step in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "y"]):
        subprocess.run(["git", "-C", str(repo), *step], check=True, capture_output=True)
    assert ims.package(repo, template, tmp_path / "payload2")["run_id"] == "probe-run"
    (repo / "exp/run.py").write_text("", encoding="utf-8")  # a dirty tree sends nothing, also with the payload already frozen
    real = subprocess.run
    monkeypatch.setattr(ims.subprocess, "run", lambda cmd, **kw: real(cmd, **kw) if cmd[0] == "git" else pytest.fail("reached IMS"))
    monkeypatch.setattr(sys, "argv", ["x", "--repo", str(repo), "--spec", str(template), "--payload", str(tmp_path / "payload2"), "--key", "unused"])
    with pytest.raises(SystemExit) as refused:
        ims.main()
    assert refused.value.code == ims.NOT_SENT
