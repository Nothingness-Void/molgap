"""IMS adapter submit: dry-run artifacts, recipe hashes, resume. No ssh, no network."""
import hashlib
import importlib.util
import json
import re
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
spec_ = importlib.util.spec_from_file_location("ims_adapter_submit", REPO / "platforms/ims/adapter.py")
ims = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(ims)
RUN_EXP = "pcqm_grit_spse_500k_20261118"


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "experiments" / RUN_EXP).mkdir(parents=True)
    for name in ("run_spec.json", "training_contract.json"):
        (repo / "experiments" / RUN_EXP / name).write_bytes((REPO / "experiments" / RUN_EXP / name).read_bytes())
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True)
    return repo


def _serial_repo(tmp_path: Path, resume_marker: bool = False) -> tuple[Path, Path, dict]:
    repo = tmp_path / "srepo"
    exp = repo / "experiments" / "serial_x"
    (exp / "a").mkdir(parents=True)
    recipe = repo / "recipes/r.json"
    recipe.parent.mkdir(parents=True)
    recipe.write_text('{"k": 1}', encoding="utf-8")
    item = {"name": "a", "recipe": "recipes/r.json", "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest()}
    (exp / "serial_spec.json").write_text(json.dumps({"format": "molgap-ims-family-serial-v1", "items": [item]}), encoding="utf-8")
    (exp / "run_spec.json").write_text(json.dumps({"run_id": "serial-x-r1"}), encoding="utf-8")
    if resume_marker:
        (exp / "a" / "pause_receipt.json").write_text(json.dumps({"reason": "quota"}), encoding="utf-8")
    spec = {"platform": {"name": "ims"}, "arms": [{"arm_id": "a"}], "logical_run_id": "serial-x-r1",
            "ims": {"kind": "serial", "spec": "experiments/serial_x/serial_spec.json"}}
    return repo, exp, spec


def _submit(repo, exp, spec, capsys, **kw):
    args = Namespace(execute=False, resume=False, repo_root=repo, **kw)
    code = ims._cmd_submit(args, "experiments/serial_x", exp, spec, ["a"])
    return code, json.loads(capsys.readouterr().out)


def test_placeholder_run_spec_is_filled_and_passes_launcher(tmp_path):
    repo = _git_repo(tmp_path)
    out = ims._filled_run_spec(repo, repo / "experiments" / RUN_EXP / "run_spec.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert data["source"]["commit"] == head and re.fullmatch(r"[0-9a-f]{64}", data["source"]["archive_sha256"])
    assert data["contract"]["sha256"] == hashlib.sha256((repo / data["contract"]["path"]).read_bytes()).hexdigest()
    assert subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout == ""


def test_changed_recipe_is_refused_and_dry_run_spawns_nothing(tmp_path, monkeypatch, capsys):
    repo, exp, spec = _serial_repo(tmp_path)
    monkeypatch.setattr(ims.subprocess, "run", lambda *a, **k: pytest.fail("dry-run started a process"))
    monkeypatch.setattr(ims.subprocess, "Popen", lambda *a, **k: pytest.fail("dry-run started a process"))
    code, out = _submit(repo, exp, spec, capsys)
    assert code == 0 and out["state"] == "DRY_RUN" and out["artifact"].endswith("serial_spec.json")
    (repo / "recipes/r.json").write_text('{"k": 2}', encoding="utf-8")
    code, out = _submit(repo, exp, spec, capsys)
    assert code == 1 and out["state"] == "BLOCKED" and "changed" in out["next"]


def test_resume_dry_run_needs_a_pause_marker(tmp_path, capsys):
    repo, exp, spec = _serial_repo(tmp_path)
    args = Namespace(execute=False, resume=True, repo_root=repo)
    assert ims._cmd_submit(args, "experiments/serial_x", exp, spec, ["a"]) == 1
    assert json.loads(capsys.readouterr().out)["state"] == "BLOCKED"
    repo, exp, spec = _serial_repo(tmp_path / "p", resume_marker=True)
    assert ims._cmd_submit(args, "experiments/serial_x", exp, spec, ["a"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "DRY_RUN"


@pytest.mark.parametrize("remote,resumed", [("PAUSED", True), ("RUNNING", False)])
def test_execute_resume_checks_remote_first(tmp_path, monkeypatch, capsys, remote, resumed):
    repo, exp, spec = _serial_repo(tmp_path, resume_marker=True)
    calls = []
    monkeypatch.setattr(ims, "_bound_ims_spec", lambda *a, **k: exp / "run_spec.json")
    monkeypatch.setattr(ims, "_ims_submit_script", lambda r: tmp_path / "s.py")
    monkeypatch.setattr(ims.submit_latency, "record", lambda *a: None)
    (tmp_path / "s.py").write_text("", encoding="utf-8")

    def fake(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"status": remote}) if "--status" in cmd else "")
    monkeypatch.setattr(ims.subprocess, "run", fake)
    args = Namespace(execute=True, resume=True, repo_root=repo)
    code = ims._cmd_submit(args, "experiments/serial_x", exp, spec, ["a"])
    assert (code == 0) == resumed and any("--resume" in c for c in calls) == resumed
    assert any("--status" in c for c in calls)


def _cpu_repo(tmp_path: Path, **edit) -> tuple[Path, Path]:
    repo = tmp_path / "crepo"
    exp = repo / "experiments" / "infra_cpu_test_ims_20261217"
    exp.mkdir(parents=True)
    for name in ("run_spec.json", "protocol.md"):
        (exp / name).write_bytes((REPO / "experiments/infra_cpu_test_ims_20261217" / name).read_bytes())
    (repo / "platforms").mkdir()
    (repo / "platforms/cpu_test_job.py").write_bytes((REPO / "platforms/cpu_test_job.py").read_bytes())
    if edit:
        data = json.loads((exp / "run_spec.json").read_text(encoding="utf-8"))
        data.update(edit)
        (exp / "run_spec.json").write_text(json.dumps(data), encoding="utf-8")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True)
    return repo, exp


def _cpu_submit(repo, exp, capsys, cpu_test, execute=False):
    from adapter_core import _ims_layout
    rel = "experiments/infra_cpu_test_ims_20261217"
    args = Namespace(execute=execute, resume=False, repo_root=repo, cpu_test=cpu_test)
    code = ims._cmd_submit(args, rel, exp, _ims_layout(rel, exp), ["cputest-ims-20261217"])
    return code, json.loads(capsys.readouterr().out)


def test_cpu_test_gate_both_directions(tmp_path, capsys):
    repo, exp = _cpu_repo(tmp_path)
    code, out = _cpu_submit(repo, exp, capsys, True)
    assert code == 0 and out["state"] == "DRY_RUN" and Path(out["artifact"]).is_file()
    code, out = _cpu_submit(repo, exp, capsys, False)  # cpu runtime without --cpu-test
    assert code == 1 and out["state"] == "BLOCKED"
    repo2, exp2 = _cpu_repo(tmp_path / "b", cpu_test=False)  # --cpu-test but the spec lacks the marker
    code, out = _cpu_submit(repo2, exp2, capsys, True)
    assert code == 1 and out["state"] == "BLOCKED"


def test_cpu_test_flag_refused_for_gpu_spec(tmp_path, capsys):
    repo = _git_repo(tmp_path)
    exp = repo / "experiments" / RUN_EXP
    args = Namespace(execute=False, resume=False, repo_root=repo, cpu_test=True)
    code = ims._cmd_submit(args, f"experiments/{RUN_EXP}", exp, {"ims": {"kind": "run"}, "arms": [{"arm_id": "a"}]}, ["a"])
    assert code == 1 and json.loads(capsys.readouterr().out)["state"] == "BLOCKED"


def test_retrieve_builds_an_evidence_pack_for_an_ims_only_experiment(tmp_path, monkeypatch):
    from argparse import Namespace
    from molgap import experiment_cli_platform as cli, local_storage
    monkeypatch.setattr(local_storage, "TIER1_LOW_DISK_WARN_GB", 0)  # not a disk test
    exp = tmp_path / "experiments" / "q"
    exp.mkdir(parents=True)
    root = tmp_path / "out"
    (root / "training").mkdir(parents=True)
    (root / "training" / "completion.json").write_text('{"status": "COMPLETE"}', encoding="utf-8")
    monkeypatch.setattr(cli, "_load_validated_spec", lambda *_: ({}, "experiments/q", Path("a.py")))
    monkeypatch.setattr(cli, "_run_adapter", lambda *a, **k: ({"ok": True, "state": "RETRIEVED", "root": str(root), "arms": {"run1": {"files": 2, "bytes": 9}}}, 0))
    args = Namespace(repo_root=tmp_path, experiment="experiments/q", destination=root, execute=True)
    data, code = cli._cmd_retrieve(args)
    assert code == 0 and data["evidence_pack"] == str(root / "evidence_pack.json") and not (exp / "evidence_pack.json").exists()
    pack = json.loads((root / "evidence_pack.json").read_text(encoding="utf-8"))
    assert pack["arms"]["run1"]["state"] == "COMPLETE"


def test_colab_long_job_detached_lifecycle_and_vm_side(tmp_path, monkeypatch, capsys):
    """Colab colab_job.json route with a mocked bridge: overrides, receipts per session, incremental pull, stop, and the real vm_helper on a fake VM folder."""
    import contextlib, io, shutil, time
    spec_mod = importlib.util.spec_from_file_location("colab_adapter_long", REPO / "platforms/colab/adapter.py")
    colab = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(colab)
    repo, store, code = tmp_path / "repo", tmp_path / "inputs/store.bin", tmp_path / "inputs/code.tgz"
    jq = repo / "experiments/job_q"
    store.parent.mkdir()
    store.write_bytes(b"0123456789")
    code.write_bytes(b"code")
    jq.mkdir(parents=True)
    (jq / "experiment.json").write_text(json.dumps({"format": "molgap-scientific-experiment-v1", "arms": [{"arm_id": "member1"}, {"arm_id": "member2"}]}), encoding="utf-8")
    digest = hashlib.sha256(b"0123456789").hexdigest()
    (jq / "colab_job.json").write_text(json.dumps({
        "format": "molgap-colab-job-spec-v1", "entry": "echo {arm} {gpu} {config}", "packages": ["torch_geometric"], "budget_cu": {"per_member_cap": 30},
        "gpu": {"preferred": "A100", "fallback": ["L4"], "forbidden": ["T4"]},
        "members": {"member1": {"config": "m1.json", "session": "s-m1", "remote_root": "/content/runs/m1"}, "member2": {"config": "m2.json", "account": "a"}},
        "inputs_outward": [{"name": "store", "local": str(store), "bytes": 10, "sha256": digest, "remote": "{remote_root}/data/store.bin"}, {"name": "code", "remote": "{remote_root}/code.tgz"}],
        "setup": ["echo setup"], "verify": [{"path": "{remote_root}/data/store.bin", "sha256": digest}], "outputs": ["member1"], "resume_files": ["member1/last_checkpoint.pt"]}), encoding="utf-8")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True)
    (tmp_path / "art").mkdir()
    monkeypatch.setenv("MOLGAP_ARTIFACT_ROOT", str(tmp_path / "art"))
    calls, mode = [], {"stop": True, "probe": None, "leak": False}
    rows = [{"id": "a", "balance": 90.0, "active": [{"name": "x", "accelerator": "T4"}], "error": None},
            {"id": "b", "balance": 20.0, "active": [], "error": None}]

    def fake_bridge(op, body):
        if op == "accounts":
            return {"ok": True, "accounts": rows, "a100_cu_per_hour": 6.77}
        calls.append((op, body))
        if op == "start":
            return {"ok": True, "state": "SUBMITTED", "created": True, "staged": {}, "pid": 7}
        if op == "pull":
            Path(body["staging"], "member1").mkdir()
            Path(body["staging"], "member1", "official_valid_dump.txt" if mode["leak"] else "w.pt").write_bytes(b"abc")
            return {"ok": True, "probe": mode["probe"], "got": ["member1/w.pt"], "skipped": 2, "torn": [], "missing": ["member1"] if mode.get("lose") else []}
        if op == "status":
            return {"ok": True, "active": True, "markers": {}, "marker_errors": ["."], "ccu": {"balance": 1.0, "rate_hourly": 0.0}, "probe": mode["probe"]}
        return {"ok": True, "stopped": mode["stop"]}

    monkeypatch.setattr(colab, "_bridge", fake_bridge)

    def run(*argv):
        rc = colab.main(list(argv))
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert (rc == 0) is data["ok"]
        return rc, data

    job = ["--experiment", "experiments/job_q", "--repo-root", str(repo)]
    sub = [*job, "--arm", "member1", "--input", f"code={code}"]
    rc, data = run("submit", *sub)
    assert data["state"] == "DRY_RUN" and data["gpu"] == "A100" and data["gpus"] == ["A100", "L4"] and data["inputs"]["store"]["sha256"] == digest and data["entry"] == "echo member1 A100 m1.json" and not calls
    assert run("submit", *sub, "--gpu", "T4")[1]["error"].startswith("gpu T4 is not allowed")
    assert run("submit", *job)[1]["error"].startswith("--arm must be one of")  # two members: no guessing
    assert "lacks resume_files" in run("submit", *sub, "--resume-from", str(tmp_path))[1]["error"]  # no checkpoint: never silently start from scratch
    original = json.loads((jq / "colab_job.json").read_text(encoding="utf-8"))
    for bad, why in (({"outputs": []}, "needs outputs"), ({"entry": "python t.py --config <member config> --gpu <A100|L4>"}, "unfilled placeholder"),
                     ({"inputs_outward": [{"name": "code", "local": str(store), "remote": "<remote_root>/x"}]}, "clean POSIX path"),
                     ({"members": {"member1": {"config": "m1.json", "account": "A (571.66 CU)"}}}, "registered id")):
        (jq / "colab_job.json").write_text(json.dumps({**original, **bad}), encoding="utf-8")  # each of these would waste an upload or lose the results
        assert why in run("submit", *sub)[1]["error"]
        if why == "needs outputs":
            assert why in run("retrieve", *job, "--arm", "member1", "--destination", str(tmp_path / "x"), "--execute")[1]["error"]
    subprocess.run(["git", "-C", str(repo), "checkout", "--", "experiments/job_q/colab_job.json"], check=True)  # --execute needs a clean tree
    assert run("submit", *sub, "--execute")[1]["state"] == "NO_CAPACITY" and not calls  # a can pay but is busy; idle b holds under the cap
    rows[0]["active"] = []
    rc, data = run("submit", *sub, "--execute", "--gpu", "L4", "--account", "a", "--session", "s-x", "--entry-args", "--stop-after-pass 25")
    start = calls[-1][1]
    assert data["state"] == "SUBMITTED" and [c[0] for c in calls] == ["start"] and start["accelerator"] == "L4" and start["account"] == "a" and start["session"] == "s-x"
    assert start["entry"] == "echo member1 L4 m1.json --stop-after-pass 25" and start["setup"] == ["echo setup"] and start["resume"] is False and start["remote_root"] == "/content/runs/m1"
    assert {i["name"]: i["remote"] for i in start["inputs"]} == {"store": "/content/runs/m1/data/store.bin", "code": "/content/runs/m1/code.tgz"}
    assert json.loads(Path(data["receipt"]).read_text(encoding="utf-8"))["state"] == "RUNNING" and Path(data["receipt"]).name == "s-x.json"
    rows[0]["active"] = [{"name": "s-x", "accelerator": "L4"}]
    run("submit", *sub, "--execute", "--resume", "--session", "s-x")  # the next segment goes to the runtime that exists, on its card
    assert calls[-1][1]["account"] == "a" and calls[-1][1]["reuse"] is True and calls[-1][1]["accelerator"] == "L4"
    rows[0]["active"] = []
    run("submit", *job, "--arm", "member2", "--execute", "--input", f"code={code}")  # the other member: own session, account named in the job file
    assert calls[-1][1]["session"] == "molgap-job_q-member2" and calls[-1][1]["account"] == "a" and (tmp_path / "art/colab_receipts/molgap-job_q-member2.json").is_file()
    mode["probe"] = {"names": [], "running": True, "exit_code": None, "log_tail": "pass 3"}
    assert run("status", *job, "--arm", "member1", "--session", "s-x", "--remote")[1]["state"] == "RUNNING" and calls[-1][1]["dirs"] == ["", "member1"]
    mode["probe"] = {"names": ["PAUSED.json"], "running": False, "exit_code": 2}
    assert run("status", *job, "--arm", "member1", "--session", "s-x", "--remote")[1]["state"] == "PAUSED"
    dest = tmp_path / "pull"
    pull = ["retrieve", *job, "--arm", "member1", "--session", "s-x", "--destination", str(dest), "--execute"]
    for _ in range(2):  # a reused destination is fine; a paused job keeps its runtime with or without --keep-running
        data = run(*pull, "--keep-running")[1]
        assert data["state"] == "RETRIEVED" and (dest / "member1/w.pt").read_bytes() == b"abc" and "stop" not in [c[0] for c in calls]
    assert run(*pull)[1]["job_state"] == "PAUSED" and "stop" not in [c[0] for c in calls]
    assert calls[-1][1]["rels"][:3] == ["member1", ".job/job.log", ".job/exit_code"] and "member1/completion.json" in calls[-1][1]["rels"]
    mode["leak"] = True
    assert run(*pull)[0] == 1 and not (dest / "member1/official_valid_dump.txt").exists()
    mode["leak"] = False
    mode["probe"] = {"names": ["completion.json"], "running": False, "exit_code": 0}
    mode["lose"] = True  # declared outputs missing on a COMPLETE job: blocked, and the VM (the only copy) is not stopped
    rc, data = run(*pull)
    assert rc == 1 and data["state"] == "BLOCKED" and calls[-1][0] == "pull"
    mode["lose"] = False
    state = lambda names, rc: colab._job_state({"names": names, "exit_code": rc, "running": False})
    assert state(["completion.json"], 2) == "PAUSED" and state(["completion.json", "PAUSED.json"], 0) == "PAUSED" and state(["completion.json"], 3) == "FAILED" and state(["completion.json"], 0) == "COMPLETE"
    assert run(*pull)[1]["job_state"] == "COMPLETE" and calls[-1][0] == "stop" and calls[-1][1]["session"] == "s-x" and calls[-1][1]["account"] == "a"
    mode["probe"] = {"names": [], "running": False, "exit_code": 3}  # a dead job is pulled and stopped too
    assert run(*pull)[1]["job_state"] == "FAILED" and calls[-1][0] == "stop"
    n = len(calls)
    assert run("stop", *job, "--arm", "member1", "--session", "s-x")[1]["state"] == "DRY_RUN" and len(calls) == n
    assert run("stop", *job, "--arm", "member1", "--session", "s-x", "--execute")[1]["state"] == "STOPPED" and calls[-1][1]["session"] == "s-x"
    assert colab._job_state({"alive_age": 700}) == "FAILED" and colab._job_state({"launched": False}) == "FAILED" and colab._job_state({"alive_age": 200}) == "UNKNOWN"

    # --- VM side with a fake engine: the real vm_helper runs against a folder standing in for /content ---
    vm = tmp_path / "vm"
    monkeypatch.setattr(colab, "PART", 4)

    class Engine:
        def __init__(self):
            self.log, self.sessions, self.broken = [], set(), ""
        def sync_sessions(self, account=""):
            return {n: 1 for n in self.sessions}, []
        def create_runtime(self, **kw):
            self.log.append(("create", kw["accelerator"]))
            self.sessions.add(kw["name"])
            if self.broken == "create":
                self.sessions.discard(kw["name"])
                raise RuntimeError("Service Unavailable")
            if kw["name"] == "s3":
                raise RuntimeError("bootstrap broke after the VM was assigned")
        def upload_file(self, local, remote, **kw):
            if self.broken == "upload":
                raise RuntimeError("503 Connection was lost")
            self.log.append(("code", remote))
        def upload_bytes(self, name, data, remote_dir="", **kw):
            self.log.append(("part", name))
            (vm / remote_dir.lstrip("/")).mkdir(parents=True, exist_ok=True)
            (vm / remote_dir.lstrip("/") / name).write_bytes(data)
        def run_shell(self, cmd, **kw):
            self.log.append(("sh", cmd))
            return {"ok": True}
        def run_code(self, code, **kw):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(code.replace("/content/", vm.as_posix() + "/content/"), {})
            return {"ok": True, "stdout": out.getvalue()}
        def download_file(self, remote, local_path="", **kw):
            self.log.append(("get", remote))
            shutil.copyfile(vm / remote.lstrip("/"), local_path)
        def stop_runtime(self, name, account=""):
            self.log.append(("stop", name))
            self.sessions.discard(name)

    eng, rroot = Engine(), "/content/runs/m1"
    pl = {"session": "s1", "account": "a", "remote_root": rroot, "accelerator": "A100", "high_mem": False, "packages": [], "auto_stop": True, "resume": False, "reuse": False, "fails": 0, "timeout": 60,
          "local_dir": str(tmp_path), "exp_rel": "experiments/job_q", "setup": ["echo setup"], "entry": "echo hi from vm",
          "inputs": [{"name": "store", "local": str(store), "remote": f"{rroot}/data/store.bin", "sha256": digest}],
          "verify": [{"path": f"{rroot}/data/store.bin", "sha256": digest}]}
    done = lambda: next((time.sleep(0.1) for _ in range(150) if not (vm / "content/runs/m1/.job/exit_code").exists()), None)
    out = colab._start(eng, pl)
    assert out["ok"] and out["created"] and out["staged"] == {"store": "sent"} and [c for c in eng.log if c[0] == "part"] == [("part", "00000"), ("part", "00001"), ("part", "00002")]
    assert (vm / "content/runs/m1/data/store.bin").read_bytes() == b"0123456789" and not (vm / "content/runs/m1/data/store.bin.parts").exists() and ("stop", "s1") not in eng.log
    done()
    assert (vm / "content/runs/m1/.job/exit_code").read_text() == "0" and "hi from vm" in (vm / "content/runs/m1/.job/job.log").read_text()
    out = colab._start(eng, pl)  # same session again: refused, and nothing is stopped
    assert out["state"] == "RECONCILE" and "already exists" in out["error"] and not out["stopped"]
    assert colab._start(eng, {**pl, "reuse": True})["state"] == "RECONCILE"  # a kept runtime whose job ran is never relaunched
    eng.log.clear()
    (vm / "content/runs/m1/completion.json").write_text("{}")  # left by the finished segment
    out = colab._start(eng, {**pl, "resume": True, "reuse": True})  # next segment on the same VM: inputs are already there, nothing is re-sent
    assert out["ok"] and not out["created"] and out["staged"] == {"store": "present"} and not [c for c in eng.log if c[0] == "part"]
    done()
    assert not (vm / "content/runs/m1/completion.json").exists()
    bad = {**pl, "session": "s2", "inputs": [{**pl["inputs"][0], "sha256": "0" * 64}]}
    out = colab._start(eng, bad)  # corrupt upload: the VM is kept for the next try ...
    assert out["state"] == "FAILED" and "sha256 mismatch" in out["error"] and out["kept"] and ("stop", "s2") not in eng.log
    out = colab._start(eng, {**bad, "reuse": True, "resume": True, "fails": 2})  # ... and stopped at the 3rd failure in a row
    assert out["stopped"] and not out["kept"] and ("stop", "s2") in eng.log
    out = colab._start(eng, {**pl, "session": "s3"})  # create_runtime raised after assigning: the VM exists, so it is kept
    assert out["state"] == "FAILED" and out["kept"]
    eng.broken = "create"
    assert colab._start(eng, {**pl, "session": "s4"})["state"] == "NO_CAPACITY"
    eng.broken = "upload"  # the same words after the runtime exists are a lost link, not a refusal
    assert colab._start(eng, {**pl, "session": "s3", "reuse": True, "resume": True})["state"] == "FAILED"
    eng.broken = ""
    ckpt = vm / "content/runs/m1/member1/last_checkpoint.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"checkpoint!")
    ask = {**pl, "dirs": ["", "member1"], "rels": ["member1", ".job/job.log", ".job/exit_code", "member1/completion.json"], "dest": str(tmp_path / "d"), "staging": str(tmp_path / "stg")}
    out = colab._pull(eng, ask)
    assert sorted(out["got"]) == [".job/exit_code", ".job/job.log", "member1/last_checkpoint.pt"] and out["probe"]["exit_code"] == 0 and not out["probe"]["running"] and out["torn"] == []
    assert (tmp_path / "stg/member1/last_checkpoint.pt").read_bytes() == b"checkpoint!"
    shutil.copytree(tmp_path / "stg", tmp_path / "d")
    out = colab._pull(eng, ask)  # incremental: everything unchanged by sha256 is skipped
    assert out["got"] == [] and out["skipped"] == 3
    ckpt.write_bytes(b"checkpoint2")
    assert colab._pull(eng, ask)["got"] == ["member1/last_checkpoint.pt"]
    assert colab._pull(eng, {**ask, "outputs": ["member1", "gone"]})["missing"] == ["gone"]
    # a remote path that climbs out of the staging folder is refused; pulled files merge only into a destination without junctions
    monkeypatch.setattr(colab, "_vm", lambda e, p, fn, **kw: [{"rel": "../x", "bytes": 1, "sha": "0"}] if fn == "manifest" else {})
    assert colab._pull(eng, ask)["ok"] is False
    stg = tmp_path / "m_stg"
    (stg / "a").mkdir(parents=True)
    (stg / "a/f").write_bytes(b"1")
    assert colab._merge_tree(stg, tmp_path / "m_dest", ["a/f"]) and (tmp_path / "m_dest/a/f").read_bytes() == b"1"
    assert not colab._merge_tree(stg, tmp_path / "m_dest", ["../f"]) and not colab._merge_tree(stg, tmp_path / "m_dest", ["C:/f"])
    monkeypatch.setattr(colab, "_no_reparse_between", lambda root, target: False)  # a junction anywhere on the way
    assert not colab._merge_tree(stg, tmp_path / "m_dest", ["a/f"])
