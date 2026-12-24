"""platforms/colab/adapter.py and resource_monitor.py with a fake plugin bridge."""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_colab_adapter_never_doubles_a_runtime_and_reports_capacity_and_loss(tmp_path: Path, monkeypatch, capsys):
    spec_mod = importlib.util.spec_from_file_location("colab_adapter", REPO_ROOT / "platforms/colab/adapter.py")
    colab = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(colab)
    repo, art = tmp_path / "repo", tmp_path / "art"
    exp = repo / "experiments/q"
    for d in (exp, repo / "src", art / "watch/pull/q.one/one"):
        d.mkdir(parents=True)
    (repo / "src/m.py").write_text("V = 1", encoding="utf-8")
    (exp / "experiment.json").write_text(json.dumps({"format": "molgap-scientific-experiment-v1", "arms": [{"arm_id": "one"}, {"arm_id": "two"}]}), encoding="utf-8")
    commit = lambda: [subprocess.run(["git", "-C", str(repo), *c], check=True) for c in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"])]
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    commit()
    monkeypatch.setenv("MOLGAP_ARTIFACT_ROOT", str(art))
    starts, reply = [], {"start": {"ok": True, "state": "SUBMITTED"}, "status": {"ok": True, "active": False, "unnamed": 0}}
    rows = [{"id": "c@x", "label": "C", "balance": None, "active": [], "error": "token expired"}]
    monkeypatch.setattr(colab, "_bridge", lambda op, body: {"ok": True, "accounts": rows} if op == "accounts" else (starts.append(body) if op == "start" else None) or reply[op])

    def run(verb, arm, *more):
        colab.main([verb, "--experiment", "experiments/q", "--repo-root", str(repo), "--arm", arm, *more])
        return json.loads(capsys.readouterr().out)

    for verb, more in (("submit", ["--execute"]), ("stop", []), ("status", ["--remote"]), ("retrieve", ["--destination", str(tmp_path / "d"), "--execute"])):
        assert run(verb, "one", *more)["error"].startswith("no experiments/q/colab_job.json")
    job = {"format": "molgap-colab-job-spec-v1", "entry": "echo {arm}", "code": ["src"], "gpu": {"preferred": "L4"}, "outputs": ["{arm}"],
           "members": {"one": {"session": "s1", "cu_cap": 30}, "two": {"session": "s2", "accounts": ["C"], "from_members": {"teacher/": ["one", "one/w.pt"]}}}}
    (exp / "colab_job.json").write_text(json.dumps(job), encoding="utf-8")
    commit()
    assert run("status", "one", "--remote")["state"] == "UNKNOWN"  # no receipt, no account: never LOST
    assert run("submit", "one", "--execute")["state"] == "NO_CAPACITY" and not starts  # unreadable accounts are retried, not BLOCKED
    rows[:] = [{"id": "a@x", "label": "A", "balance": 90.0, "active": [{"name": "other", "accelerator": "T4"}], "error": None},
               {"id": "b@x", "label": "B", "balance": 20.0, "active": [], "error": None}, {"id": "c@x", "label": "C", "balance": 80.0, "active": [], "error": None}]
    assert run("submit", "one", "--execute")["account"] == "c@x"  # never the busy a, never b under the cap
    receipt = lambda: json.loads((art / "colab_receipts/s1.json").read_text(encoding="utf-8"))
    first = receipt()["commit"]
    assert starts[-1]["inputs"][-1]["name"] == "code_bundle_git" and starts[-1]["unpack"] == [starts[-1]["inputs"][-1]["remote"]]
    rows[2]["active"] = [{"name": "s1", "accelerator": "L4"}]
    assert run("submit", "one", "--execute")["state"] == "RECONCILE" and len(starts) == 1
    rows[2].update(active=[], error="timeout")  # the account that may still hold s1 cannot be asked: nothing is created elsewhere
    assert run("submit", "one", "--execute")["state"] == "NO_CAPACITY" and len(starts) == 1
    assert run("status", "one", "--remote")["state"] == "LOST"
    reply["status"] = {"ok": True, "active": False, "unnamed": 1}
    assert run("status", "one", "--remote")["state"] == "UNKNOWN"
    rows[2]["error"] = None
    reply["start"] = {"ok": False, "state": "FAILED", "kept": True, "error": "Connection was lost."}
    data = run("submit", "one", "--execute")
    assert data["state"] == "FAILED" and "STILL BILLING" in data["next"] and (receipt()["state"], receipt()["fails"]) == ("KEPT", 1)
    (repo / "src/m.py").write_text("V = 2", encoding="utf-8")
    commit()
    rows[2].update(balance=1.0, active=[{"name": "s1", "accelerator": "L4"}])
    reply["start"] = {"ok": False, "state": "NO_CAPACITY"}
    run("submit", "one", "--execute")  # the retry reuses the kept runtime, whatever it has left, with the first commit's code
    assert starts[-1]["reuse"] is True and starts[-1]["account"] == "c@x" and receipt()["commit"] == first
    assert "not COMPLETE" in run("submit", "two", "--execute")["error"]
    (art / "watch/pull/q.one/one/w.pt").write_bytes(b"w")
    (art / "watch/q.one.json").write_text(json.dumps({"done": True, "state": "COMPLETE"}), encoding="utf-8")
    rows[2].update(balance=80.0, active=[])
    assert run("submit", "two", "--execute")["account"] == "c@x"
    assert starts[-1]["inputs"][0]["remote"] == "/content/molgap_runs/q/two/extras/teacher/w.pt"
    (exp / "colab_job.json").write_text(json.dumps({**job, "code": ["data/shard_0066"]}), encoding="utf-8")
    commit()
    assert "unprotected" in run("submit", "one", "--execute")["error"]
    (exp / "colab_job.json").write_text(json.dumps({**job, "entry": "python train.py --train-rows 3378606"}), encoding="utf-8")
    commit()
    assert "tail holdout" in run("submit", "one", "--execute")["error"]


def test_colab_plugin_lookup_decodes_git_path_as_utf8(monkeypatch):
    seen = {}
    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, stdout="D:/文档/molgap/.git\n")
    with monkeypatch.context() as m:  # a worktree: the plugin is not beside the adapter, so git names the main checkout
        m.setattr(Path, "is_dir", lambda self: False)
        m.setattr(subprocess, "run", fake_run)
        spec_mod = importlib.util.spec_from_file_location("colab_adapter_utf8", REPO_ROOT / "platforms/colab/adapter.py")
        colab = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(colab)
    assert seen["encoding"] == "utf-8" and colab.PLUGIN_SERVER == Path("D:/文档/molgap") / colab.PLUGIN_REL


def test_colab_monitor_reports_accounts_and_quota_hours(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monitor = importlib.import_module("platforms.colab.resource_monitor")
    facts = json.loads((REPO_ROOT / "platforms/colab/platform.json").read_text(encoding="utf-8"))["resources"]
    assert (facts["gpus"], facts["vram_gb"], facts["wall_cap_h"], facts["monitor"], facts["quota"]) == (1, 80, None, True, True) and "opt_in" not in facts
    alert = lambda rule, target, detail: (rule, target, str(detail))
    rows = [{"id": "a", "balance": 90.0, "rate_hourly": 5.3, "gpus": ["T4"], "error": None, "active": [{"name": "r1", "accelerator": "A100"}]},
            {"id": "b", "balance": 6.77, "rate_hourly": 0.0, "gpus": [], "error": None, "active": []},
            {"id": "c", "balance": None, "rate_hourly": None, "gpus": [], "error": "token expired", "active": []}]
    reply = {"ok": True, "accounts": rows, "a100_cu_per_hour": 6.77}
    monkeypatch.setattr(monitor.adapter, "_bridge", lambda op, body: reply)
    monkeypatch.setattr(monitor, "ART", REPO_ROOT / "no-watch-states")
    alerts, state = monitor.collect(alert)
    assert [a[:2] for a in alerts] == [("quota_unreadable", "c"), ("colab_runtime_active", "a")] and "r1 (A100)" in alerts[1][2]
    assert state["balance_cu"] == 96.77 and state["active_instances"] == 1 and "token" not in json.dumps(state).lower().replace("token expired", "")
    assert monitor.quota_hours() == pytest.approx(1.0)  # the idle account b, at the dearer A100 rate
    rows[:] = [{**rows[1], "balance": 3.0}]
    assert [a[0] for a in monitor.collect(alert)[0]] == ["low_balance"]
    reply.update(ok=False, error="uv missing")
    with pytest.raises(RuntimeError, match="uv missing"):  # the registry turns this into a source_error alert
        monitor.collect(alert)
    with pytest.raises(RuntimeError):
        monitor.quota_hours()


def test_colab_long_job_detached_lifecycle_and_vm_side(tmp_path, monkeypatch, capsys):
    """Colab colab_job.json route with a mocked bridge: overrides, receipts per session, incremental pull, stop, and the real vm_helper on a fake VM folder."""
    import contextlib, io, shutil, time
    spec_mod = importlib.util.spec_from_file_location("colab_adapter_long", REPO_ROOT / "platforms/colab/adapter.py")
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
