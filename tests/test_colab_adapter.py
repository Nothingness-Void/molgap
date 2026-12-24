"""platforms/colab/adapter.py and resource_monitor.py with a fake plugin bridge."""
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
