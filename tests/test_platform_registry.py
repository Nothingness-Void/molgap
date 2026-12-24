"""Platforms register from their own directory; routing belongs to descriptors."""
import importlib.util, json, os, re, shutil, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from molgap import platform_registry as reg  # noqa: E402

_REMOTE = [n for n, d in reg.all_platforms().items() if not d.get("local_gpu")] + ["scnet"]  # scnet is retired
_NAME = re.compile(rf"\b({'|'.join(_REMOTE)})\b", re.I)

def test_shared_src_has_no_platform_names():
    found = []
    for path in (ROOT / "src/molgap").rglob("*.py"):
        if "archive" in path.parts or path.name.startswith("local_"):
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if path.name == "platform_registry.py":
                line = line.removeprefix('PLAN_KEY = "kaggle"')
            # These immutable identifiers label existing data irrespective of the execution platform.
            line = line.replace('"molgap-pcqm4mv2-kaggle-fixed-subset-v1"', '').replace('"ogb-train-500k-scnet-v1"', '')
            line = line.replace('"molgap-ims-family-recipe-run-v1"', '')
            if _NAME.search(line):
                found.append((path.name, i, line.strip()))
    assert not found


def test_descriptors_are_consistent():
    plats = reg.all_platforms()
    assert set(plats) == {p.parent.name for p in (ROOT / "platforms").glob("*/platform.json")}
    if marked := [n for n, d in plats.items() if d.get("default")]:
        assert [reg.default_platform()["name"]] == marked
    for name, d in plats.items():
        assert (ROOT / "platforms" / name).is_dir() and d["name"] == name
        for key in ("worker_source_files", "host_only_files", "test_support_files"):
            assert all((ROOT / f).is_file() for f in d.get(key, ())), (name, key)
    assert not reg.flag("nope", "local_gpu") and reg.flag("local", "local_gpu") == ("local" in plats)
    with pytest.raises(ValueError):
        reg.backend("scnet")


def test_fake_platform_listed_and_dry_run(tmp_path):
    repo = tmp_path / "repo"
    (repo / "platforms/fakeplat").mkdir(parents=True)
    shutil.copy(ROOT / "platforms/adapter_core.py", repo / "platforms/adapter_core.py")
    (repo / "platforms/fakeplat/platform.json").write_text('{"name":"fakeplat"}', encoding="utf-8")
    (repo / "platforms/fakeplat/adapter.py").write_text('''"""fake"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_core import _emit, run_adapter
def _submit(a, rel, d, spec, ids):
    return _emit({"ok": True, "state": "DRY_RUN", "job": None, "arms": ids, "receipt": None, "next": ""}, 0)
def _status(a, rel, d, spec, ids):
    return _emit({"ok": True, "state": "UNKNOWN", "arms": {i: {"state": "UNKNOWN", "marker": None, "reason": None} for i in ids}, "next": ""}, 0)
def _retrieve(a, rel, d, spec, ids):
    return _emit({"ok": True, "state": "DRY_RUN", "root": str(a.destination), "arms": {}, "next": ""}, 0)
if __name__ == "__main__":
    raise SystemExit(run_adapter(__doc__, _submit, _status, _retrieve))
''', encoding="utf-8")
    exp = repo / "experiments/q_fake"
    exp.mkdir(parents=True)
    (exp / "experiment.json").write_text(json.dumps({"format": "x", "profile": {"platform": "fakeplat", "hardware": "cpu"}, "arms": [{"arm_id": "a1"}]}), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    run = lambda *a: subprocess.run([sys.executable, "-m", "molgap.experiment_cli", a[0], "--repo-root", str(repo), *a[1:]], capture_output=True, text=True, env=env, cwd=repo)  # noqa: E731
    who = run("whoami")
    adapters = json.loads(who.stdout.strip().splitlines()[-1])["adapters"]
    assert "fakeplat" in adapters and "scnet" not in adapters, who.stdout + who.stderr
    sub = run("submit", "--experiment", "experiments/q_fake")
    assert json.loads(sub.stdout.strip().splitlines()[-1])["state"] == "DRY_RUN", sub.stdout + sub.stderr


FAKE = """import json, sys
from pathlib import Path
here, verb, argv = Path(__file__).parent, sys.argv[1], sys.argv[2:]
script = json.loads((here / "script.json").read_text())
if verb == "submit" and "--execute" not in argv:
    raise SystemExit(print(json.dumps({"state": "DRY_RUN", "gpus": ["L4", "T4"], "cap": script["cap"], "worst": 1})))
gone = verb == "status" and script.get("gone")
reply = "LOST" if gone else script[verb].pop(0) if len(script[verb]) > 1 else script[verb][0]
if verb == "stop":
    script["gone"] = reply == "STOPPED"
if verb == "submit":
    script["gone"] = False
(here / "script.json").write_text(json.dumps(script))
with open(here / "calls.txt", "a") as log:
    log.write(" ".join([verb, *argv]) + chr(10))
out = {"state": reply}
if verb == "retrieve":
    out = {"state": "BLOCKED" if reply == "BLOCKED" else "RETRIEVED", "torn": ["ck"] if reply == "torn" else []}
    if reply.startswith("ck"):
        dest = Path(argv[argv.index("--destination") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "ck").write_text(reply)
print(json.dumps(out))
"""


def _watched(tmp_path, monkeypatch, capsys, script, **watch_keys):
    """A fake platform whose replies are scripted; returns run(), the adapter calls made so far and wait()."""
    spec = importlib.util.spec_from_file_location("molgap_watch", ROOT / "platforms/watch.py")
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    plat, exp = tmp_path / "platforms/fake", tmp_path / "experiments/q"
    plat.mkdir(parents=True), exp.mkdir(parents=True)
    cfg = {"poll_s": 0, "has_stop": True, "arm_flag": True, "resume": "pulled", "job_file": "job.json", "cap_key": "cu_cap",
           "rates": {"L4": 3.0, "T4": 1.9}, "waiting_s": 0, **watch_keys}
    (plat / "platform.json").write_text(json.dumps({"name": "fake", "watch": cfg}))
    (plat / "adapter.py").write_text(FAKE)
    replies = {"cap": 100, "submit": ["SUBMITTED"], "status": ["COMPLETE"], "retrieve": ["ck1"], "stop": ["STOPPED"], **script}
    (plat / "script.json").write_text(json.dumps(replies))
    (exp / "experiment.json").write_text(json.dumps({"profile": {"platform": "fake"}}))
    (exp / "job.json").write_text(json.dumps({"resume_files": ["ck"], "members": {"a": {"cu_cap": replies["cap"]} if replies["cap"] else {}}}))
    monkeypatch.setenv("MOLGAP_ARTIFACT_ROOT", str(tmp_path / "art"))

    def run():
        code = watch.main(["run", "--experiment", "experiments/q", "--repo-root", str(tmp_path), "--arm", "a", "--execute"])
        state = json.loads((tmp_path / "art/watch/q.a.json").read_text())
        return code, state, [a["kind"] for a in state["alerts"]]

    calls = lambda verb: [c for c in (plat / "calls.txt").read_text().splitlines() if c.startswith(verb)]  # noqa: E731
    wait = lambda: (capsys.readouterr(), watch.main(["wait", "--since", "0"]), json.loads(capsys.readouterr().out))[2]  # noqa: E731
    return run, calls, wait, plat


def test_watch_waits_resumes_and_finishes_once(tmp_path, monkeypatch, capsys):
    run, calls, wait, _ = _watched(tmp_path, monkeypatch, capsys, {
        "submit": ["NO_CAPACITY", "FAILED", "SUBMITTED"],
        "status": ["LOST", "LOST", "LOST", "PAUSED", "FAILED", "FAILED", "COMPLETE"],
        "retrieve": ["ck1", "ck2", "torn", "torn", "ck3"], "stop": ["STOPPED", "STOPPED", "RECONCILE", "STOPPED"]})
    code, state, alerts = run()
    assert (code, state["state"], state["done"]) == (0, "COMPLETE", True), alerts
    assert alerts == ["waiting_capacity", "failed", "pull_failed", "stop_failed", "complete"]
    sent = calls("submit")
    assert [c.split("--gpu ")[1].split()[0] for c in sent] == ["L4"] + ["T4"] * 5
    assert ["--resume-from" in c for c in sent] == [False] * 4 + [True] * 2  # LOST before any pull: from scratch
    order = [c.split()[0] for c in (tmp_path / "platforms/fake/calls.txt").read_text().splitlines() if c.split()[0] in ("retrieve", "stop")]
    assert order[-5:] == ["retrieve", "retrieve", "retrieve", "stop", "stop"]  # a torn pull never stops the runtime
    assert run()[0] == 0 and len(calls("submit")) == len(sent) and wait()["finished"][0]["state"] == "COMPLETE"


def test_watch_never_resubmits_an_unconfirmed_job(tmp_path, monkeypatch, capsys):
    run, calls, wait, plat = _watched(tmp_path, monkeypatch, capsys, {"status": ["LOST", "LOST", "LOST", "LOST", "RUNNING", "COMPLETE"]})
    (tmp_path / "art/watch").mkdir(parents=True)  # a watcher killed in the middle of its submit call
    (tmp_path / "art/watch/q.a.json").write_text(json.dumps({"experiment": "q", "arm": "a", "state": "SUBMITTING", "live": True,
                                                             "uncertain": True, "done": False, "alerts": [], "updated": 0, "pid": 0}))
    assert wait()["watcher_dead"] == ["q.a"]
    code, _, alerts = run()
    assert code == 0 and alerts == ["reconcile", "complete"] and not calls("submit")


def test_watch_stops_at_its_limits(tmp_path, monkeypatch, capsys):
    run, calls, _, _ = _watched(tmp_path / "nocap", monkeypatch, capsys, {"cap": None})
    with pytest.raises(SystemExit):
        run()
    run, calls, _, _ = _watched(tmp_path / "cap", monkeypatch, capsys, {"status": ["RUNNING"]}, rates={"L4": 1e12, "T4": 1e12})
    code, state, alerts = run()
    assert (code, state["state"], alerts) == (1, "GAVE_UP", ["gave_up"]) and len(calls("stop")) == 1 and len(calls("submit")) == 1
    # a runtime at its wall goes on in a new one from the checkpoint; the same checkpoint twice ends the arm
    run, calls, _, _ = _watched(tmp_path / "wall", monkeypatch, capsys, {"status": ["LOST"], "retrieve": ["torn", "ck1", "ck1"]}, wall_h=1e-9)
    assert run()[1]["state"] == "GAVE_UP" and len(calls("stop")) == 2
    assert ["--resume-from" in c for c in calls("submit")] == [False, True]
    run, calls, _, _ = _watched(tmp_path / "kept", monkeypatch, capsys, {"submit": ["FAILED"]})
    assert run()[1]["state"] == "GAVE_UP" and len(calls("submit")) == 4 and len(calls("stop")) == 1  # a kept runtime is stopped
    # no stop verb, no rates: a blocked pull of a failed job does not block the one retry; the unit cap bounds launches
    run, calls, _, _ = _watched(tmp_path / "paid", monkeypatch, capsys, {"cap": 2, "status": ["FAILED"], "retrieve": ["BLOCKED"]},
                                has_stop=False, resume="flag", rates={}, job_file=None)
    code, state, _ = run()
    assert (code, state["state"], state["cu_used"]) == (1, "GAVE_UP", 2)
    assert ["--resume" in c for c in calls("submit")] == [False, True] and not calls("stop")
