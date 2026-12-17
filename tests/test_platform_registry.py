"""Platforms register from their own directory; routing belongs to descriptors."""
import json, os, re, shutil, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from molgap import platform_registry as reg  # noqa: E402

_NAME = re.compile(r"\b(kaggle|colab|ims|scnet)\b", re.I)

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
    if "kaggle" in plats:
        assert reg.default_platform()["name"] == "kaggle" and sum(bool(d.get("default")) for d in plats.values()) == 1
    for name, d in plats.items():
        assert (ROOT / "platforms" / name).is_dir() and d["name"] == name
        for key in ("worker_source_files", "host_only_files", "test_support_files"):
            assert all((ROOT / f).is_file() for f in d.get(key, ())), (name, key)
    assert not reg.flag("nope", "local_gpu") and reg.flag("local", "local_gpu")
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
