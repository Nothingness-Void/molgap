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
    rel = "experiments/infra_cpu_test_ims_20261217"
    args = Namespace(execute=execute, resume=False, repo_root=repo, cpu_test=cpu_test)
    code = ims._cmd_submit(args, rel, exp, ims._ims_layout(rel, exp), ["cputest-ims-20261217"])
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
