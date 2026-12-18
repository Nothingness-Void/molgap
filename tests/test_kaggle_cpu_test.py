"""Kaggle CPU route test: request body, the cpu_test gate in both directions, read-back, and a resume that asks Kaggle."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "platforms/kaggle"), str(REPO / "src")]
import adapter  # noqa: E402
import pair  # noqa: E402
from molgap import kaggle_accelerator_push as kap  # noqa: E402
from molgap import kaggle_unified as ku  # noqa: E402

CPU_PAIR, CPU_SINGLE, REAL = "infra_cpu_test_pair_20261217", "infra_cpu_test_single_20261217", "pcqm_gptrans_bondlocal_pairnorm_100k"


def _cli(repo: Path, experiment: str, *flags: str) -> dict:
    proc = subprocess.run([sys.executable, str(REPO / "platforms/kaggle/adapter.py"), "submit", "--experiment", f"experiments/{experiment}",
                           "--repo-root", str(repo), *flags], capture_output=True, text=True, encoding="utf-8", check=False)
    return json.loads(proc.stdout)


def _copy(tmp_path: Path, experiment: str) -> Path:
    shutil.copytree(REPO / "experiments" / experiment, tmp_path / "experiments" / experiment)
    return tmp_path


def test_cpu_request_has_no_gpu_and_no_machine_shape(tmp_path, monkeypatch):
    (tmp_path / "s.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "kernel-metadata.json").write_text(json.dumps({"id": "o/k", "title": "t", "code_file": "s.py", "language": "python", "kernel_type": "script",
                                                               "is_private": True, "enable_gpu": False}), encoding="utf-8")
    cred, sent = tmp_path / "k.json", {}
    cred.write_text(json.dumps({"username": "o", "key": "x"}), encoding="utf-8")
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"ref": "o/k", "versionNumber": 1})
    monkeypatch.setattr(kap.requests, "post", lambda url, **kw: sent.update(kw["json"]) or response)
    kap.push_kernel_with_accelerator(package_dir=tmp_path, credential_path=cred, accelerator="cpu")
    assert sent["enableGpu"] is False and "machineShape" not in sent and sent["isPrivate"] is True


def test_cpu_pair_stage_has_short_defaults_and_pair_file_forwards_timing(tmp_path):
    pair_file = REPO / "experiments" / CPU_PAIR / "pair.json"
    _, manifest, _ = pair.load(Namespace(pair=pair_file, repo_root=REPO))
    assert (manifest["slack_seconds"], manifest["startup_seconds"]) == (60, 60)
    receipt = ku.stage_dual_t4_bundle(manifest, tmp_path / "a", repo_root=REPO, allow_dirty=True, check_imports=False, cpu=True)
    meta = json.loads((tmp_path / "a/kernel/kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is False and receipt["accelerator"] == "cpu" and receipt["idle_gpu"] is False
    for key in ("slack_seconds", "startup_seconds"):
        del manifest[key]
    ku.stage_dual_t4_bundle({**manifest, "arms": manifest["arms"][:1]}, tmp_path / "b", repo_root=REPO, allow_dirty=True, check_imports=False, cpu=True)
    assert "'slack_seconds': 120.0" in (tmp_path / "b/kernel/kernel.py").read_text(encoding="utf-8") and "'startup_seconds': 60.0" in (tmp_path / "b/kernel/kernel.py").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="needs exactly 2 arms"):
        ku.stage_dual_t4_bundle({**manifest, "arms": manifest["arms"][:1]}, tmp_path / "c", repo_root=REPO, allow_dirty=True, check_imports=False)


@pytest.mark.parametrize("enable_gpu, private, expected", [(False, True, "SUBMITTED"), (True, True, "PUSH_NEEDS_RECONCILIATION"), (False, False, "PUSH_NEEDS_RECONCILIATION")])
def test_cpu_push_is_read_back_and_a_wrong_setting_needs_reconciliation(tmp_path, monkeypatch, enable_gpu, private, expected):
    import molgap.common.kaggle as common
    pair_file = REPO / "experiments" / CPU_SINGLE / "pair.json"
    _, manifest, _ = pair.load(Namespace(pair=pair_file, repo_root=REPO))
    ku.stage_dual_t4_bundle(manifest, tmp_path / "s", repo_root=REPO, allow_dirty=True, check_imports=False, cpu=True)
    (tmp_path / "s/build_receipt.json").write_text(json.dumps({**json.loads((tmp_path / "s/build_receipt.json").read_text(encoding="utf-8")),
                                                               "clean_check": {"status": "PASSED"}}), encoding="utf-8")
    cred, pushed, quota = tmp_path / "k.json", [], []
    cred.write_text(json.dumps({"username": "nothingnessvoid", "key": "x"}), encoding="utf-8")
    meta = SimpleNamespace(enable_gpu=enable_gpu, machine_shape=None, is_private=private, current_version_number=1)
    monkeypatch.setattr(common, "kernel_source", lambda _a, _r: SimpleNamespace(metadata=meta) if pushed else None)
    monkeypatch.setattr(ku.time, "sleep", lambda _s: None)
    monkeypatch.setattr(common, "_quota", lambda *_: quota.append(1))
    push = lambda **kw: pushed.append(kw["accelerator"]) or {"status": "submitted", "version_number": 1, "kernel": "nothingnessvoid/x", "requested_kernel": "x"}  # noqa: E731
    result, code = ku.submit_dual_t4_bundle(tmp_path / "s", credentials=cred, execute=True, _api_for=lambda _o: None, _push=push)
    assert pushed == ["cpu"] and quota == [] and result["status"] == expected
    assert result["push"]["kernel_settings"] == {"enable_gpu": enable_gpu, "machine_shape": None, "is_private": private, "version": 1}
    assert result["push"]["settings_ok"] is (expected == "SUBMITTED") and (code == 0) is (expected == "SUBMITTED")
    assert json.loads((tmp_path / "s/push_receipt.json").read_text(encoding="utf-8"))["kernel_settings"]["enable_gpu"] is enable_gpu


def test_cpu_test_flag_and_config_must_agree_in_both_directions(tmp_path):
    out = _cli(_copy(tmp_path, REAL), REAL, "--cpu-test")  # a real experiment is never pushed as CPU
    assert out["state"] == "BLOCKED" and "cpu_test" in out["next"]
    out = _cli(_copy(tmp_path, CPU_PAIR), CPU_PAIR)  # a CPU test never goes out as a real one
    assert out["state"] == "BLOCKED" and "cpu_test" in out["next"]
    assert _cli(tmp_path, CPU_PAIR, "--cpu-test")["state"] == "DRY_RUN"


def test_cpu_submit_returns_recorded_settings_and_push_receipt_path(tmp_path, monkeypatch, capsys):
    repo = _copy(tmp_path, CPU_SINGLE)
    spec = json.loads((repo / "experiments" / CPU_SINGLE / "experiment.json").read_text(encoding="utf-8"))
    stage = "D:/molgap-artifacts/kaggle/nothingnessvoid/molgap-cpu-test-single-20261217-abcd1234"
    payload = {"status": "SUBMITTED", "kernel": "nothingnessvoid/molgap-cpu-test-single-20261217", "stage_dir": stage,
               "push": {"settings_ok": True, "kernel_settings": {"enable_gpu": False, "machine_shape": "None",
                       "is_private": True, "version": 2}}}
    monkeypatch.setattr(adapter, "_git_clean_head", lambda _repo: "abc")
    replies = iter(({"status": "DRY_RUN", "kernel": payload["kernel"], "arms": ["arm_a"]}, payload))
    monkeypatch.setattr(adapter, "_run_json", lambda _cmd: (subprocess.CompletedProcess([], 0, "", ""), next(replies)))
    monkeypatch.setattr(adapter.subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    args = Namespace(repo_root=repo, execute=True, resume=False, allow_idle_gpu=False, cpu_test=True)
    code = adapter._cmd_submit(args, f"experiments/{CPU_SINGLE}", repo / "experiments" / CPU_SINGLE, spec, ["arm_a"])
    result = json.loads(capsys.readouterr().out)
    assert code == 0 and result["state"] == "SUBMITTED"
    assert result["receipt"] == str(Path(stage) / "push_receipt.json")
    assert result["cpu_settings"] == payload["push"]["kernel_settings"]


def _fake_kaggle(monkeypatch, state, verdict):
    """kernel_download.py as a fake: the state query, or a download that holds status.json with this verdict."""
    def run(cmd, **_):
        if "--destination" in cmd:
            out = Path(cmd[cmd.index("--destination") + 1])
            (out / "run").mkdir(parents=True)
            (out / "run" / "status.json").write_text(json.dumps({"status": verdict}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"scheduler_status": state}), "")
    monkeypatch.setattr(adapter.subprocess, "run", run)


@pytest.mark.parametrize("state, verdict, expected", [
    ("COMPLETE", {"arm_a": {"paused": True}, "arm_b": {"complete": True}}, None),
    ("COMPLETE", {"arm_a": {"complete": True}, "arm_b": {"complete": True}}, "nothing to resume"),
    ("RUNNING", {}, "RUNNING"),
    ("ERROR", {"arm_a": {"paused": False, "complete": False}, "arm_b": {"complete": True}}, "failed"),
])
def test_resume_asks_kaggle_for_state_and_arm_verdicts(monkeypatch, state, verdict, expected):
    _fake_kaggle(monkeypatch, state, verdict)
    problem = adapter._remote_resume_problem("o", "s", ["arm_a", "arm_b"])
    assert problem is None if expected is None else expected in problem


def test_execute_resume_needs_no_local_pause_marker(tmp_path, monkeypatch, capsys):
    repo = _copy(tmp_path, CPU_PAIR)  # no pause marker, no git: only Kaggle can say whether it is paused
    spec = json.loads((repo / "experiments" / CPU_PAIR / "experiment.json").read_text(encoding="utf-8"))
    args = Namespace(repo_root=repo, execute=True, resume=True, allow_idle_gpu=False, cpu_test=True)
    call = lambda: adapter._cmd_submit(args, f"experiments/{CPU_PAIR}", repo / "experiments" / CPU_PAIR, spec, ["arm_a", "arm_b"])  # noqa: E731
    _fake_kaggle(monkeypatch, "COMPLETE", {"arm_a": {"complete": True}, "arm_b": {"complete": True}})
    assert call() == 1 and "nothing to resume" in capsys.readouterr().out
    _fake_kaggle(monkeypatch, "QUEUED", {})
    assert call() == 1 and "QUEUED" in capsys.readouterr().out
    _fake_kaggle(monkeypatch, "COMPLETE", {"arm_a": {"paused": True}, "arm_b": {"paused": True}})
    assert call() == 1 and "commit" in capsys.readouterr().out  # past the Kaggle check, stopped by the clean-checkout rule


def test_a_kernel_that_never_shows_up_after_the_push_needs_reconciliation(tmp_path, monkeypatch):
    import molgap.common.kaggle as common
    _, manifest, _ = pair.load(Namespace(pair=REPO / "experiments" / CPU_SINGLE / "pair.json", repo_root=REPO))
    ku.stage_dual_t4_bundle(manifest, tmp_path / "s", repo_root=REPO, allow_dirty=True, check_imports=False, cpu=True)
    receipt = json.loads((tmp_path / "s/build_receipt.json").read_text(encoding="utf-8"))
    (tmp_path / "s/build_receipt.json").write_text(json.dumps({**receipt, "clean_check": {"status": "PASSED"}}), encoding="utf-8")
    cred = tmp_path / "k.json"
    cred.write_text(json.dumps({"username": "nothingnessvoid", "key": "x"}), encoding="utf-8")
    monkeypatch.setattr(common, "kernel_source", lambda _a, _r: None)
    monkeypatch.setattr(ku.time, "sleep", lambda _s: None)
    push = lambda **kw: {"status": "submitted", "version_number": 1, "kernel": "nothingnessvoid/x", "requested_kernel": "x"}  # noqa: E731
    result, code = ku.submit_dual_t4_bundle(tmp_path / "s", credentials=cred, execute=True, _api_for=lambda _o: None, _push=push)
    assert result["status"] == "PUSH_NEEDS_RECONCILIATION" and code == 1 and "does not list" in result["push"]["next_action"]
    assert (tmp_path / "s/push_receipt.json").is_file()


@pytest.mark.parametrize("absent, expected", [(True, "SUBMITTED"), (False, "RECONCILE")])
def test_a_lost_first_push_is_retried_only_when_kaggle_lists_no_kernel(tmp_path, monkeypatch, capsys, absent, expected):
    spec = json.loads((REPO / "experiments" / CPU_SINGLE / "experiment.json").read_text(encoding="utf-8"))
    calls = []
    def run_json(cmd):
        calls.append(cmd)
        if "--new-push" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", ""), {"status": "SUBMITTED", "kernel": "nothingnessvoid/molgap-cpu-test-single-20261217"}
        if "--execute" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", ""), {"status": "PUSH_STATE_UNKNOWN"}
        return subprocess.CompletedProcess(cmd, 0, "", ""), {"status": "DRY_RUN", "kernel": "nothingnessvoid/molgap-cpu-test-single-20261217", "arms": ["arm_a"]}
    monkeypatch.setattr(adapter, "_run_json", run_json)
    monkeypatch.setattr(adapter, "_git_clean_head", lambda _r: "abc")
    monkeypatch.setattr(adapter, "_kernel_is_absent", lambda _o, _s: absent)
    args = Namespace(repo_root=REPO, execute=True, resume=False, allow_idle_gpu=False, cpu_test=True)
    adapter._cmd_submit(args, f"experiments/{CPU_SINGLE}", REPO / "experiments" / CPU_SINGLE, spec, ["arm_a"])
    assert json.loads(capsys.readouterr().out)["state"] == expected and any("--new-push" in c for c in calls) is absent


def test_a_family_arm_is_terminal_when_it_leaves_a_completion_manifest(tmp_path):
    from adapter_core import _read_arm_state
    (tmp_path / "completion_manifest.json").write_text(json.dumps({"status": "COMPLETE"}), encoding="utf-8")
    assert _read_arm_state(tmp_path, tmp_path)["state"] == "COMPLETE"
