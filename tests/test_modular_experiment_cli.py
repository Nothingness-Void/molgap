"""New local commands delegate to the existing owners; no submission/model IO."""
from unittest.mock import Mock
import json

from molgap.closure_prep import current_state_missing
from molgap import experiment_cli as cli
from molgap import experiment_cli_close as cli_close
from molgap import experiment_cli_platform as cli_platform
from test_experiment_cli import invoke as _invoke, spec_file
from test_experiment_spec import payload


def test_dependency_command_is_read_only(capsys, spec_file, tmp_path, monkeypatch):
    import molgap.source_dependencies as dependencies
    report = dependencies.DependencyClosure(("src/molgap/owner.py",),
        ("src/molgap/owner.py", "src/molgap/helper.py"), ("torch",), (), ())
    inspect = Mock(return_value=report)
    monkeypatch.setattr(dependencies, "registered_dependencies", inspect)
    result = _invoke(capsys, ["source-dependencies", "--spec", spec_file,
        "--repo-root", tmp_path, "--extra-source", "src/molgap/addon.py", "--strict-dynamic"])
    assert result["submitted"] is False and result["execution_qualification"] == "NOT_EVALUATED"
    assert inspect.call_args.kwargs == {"require_static": True}
    assert inspect.call_args.args[2] == ["src/molgap/addon.py"]


def test_auto_package_delegates_existing_immutable_packager(capsys, spec_file, tmp_path, monkeypatch):
    import molgap.experiment_source_inventory as inventory
    selected = ["src/molgap/owner.py", "src/molgap/addon.py"]
    discover = Mock(return_value=selected)
    package = Mock(return_value={"status": "source_packaged"})
    monkeypatch.setattr(inventory, "registered_source_files", discover)
    monkeypatch.setattr(cli, "build_experiment_source_package", package)
    output = tmp_path / "package"
    _invoke(capsys, ["package", "--spec", spec_file, "--repo-root", tmp_path,
        "--output", output, "--auto-dependencies"])
    assert discover.call_args.kwargs == {"repo_root": tmp_path, "auto_dependencies": True}
    assert package.call_args.args[2:] == (selected, output)


def test_auto_family_preparation_reuses_existing_plan_and_entry(capsys, spec_file, tmp_path, monkeypatch):
    import molgap.experiment_source_inventory as inventory
    import molgap.experiment_workflow as workflow
    plan_path = tmp_path / "plan.json"
    plan = {"source_files": ["src/molgap/custom.py"], "arms": [], "format": "fixture"}
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    discover = Mock(return_value=["src/molgap/custom.py", "src/molgap/helper.py"])
    prepare = Mock(return_value={"status": "SOURCE_INPUTS_PREPARED"})
    monkeypatch.setattr(inventory, "registered_source_files", discover)
    monkeypatch.setattr(workflow, "prepare_family_training", prepare)
    _invoke(capsys, ["prepare-family-training", "--spec", spec_file, "--repo-root", tmp_path,
        "--plan", plan_path, "--output", tmp_path / "prepared", "--auto-dependencies"])
    assert discover.call_args.args[1] == plan["source_files"]
    assert prepare.call_args.args[2] == {**plan, "source_files": discover.return_value}


def test_auto_and_manual_package_inputs_are_exclusive(capsys, spec_file, tmp_path):
    code = cli.main(["package", "--spec", str(spec_file), "--repo-root", str(tmp_path),
        "--output", str(tmp_path / "out"), "--auto-dependencies", "--allowlist", "README.md"])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "ERROR"


# --- Stage 1: contract spec, single-source roles, whoami/submit/status, shared adapter contract ---
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import pytest
from molgap.common.spec import DEFAULT_CONTRACT_OUTPUTS, FINAL_WEIGHT_TOKENS
from molgap.experiment_spec import ExperimentSpec
from molgap.research_memory.roles import PROTECTED_ROLES, TERMINAL_AUDIT_ROLES
from molgap.research_memory import saved_analysis

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = sorted((REPO_ROOT / "platforms").glob("*/adapter.py"))
AVAILABLE_ADAPTERS = {p.parent.name for p in ADAPTERS}


def _contract_spec(base_payload, platform_name="kaggle", arms=("ref", "cand"), final_weight="selected_model.pt",
                   selection_split="dev_50k", extra_arm_fields=None, entry_prefix="experiments/synth_q"):
    spec = copy.deepcopy(base_payload)
    spec["platform"]["name"] = platform_name
    spec["arms"] = [{"arm_id": aid, "scientific_role": "reference" if i == 0 else "candidate", **(extra_arm_fields or {})}
                    for i, aid in enumerate(arms)]
    spec["contract"] = {
        "task": {"task_id": "custom_prop", "targets": ["y_val"], "metric": "mae",
                 "selection_split": selection_split, "comparability_key": {"split": "dev"}, "scale_bucket": "100k"},
        "submit": {"owner": "acct", "slug": "synth-q-run"},
        "arms": {aid: {"entry": f"{entry_prefix}/train_{aid}.py", "config": f"{entry_prefix}/cfg_{aid}.json",
                       "outputs": {**DEFAULT_CONTRACT_OUTPUTS, "final_weight": final_weight}} for aid in arms},
    }
    return spec


def _write_contract_exp(tmp_path, base_payload, platform_name="kaggle", arms=("ref", "cand")):
    exp_dir = tmp_path / "experiments" / "synth_q"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "experiment.json").write_text(json.dumps(_contract_spec(base_payload, platform_name=platform_name, arms=arms)), encoding="utf-8")
    return "experiments/synth_q"


def _run_adapter(adapter: Path, args: list[str]) -> tuple[int, str, dict]:
    proc = subprocess.run([sys.executable, str(adapter), *args], capture_output=True, text=True, check=False)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"{adapter}: expected 1 stdout line, got {len(lines)}: {proc.stdout!r} {proc.stderr!r}"
    data = json.loads(lines[0])
    assert isinstance(data.get("ok"), bool) and isinstance(data.get("state"), str) and isinstance(data.get("next"), str)
    assert (proc.returncode == 0) is data["ok"]
    return proc.returncode, lines[0], data


@pytest.mark.parametrize("adapter", ADAPTERS, ids=[p.parent.name for p in ADAPTERS])
def test_shared_platform_adapter_contract(adapter: Path, tmp_path: Path, payload):
    exp_rel = _write_contract_exp(tmp_path, payload, platform_name=adapter.parent.name)
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    rc1, line1, sub = _run_adapter(adapter, ["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    rc2, line2, _ = _run_adapter(adapter, ["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    assert rc1 == rc2 == 0 and sub["state"] == "DRY_RUN"
    assert {k: v for k, v in json.loads(line1).items() if k != "artifact"} == {k: v for k, v in json.loads(line2).items() if k != "artifact"}  # local: each dry-run writes its own job file
    assert set(sub) >= {"ok", "state", "next", "job", "arms", "receipt"} and sub["arms"] == ["ref", "cand"]
    rc_s, _, st = _run_adapter(adapter, ["status", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    assert rc_s == 0 and st["state"] in {"RUNNING", "PAUSED", "COMPLETE", "FAILED", "UNKNOWN"} and set(st["arms"]) == {"ref", "cand"}
    dest = tmp_path / "out_dir"
    rc_r1, rline1, ret = _run_adapter(adapter, ["retrieve", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--destination", str(dest)])
    rc_r2, rline2, _ = _run_adapter(adapter, ["retrieve", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--destination", str(dest)])
    assert rc_r1 == rc_r2 == 0 and rline1 == rline2 and ret["state"] == "DRY_RUN" and set(ret) >= {"ok", "state", "next", "root", "arms"}
    for bad in ("official_validation", "tail_holdout_v1", "official_valid_dump"):
        proc = subprocess.run([sys.executable, str(adapter), "retrieve", "--experiment", exp_rel,
                               "--repo-root", str(tmp_path), "--destination", str(tmp_path / bad)],
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 2 and json.loads(proc.stdout.strip())["ok"] is False
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == before


def test_kaggle_single_arm_requires_allow_idle_gpu(tmp_path: Path, payload):
    kaggle = REPO_ROOT / "platforms/kaggle/adapter.py"
    if not kaggle.is_file():
        pytest.skip("Kaggle adapter is absent from this isolated checkout")
    exp_rel = _write_contract_exp(tmp_path, payload, platform_name="kaggle", arms=("solo",))
    rc, _, data = _run_adapter(kaggle, ["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    assert rc == 1 and data["state"] == "BLOCKED"
    rc2, _, data2 = _run_adapter(kaggle, ["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--allow-idle-gpu"])
    assert rc2 == 0 and data2["state"] == "DRY_RUN"


def test_contract_spec_accepts_new_model_and_platform_and_rejects_violations(payload):
    spec = ExperimentSpec(_contract_spec(payload, platform_name="slurm_custom"))
    assert spec.to_dict()["platform"]["name"] == "slurm_custom"
    for bad_weight in ("last.pt", "selected_model_predictions.pt", "best_model_oof.pt", "selected_model.json"):
        with pytest.raises(ValueError, match="final_weight"):
            ExperimentSpec(_contract_spec(payload, final_weight=bad_weight))
    for bad_split in ("official_validation", "tail_holdout_v1", "tail-holdout-v1"):
        with pytest.raises(ValueError, match="protected role"):
            ExperimentSpec(_contract_spec(payload, selection_split=bad_split))
    with pytest.raises(ValueError, match="data.target"):
        ExperimentSpec(_contract_spec(payload, extra_arm_fields={"data": {"target": "other"}}))
    with pytest.raises(ValueError, match="experiments"):
        ExperimentSpec(_contract_spec(payload, entry_prefix="src/molgap"))
    bad_arms = _contract_spec(payload)
    bad_arms["contract"]["arms"].pop("cand")
    with pytest.raises(ValueError, match="contract.arms"):
        ExperimentSpec(bad_arms)


def test_protected_roles_reclaim_alignment_and_fold_job_state(capsys, monkeypatch, tmp_path, payload):
    assert TERMINAL_AUDIT_ROLES == ("official_validation", "test_dev", "test_challenge")
    assert PROTECTED_ROLES == ("official_validation", "test_dev", "test_challenge", "tail_holdout_v1")
    with pytest.raises(ValueError, match="protected"):
        saved_analysis.run("summary", {}, role_id="tail_holdout_v1")
    spec_mod = importlib.util.spec_from_file_location("reclaim_storage", REPO_ROOT / "platforms/local/reclaim_storage.py")
    reclaim = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(reclaim)
    assert set(FINAL_WEIGHT_TOKENS) <= set(reclaim.KEEP_TOKENS)
    assert DEFAULT_CONTRACT_OUTPUTS["resume_checkpoint"] in reclaim.CKPT_NAMES
    assert cli_platform.fold_job_state({}) == "UNKNOWN"
    assert cli_platform.fold_job_state({"a": {"state": "COMPLETE"}, "b": {"state": "UNKNOWN"}}) == "UNKNOWN"
    assert cli_platform.fold_job_state({"a": {"state": "PAUSED"}, "b": {"state": "RUNNING"}}) == "RUNNING"
    assert cli_platform.fold_job_state({"a": {"state": "COMPLETE"}, "b": {"state": "PAUSED"}}) == "PAUSED"
    assert cli_platform.fold_job_state({"a": {"state": "COMPLETE"}, "b": {"state": "FAILED"}}) == "TERMINAL"
    monkeypatch.setattr(cli_platform, "_local_gpu_preflight", lambda probe=None: (True, {"available": True, "util_pct": 5.0, "free_mib": 7000.0}))
    code = cli.main(["whoami", "--repo-root", str(REPO_ROOT)])
    out = capsys.readouterr().out
    assert code == 0 and len(out.splitlines()) == 1 and AVAILABLE_ADAPTERS <= set(json.loads(out)["adapters"])
    exp_rel = _write_contract_exp(tmp_path, payload, platform_name="local")
    (tmp_path / "platforms/local").mkdir(parents=True)
    (tmp_path / "platforms/local/adapter.py").write_text((REPO_ROOT / "platforms/local/adapter.py").read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy(REPO_ROOT / "platforms/adapter_core.py", tmp_path / "platforms/adapter_core.py")
    for f in (REPO_ROOT / "platforms").glob("*.py"): shutil.copy(f, tmp_path / "platforms" / f.name)  # the scheduler module imports its helpers
    for f in (REPO_ROOT / "platforms/local").glob("*.py"): shutil.copy(f, tmp_path / "platforms/local" / f.name)
    queued = []
    real_adapter = cli_platform._run_adapter
    monkeypatch.setattr(cli_platform, "_run_adapter", lambda adapter, verb, *a: queued.append(verb) or ({"ok": True, "state": "SUBMITTED", "next": ""}, 0))
    monkeypatch.setattr(cli_platform, "_local_gpu_preflight", lambda probe=None, device_count=1: (False, {"available": True, "util_pct": 85.0, "free_mib": 2000.0}))
    assert cli.main(["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--execute"]) == 0  # a busy card queues
    assert json.loads(capsys.readouterr().out)["state"] == "SUBMITTED" and queued[-1] == "submit"
    monkeypatch.setattr(cli_platform, "_run_adapter", real_adapter)
    monkeypatch.setattr(cli_platform, "_local_gpu_preflight", lambda probe=None, device_count=1: (False, {"available": False, "error": "FileNotFoundError"}))
    assert cli.main(["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--execute"]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "gpu_probe_failed"
    cpu_spec = _contract_spec(payload, platform_name="local")
    cpu_spec["platform"]["accelerator"] = "CPU"
    (tmp_path / exp_rel / "experiment.json").write_text(json.dumps(cpu_spec), encoding="utf-8")
    assert cli.main(["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "DRY_RUN"


def test_stage1_hardening_confinement_precedence_remote_and_local_exec(tmp_path: Path, payload):
    assert {"local"} <= AVAILABLE_ADAPTERS
    bad_cross = _contract_spec(payload)
    bad_cross["contract"]["arms"]["cand"]["entry"] = "experiments/other_q/train.py"
    with pytest.raises(ValueError, match="one experiments/<q>/"):
        ExperimentSpec(bad_cross)
    with pytest.raises(ValueError, match="contract mode"):
        ExperimentSpec(_contract_spec(payload, extra_arm_fields={"family": {"name": "x", "version": "1"}}))
    local = REPO_ROOT / "platforms/local/adapter.py"
    exp_rel = _write_contract_exp(tmp_path, payload, platform_name="local")
    proc_trav = subprocess.run([sys.executable, str(local), "status", "--experiment", "experiments/../etc",
                                "--repo-root", str(tmp_path)], capture_output=True, text=True, check=False)
    assert proc_trav.returncode == 2 and json.loads(proc_trav.stdout.strip())["ok"] is False
    rc_rem, _, d_rem = _run_adapter(local, ["status", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--remote"])
    assert rc_rem == 1 and d_rem["state"] == "UNKNOWN"
    arm_ref = tmp_path / exp_rel / "ref"
    arm_ref.mkdir()
    (arm_ref / "pause_receipt.json").write_text(json.dumps({"reason": "gpu_busy"}), encoding="utf-8")
    (arm_ref / "completion.json").write_text(json.dumps({"status": "COMPLETE"}), encoding="utf-8")
    rc_st, _, d_st = _run_adapter(local, ["status", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    assert rc_st == 0 and d_st["arms"]["ref"]["state"] == "COMPLETE"
    (arm_ref / "completion.json").write_text("{bad json", encoding="utf-8")
    rc_bad, _, d_bad = _run_adapter(local, ["status", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    assert rc_bad == 0 and d_bad["arms"]["ref"]["state"] == "UNKNOWN"
    # Pre-validation: arm 1 script must NOT run if arm 2 config is missing.
    marker = tmp_path / "ran_arm1.txt"
    (tmp_path / exp_rel / "train_ref.py").write_text(f"from pathlib import Path; Path({str(marker)!r}).write_text('x')", encoding="utf-8")
    (tmp_path / exp_rel / "cfg_ref.json").write_text("{}", encoding="utf-8")
    rc_pre, _, d_pre = _run_adapter(local, ["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--execute"])
    assert rc_pre == 1 and d_pre["state"] == "BLOCKED" and not marker.exists()
    # Local retrieve --execute copies non-protected outputs into --destination.
    (arm_ref / "selected_model.pt").write_bytes(b"weights")
    dest = tmp_path / "retrieved_out"
    rc_ret, _, d_ret = _run_adapter(local, ["retrieve", "--experiment", exp_rel, "--repo-root", str(tmp_path),
                                            "--destination", str(dest), "--execute"])
    assert rc_ret == 0 and d_ret["state"] == "RETRIEVED" and (dest / "ref" / "selected_model.pt").read_bytes() == b"weights"
    # GPU preflight handles malformed rows, zero device_count, and multi-GPU readings safely.
    assert cli_platform._local_gpu_preflight(probe=lambda: [(10.0,)], device_count=1)[0] is False
    assert cli_platform._local_gpu_preflight(probe=lambda: [(10.0, 6000.0), (80.0, 6000.0)], device_count=2)[0] is False
    assert cli_platform._local_gpu_preflight(probe=lambda: [(10.0, 6000.0), (15.0, 5000.0)], device_count=2)[0] is True
    assert cli_platform._local_gpu_preflight(probe=lambda: [(10.0, 6000.0)], device_count=0)[0] is True
    # Direct argparse error on adapter emits one JSON line with exit 2.
    bad_arg = subprocess.run([sys.executable, str(local), "submit", "--bad-flag"], capture_output=True, text=True, check=False)
    assert bad_arg.returncode == 2 and json.loads(bad_arg.stdout.strip())["ok"] is False
    # Malformed pause receipt does not mask a valid completion receipt.
    (arm_ref / "completion.json").write_text(json.dumps({"status": "COMPLETE"}), encoding="utf-8")
    (arm_ref / "pause_receipt.json").write_text("{corrupt", encoding="utf-8")
    rc_mask, _, d_mask = _run_adapter(local, ["status", "--experiment", exp_rel, "--repo-root", str(tmp_path)])
    assert rc_mask == 0 and d_mask["arms"]["ref"]["state"] == "COMPLETE"


# --- Stage 2: retrieve + evidence pack, local VRAM watchdog ---
import shutil
from types import SimpleNamespace


def _retrieved_exp(tmp_path, payload, monkeypatch, shift=0, pause_cand=False):
    import torch
    exp_rel = _write_contract_exp(tmp_path, payload, platform_name="local")
    (tmp_path / "platforms/local").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "platforms/local/adapter.py", tmp_path / "platforms/local/adapter.py")
    shutil.copy(REPO_ROOT / "platforms/adapter_core.py", tmp_path / "platforms/adapter_core.py")
    gen = torch.Generator().manual_seed(0)
    truth = torch.randn(64, generator=gen)
    for i, aid in enumerate(("ref", "cand")):
        arm = tmp_path / exp_rel / aid
        arm.mkdir()
        torch.save({"source_idx": torch.arange(64) + (shift if i else 0), "target_eV": truth,
                    "prediction_eV": truth + 0.02 / (i + 1) * torch.randn(64, generator=gen)}, arm / "development_predictions.pt")
        (arm / "train_log.jsonl").write_text(json.dumps({"epoch": 1, "train_mae": 0.001, "dev_mae": 0.02}) + "\n", encoding="utf-8")
        if pause_cand and i:
            (arm / "pause_receipt.json").write_text(json.dumps({"reason": "gpu_busy"}), encoding="utf-8")
        else:
            (arm / "completion.json").write_text(json.dumps({"status": "COMPLETE", "wall_seconds": 12.5}), encoding="utf-8")
    monkeypatch.setattr(cli_platform, "_rml_baseline_lines", lambda root: ["T-x | CLOSED | f | m | null | -"])
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 40))
    return exp_rel


def _retrieve_args(tmp_path, exp_rel, dest="got"):
    return ["retrieve", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--destination", str(tmp_path / dest)]


def test_stage2_retrieve_dry_run_then_execute_builds_evidence_pack(capsys, tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch)
    args = _retrieve_args(tmp_path, exp_rel)
    assert cli.main(args) == 0 and json.loads(capsys.readouterr().out)["state"] == "DRY_RUN" and not list(tmp_path.rglob("evidence_pack*.json"))
    probed = []
    monkeypatch.setattr(shutil, "disk_usage", lambda path: probed.append(Path(path)) or SimpleNamespace(free=0))
    assert cli.main([*args, "--execute"]) == 1 and json.loads(capsys.readouterr().out)["reason"] == "low_disk"
    assert probed == [tmp_path.resolve()] and not (tmp_path / "got").exists()  # nearest existing ancestor of a new destination
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 40))
    assert cli.main([*args, "--execute"]) == 0
    out = capsys.readouterr().out
    pack_path = Path(json.loads(out)["evidence_pack"])
    assert len(out.splitlines()) == 1 and pack_path.name == "evidence_pack.json" and pack_path.is_relative_to(tmp_path / "got")
    assert not (tmp_path / exp_rel / "evidence_pack.json").exists()  # the git tree stays clean
    assert "KEEP or STOP" in json.loads(out)["next"]
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert pack["pack"] == 1 and pack["pairs_note"] is None and pack["protected_paths_checked"] > 0
    assert pack["pairs"][0]["candidate"] == "cand" and {"delta", "ci95"} <= set(pack["pairs"][0])
    assert pack["arms"]["ref"]["state"] == "COMPLETE" and pack["arms"]["ref"]["wall_seconds"] == 12.5
    assert pack["arms"]["ref"]["curve"]["digest"] and pack["arms"]["cand"]["saved_pred_mae_meV"] > 0
    assert pack["arms"]["cand"]["log_best_dev_mae"] == {"key": "dev_mae", "value": 0.02, "unit": "as_logged"}  # never train_mae
    assert pack["rml_baselines"] == [{"line": "T-x | CLOSED | f | m | null | -", "comparable": "unchecked"}]


def test_family_completion_manifest_ends_retrieval(tmp_path):
    arm = tmp_path / "demol_cpu"
    arm.mkdir()
    (arm / "completion_manifest.json").write_text('{"format":"molgap-ims-family-recipe-run-v1","status":"COMPLETE","optimizer_steps":8}')
    pack = cli_platform.build_evidence_pack(tmp_path, "experiments/q", tmp_path, {"arms": [{"arm_id": arm.name}]})
    assert pack["arms"][arm.name]["state"] == "COMPLETE"


def test_stage2_paused_retrieve_leaves_canonical_pack_for_the_terminal_run(capsys, tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch, pause_cand=True)
    exp_dir = tmp_path / exp_rel
    assert cli.main([*_retrieve_args(tmp_path, exp_rel, "got1"), "--execute"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["evidence_pack"].endswith("evidence_pack_paused.json") and "cand" in out["next"] and "resume" in out["next"]
    assert Path(out["evidence_pack"]).is_file() and not list(tmp_path.rglob("evidence_pack.json")) and not list(exp_dir.glob("evidence_pack*"))
    (exp_dir / "cand" / "completion.json").write_text(json.dumps({"status": "COMPLETE"}), encoding="utf-8")
    assert cli.main([*_retrieve_args(tmp_path, exp_rel, "got2"), "--execute"]) == 0
    final = Path(json.loads(capsys.readouterr().out)["evidence_pack"])
    assert final.name == "evidence_pack.json" and json.loads(final.read_text(encoding="utf-8"))["arms"]["cand"]["state"] == "COMPLETE"


def test_stage2_retrieve_rejects_protected_destination_and_foreign_root(capsys, tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch)
    adapter = Mock(return_value=({"ok": True, "state": "RETRIEVED", "root": str(tmp_path / "elsewhere"), "arms": {}, "next": ""}, 0))
    monkeypatch.setattr(cli_platform, "_run_adapter", adapter)
    assert cli.main([*_retrieve_args(tmp_path, exp_rel, "official_validation"), "--execute"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "ERROR" and adapter.call_count == 0
    assert cli.main([*_retrieve_args(tmp_path, exp_rel), "--execute"]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "root_outside_destination"
    assert not (tmp_path / exp_rel / "evidence_pack.json").exists()


def test_stage2_evidence_pack_degrades_and_refuses_protected_paths(tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch, shift=1)
    spec = json.loads((tmp_path / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    root = tmp_path / exp_rel
    mismatched = cli_platform.build_evidence_pack(tmp_path, exp_rel, root, spec)
    assert mismatched["pairs"] is None and "source_idx" in mismatched["pairs_note"] and mismatched["arms"]["ref"]["curve"]
    assert mismatched["arms"]["ref"]["saved_pred_mae_meV"] > 0 and mismatched["arms"]["cand"]["saved_pred_mae_meV"] > 0
    # Case-colliding arm IDs on case-insensitive FS must never form a false zero-delta pair.
    colliding = json.loads(json.dumps(spec))
    colliding["arms"] = [{"arm_id": "ref", "scientific_role": "reference"}, {"arm_id": "REF", "scientific_role": "candidate"}]
    colliding["contract"]["arms"] = {"ref": spec["contract"]["arms"]["ref"], "REF": spec["contract"]["arms"]["ref"]}
    col_pack = cli_platform.build_evidence_pack(tmp_path, exp_rel, root, colliding)
    assert col_pack["pairs"] is None and ("collide" in col_pack["pairs_note"] or "missing" in col_pack["pairs_note"])
    # Two arms must never alias one root-level predictions file into a false zero-delta pair.
    flat = tmp_path / "flat"
    flat.mkdir()
    shutil.copy(root / "ref" / "development_predictions.pt", flat)
    unpaired = cli_platform.build_evidence_pack(tmp_path, exp_rel, flat, spec)
    assert unpaired["pairs"] is None and "missing" in unpaired["pairs_note"]
    assert {row["state"] for row in unpaired["arms"].values()} == {"UNKNOWN"}
    escaping = json.loads(json.dumps(spec))
    escaping["contract"]["arms"]["ref"]["outputs"]["final_weight"] = "../outside/selected_model.pt"
    with pytest.raises(ValueError):
        cli_platform.build_evidence_pack(tmp_path, exp_rel, root, escaping)
    spec["arms"] = spec["arms"][:1]
    assert cli_platform.build_evidence_pack(tmp_path, exp_rel, root, spec)["pairs"] is None
    monkeypatch.setattr(saved_analysis, "run", Mock(side_effect=AssertionError("read before refusal")))
    for bad in ("official_validation", "Tail_Holdout_v1", "test_dev", "official_valid_dump"):
        shutil.copytree(root, tmp_path / bad)
        with pytest.raises(ValueError, match="protected"):
            cli_platform.build_evidence_pack(tmp_path, exp_rel, tmp_path / bad, spec)


def test_stage2_rml_baseline_lines_filter_blanks_keep_order_and_cap(monkeypatch, tmp_path):
    out = "\n".join(["l1", "", "l2", "   ", "l3", "l4", "l5", "l6", "l7"])
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=out.encode()))
    monkeypatch.setattr(subprocess, "run", run)
    assert cli_platform._rml_baseline_lines(tmp_path) == ["l1", "l2", "l3", "l4", "l5"]
    run.return_value = SimpleNamespace(returncode=1, stdout=b"l1")
    assert cli_platform._rml_baseline_lines(tmp_path) == []


def test_stage2_vram_watchdog_uses_torch_order_baseline_interval_and_debounce(monkeypatch):
    import torch
    from molgap.family_training_runner import make_local_vram_watchdog
    mib, used, reserved = 1 << 20, [1641.0], [0]
    probe = lambda: (int((8192 - used[0]) * mib), 8192 * mib)  # torch.cuda.mem_get_info() is (free, total)
    dog = make_local_vram_watchdog(probe, lambda: reserved[0], check_interval_steps=1)
    used[0] = 6000.0  # desktop or game already busy at start: baseline, never a breach
    assert dog() is False
    used[0] = 7200.0
    assert [dog()] == [False]
    used[0] = 6100.0
    assert [dog(), dog()] == [False, False]
    used[0] = 7200.0
    assert [dog(), dog()] == [False, True]
    own = make_local_vram_watchdog(probe, lambda: reserved[0], check_interval_steps=1)
    reserved[0], used[0] = 0, 1641.0
    assert own() is False
    reserved[0], used[0] = 2048 * mib, 1641.0 + 2048  # our own allocator growth is not external use
    assert [own(), own(), own()] == [False] * 3
    gated = make_local_vram_watchdog(probe, lambda: 0, check_interval_steps=100, consecutive_breaches=1)
    used[0], reserved[0] = 1641.0, 0
    assert gated() is False
    used[0] = 7000.0
    assert not any(gated() for _ in range(98)) and gated() is True
    failing = make_local_vram_watchdog(Mock(side_effect=RuntimeError("probe")), lambda: 0, check_interval_steps=1)
    assert failing() is False and failing() is False
    # Default probes: the real torch.cuda calls, patched, in torch's (free, total) order.
    state = {"free": 6000 * mib}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (state["free"], 8192 * mib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    default = make_local_vram_watchdog(check_interval_steps=1, consecutive_breaches=1)
    assert default() is False
    state["free"] = 4000 * mib  # 2000 MiB of new external use
    assert default() is True


def test_stage2_pause_reason_precedence_and_receipt_payload():
    from molgap.family_training_runner import _pause_receipt, _resolve_pause_reason
    assert _resolve_pause_reason(False, False, False, False, False) is None
    assert _resolve_pause_reason(True, False, True, True, True) == "user_pause"
    assert _resolve_pause_reason(False, True, False, False, True) == "user_pause"
    assert _resolve_pause_reason(False, False, True, True, True) == "timeout"
    assert _resolve_pause_reason(False, False, True, True, False) == "quota"
    assert _resolve_pause_reason(False, False, False, True, False) == "gpu_busy"
    context, progress = SimpleNamespace(to_dict=lambda: {"arm": "a"}), SimpleNamespace(optimizer_step=7, sample_presentations=9)
    for reason in ("user_pause", "quota", "timeout", "gpu_busy"):
        receipt = _pause_receipt(context, progress, "digest", reason)
        assert [receipt.pop(key) for key in sorted(receipt) if key.startswith("checkpoint")] == ["digest"]
        assert receipt == {"context": {"arm": "a"}, "status": "PAUSED", "reason": reason, "optimizer_steps": 7, "sample_presentations": 9}
    assert _pause_receipt(context, progress, "digest", None)["reason"] == "user_pause"


# --- Stage 3: close verb ---
EXP, TID = "experiments/synth_q", "T-synth"
SHIM = """import json, os, pathlib, sys
a = sys.argv
repo = pathlib.Path(a[a.index("--repo-root") + 1])
outcome = json.loads(pathlib.Path(a[a.index("--terminal") + 1]).read_text())["decision"]["outcome"]
(repo / "clean_env.txt").write_text(os.environ.get("MOLGAP_CLOSURE_CLEAN_TIER1", "unset"))
if not (repo / "shim_noop").exists():
    record = repo / "experiments/synth_q/rml_finalized/trajectory.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"trajectory_id": "T-synth", "decision": {"decision_ref": "experiments/synth_q/decision.md", "outcome": outcome}}))
    index = repo / "research_memory/derived/trajectory_index.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps({"trajectories": [{"trajectory_id": "T-synth", "outcome": outcome, "decision_ref": "experiments/synth_q/decision.md",
                                                   "record_path": "experiments/synth_q/rml_finalized/trajectory.json"}]}))
"""
GATE_STUB = ("import json, pathlib, sys\nroot = pathlib.Path(__file__).parents[2]\n"
             "root.joinpath('gate_argv.json').write_text(json.dumps(sys.argv[1:]))\n"
             "print(root.joinpath('gate_out.json').read_text())\n")


def _sh(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _git_repo(tmp_path, branch="molgap-desktop"):
    """Repo with a tracked adapter and stub gate, pushed to a local bare remote; scratch files are excluded."""
    remote = tmp_path.parent / f"{tmp_path.name}_remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", branch, str(remote)], check=True)
    _sh(tmp_path, "init", "-q", "-b", branch)
    for key, value in (("user.name", "t"), ("user.email", "t@example.org")):
        _sh(tmp_path, "config", key, value)
    (tmp_path / "platforms/local").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "platforms/local/adapter.py", tmp_path / "platforms/local/adapter.py")
    shutil.copy(REPO_ROOT / "platforms/adapter_core.py", tmp_path / "platforms/adapter_core.py")
    (tmp_path / "platforms/local/close_experiment_gate.py").write_text(GATE_STUB, encoding="utf-8")
    (tmp_path / "README.md").write_text("base\n", encoding="utf-8")
    (tmp_path / ".git/info/exclude").write_text("src/\n__pycache__/\n*.tmp\ngate_*.json\nclean_env.txt\nshim_noop\n", encoding="utf-8")
    _sh(tmp_path, "add", "-A")
    _sh(tmp_path, "commit", "-q", "-m", "base")
    _sh(tmp_path, "remote", "add", "origin", str(remote))
    _sh(tmp_path, "push", "-q", "-u", "origin", branch)
    return remote


def _retrieved(tmp_path):
    root = tmp_path.parent / f"{tmp_path.name}_retrieved"
    for aid in () if root.exists() else ("ref", "cand"):
        (root / aid).mkdir(parents=True)
        (root / aid / "selected_model.pt").write_bytes(b"w")
    return root


def _trajectory(outcome):
    return {"trajectory_id": TID, "decision": {"decision_ref": f"{EXP}/decision.md", "outcome": outcome}}


def _close_repo(tmp_path, payload, *, shim=None, branch=None, target="molgap-desktop", outcome="POSITIVE_UNDER_CONTRACT"):
    """Terminal two-arm experiment; with branch it is committed only on that branch's worktree."""
    import os
    remote, root = _git_repo(tmp_path, target), tmp_path
    if branch:
        root = tmp_path.parent / f"{tmp_path.name}_wt"
        _sh(tmp_path, "worktree", "add", "-q", "-b", branch, str(root))
    _write_contract_exp(root, payload, platform_name="local")
    for aid in ("ref", "cand"):
        (root / EXP / aid).mkdir()
        (root / EXP / aid / "completion.json").write_text(json.dumps({"status": "COMPLETE"}), encoding="utf-8")
    (root / "CURRENT_STATE.md").write_text("synth_q: closed\n", encoding="utf-8")
    if branch:
        _sh(root, "add", "-A")
        _sh(root, "commit", "-q", "-m", "experiment")
    _retrieved(tmp_path)
    (tmp_path / "gate_out.json").write_text(json.dumps({"ok": True, "gates": [], "reclaim": None}), encoding="utf-8")
    if shim:  # shim is the monkeypatch: a fake molgap.research_memory, visible to terminal-pipeline only
        package = tmp_path.parent / f"{tmp_path.name}_shim/molgap/research_memory"
        package.mkdir(parents=True)
        for init in (package, package.parent):
            (init / "__init__.py").write_text("", encoding="utf-8")
        (package / "__main__.py").write_text(SHIM, encoding="utf-8")
        shim.setattr(cli_close, "_rml_env", lambda repo, **extra: {**os.environ, **extra, "PYTHONPATH": str(package.parents[1])})
        inputs = tmp_path.parent / f"{tmp_path.name}_inputs"
        inputs.mkdir()
        (inputs / "trajectory.json").write_text(json.dumps(_trajectory("ACTIVE")), encoding="utf-8")
        (inputs / "terminal.json").write_text(json.dumps(_trajectory(outcome)), encoding="utf-8")
    else:
        record = tmp_path / EXP / "rml_finalized/trajectory.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(_trajectory(outcome)), encoding="utf-8")
        (tmp_path / "research_memory/derived").mkdir(parents=True)
        (tmp_path / "research_memory/derived/trajectory_index.json").write_text(json.dumps({"trajectories": [
            {"trajectory_id": TID, "outcome": outcome, "decision_ref": f"{EXP}/decision.md", "record_path": f"{EXP}/rml_finalized/trajectory.json"}]}), encoding="utf-8")
    return remote, root


@pytest.fixture(autouse=True)
def _inprocess_local_adapter(request, monkeypatch):
    """Close runs call the local adapter ~4x each; run the repo's own adapter in-process (same argv, same JSON line)."""
    if "close" not in request.node.name:
        return
    monkeypatch.setenv("MOLGAP_VAULT_AUTOREFRESH", "0")  # close refreshes the real vault otherwise
    import contextlib, io
    from types import SimpleNamespace
    real, loaded = cli_platform._run_adapter, {}

    def run(adapter, verb, repo_root, exp_rel, extra):
        if adapter.parent.name != "local":
            return real(adapter, verb, repo_root, exp_rel, extra)
        if adapter not in loaded:
            loaded[adapter] = SimpleNamespace(__name__="adapter", __file__=str(adapter))  # no import: it would write __pycache__ into the worktree
            exec(compile(adapter.read_text(encoding="utf-8"), str(adapter), "exec"), vars(loaded[adapter]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = loaded[adapter].main([verb, "--experiment", exp_rel, "--repo-root", str(repo_root), *extra])
        return json.loads(out.getvalue()), code
    for module in (cli_close, cli_platform):
        monkeypatch.setattr(module, "_run_adapter", run)


def _close(capsys, repo, verdict="KEEP", *extra, execute=True, push=True):
    inputs = repo.parent / f"{repo.name}_inputs"
    given = ["--trajectory", str(inputs / "trajectory.json"), "--terminal", str(inputs / "terminal.json")] if inputs.is_dir() else []
    code = cli.main(["close", "--experiment", EXP, "--verdict", verdict, "--repo-root", str(repo), *given,
                     "--retrieved-root", str(_retrieved(repo)), "--baseline-receipt", str(repo / "none.json"),
                     *extra, *(["--execute", *(["--push"] if push else [])] if execute else [])])
    return code, json.loads(capsys.readouterr().out)


def _blocked(capsys, repo, verdict="KEEP", *extra):
    code, out = _close(capsys, repo, verdict, *extra)
    assert code == 1 and out["state"] == "BLOCKED"
    return out


def test_submit_refuses_finished_experiment_in_dry_run_and_execute(capsys, tmp_path, payload):
    _close_repo(tmp_path, payload)  # both arms COMPLETE and RML finalized
    for extra in ([], ["--execute"]):
        code = cli.main(["submit", "--experiment", EXP, "--repo-root", str(tmp_path), *extra])
        out = json.loads(capsys.readouterr().out)
        assert code == 1 and out["ok"] is False and out["state"] == "TERMINAL" and "DRY_RUN" not in json.dumps(out) and "--execute" not in out["next"]


def test_stage3_close_preconditions_refuse_before_any_step(capsys, tmp_path, payload, monkeypatch):
    _close_repo(tmp_path, payload)
    exp, head, retrieved = tmp_path / EXP, _sh(tmp_path, "rev-parse", "HEAD"), _retrieved(tmp_path)
    refused = lambda verdict="KEEP", *extra: _blocked(capsys, tmp_path, verdict, *extra)
    assert "--route archive" in refused("INCONCLUSIVE")["next"]
    with monkeypatch.context() as patched:
        patched.setattr(cli_close, "_run_adapter", lambda *a: ({"ok": False, "state": "UNKNOWN", "next": "", "arms": {}}, 1))
        assert "adapter status failed" in refused()["next"]
    (exp / "cand/completion.json").rename(exp / "cand/pause_receipt.json")
    assert "PAUSED" in json.dumps(refused())
    (exp / "cand/pause_receipt.json").rename(exp / "cand/completion.json")
    weight = retrieved / "ref/selected_model.pt"
    weight.rename(weight.with_name("last.pt"))
    assert refused()["arms"] == ["ref"] and "RML already finalized" in refused()["next"]  # not "retrieve again" for a closed run
    weight.with_name("last.pt").rename(weight)
    weight.unlink()
    try:
        weight.symlink_to(retrieved / "cand/selected_model.pt")
        assert refused()["arms"] == ["ref"]  # a link is not a retained weight
    except OSError:
        pass
    weight.unlink(missing_ok=True)
    weight.write_bytes(b"w")
    for scope in (".cache/codex-runtimes", "scratch-run"):  # any ancestor directory in a cleanup scope
        moved = tmp_path.parent / f"{tmp_path.name}_{scope.replace('/', '_')}" / scope
        shutil.copytree(retrieved, moved)
        assert refused("KEEP", "--retrieved-root", str(moved))["arms"] == ["ref", "cand"]
    (tmp_path / "CURRENT_STATE.md").write_text("synth_q10 only\n", encoding="utf-8")
    assert "CURRENT_STATE.md" in refused()["next"]  # q must not match q10
    (tmp_path / "CURRENT_STATE.md").write_text("synth_q: closed\n", encoding="utf-8")
    record, index = tmp_path / EXP / "rml_finalized/trajectory.json", tmp_path / "research_memory/derived/trajectory_index.json"
    record.write_text(json.dumps(_trajectory("NEGATIVE_UNDER_CONTRACT")), encoding="utf-8")  # a STOP outcome cannot close a KEEP
    assert "RML is not finalized" in refused()["next"]
    record.write_text("{}", encoding="utf-8")  # no identity inside the record
    assert "RML is not finalized" in refused()["next"]
    record.write_text(json.dumps({**_trajectory("POSITIVE_UNDER_CONTRACT"), "decision": {"decision_ref": f"{EXP}/../other/decision.md", "outcome": ["bad"]}}), encoding="utf-8")
    assert "RML is not finalized" in refused()["next"]  # traversal ref & non-string outcome rejected without TypeError
    record.write_text(json.dumps(_trajectory("POSITIVE_UNDER_CONTRACT")), encoding="utf-8")
    good = index.read_text(encoding="utf-8")
    index.write_text('{"trajectories": "x"}', encoding="utf-8")
    assert "malformed" in refused()["detail"]
    index.write_text(good, encoding="utf-8")
    (tmp_path / "research_memory/policies").mkdir(parents=True, exist_ok=True)
    (tmp_path / "research_memory/policies/other.json").write_text("{}", encoding="utf-8")
    assert "research_memory/policies/other.json" in refused()["files"]  # unrelated RML draft never committed
    (tmp_path / "research_memory/policies/other.json").unlink()
    (tmp_path / "stray.txt").write_text("x", encoding="utf-8")
    _sh(tmp_path, "add", "stray.txt")
    assert refused()["staged"] == ["stray.txt"] and _sh(tmp_path, "rev-parse", "HEAD") == head


def test_stage3_push_allowlist_and_a2_receipt_paths(tmp_path):
    from molgap.research_memory.paths import file_digest
    _git_repo(tmp_path)
    check = lambda: cli_close.validate_push_allowlist(tmp_path, "experiments/q", "molgap-desktop")

    def commit(files, message):
        for rel, data in files.items():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes(data)
        _sh(tmp_path, "add", "-A")
        _sh(tmp_path, "commit", "-q", "-m", message)
    commit({"experiments/q/note.md": b"x", "research_memory/x.json": b"x", "CURRENT_STATE.md": b"x"}, "allowed")
    assert check() == []
    big = b"x" * (2 * 1024 * 1024 + 1)
    commit({"tools/x.py": b"x", "experiments/q/w.PT": b"x", "research_memory/gone.json": big}, "bad")
    for rel in ("experiments/q/w.PT", "research_memory/gone.json"):
        (tmp_path / rel).unlink()
    commit({}, "removed again")  # the endpoint diff is clean of them; the history is not
    assert set(check()) == {"outside allowlist: tools/x.py", "forbidden suffix: experiments/q/w.PT", "over 2097152 bytes: research_memory/gone.json"}
    assert cli_close.validate_push_allowlist(tmp_path, "experiments/q", "molgap-desktop", remote="nowhere")[0].startswith("cannot diff")
    for text in (":100644 100644 a b M\0path", ":100644 100644 a b M\0\0", ":100644 100644 a b M\0"):  # truncated or pathless records fail closed
        with pytest.raises(ValueError):
            cli_close._raw_entries(text)
    assert cli_close._raw_entries("") == []
    good = {rel: {"sha" + "256": file_digest(tmp_path / rel)} for rel in ("tools/x.py", "CURRENT_STATE.md")}
    receipt = tmp_path / "receipt.json"
    for entries, kept in ((good, ["tools/x.py", "CURRENT_STATE.md"]), ({**good, "../x": {}, "C:/x": {}, "/x": {}}, ["tools/x.py", "CURRENT_STATE.md"]), ([], [])):
        receipt.write_text(json.dumps({"a2_dirty_paths": entries}), encoding="utf-8")
        assert cli_close._verified_a2_allow_dirty_paths(tmp_path, receipt) == kept
    (tmp_path / "CURRENT_STATE.md").write_bytes(b"edited")
    receipt.write_text(json.dumps({"a2_dirty_paths": good}), encoding="utf-8")
    assert cli_close._verified_a2_allow_dirty_paths(tmp_path, receipt) == ["tools/x.py"]


def test_stage3_close_merges_branch_and_resumes_from_real_postconditions(capsys, tmp_path, payload, monkeypatch):
    from molgap.research_memory.paths import file_digest
    remote, wt = _close_repo(tmp_path, payload, shim=monkeypatch, branch="codex/exp/q")
    branch, head, gate = ("--branch", "codex/exp/q"), _sh(tmp_path, "rev-parse", "HEAD"), tmp_path / "gate_out.json"
    put = lambda **reclaim: gate.write_text(json.dumps({"ok": True, "gates": [], "reclaim": reclaim or None}), encoding="utf-8")
    # Target-only README edit after fork must not trigger a false dry-run violation on branch.
    (tmp_path / "README.md").write_text("target moved\n", encoding="utf-8")
    _sh(tmp_path, "add", "README.md")
    _sh(tmp_path, "commit", "-q", "-m", "target readme")
    _sh(tmp_path, "push", "-q", "origin", "molgap-desktop")
    head = _sh(tmp_path, "rev-parse", "HEAD")
    code, out = _close(capsys, tmp_path, "KEEP", *branch, execute=False)
    assert code == 0 and out["pending"] == ["rml_terminal", "git", "gate", "push"] and out["next_argv"][:1] == ["close"] and out["next_argv"][-1] == "--execute"
    assert "--branch codex/exp/q" in out["next"]
    (wt / "junk.txt").write_text("x", encoding="utf-8")  # leftovers in the worktree are never forced away
    code, out = _close(capsys, tmp_path, "KEEP", *branch)
    assert code == 1 and out["state"] == "BLOCKED" and "junk.txt" in str(out["files"]) and wt.exists() and _sh(tmp_path, "rev-parse", "HEAD") == head
    assert not (tmp_path / "clean_env.txt").exists()  # refused before the terminal pipeline ran
    (wt / "junk.txt").unlink()
    put(status="PARTIAL")  # an unrecognized reclaim status is a failure
    code, out = _close(capsys, tmp_path, "KEEP", *branch)
    assert code == 1 and out["state"] == "CLOSED_RECLAIM_FAILED" and "reclaim_storage.py" in out["next"] and not wt.exists()
    assert out["steps_skipped"] == [] and out["steps_run"] == ["rml_terminal", "refresh", "git", "gate"]
    assert (tmp_path / "clean_env.txt").read_text(encoding="utf-8") == "unset" and (tmp_path / EXP / "experiment.json").is_file()
    put(status="CLEAN", low_disk_warning=True)
    _sh(tmp_path, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    code, out = _close(capsys, tmp_path, "KEEP", *branch)
    assert (code, out["state"], out["steps_skipped"], out["steps_run"]) == (1, "PUSH_PENDING", ["rml_terminal", "git"], ["gate"]) and out["low_disk_warning"]
    assert out["next_argv"][-2:] == ["--execute", "--push"]
    _sh(tmp_path, "remote", "set-url", "origin", str(remote))
    gate.write_text(json.dumps({"ok": False, "gates": []}), encoding="utf-8")  # a cached gate is not asked again
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/x.py").write_text("x", encoding="utf-8")
    receipt = tmp_path.parent / f"{tmp_path.name}_receipt.json"  # outside the checkout: it must not dirty the tree
    receipt.write_text(json.dumps({"a2_dirty_paths": {"tools/x.py": {"sha" + "256": file_digest(tmp_path / "tools/x.py")}}}), encoding="utf-8")
    (tmp_path / "tools/x.py.bak").write_text("x", encoding="utf-8")  # a prefix match would have excused this
    code, out = _close(capsys, tmp_path, "KEEP", *branch, "--baseline-receipt", str(receipt))
    assert out["state"] == "GATE_FAILED"
    (tmp_path / "tools/x.py.bak").unlink()
    code, out = _close(capsys, tmp_path, "KEEP", *branch, "--baseline-receipt", str(receipt))
    assert (code, out["state"], out["steps_skipped"], out["steps_run"]) == (0, "CLOSED", ["rml_terminal", "git", "gate"], ["push"]) and out["low_disk_warning"]
    assert _sh(remote, "rev-parse", "molgap-desktop") == _sh(tmp_path, "rev-parse", "HEAD")
    put(status="CLEAN")
    _sh(tmp_path, "commit", "-q", "--allow-empty", "-m", "later")
    other_tip = _sh(remote, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit-tree", "-m", "elsewhere", "4b825dc642cb6eb9a060e54bf8d69288fbee4904")
    _sh(remote, "update-ref", "refs/heads/molgap-desktop", other_tip)  # the live remote moved to a commit we never saw
    assert _close(capsys, tmp_path, "KEEP", *branch)[1]["state"] == "PUSH_PENDING"
    assert _sh(remote, "rev-parse", "molgap-desktop") == other_tip
    for url in (str(remote), str(tmp_path / "second.git")):  # two push URLs: nothing says where the push would go
        _sh(tmp_path, "remote", "set-url", "--add", "--push", "origin", url)
    assert _close(capsys, tmp_path, "KEEP", *branch)[1]["state"] == "PUSH_BLOCKED"
    # Two bare remotes at the same tip with custom pushurl + pushInsteadOf: probe and push hit the same endpoint.
    push_a, push_b = tmp_path.parent / f"{tmp_path.name}_push_a.git", tmp_path.parent / f"{tmp_path.name}_push_b.git"
    for dest in (push_a, push_b):
        shutil.copytree(remote, dest)
        _sh(tmp_path, "push", "-q", "-f", str(dest), "HEAD^:refs/heads/molgap-desktop")
    _sh(tmp_path, "config", "--unset-all", "remote.origin.pushurl")
    _sh(tmp_path, "config", "remote.origin.pushurl", str(push_a))
    _sh(tmp_path, "config", f"url.{push_b.as_posix()}.pushInsteadOf", str(push_a))
    code, out = _close(capsys, tmp_path, "KEEP", *branch)  # explicit pushurl beats pushInsteadOf -> push_a only
    assert code == 0 and out["state"] == "CLOSED" and _sh(push_a, "rev-parse", "molgap-desktop") == _sh(tmp_path, "rev-parse", "HEAD")
    assert _sh(push_b, "rev-parse", "molgap-desktop") != _sh(tmp_path, "rev-parse", "HEAD")
    _sh(tmp_path, "config", "--unset-all", "remote.origin.pushurl")
    _sh(tmp_path, "remote", "set-url", "origin", str(push_a))  # no pushurl: pushInsteadOf rewrites origin -> push_b
    _sh(tmp_path, "commit", "-q", "--allow-empty", "-m", "rewrite_check")
    code, out = _close(capsys, tmp_path, "KEEP", *branch)
    assert code == 0 and out["state"] == "CLOSED" and _sh(push_b, "rev-parse", "molgap-desktop") == _sh(tmp_path, "rev-parse", "HEAD")
    assert _sh(push_a, "rev-parse", "molgap-desktop") != _sh(tmp_path, "rev-parse", "HEAD")


def test_stage3_close_inconclusive_archive_conflict_and_inprogress_guard(capsys, tmp_path, payload, monkeypatch):
    remote, _ = _close_repo(tmp_path, payload, shim=monkeypatch, target="archive", outcome="INCONCLUSIVE")
    route, noop, inputs = ("--route", "archive"), tmp_path / "shim_noop", tmp_path.parent / f"{tmp_path.name}_inputs"
    traj, term = inputs / "trajectory.json", inputs / "terminal.json"
    saved = traj.read_text(encoding="utf-8"), term.read_text(encoding="utf-8")
    traj.write_text("{}", encoding="utf-8")  # no identity: never enough
    assert "trajectory_id" in _blocked(capsys, tmp_path, "INCONCLUSIVE", *route)["next"]
    traj.write_text(saved[0], encoding="utf-8")
    term.write_text(json.dumps(_trajectory("NEGATIVE_UNDER_CONTRACT")), encoding="utf-8")  # another verdict's outcome
    assert "verdict" in _blocked(capsys, tmp_path, "INCONCLUSIVE", *route)["next"]
    term.write_text(json.dumps({**_trajectory("INCONCLUSIVE"), "trajectory_id": "T-other"}), encoding="utf-8")
    assert "trajectory_id" in _blocked(capsys, tmp_path, "INCONCLUSIVE", *route)["next"]
    term.write_text(saved[1], encoding="utf-8")
    noop.write_text("x", encoding="utf-8")
    code, out = _close(capsys, tmp_path, "INCONCLUSIVE", *route)
    assert code == 1 and out["state"] == "RML_FAILED"  # exit 0 without a finalized record is not success
    noop.unlink()
    _sh(tmp_path, "remote", "set-url", "origin", str(tmp_path / "missing.git"))
    code, out = _close(capsys, tmp_path, "INCONCLUSIVE", *route)
    assert out["state"] == "PUSH_PENDING" and "--route archive" in out["next"] and out["steps_run"] == ["rml_terminal", "refresh", "git", "gate"]
    argv = json.loads((tmp_path / "gate_argv.json").read_text(encoding="utf-8"))
    assert {"--no-reclaim", "--require-archived"} <= set(argv) and (tmp_path / "clean_env.txt").read_text(encoding="utf-8") == "0"
    _sh(tmp_path, "remote", "set-url", "origin", str(remote))
    assert _close(capsys, tmp_path, "INCONCLUSIVE", *route)[1]["state"] == "CLOSED"
    # A conflicting merge stops cleanly; a merge in progress and a held lock are never touched.
    other = tmp_path.parent / f"{tmp_path.name}_other"
    other.mkdir()
    _, wt = _close_repo(other, payload, branch="codex/exp/q")
    (wt / "outside.py").write_text("x", encoding="utf-8")
    _sh(wt, "add", "outside.py")
    _sh(wt, "commit", "-q", "-m", "outside")
    code, out = _close(capsys, other, "KEEP", "--branch", "codex/exp/q", execute=False)
    assert code == 1 and "outside allowlist: outside.py" in out["violations"]  # seen before anything changes
    (other / "CURRENT_STATE.md").write_text("synth_q on target\n", encoding="utf-8")
    lock = other / _sh(other, "rev-parse", "--git-path", "molgap_close.lock")
    lock.write_text("x", encoding="utf-8")
    assert "another close" in _blocked(capsys, other, "KEEP", "--branch", "codex/exp/q")["next"] and lock.exists()
    lock.unlink()
    code, out = _close(capsys, other, "KEEP", "--branch", "codex/exp/q")
    merge_head = other / _sh(other, "rev-parse", "--git-path", "MERGE_HEAD")
    assert (code, out["state"]) == (1, "MERGE_CONFLICT") and not merge_head.exists() and wt.exists() and not lock.exists()
    subprocess.run(["git", "-C", str(other), "merge", "--no-edit", "codex/exp/q"], capture_output=True, check=False)
    assert "in-progress" in _blocked(capsys, other, "KEEP", "--branch", "codex/exp/q")["next"] and merge_head.exists()


def test_real_world_adapter_remote_status_legacy_layout_and_slim_archive_close(capsys, tmp_path, payload, monkeypatch):
    import importlib.util
    load_mod = lambda rel, name: (spec := importlib.util.spec_from_file_location(name, REPO_ROOT / rel)) and (mod := importlib.util.module_from_spec(spec)) and (spec.loader.exec_module(mod) or mod)
    kaggle_adapter = REPO_ROOT / "platforms/kaggle/adapter.py"
    if not kaggle_adapter.is_file():
        pytest.skip("Kaggle adapter is absent from this isolated checkout")
    k_mod = load_mod("platforms/kaggle/adapter.py", "k_adp")
    # Bug 1: legacy kernel lookup via receipt + scheduler_status mapping
    art = tmp_path / "arts"
    rec = art / "runs/lrid-vram/v1/operations/launch_receipt.json"
    rec.parent.mkdir(parents=True)
    rec.write_text(json.dumps({"canonical_platform_reference": {"value": "acct1/real-slug"}}), encoding="utf-8")
    prof = tmp_path / "profile.json"
    prof.write_text(json.dumps({"artifact_root": str(art)}), encoding="utf-8")
    assert k_mod._resolve_kaggle_kernel({"logical_run_id": "lrid-vram", "attempt_id": "v1", "machine_profile": str(prof)}, tmp_path, ["c"]) == ("acct1", "real-slug")
    # Bugs 4 & 5: output_manifest.json + PAUSED.json + nested experiment/<arm>/ + canonical_trace.json + _count_arm_files
    ret = tmp_path / "ret"
    for aid, status in (("control", "complete"), ("cand", "complete")):
        d = ret / "experiment" / aid
        d.mkdir(parents=True)
        (d / "output_manifest.json").write_text(json.dumps({"progress": {"status": status}, "costs": [{"metric": "wall_seconds", "value": 123.5}]}), encoding="utf-8")
        (d / "canonical_trace.json").write_text(json.dumps({"metric_semantics": {"ema_dev_metric": {"unit": "eV"}}, "observations": [{"ema_dev_metric": 0.11}, {"ema_dev_metric": 0.095}]}), encoding="utf-8")
        (d / "selected_model.pt").write_bytes(b"w" * 7)
    counts = k_mod._count_arm_files(ret, ["control", "cand"])
    assert counts["control"]["files"] == 3 and counts["control"]["bytes"] > 7
    legacy_spec = {"format": "legacy-exp", "profile": {"platform": "kaggle", "hardware": "T4x2"}, "arms": [{"arm_id": "control"}, {"arm_id": "cand"}]}
    pack = cli_platform.build_evidence_pack(REPO_ROOT, "experiments/q", ret, legacy_spec)
    assert pack["arms"]["control"]["state"] == "COMPLETE" and pack["arms"]["control"]["wall_seconds"] == 123.5
    assert pack["arms"]["control"]["log_best_dev_mae"] == {"key": "ema_dev_metric", "value": 0.095, "unit": "eV"}
    (ret / "experiment/cand/output_manifest.json").unlink()
    (ret / "experiment/cand/PAUSED.json").write_text(json.dumps({"reason": "timeout"}), encoding="utf-8")
    assert k_mod._read_arm_state(ret / "experiment/cand", tmp_path)["state"] == "PAUSED"
    # Bug 3: legacy git checkout without platforms/kaggle/adapter.py falls back to main checkout adapter
    leg_wt = tmp_path / "legacy_wt"
    (leg_wt / ".git").mkdir(parents=True)
    (leg_wt / "experiments/leg").mkdir(parents=True)
    (leg_wt / "experiments/leg/experiment.json").write_text(json.dumps(legacy_spec), encoding="utf-8")
    assert cli_platform._load_validated_spec(leg_wt, "experiments/leg")[2].resolve() == kaggle_adapter.resolve()
    # Real-world Bug 6: slimmed archive branch STOP closure runs from molgap-desktop & replay_pool.json > 2MB allowed
    repo = tmp_path / "slim_repo"
    repo.mkdir()
    remote, wt = _close_repo(repo, payload, shim=monkeypatch, branch="codex/exp/q", outcome="NEGATIVE_UNDER_CONTRACT")
    arch_wt = tmp_path / "arch_wt"
    _sh(repo, "worktree", "add", "-q", "-b", "archive", str(arch_wt))
    (arch_wt / "ARCHIVE_INDEX.md").write_text("# slim\n", encoding="utf-8")
    (arch_wt / "README.md").write_text("slimmed archive\n", encoding="utf-8")
    _sh(arch_wt, "add", "-A")
    _sh(arch_wt, "commit", "-q", "-m", "slim archive")
    _sh(arch_wt, "push", "-q", "-u", "origin", "archive")
    # Running STOP from slimmed archive worktree must redirect to molgap-desktop
    assert "molgap-desktop" in _blocked(capsys, arch_wt, "STOP", "--branch", "codex/exp/q")["next"]
    # Running STOP from molgap-desktop before import must ask for import-closure
    assert "import-closure" in _blocked(capsys, repo, "STOP", "--branch", "codex/exp/q")["next"]
    # Import experiment files onto molgap-desktop and have terminal-pipeline emit >2MB replay_pool.json, then close STOP end-to-end
    _sh(repo, "checkout", "codex/exp/q", "--", EXP)
    shim_py = repo.parent / f"{repo.name}_shim/molgap/research_memory/__main__.py"
    shim_py.write_text(shim_py.read_text(encoding="utf-8") + '\n(repo / "research_memory/derived/replay_pool.json").write_bytes(b" " * (2 * 1024 * 1024 + 10))\n', encoding="utf-8")
    (repo / "gate_out.json").write_text(json.dumps({"ok": True, "gates": [], "reclaim": {"status": "CLEAN"}}), encoding="utf-8")
    code, out = _close(capsys, repo, "STOP", "--branch", "codex/exp/q")
    assert code == 0 and out["state"] == "CLOSED" and out["target_branch"] == "archive" and not wt.exists()
    assert cli_close._is_ancestor(repo, "codex/exp/q", "archive")
    assert _sh(remote, "rev-parse", "archive") == _sh(arch_wt, "rev-parse", "HEAD")
    assert _sh(remote, "rev-parse", "molgap-desktop") == _sh(repo, "rev-parse", "HEAD")
    # Round 2 Blocker A: import-closure honors verified A2 baseline-receipt dirty allowlist (while rejecting edited files)
    from molgap.research_memory.paths import file_digest
    (repo / "platforms/ims").mkdir(parents=True, exist_ok=True)
    a2_f = repo / "platforms/ims/a2.py"
    a2_f.write_text("# a2\n", encoding="utf-8")
    rec_path = tmp_path / "a2_rec.json"
    rec_path.write_text(json.dumps({"a2_dirty_paths": {"platforms/ims/a2.py": {"sha" + "256": file_digest(a2_f)}}}), encoding="utf-8")
    code_imp = cli.main(["import-closure", "--repo-root", str(repo), "--experiment", "synth_q", "--source-branch", "codex/exp/q", "--baseline-receipt", str(rec_path)])
    imp_out = json.loads(capsys.readouterr().out)
    assert code_imp == 0 and imp_out["checks"]["worktree_clean"] is True and imp_out["checks"]["dirty"] == []
    a2_f.write_text("# edited\n", encoding="utf-8")
    cli.main(["import-closure", "--repo-root", str(repo), "--experiment", "synth_q", "--source-branch", "codex/exp/q", "--baseline-receipt", str(rec_path)])
    imp_dirty = json.loads(capsys.readouterr().out)
    assert imp_dirty["checks"]["worktree_clean"] is False and any("platforms/ims/a2.py" in x for x in imp_dirty["checks"]["dirty"])
    # Control CLOSED + candidate POSITIVE_BELOW_GATE must satisfy STOP but NOT KEEP
    ctrl_rec = repo / EXP / "control/rml_finalized/trajectory.json"
    ctrl_rec.parent.mkdir(parents=True, exist_ok=True)
    ctrl_rec.write_text(json.dumps({"trajectory_id": "T-ctrl", "decision": {"decision_ref": f"{EXP}/decision.md", "outcome": "CLOSED"}}), encoding="utf-8")
    (repo / EXP / "rml_finalized/trajectory.json").write_text(json.dumps({"trajectory_id": "T-cand", "decision": {"decision_ref": f"{EXP}/decision.md", "outcome": "POSITIVE_BELOW_GATE"}}), encoding="utf-8")
    (repo / "research_memory/derived/trajectory_index.json").write_text(json.dumps({"trajectories": [
        {"trajectory_id": "T-ctrl", "outcome": "CLOSED", "decision_ref": f"{EXP}/decision.md", "record_path": f"{EXP}/control/rml_finalized/trajectory.json"},
        {"trajectory_id": "T-cand", "outcome": "POSITIVE_BELOW_GATE", "decision_ref": f"{EXP}/decision.md", "record_path": f"{EXP}/rml_finalized/trajectory.json"}]}), encoding="utf-8")
    assert cli_platform._rml_is_finalized(repo, EXP, {}, "STOP") and not cli_platform._rml_is_finalized(repo, EXP, {}, "KEEP")
    # Round 2 Bug B: molgap-training-log-v1 train_log.jsonl keys (development_mae_eV / best_development_mae_eV) + canonical_trace fallback
    v1_ret = tmp_path / "v1_ret"
    for aid, best_v in (("control", 0.0977), ("cand", 0.0991)):
        d = v1_ret / aid
        d.mkdir(parents=True)
        (d / "train_log.jsonl").write_text(json.dumps({"format": "molgap-training-log-v1", "development_mae_eV": best_v + 0.01, "best_development_mae_eV": best_v, "train_live_mae_eV": 0.04}) + "\n", encoding="utf-8")
        (d / "output_manifest.json").write_text(json.dumps({"progress": {"status": "complete"}}), encoding="utf-8")
    v1_pack = cli_platform.build_evidence_pack(REPO_ROOT, "experiments/q", v1_ret, legacy_spec)
    assert v1_pack["arms"]["control"]["log_best_dev_mae"] == {"key": "best_development_mae_eV", "value": 0.0977, "unit": "eV"}


def test_ims_remote_status_handles_stages_and_submit_unknown():
    adapter = REPO_ROOT / "platforms/ims/adapter.py"
    if not adapter.is_file():
        pytest.skip("IMS adapter is absent from this isolated checkout")
    import importlib.util
    spec = importlib.util.spec_from_file_location("ims_status_plugin", adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._parse_ims_remote_status({"status": "NOT_STAGED"}, ["a"], "r1")[0] == "UNKNOWN"
    assert module._parse_ims_remote_status({"submission": {"status": "submitted"}, "stages": {"prep": {"status": "completed"}, "train": {"status": "paused"}, "eval": None}}, ["a"], "r1")[0] == "PAUSED"
    assert module._parse_ims_remote_status({"submission": {"status": "submitted"}, "stages": {"prep": {"status": "completed"}, "train": None}}, ["a"], "r1")[0] == "RUNNING"
    assert module._parse_ims_remote_status({"submission": {"status": "submitted"}, "stages": {"train": {"status": "completed"}}}, ["a"], "r1")[0] == "COMPLETE"
    uncertain = {"submission": {"status": "submit_unknown"}, "stages": {"train": {"status": "failed"}}}
    assert module._parse_ims_remote_status(uncertain, ["a"], "r1")[0] == "UNKNOWN"


def test_colab_adapter_never_doubles_a_runtime_and_reports_capacity_and_loss(tmp_path: Path, monkeypatch, capsys):
    if not (REPO_ROOT / "platforms/colab/adapter.py").is_file(): pytest.skip("colab adapter absent")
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
    if not (REPO_ROOT / "platforms/colab/adapter.py").is_file(): pytest.skip("colab adapter absent")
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
    if not (REPO_ROOT / "platforms/colab/resource_monitor.py").is_file(): pytest.skip("colab platform absent")
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monitor = importlib.import_module("platforms.colab.resource_monitor")
    facts = json.loads((REPO_ROOT / "platforms/colab/resources.json").read_text(encoding="utf-8"))
    assert (facts["gpus"], facts["vram_gb"], facts["wall_cap_h"], facts["monitor"], facts["quota"]) == (1, 80, None, True, True) and "opt_in" not in facts
    alert = lambda rule, target, detail: (rule, target, str(detail))
    rows = [{"id": "a", "balance": 90.0, "rate_hourly": 5.3, "gpus": ["T4"], "error": None, "active": [{"name": "r1", "accelerator": "A100"}]},
            {"id": "b", "balance": 6.77, "rate_hourly": 0.0, "gpus": [], "error": None, "active": []},
            {"id": "c", "balance": None, "rate_hourly": None, "gpus": [], "error": "token expired", "active": []}]
    reply = {"ok": True, "accounts": rows, "a100_cu_per_hour": 6.77}
    monkeypatch.setattr(monitor.adapter, "_bridge", lambda op, body: reply)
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


def test_close_refuses_while_another_checkout_names_the_worktree(capsys, tmp_path, payload, monkeypatch):
    """U10: no other checkout may name, by absolute path, the worktree close is about to remove."""
    remote, wt = _close_repo(tmp_path, payload, shim=monkeypatch, branch="codex/exp/q")
    other = tmp_path.parent / f"{tmp_path.name}_other"
    _sh(tmp_path, "worktree", "add", "-q", "-b", "other", str(other))
    (other / "train.py").write_text(f'import sys\nsys.path.insert(0, "{wt.as_posix()}")\n', encoding="utf-8")  # untracked, like the acc1 case
    for execute in (False, True):
        out = _close(capsys, tmp_path, "KEEP", "--branch", "codex/exp/q", execute=execute)[1]
        assert out["state"] == "BLOCKED" and "train.py" in str(out["referenced_by"]) and wt.exists()
    (other / "train.py").unlink()
    assert _close(capsys, tmp_path, "KEEP", "--branch", "codex/exp/q", execute=False)[1]["state"] == "DRY_RUN"


def test_close_refuses_a_decision_edited_after_publish(capsys, tmp_path, payload):
    """W5: the hash RML recorded for decision.md must still match it, LF or CRLF."""
    from molgap.research_memory.paths import file_digest
    _close_repo(tmp_path, payload)
    decision = tmp_path / EXP / "decision.md"
    decision.write_bytes(b"verdict\nline two\n")
    (tmp_path / EXP / "rml_finalized/finalization.json").write_text(json.dumps({"input_artifact_hashes": {f"{EXP}/decision.md": file_digest(decision)}}), encoding="utf-8")
    assert _close(capsys, tmp_path, "KEEP", execute=False)[1]["steps"]["frozen"] is True
    _sh(tmp_path, "add", "-f", f"{EXP}/decision.md")
    _sh(tmp_path, "commit", "-q", "-m", "decision")  # the CRLF tolerance holds only for the committed file
    decision.write_bytes(b"verdict\r\nline two\r\n")  # a Windows checkout of the same text is not drift
    assert _close(capsys, tmp_path, "KEEP", execute=False)[1]["state"] == "DRY_RUN"
    decision.write_bytes(b"verdict changed\n")
    for execute in (False, True):
        out = _close(capsys, tmp_path, "KEEP", execute=execute)[1]
        assert out["state"] == "BLOCKED" and out["changed"] == [f"{EXP}/decision.md"]


def test_close_accepts_a_hand_queued_layout(capsys, tmp_path):
    """Task 7: no experiment.json, only decision.md and the RML records a scheduler-queued run leaves; close runs without arms or an adapter."""
    _git_repo(tmp_path)
    (tmp_path / EXP / "rml/rml_finalized").mkdir(parents=True)
    (tmp_path / EXP / "decision.md").write_text("decision\n", encoding="utf-8")
    record = f"{EXP}/rml/rml_finalized/trajectory.json"
    (tmp_path / record).write_text(json.dumps(_trajectory("POSITIVE_UNDER_CONTRACT")), encoding="utf-8")
    (tmp_path / "research_memory/derived").mkdir(parents=True)
    (tmp_path / "research_memory/derived/trajectory_index.json").write_text(json.dumps({"trajectories": [
        {"trajectory_id": TID, "outcome": "POSITIVE_UNDER_CONTRACT", "decision_ref": f"{EXP}/decision.md", "record_path": record}]}), encoding="utf-8")
    (tmp_path / "CURRENT_STATE.md").write_text("synth_q: closed\n", encoding="utf-8")
    (tmp_path / "gate_out.json").write_text(json.dumps({"ok": True, "gates": [], "reclaim": None}), encoding="utf-8")
    _sh(tmp_path, "add", "-A")
    _sh(tmp_path, "commit", "-q", "-m", "experiment")
    _sh(tmp_path, "push", "-q")
    code, out = _close(capsys, tmp_path, "KEEP", execute=False)
    assert (code, out["state"], out["steps"]["published"]) == (0, "DRY_RUN", True)
    code, out = _close(capsys, tmp_path, "KEEP")
    assert (code, out["state"]) == (0, "CLOSED")


def test_close_execute_registers_and_never_pushes_without_the_push_step(capsys, tmp_path, payload, monkeypatch):
    remote, wt = _close_repo(tmp_path, payload, shim=monkeypatch, branch="codex/exp/q")
    pushed, branch = _sh(remote, "rev-parse", "molgap-desktop"), ("--branch", "codex/exp/q")
    code, out = _close(capsys, tmp_path, "KEEP", *branch, push=False)
    assert (code, out["state"], out["steps_run"]) == (0, "REGISTERED", ["rml_terminal", "refresh"]) and out["next_argv"][-1] == "--push"
    assert out["next_needs_user_yes"]
    assert wt.exists() and not (tmp_path / "gate_argv.json").exists() and _sh(remote, "rev-parse", "molgap-desktop") == pushed
    assert _sh(tmp_path, "log", "-1", "--format=%s") == f"Close {EXP} (KEEP)"
    code, out = _close(capsys, tmp_path, "KEEP", *branch)
    assert (code, out["state"]) == (0, "CLOSED") and not wt.exists() and _sh(remote, "rev-parse", "molgap-desktop") != pushed


def test_close_merges_into_the_branch_it_is_told_to(capsys, tmp_path):
    """A route test closes into its own branch: --target-branch replaces the fixed molgap-desktop."""
    _git_repo(tmp_path, "infra-scratch")
    (tmp_path / EXP / "rml/rml_finalized").mkdir(parents=True)
    (tmp_path / EXP / "decision.md").write_text("decision\n", encoding="utf-8")
    record = f"{EXP}/rml/rml_finalized/trajectory.json"
    (tmp_path / record).write_text(json.dumps(_trajectory("POSITIVE_UNDER_CONTRACT")), encoding="utf-8")
    (tmp_path / "research_memory/derived").mkdir(parents=True)
    (tmp_path / "research_memory/derived/trajectory_index.json").write_text(json.dumps({"trajectories": [
        {"trajectory_id": TID, "outcome": "POSITIVE_UNDER_CONTRACT", "decision_ref": f"{EXP}/decision.md", "record_path": record}]}), encoding="utf-8")
    (tmp_path / "CURRENT_STATE.md").write_text("synth_q: closed\n", encoding="utf-8")
    (tmp_path / "gate_out.json").write_text(json.dumps({"ok": True, "gates": [], "reclaim": None}), encoding="utf-8")
    _sh(tmp_path, "add", "-A")
    _sh(tmp_path, "commit", "-q", "-m", "experiment")
    _sh(tmp_path, "push", "-q")
    code, out = _close(capsys, tmp_path, "KEEP", "--target-branch", "infra-scratch", execute=False)
    assert (code, out["state"], out["steps"]["published"]) == (0, "DRY_RUN", True)
    code, out = _close(capsys, tmp_path, "KEEP", "--target-branch", "infra-scratch")
    assert (code, out["state"]) == (0, "CLOSED")


def test_close_accepts_a_small_experiment_with_only_decision_md(capsys, tmp_path, monkeypatch):
    """Real closure gate: nothing to publish or reclaim; full scale needs a trajectory; a paused pair arm still blocks."""
    monkeypatch.setenv("MOLGAP_VAULT_ROOT", str(tmp_path.parent / f"{tmp_path.name}_vault"))
    monkeypatch.setenv("MOLGAP_VAULT_AUTOREFRESH", "0")
    _git_repo(tmp_path)
    (tmp_path / "platforms/local/close_experiment_gate.py").unlink()  # close then runs the real gate
    (tmp_path / EXP).mkdir(parents=True)
    (tmp_path / EXP / "decision.md").write_text("decision\n", encoding="utf-8")
    (tmp_path / "CURRENT_STATE.md").write_text("nothing here\n", encoding="utf-8")
    for declared, required in (({}, True), ({"train_rows": 3_250_000}, True),
                               ({"train_rows": 500_000, "recommended_model_change": True}, True),
                               ({"train_rows": 500_000}, False)):
        (tmp_path / EXP / "recipe.json").write_text(json.dumps(declared), encoding="utf-8")
        assert current_state_missing(tmp_path, tmp_path / EXP, ("synth_q",)) is required, declared

    def commit(message):
        _sh(tmp_path, "add", "-A")
        _sh(tmp_path, "commit", "-q", "-m", message)
        _sh(tmp_path, "push", "-q")

    (tmp_path / EXP / "recipe.json").write_text('{"train_rows": 3250000}', encoding="utf-8")
    commit("full scale")
    assert "trajectory.json" in _blocked(capsys, tmp_path)["next"]
    (tmp_path / EXP / "recipe.json").write_text('{"train_rows": 500000}', encoding="utf-8")
    (tmp_path / EXP / "pair.json").write_text("{}", encoding="utf-8")
    commit("small pair")
    status = _retrieved(tmp_path) / "status.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(json.dumps({"status": {"arm": {"paused": True, "complete": False}}}), encoding="utf-8")
    assert "paused" in _blocked(capsys, tmp_path)["next"]
    status.unlink()
    code, out = _close(capsys, tmp_path, "KEEP")
    assert (code, out["state"]) == (0, "CLOSED"), out


def test_close_a_pair_experiment_waits_for_its_kernel_verdict(capsys, tmp_path):
    """Task 7: a pair experiment (pair.json, rml/trajectory.json still ACTIVE, no experiment.json) closes from the retrieve folder; a paused arm blocks."""
    _git_repo(tmp_path)
    (tmp_path / EXP / "rml").mkdir(parents=True)
    (tmp_path / EXP / "decision.md").write_text("decision\n", encoding="utf-8")
    (tmp_path / EXP / "pair.json").write_text("{}", encoding="utf-8")
    (tmp_path / EXP / "rml/trajectory.json").write_text(json.dumps(_trajectory("ACTIVE")), encoding="utf-8")
    (tmp_path / "CURRENT_STATE.md").write_text("synth_q: closed\n", encoding="utf-8")
    _sh(tmp_path, "add", "-A")
    _sh(tmp_path, "commit", "-q", "-m", "experiment")
    run = tmp_path.parent / f"{tmp_path.name}_dest/run1"
    run.mkdir(parents=True)
    inputs = tmp_path.parent / f"{tmp_path.name}_inputs"
    inputs.mkdir()
    for name, outcome in (("trajectory", "ACTIVE"), ("terminal", "POSITIVE_UNDER_CONTRACT")):
        (inputs / f"{name}.json").write_text(json.dumps(_trajectory(outcome)), encoding="utf-8")
    for status in ({"a": {"complete": True}, "b": {"paused": True}}, {"a": {"complete": True}, "b": {"complete": True}}):
        (run / "status.json").write_text(json.dumps({"status": status}), encoding="utf-8")
        code, out = _close(capsys, tmp_path, "KEEP", "--retrieved-root", str(run.parent), execute=False)
        assert (code, out["state"]) == ((1, "BLOCKED") if "paused" in json.dumps(status) else (0, "DRY_RUN"))
    assert out["pending"][0] == "rml_terminal"


def test_close_accepts_the_pair_retrieve_destination(capsys, tmp_path, payload):
    """U4: pair.py retrieve --destination D leaves <run>/status.json beside <run>/<arm>/; close takes D as is."""
    _close_repo(tmp_path, payload)
    run = tmp_path.parent / f"{tmp_path.name}_dest/run1"
    shutil.copytree(_retrieved(tmp_path), run)
    (run / "status.json").write_text(json.dumps({"status": {"ref": {"complete": True}, "cand": {"complete": True}}}), encoding="utf-8")
    assert cli_close._pair_run_folder(run.parent) == run and cli_close._pair_run_folder(run) == run
    code, out = _close(capsys, tmp_path, "KEEP", "--retrieved-root", str(run.parent), execute=False)
    assert (code, out["state"]) == (0, "DRY_RUN")


def test_vault_refresh_runs_from_the_primary_checkout(tmp_path, monkeypatch):
    """U12: a refresh started inside a temporary worktree must link the vault to the primary checkout."""
    import subprocess
    from molgap.research_memory import pipeline
    _git_repo(tmp_path)
    wt = tmp_path.parent / f"{tmp_path.name}_wt"
    _sh(tmp_path, "worktree", "add", "-q", "-b", "b", str(wt))
    vault = tmp_path.parent / f"{tmp_path.name}_vault"
    (vault / "_scripts").mkdir(parents=True)
    (vault / "_scripts/refresh_vault.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("MOLGAP_VAULT_ROOT", str(vault))
    monkeypatch.delenv("MOLGAP_VAULT_AUTOREFRESH", raising=False)
    real, seen = subprocess.run, []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda cmd, **kw: real(cmd, **kw) if cmd[0] == "git" else seen.append(kw["env"]["MOLGAP_REPO_ROOT"]))
    assert pipeline.refresh_vault(wt).startswith("ok")
    assert [Path(p).resolve() for p in seen] == [tmp_path.resolve()]


def test_gate_accepts_hand_queued_layout(tmp_path, monkeypatch):
    """U13: records in rml/rml_finalized and no train_config.json are a layout, not three false failures."""
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("gate_u13", REPO_ROOT / "platforms/local/close_experiment_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    exp = tmp_path / "experiments/q"
    (exp / "evidence").mkdir(parents=True)
    (exp / "rml/rml_finalized").mkdir(parents=True)
    (exp / "decision.md").write_text("decision\n", encoding="utf-8")
    (exp / "evidence/result.json").write_text("{}", encoding="utf-8")
    record = "experiments/q/rml/rml_finalized/trajectory.json"
    (tmp_path / record).write_text(json.dumps({"trajectory_id": "T-q"}), encoding="utf-8")
    index = tmp_path / "research_memory/derived/trajectory_index.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"trajectories": [{"trajectory_id": "T-q", "record_path": record}]}), encoding="utf-8")
    monkeypatch.setattr(gate, "run", lambda *a, **k: (0, ""))  # the frozen check itself is not under test
    args, meta = SimpleNamespace(verdict=None), gate.manual_layout(exp)
    assert meta["trajectory_id"] == "T-q"
    assert gate.gate_evidence(args, tmp_path, exp, meta)[0] == [] and gate.gate_rml(args, tmp_path, exp, meta)[0] == []
    index.write_text(json.dumps({"trajectories": []}), encoding="utf-8")  # an unindexed record is still a real failure
    assert gate.gate_rml(args, tmp_path, exp, meta)[0]
    (exp / "decision.md").unlink()
    assert gate.gate_evidence(args, tmp_path, exp, meta)[0] == ["decision.md"]


def test_reindex_lists_missing_experiments_and_is_idempotent(tmp_path, capsys):
    """W6: the index command names every unindexed folder once; a longer name is not hidden by a shorter indexed one."""
    from molgap import experiment_cli as cli
    for name, entry in (("pcqm_x", "README.md"), ("pcqm_x_long", "decision.md"), ("pcqm_b", "decision.md"), ("_hidden", "README.md"), ("empty", None)):
        (tmp_path / "experiments" / name).mkdir(parents=True)
        entry and (tmp_path / "experiments" / name / entry).write_text("x\n", encoding="utf-8")
    index = tmp_path / "experiments/README.md"
    index.write_text("# Experiments\n\n## Additional experiment records\n\n- [pcqm_x](pcqm_x/README.md)\n- [pcqm_z](pcqm_z/decision.md)\n\ntail text\n", encoding="utf-8")
    run = lambda *extra: (cli.main(["reindex", "--repo-root", str(tmp_path), *extra]), json.loads(capsys.readouterr().out))  # noqa: E731
    code, out = run()
    assert code == 0 and out["state"] == "DRY_RUN" and out["added"] == ["pcqm_b", "pcqm_x_long"] and "pcqm_b" not in index.read_text(encoding="utf-8")
    assert run("--execute")[1]["added"] == ["pcqm_b", "pcqm_x_long"]
    text = index.read_text(encoding="utf-8")
    assert text.index("(pcqm_b/") < text.index("(pcqm_x/") < text.index("(pcqm_x_long/") < text.index("(pcqm_z/") < text.index("tail text")
    assert run("--execute")[1]["added"] == [] and index.read_text(encoding="utf-8") == text


def test_modal_job_lifecycle_with_local_fake_bridge(tmp_path, capsys, monkeypatch):
    """Submit, pause, refuse a second submit, resume, retrieve and reject a damaged file; a local folder stands in for the Volume."""
    import importlib.util, shutil, subprocess, sys, tarfile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if not (root / "platforms/modal/adapter.py").is_file(): pytest.skip("modal platform absent")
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
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    if not (root / "platforms/modal/worker.py").is_file(): pytest.skip("modal platform absent")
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
