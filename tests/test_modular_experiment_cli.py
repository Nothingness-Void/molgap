"""New local commands delegate to the existing owners; no submission/model IO."""
from unittest.mock import Mock
import json

from molgap import experiment_cli as cli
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
    assert rc1 == rc2 == 0 and line1 == line2 and sub["state"] == "DRY_RUN"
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
    assert cli.fold_job_state({}) == "UNKNOWN"
    assert cli.fold_job_state({"a": {"state": "COMPLETE"}, "b": {"state": "UNKNOWN"}}) == "UNKNOWN"
    assert cli.fold_job_state({"a": {"state": "PAUSED"}, "b": {"state": "RUNNING"}}) == "RUNNING"
    assert cli.fold_job_state({"a": {"state": "COMPLETE"}, "b": {"state": "PAUSED"}}) == "PAUSED"
    assert cli.fold_job_state({"a": {"state": "COMPLETE"}, "b": {"state": "FAILED"}}) == "TERMINAL"
    monkeypatch.setattr(cli, "_local_gpu_preflight", lambda probe=None: (True, {"available": True, "util_pct": 5.0, "free_mib": 7000.0}))
    code = cli.main(["whoami", "--repo-root", str(REPO_ROOT)])
    out = capsys.readouterr().out
    assert code == 0 and len(out.splitlines()) == 1 and {"kaggle", "ims", "local"} <= set(json.loads(out)["adapters"])
    exp_rel = _write_contract_exp(tmp_path, payload, platform_name="local")
    (tmp_path / "platforms/local").mkdir(parents=True)
    (tmp_path / "platforms/local/adapter.py").write_text((REPO_ROOT / "platforms/local/adapter.py").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(cli, "_local_gpu_preflight", lambda probe=None, device_count=1: (False, {"available": True, "util_pct": 85.0, "free_mib": 2000.0}))
    assert cli.main(["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "gpu_busy"
    monkeypatch.setattr(cli, "_local_gpu_preflight", lambda probe=None, device_count=1: (False, {"available": False, "error": "FileNotFoundError"}))
    assert cli.main(["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "gpu_probe_failed"
    cpu_spec = _contract_spec(payload, platform_name="local")
    cpu_spec["platform"]["accelerator"] = "CPU"
    (tmp_path / exp_rel / "experiment.json").write_text(json.dumps(cpu_spec), encoding="utf-8")
    assert cli.main(["submit", "--experiment", exp_rel, "--repo-root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "DRY_RUN"


def test_stage1_hardening_confinement_precedence_remote_and_local_exec(tmp_path: Path, payload):
    assert {"ims", "kaggle", "local"} <= {p.parent.name for p in ADAPTERS}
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
    assert cli._local_gpu_preflight(probe=lambda: [(10.0,)], device_count=1)[0] is False
    assert cli._local_gpu_preflight(probe=lambda: [(10.0, 6000.0), (80.0, 6000.0)], device_count=2)[0] is False
    assert cli._local_gpu_preflight(probe=lambda: [(10.0, 6000.0), (15.0, 5000.0)], device_count=2)[0] is True
    assert cli._local_gpu_preflight(probe=lambda: [(10.0, 6000.0)], device_count=0)[0] is True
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
    monkeypatch.setattr(cli, "_rml_baseline_lines", lambda root: ["T-x | CLOSED | f | m | null | -"])
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 40))
    return exp_rel


def _retrieve_args(tmp_path, exp_rel, dest="got"):
    return ["retrieve", "--experiment", exp_rel, "--repo-root", str(tmp_path), "--destination", str(tmp_path / dest)]


def test_stage2_retrieve_dry_run_then_execute_builds_evidence_pack(capsys, tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch)
    args = _retrieve_args(tmp_path, exp_rel)
    pack_path = tmp_path / exp_rel / "evidence_pack.json"
    assert cli.main(args) == 0 and json.loads(capsys.readouterr().out)["state"] == "DRY_RUN" and not pack_path.exists()
    probed = []
    monkeypatch.setattr(shutil, "disk_usage", lambda path: probed.append(Path(path)) or SimpleNamespace(free=0))
    assert cli.main([*args, "--execute"]) == 1 and json.loads(capsys.readouterr().out)["reason"] == "low_disk"
    assert probed == [tmp_path.resolve()] and not (tmp_path / "got").exists()  # nearest existing ancestor of a new destination
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 40))
    assert cli.main([*args, "--execute"]) == 0
    out = capsys.readouterr().out
    assert len(out.splitlines()) == 1 and json.loads(out)["evidence_pack"] == f"{exp_rel}/evidence_pack.json"
    assert "KEEP or STOP" in json.loads(out)["next"]
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    assert pack["pack"] == 1 and pack["pairs_note"] is None and pack["protected_paths_checked"] > 0
    assert pack["pairs"][0]["candidate"] == "cand" and {"delta", "ci95"} <= set(pack["pairs"][0])
    assert pack["arms"]["ref"]["state"] == "COMPLETE" and pack["arms"]["ref"]["wall_seconds"] == 12.5
    assert pack["arms"]["ref"]["curve"]["digest"] and pack["arms"]["cand"]["saved_pred_mae_meV"] > 0
    assert pack["arms"]["cand"]["log_best_dev_mae"] == {"key": "dev_mae", "value": 0.02, "unit": "as_logged"}  # never train_mae
    assert pack["rml_baselines"] == [{"line": "T-x | CLOSED | f | m | null | -", "comparable": "unchecked"}]


def test_stage2_paused_retrieve_leaves_canonical_pack_for_the_terminal_run(capsys, tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch, pause_cand=True)
    exp_dir = tmp_path / exp_rel
    assert cli.main([*_retrieve_args(tmp_path, exp_rel, "got1"), "--execute"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["evidence_pack"].endswith("evidence_pack_paused.json") and "cand" in out["next"] and "resume" in out["next"]
    assert (exp_dir / "evidence_pack_paused.json").is_file() and not (exp_dir / "evidence_pack.json").exists()
    (exp_dir / "cand" / "completion.json").write_text(json.dumps({"status": "COMPLETE"}), encoding="utf-8")
    assert cli.main([*_retrieve_args(tmp_path, exp_rel, "got2"), "--execute"]) == 0
    assert json.loads(capsys.readouterr().out)["evidence_pack"].endswith("/evidence_pack.json")
    assert json.loads((exp_dir / "evidence_pack.json").read_text(encoding="utf-8"))["arms"]["cand"]["state"] == "COMPLETE"


def test_stage2_retrieve_rejects_protected_destination_and_foreign_root(capsys, tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch)
    adapter = Mock(return_value=({"ok": True, "state": "RETRIEVED", "root": str(tmp_path / "elsewhere"), "arms": {}, "next": ""}, 0))
    monkeypatch.setattr(cli, "_run_adapter", adapter)
    assert cli.main([*_retrieve_args(tmp_path, exp_rel, "official_validation"), "--execute"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "ERROR" and adapter.call_count == 0
    assert cli.main([*_retrieve_args(tmp_path, exp_rel), "--execute"]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == "root_outside_destination"
    assert not (tmp_path / exp_rel / "evidence_pack.json").exists()


def test_stage2_evidence_pack_degrades_and_refuses_protected_paths(tmp_path, payload, monkeypatch):
    exp_rel = _retrieved_exp(tmp_path, payload, monkeypatch, shift=1)
    spec = json.loads((tmp_path / exp_rel / "experiment.json").read_text(encoding="utf-8"))
    root = tmp_path / exp_rel
    mismatched = cli.build_evidence_pack(tmp_path, exp_rel, root, spec)
    assert mismatched["pairs"] is None and "source_idx" in mismatched["pairs_note"] and mismatched["arms"]["ref"]["curve"]
    assert mismatched["arms"]["ref"]["saved_pred_mae_meV"] > 0 and mismatched["arms"]["cand"]["saved_pred_mae_meV"] > 0
    # Case-colliding arm IDs on case-insensitive FS must never form a false zero-delta pair.
    colliding = json.loads(json.dumps(spec))
    colliding["arms"] = [{"arm_id": "ref", "scientific_role": "reference"}, {"arm_id": "REF", "scientific_role": "candidate"}]
    colliding["contract"]["arms"] = {"ref": spec["contract"]["arms"]["ref"], "REF": spec["contract"]["arms"]["ref"]}
    col_pack = cli.build_evidence_pack(tmp_path, exp_rel, root, colliding)
    assert col_pack["pairs"] is None and ("collide" in col_pack["pairs_note"] or "missing" in col_pack["pairs_note"])
    # Two arms must never alias one root-level predictions file into a false zero-delta pair.
    flat = tmp_path / "flat"
    flat.mkdir()
    shutil.copy(root / "ref" / "development_predictions.pt", flat)
    unpaired = cli.build_evidence_pack(tmp_path, exp_rel, flat, spec)
    assert unpaired["pairs"] is None and "missing" in unpaired["pairs_note"]
    assert {row["state"] for row in unpaired["arms"].values()} == {"UNKNOWN"}
    escaping = json.loads(json.dumps(spec))
    escaping["contract"]["arms"]["ref"]["outputs"]["final_weight"] = "../outside/selected_model.pt"
    with pytest.raises(ValueError):
        cli.build_evidence_pack(tmp_path, exp_rel, root, escaping)
    spec["arms"] = spec["arms"][:1]
    assert cli.build_evidence_pack(tmp_path, exp_rel, root, spec)["pairs"] is None
    monkeypatch.setattr(saved_analysis, "run", Mock(side_effect=AssertionError("read before refusal")))
    for bad in ("official_validation", "Tail_Holdout_v1", "test_dev", "official_valid_dump"):
        shutil.copytree(root, tmp_path / bad)
        with pytest.raises(ValueError, match="protected"):
            cli.build_evidence_pack(tmp_path, exp_rel, tmp_path / bad, spec)


def test_stage2_rml_baseline_lines_filter_blanks_keep_order_and_cap(monkeypatch, tmp_path):
    out = "\n".join(["l1", "", "l2", "   ", "l3", "l4", "l5", "l6", "l7"])
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=out.encode()))
    monkeypatch.setattr(subprocess, "run", run)
    assert cli._rml_baseline_lines(tmp_path) == ["l1", "l2", "l3", "l4", "l5"]
    run.return_value = SimpleNamespace(returncode=1, stdout=b"l1")
    assert cli._rml_baseline_lines(tmp_path) == []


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
