"""Run-ID delegation over real synthetic packages/receipts; no remote access."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from molgap import experiment_cli as cli
from molgap import experiment_run as runs
from molgap.common.paths import MachinePaths
from molgap.experiment_input import locate_run
from molgap.experiment_launch import canonical_json
from molgap.experiment_spec import ExperimentSpec
from molgap.screen_policy import canonical_fingerprint
from test_experiment_launch import build, envelope, known
from test_experiment_package import packed, repo
from test_experiment_spec import payload


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(value).encode())


@pytest.fixture
def frozen_run(tmp_path, repo, payload):
    profile = tmp_path / "machine.json"
    write(profile, {"format": "molgap-machine-paths-v1", "python": sys.executable,
        **{name: str(tmp_path / name) for name in ("data_root", "artifact_root", "scratch_root")}})
    spec = ExperimentSpec(payload)
    run = MachinePaths.from_file(profile).run_directory("synthetic-run", "v1")
    prepared = run / "prepared"
    package = prepared / "package"
    packed(spec, repo, ["src/example.py", "README.md"], package)
    manifest = json.loads((package / "package_manifest.json").read_bytes())
    plan = {"spec_identity": spec.identity,
            "platform": {"source_dataset": "synthetic-owner/source"}}
    binding = {"format": "molgap-experiment-input-v1", "input_identity": "f" * 64,
        "spec_identity": spec.identity, "workflow_identity": canonical_fingerprint(plan),
        "authority_ref": "authority.json", "monitor_paths": ["experiments/question/STATUS.md"],
        "source_commit": manifest["source_commit"]}
    for name, value in (("input_binding.json", binding), ("experiment_spec.json", spec.to_dict()),
                        ("workflow_plan.json", plan)):
        write(run / "inputs" / name, value)
    write(prepared / "workflow_report.json", {"status": "PREPARED_FOR_PLATFORM",
        "spec_identity": spec.identity, "package_identity": manifest["package_identity"],
        "source_commit": manifest["source_commit"]})
    context = spec, package, manifest["package_identity"]
    response = envelope(context)
    response["platform_version"] = known("7")
    response["physical_runs"] = known([{"arm_ids": [a["arm_id"] for a in spec.to_dict()["arms"]],
        "run_identity": "kernel1/version7", "canonical_reference": "synthetic-owner/workload",
        "platform_version": known("7")}])
    receipt = build(context, response)
    write(run / "operations/launch_receipt.json", receipt)
    write(run / "operations/submission_state.json", {"phase": "BOUND", "binding": {
        "package_identity": manifest["package_identity"], "kernel": "synthetic-owner/workload",
        "dataset": "synthetic-owner/source", "authority_ref": binding["authority_ref"],
        "monitor_paths": binding["monitor_paths"]},
        "kernel_response": {"kernel": "synthetic-owner/workload", "version_number": 7}})
    return SimpleNamespace(profile=profile, repo=repo, run=run, prepared=prepared,
        package=package, spec=spec, manifest=manifest, receipt=receipt,
        original=(profile, repo, "synthetic-run", "v1"))


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("phase,operation", [("SUBMIT_UNKNOWN", "inspect"), ("KERNEL_SUBMITTING", "inspect"),
    ("SUBMIT_UNKNOWN", "accept"), ("SUBMIT_UNKNOWN", "prepare")])
def test_unknown_journal_never_calls_owner_or_mutates(frozen_run, tmp_path, monkeypatch, phase, operation):
    case = frozen_run
    path = case.run / "operations/submission_state.json"
    journal = json.loads(path.read_bytes())
    journal["phase"] = phase
    write(path, journal)
    owner = Mock(side_effect=AssertionError("Reconcile only"))
    for name in ("molgap.experiment_family_workflow.inspect_output",
                 "molgap.experiment_workflow.accept_workflow",
                 "molgap.experiment_workflow_resume.build_workflow_resume",
                 "molgap.experiment_workflow_resume.prepare_resumed_workflow"):
        monkeypatch.setattr(name, owner)
    actions = {
        "inspect": lambda: runs.inspect_run_output(*case.original, arm_id="gptrans_t",
            artifact_root=tmp_path / "retrieved", expectations={}),
        "accept": lambda: runs.accept_run_workflow(*case.original, supplied={}, locations={}),
        "build": lambda: runs.build_run_resume(*case.original, arm_id="gptrans_t",
            source_output=tmp_path / "retrieved", output=tmp_path / "bundle"),
        "prepare": lambda: runs.prepare_run_resume(*case.original, plan={}, output=tmp_path / "recovery"),
    }
    before = snapshot(case.run)
    with pytest.raises(runs.RunReconciliationRequired, match="original submission journal"):
        actions[operation]()
    owner.assert_not_called()
    assert snapshot(case.run) == before


@pytest.mark.parametrize("fault", ["package", "receipt", "journal_version"])
def test_tampered_original_fails_before_owner(frozen_run, monkeypatch, fault):
    case = frozen_run
    if fault == "package":
        path = case.package / "source.tar.gz"
        path.write_bytes(path.read_bytes() + b"tampered")
    else:
        name = {"receipt": "operations/launch_receipt.json", "journal_version": "operations/submission_state.json"}[fault]
        path = case.run / name
        value = json.loads(path.read_bytes())
        if fault == "receipt":
            value["receipt_identity"] = "0" * 64
        else:
            value["kernel_response"]["version_number"] = 8
        write(path, value)
    before = snapshot(case.run)
    owner = Mock(side_effect=AssertionError("Tampered input cannot reach acceptance"))
    monkeypatch.setattr("molgap.experiment_workflow.accept_workflow", owner)
    with pytest.raises(ValueError):
        runs.accept_run_workflow(*case.original, supplied={}, locations={})
    owner.assert_not_called()
    assert snapshot(case.run) == before


@pytest.mark.parametrize("state", ["missing", "unknown"])
def test_missing_or_unreconciled_receipt_requires_reconciliation(frozen_run, monkeypatch, state):
    case = frozen_run
    path = case.run / "operations/launch_receipt.json"
    if state == "missing":
        path.unlink()
    else:
        response = envelope((case.spec, case.package, case.manifest["package_identity"]), "unknown")
        write(path, build((case.spec, case.package, case.manifest["package_identity"]), response))
    owner = Mock(side_effect=AssertionError("No original observed receipt"))
    monkeypatch.setattr("molgap.experiment_workflow.accept_workflow", owner)
    with pytest.raises(runs.RunReconciliationRequired, match="observed launch receipt"):
        runs.accept_run_workflow(*case.original, supplied={}, locations={})
    owner.assert_not_called()


@pytest.mark.parametrize("operation,destination", [("build", "checkout"), ("prepare", "operations"),
                                                   ("build", "existing")])
def test_resume_destination_cannot_change_checkout_or_frozen_records(frozen_run, tmp_path, monkeypatch, destination, operation):
    case = frozen_run
    output = {"checkout": case.repo / "resume", "inputs": case.run / "inputs/resume",
        "prepared": case.prepared / "resume", "operations": case.run / "operations/resume",
        "existing": tmp_path / "existing"}[destination]
    if destination == "existing": output.mkdir()
    owner = Mock(side_effect=AssertionError("Invalid destination"))
    monkeypatch.setattr("molgap.experiment_workflow_resume.build_workflow_resume", owner)
    monkeypatch.setattr("molgap.experiment_workflow_resume.prepare_resumed_workflow", owner)
    with pytest.raises(ValueError, match="outside|fresh"):
        if operation == "build":
            runs.build_run_resume(*case.original, arm_id="gptrans_t", source_output=tmp_path / "retrieved", output=output)
        else:
            runs.prepare_run_resume(*case.original, plan={}, output=output)
    owner.assert_not_called()


@pytest.mark.parametrize("identity", ["spec", "run"])
@pytest.mark.parametrize("command,status,owner_path", [
    ("accept-workflow", "MECHANICALLY_VERIFIED", "molgap.experiment_workflow.accept_workflow"),
])
def test_cli_old_and_run_id_delegate_same_original_bindings(frozen_run, tmp_path, monkeypatch, capsys, command, status, owner_path, identity):
    case = frozen_run
    for name in ("outputs", "locations"):
        write(tmp_path / (name + ".json"), {})
    args = [command, "--repo-root", str(case.repo)]
    if identity == "run":
        args += ["--run-id", "synthetic-run", "--attempt-id", "v1", "--profile", str(case.profile)]
    else:
        args += ["--spec", str(case.run / "inputs/experiment_spec.json"), "--package", str(case.package),
            "--expected-package-identity", case.manifest["package_identity"],
            "--receipt", str(case.run / "operations/launch_receipt.json")]
    args += ["--outputs", str(tmp_path / "outputs.json"), "--locations", str(tmp_path / "locations.json")]
    # The real acceptance owner always returns its per-arm mechanical reports.
    owner = Mock(return_value={"status": status, "arms": {}})
    monkeypatch.setattr(owner_path, owner)
    if identity == "run":
        original_run = Mock(wraps=runs._original_run)

        def resolve_acceptance(profile, repo_root, run_id, attempt_id, *,
                               retrieved_root=None, supplied=None, locations=None):
            spec, options, prepared = original_run(profile, repo_root, run_id, attempt_id)
            from molgap.experiment_family_workflow import RunContext
            contexts = {arm["arm_id"]: RunContext.from_launch(spec, options["receipt_path"],
                options["package_dir"], expected_package_identity=options["expected_package_identity"],
                arm_id=arm["arm_id"]) for arm in spec.to_dict()["arms"]}
            return {"spec": spec, "options": options, "outputs": supplied,
                "locations": locations, "contexts": contexts, "target_identities": None,
                "run_directory": prepared.parent}

        monkeypatch.setattr("molgap.experiment_run_acceptance.resolve_run_acceptance_inputs", resolve_acceptance)
    assert cli.main(args) == 0
    expected_result = {"status": status, "arms": {}}
    if identity == "run":
        expected_result.update(run_id="synthetic-run", attempt_id="v1", spec_identity=case.spec.identity)
    assert json.loads(capsys.readouterr().out) == expected_result
    owner.assert_called_once()
    assert owner.call_args.kwargs["package_dir"] == case.package
    assert owner.call_args.kwargs["expected_package_identity"] == case.manifest["package_identity"]


def test_cli_unknown_journal_is_reconcile_only(frozen_run, tmp_path, monkeypatch, capsys):
    case = frozen_run
    path = case.run / "operations/submission_state.json"
    journal = json.loads(path.read_bytes())
    journal["phase"] = "SUBMIT_UNKNOWN"
    write(path, journal)
    write(tmp_path / "expectations.json", {})
    owner = Mock(side_effect=AssertionError("Uncertainty cannot be bypassed"))
    monkeypatch.setattr("molgap.experiment_family_workflow.inspect_output", owner)
    assert cli.main(["inspect-output", "--run-id", "synthetic-run", "--attempt-id", "v1",
        "--profile", str(case.profile), "--repo-root", str(case.repo), "--arm", "gptrans_t",
        "--artifact-root", str(tmp_path / "retrieved"), "--expectations", str(tmp_path / "expectations.json")]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "RECONCILIATION_REQUIRED"
    assert result["executed"] is False and result["network_accessed"] is False
    owner.assert_not_called()


@pytest.mark.parametrize("identity_args", [["--run-id", "synthetic-run"], ["--spec", "SPEC", "--profile", "PROFILE"]])
def test_cli_missing_or_conflicting_identity_arguments_fail(tmp_path, capsys, identity_args):
    args = [str(tmp_path / word.lower()) if word in {"SPEC", "PROFILE", "PACKAGE"} else word
            for word in identity_args]
    write(tmp_path / "expectations.json", {})
    assert cli.main(["inspect-output", *args, "--repo-root", str(tmp_path), "--arm", "gptrans_t",
        "--artifact-root", str(tmp_path / "retrieved"), "--expectations", str(tmp_path / "expectations.json")]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "ERROR"
