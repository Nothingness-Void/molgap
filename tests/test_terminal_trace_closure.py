"""Tests for terminal-side trace closure and orchestration contract.

Verifies that:
1. Retained trace declared in evidence is automatically resolved and canonicalized,
   preventing silent finalization with trace_status=unavailable when --trace is omitted.
2. Missing or corrupt retained trace files fail closed.
3. Multi-arm runs (e.g. conditional-flow) execute independent 1:1 finalizations.
4. Cross-arm trace ingestion is rejected with fail-closed identity mismatch.
5. Genuine no-trace experiments legally finalize with trace_status=unavailable.
6. CLI terminal-pipeline enforces the fail-closed trace guard.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from molgap.constants import REPO_ROOT
from molgap.evidence_pointers import load_json_object
from molgap.research_memory.finalize import legacy_terminal, verified_receipt
from molgap.research_memory.compiler import compile_research_memory
from molgap.research_memory.backtest import build_screening_backtest
from molgap.research_memory.schemas import validate_trace_manifest
from molgap.research_memory.paired import validate_ineligible_continuation, validate_terminal_continuation
from molgap.research_memory.terminal_wiring import (
    build_default_trace_manifest,
    close_terminal_arm,
    close_terminal_multi_arm,
    inspect_trace_retention_evidence,
    is_trace_artifact,
    resolve_trace_for_terminal_arm,
)
from molgap.research_memory.trace import (
    canonicalize_trace,
    file_digest,
    json_bytes,
    load_canonical_trace,
)
from molgap.research_memory.validate import validate_repository_records

REPO_ROOT_PATH = Path(REPO_ROOT).resolve()


@pytest.mark.parametrize("checkpoint", [None, "sha256:" + "a" * 64])
def test_default_manifest_retains_observed_checkpoint_without_enabling_replay(tmp_path, checkpoint):
    trajectory = {"trajectory_id": "synthetic-checkpoint", "state_at_start": {}}
    terminal = {"run_id": "synthetic-checkpoint:run"}
    trace = {"observations": [{"checkpoint_identity": checkpoint}]}
    manifest = build_default_trace_manifest(tmp_path, trajectory, terminal, trace)
    assert manifest["trace_fields"]["checkpoint_identity"] is (checkpoint is not None)
    assert manifest["backtest_eligibility"]["eligible"] is False
    assert "closure_synthesized_manifest_not_prelaunch_calibrated" in manifest["backtest_eligibility"]["exclusion_reasons"]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _continuation_case(root: Path, *, mutation: str | None = None):
    base_context = {
        "spec_identity": "a" * 64,
        "logical_run_id": "paired-logical-run",
        "arm_id": "reference-arm",
        "source_commit": "1" * 40,
        "source_archive_sha256": "2" * 64,
        "package_identity": "3" * 64,
        "platform": "kaggle",
        "account": "synthetic-account",
        "run_reference": "synthetic-account/kernel",
    }
    origin = {
        "schema": "molgap-same-run-observation-v1",
        "spec_identity": base_context["spec_identity"],
        "logical_run_id": base_context["logical_run_id"],
        "platform_name": base_context["platform"],
        "platform_run_reference": "synthetic-account/kernel@origin:1",
        "attempt_id": "origin-attempt",
        "source_commit": base_context["source_commit"],
        "source_package_sha256": base_context["source_archive_sha256"],
    }
    continued = {**origin,
        "platform_run_reference": "synthetic-account/kernel@continued:2",
        "attempt_id": "continued-attempt",
    }
    trajectory_id, run_id = "T-continuation", "run-continuation"
    semantics = {
        "live_train_metric": None,
        "live_dev_metric": None,
        "ema_dev_metric": None,
    }

    def row(epoch):
        return {"epoch_or_pass": epoch, "optimizer_step": epoch,
                "sample_presentations": epoch, "learning_rate": 0.01}

    source = canonicalize_trace({
        "trajectory_id": trajectory_id, "run_id": run_id,
        "metric_semantics": semantics, "observations": [row(1)],
    })
    continued_rows = [row(1), row(2)]
    if mutation == "corrupted_prefix":
        continued_rows[0]["learning_rate"] = 0.02
    final = canonicalize_trace({
        "trajectory_id": trajectory_id, "run_id": run_id,
        "metric_semantics": semantics, "observations": continued_rows,
    })

    folder = root / "experiments" / "continuation"
    folder.mkdir(parents=True)

    def put(name: str, content: bytes) -> tuple[str, str]:
        path = folder / name
        path.write_bytes(content)
        return path.relative_to(root).as_posix(), sha256_bytes(content)

    source_trace = put("source_trace.json", json_bytes(source))
    final_trace = put("continued_trace.json", json_bytes(final))
    checkpoint = put("source_checkpoint.pt", b"retained source checkpoint\n")
    source_context = dict(base_context)
    if mutation == "changed_source_context":
        source_context["source_commit"] = "f" * 40
    source_context_ref = put("source_context.json", json_bytes({"context": source_context}))
    resume_files = {
        Path(checkpoint[0]).name: checkpoint[1],
        Path(source_trace[0]).name: source_trace[1],
    }
    if mutation == "changed_checkpoint":
        resume_files[Path(checkpoint[0]).name] = "f" * 64
    resume_binding = {
        "spec_identity": base_context["spec_identity"],
        "package_identity": base_context["package_identity"],
        "arm_id": base_context["arm_id"],
        "start_epoch": 1,
        "end_epoch": 2,
        "files": resume_files,
    }
    resume_ref = put("resume_binding.json", json_bytes(resume_binding))
    manifest = {
        "format": "molgap-family-output-v1",
        "context": base_context,
        "artifacts": {"trace": {"sha256": final_trace[1]}},
    }
    manifest_ref = put("continued_manifest.json", json_bytes(manifest))
    authority = put("authority.json", json_bytes({"user_authorized": True}))

    record = {
        "format": "molgap-terminal-continuation-v1",
        "origin": origin,
        "continued": continued,
        "source_trace": {"path": source_trace[0], "sha256": source_trace[1]},
        "continued_trace": {"path": final_trace[0], "sha256": final_trace[1]},
        "source_context": {"path": source_context_ref[0], "sha256": source_context_ref[1]},
        "resume_binding": {"path": resume_ref[0], "sha256": resume_ref[1]},
        "continued_manifest": {"path": manifest_ref[0], "sha256": manifest_ref[1]},
        "checkpoint": {"path": checkpoint[0], "sha256": checkpoint[1]},
        "authority": {"path": authority[0], "sha256": authority[1]},
    }
    continuation_path = folder / "continuation.json"
    continuation_path.write_bytes(json_bytes(record))
    artifact_hashes = {
        item[0]: item[1]
        for item in (source_trace, final_trace, source_context_ref, resume_ref,
                     manifest_ref, checkpoint, authority)
    }
    continuation_pointer = continuation_path.relative_to(root).as_posix()
    artifact_hashes[continuation_pointer] = file_digest(continuation_path)
    if mutation == "missing_authority_hash":
        artifact_hashes.pop(authority[0])

    terminal = {
        "continuation_ref": continuation_pointer,
        "artifact_hashes": artifact_hashes,
        "same_run_observation": continued,
        "run_id": run_id,
        "trajectory_id": trajectory_id,
        "evidence": {"artifacts": [{"locator": final_trace[0], "sha256": final_trace[1]}]},
        "trace_manifest": {"trace_artifact_ref": final_trace[0]},
    }
    return terminal, origin


def test_ineligible_cross_job_continuation_requires_prefix_context_and_checkpoint_authority(tmp_path):
    terminal, origin = _continuation_case(tmp_path)

    assert validate_ineligible_continuation(tmp_path, terminal) == origin
    assert origin["platform_run_reference"] != terminal["same_run_observation"]["platform_run_reference"]
    # Legacy prefix/authority evidence can preserve custody, but cannot pass
    # the stronger bundle/receipt/native gates of replay admission.
    with pytest.raises(ValueError, match="strict continuation requires"):
        validate_terminal_continuation(tmp_path, terminal, require_strict=True)


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("corrupted_prefix", "exact retained trace prefix"),
        ("changed_source_context", "output context changed"),
        ("changed_checkpoint", "source endpoint"),
        ("missing_authority_hash", "continuation artifact is not bound"),
    ],
)
def test_ineligible_cross_job_continuation_rejects_unbound_or_changed_state(
    tmp_path, mutation, match,
):
    terminal, _ = _continuation_case(tmp_path, mutation=mutation)

    with pytest.raises(ValueError, match=match):
        validate_ineligible_continuation(tmp_path, terminal)


def setup_mock_repo(temp_dir: Path) -> dict[str, Path]:
    """Copy the session-cached mock repository (real `.git`, schemas, reference experiment) into `temp_dir`."""
    if (temp_dir / ".git").exists():  # layering on an existing history must extend it, not replace it
        return _build_mock_repo(temp_dir)
    from conftest import copy_template
    copy_template("mock_repo", _build_mock_repo, temp_dir)
    return {"temp_dir": temp_dir, "ref_dir": temp_dir / "experiments/ref_exp"}


def _build_mock_repo(temp_dir: Path) -> dict[str, Path]:
    subprocess.run(["git", "init", "-q", str(temp_dir)], check=True)
    for relative in ("experiments/.gitattributes", "research_memory/policies/.gitattributes"):
        target = temp_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO_ROOT_PATH / relative).read_bytes())
    subprocess.run(["git", "add", "experiments/.gitattributes", "research_memory/policies/.gitattributes"], cwd=temp_dir, check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "commit", "-qm", "Preserve evidence bytes"], cwd=temp_dir, check=True)
    schemas_dst = temp_dir / "research_memory/schemas"
    schemas_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO_ROOT_PATH / "research_memory/schemas", schemas_dst)

    # Reference experiment for prospective hypothesis link
    ref_dir = temp_dir / "experiments/ref_exp"
    ref_dir.mkdir(parents=True, exist_ok=True)

    contract_text = json.dumps({"schema": "contract-v1", "name": "contract-ref"}) + "\n"
    (ref_dir / "contract.json").write_text(contract_text, encoding="utf-8")
    decision_text = "# Decision\nAccepted reference.\n"
    (ref_dir / "decision.md").write_text(decision_text, encoding="utf-8")

    evidence = {
        "format": "molgap-v5-evidence-envelope-v1",
        "contract": "MOLGAP-COMMON-V5-FINAL",
        "evidence_id": "ev-ref-1",
        "track": "B",
        "scope": "100k",
        "legacy_contract": "molgap-test-contract",
        "outcome": {
            "execution_status": "complete",
            "artifact_status": "durable_local_verified",
            "comparison_status": "context_only",
            "scientific_status": "POSITIVE_UNDER_CONTRACT",
            "transfer_status": "reusable_reference",
            "budget_decision": "closed",
            "full_handoff_status": "not_applicable",
        },
        "artifacts": [
            {
                "locator": "experiments/ref_exp/decision.md",
                "name": "decision",
                "availability": "durable_local_verified",
                "sha256": sha256_bytes(decision_text.encode()),
            }
        ],
        "authority": {"pointers": ["experiments/ref_exp/decision.md"]},
        "role_use": {
            "official_validation": "untouched",
            "test_dev": "untouched",
            "test_challenge": "untouched",
        },
        "migration": {
            "migrated_at": "2026-09-21",
            "verification_scope": "Test reference",
            "training_executed": False,
            "inference_executed": False,
            "scientific_reinterpretation": False,
        },
    }
    (ref_dir / "v5_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )

    ref_traj = {
        "schema": "molgap-trajectory-v1",
        "trajectory_id": "TB-ref-exp",
        "record_mode": "retrospective_partial",
        "track": "B",
        "owner": "historical",
        "family_id": "F-ref",
        "question": "Reference trajectory",
        "hypothesis": {
            "hypothesis_id": "H-ref",
            "supporting_evidence_ids": [],
            "alternative_explanations": [],
            "related_closed_family_ids": [],
            "historical_unknowns": ["None"],
        },
        "state_at_start": {
            "source_commit": "0" * 40,
            "source_config_identity": "cfg-ref",
            "contract_refs": ["experiments/ref_exp/contract.json"],
            "reference_ids": [],
            "parent_trajectory_ids": [],
            "prior_evidence_ids": [],
            "role_snapshot_refs": [],
        },
        "actions": [
            {
                "action_id": "act-ref",
                "type": "TRAIN",
                "source_commit": "0" * 40,
                "run_ids": ["run-ref-1"],
                "attempt_ids": ["att-ref-1"],
                "evidence_refs": ["experiments/ref_exp/v5_evidence.json"],
                "cost_event_ids": [],
            }
        ],
        "result": {
            "evidence_ids": ["ev-ref-1"],
            "evidence_refs": ["experiments/ref_exp/v5_evidence.json"],
        },
        "decision": {
            "outcome": "POSITIVE_UNDER_CONTRACT",
            "final": True,
            "decision_ref": "experiments/ref_exp/decision.md",
            "next_allowed_actions": [],
            "reopen_conditions": [],
        },
    }
    (ref_dir / "trajectory.json").write_text(
        json.dumps(ref_traj, indent=2) + "\n", encoding="utf-8"
    )

    cost_event = {
        "schema": "molgap-cost-event-v1",
        "cost_event_id": "cost-test-1",
        "trajectory_id": "TB-ref-exp",
        "action_id": "act-ref",
        "run_id": "run-ref-1",
        "attempt_id": "att-ref-1",
        "platform": "kaggle",
        "hardware": "Tesla_T4",
        "category": "training",
        "evidence_ref": "experiments/ref_exp/v5_evidence.json",
        "measurement": {
            "device_hours": {"value": 1.0, "status": "measured"},
            "cpu_hours": {"value": None, "status": "not_applicable"},
            "wall_hours": {"value": 1.1, "status": "measured"},
            "queue_hours": {"value": None, "status": "not_applicable"},
        },
    }
    costs_dir = ref_dir / "costs"
    costs_dir.mkdir(parents=True, exist_ok=True)
    (costs_dir / "cost-test-1.json").write_text(
        json.dumps(cost_event, indent=2) + "\n", encoding="utf-8"
    )

    return {"temp_dir": temp_dir, "ref_dir": ref_dir}


def create_candidate_arm(
    temp_dir: Path,
    exp_name: str,
    traj_id: str,
    run_id: str,
    ev_id: str,
    *,
    include_trace_artifact: bool = True,
    trace_artifact_name: str = "training_trace",
    trace_relative_path: str = "raw_trace.json",
    create_trace_file: bool = True,
    manifest_in_terminal: bool = False,
) -> dict[str, Any]:
    """Create a prospective candidate experiment arm in mock repo."""
    exp_dir = temp_dir / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    contract_path = exp_dir / "contract.json"
    contract_bytes = (
        json.dumps(
            {
                "schema": "contract-v1",
                "name": f"contract-{exp_name}",
                "target": "Gap",
                "metric": "MAE",
                "unit": "eV",
                "direction": "minimize",
            }
        )
        + "\n"
    ).encode()
    contract_path.write_bytes(contract_bytes)

    role_plan_path = exp_dir / "role_plan.json"
    role_plan_bytes = (json.dumps({"schema": "role-plan-v1", "plan": "testing"}) + "\n").encode()
    role_plan_path.write_bytes(role_plan_bytes)

    budget_path = exp_dir / "budget.json"
    budget_bytes = (json.dumps({"schema": "budget-v1", "budget": "testing"}) + "\n").encode()
    budget_path.write_bytes(budget_bytes)

    decision_path = exp_dir / "decision.md"
    decision_bytes = f"# Terminal Decision for {traj_id}\nNEGATIVE_UNDER_CONTRACT.\n".encode()
    decision_path.write_bytes(decision_bytes)

    evidence_outcome = {
        "execution_status": "complete",
        "artifact_status": "durable_local_verified",
        "comparison_status": "context_only",
        "scientific_status": "NEGATIVE_UNDER_CONTRACT",
        "transfer_status": "stop",
        "budget_decision": "closed",
        "full_handoff_status": "not_applicable",
    }

    acceptance_path = exp_dir / "acceptance.json"
    acceptance = {
        "format": "acceptance-v1",
        "evidence_id": ev_id,
        "run_id": run_id,
        "outcome": evidence_outcome,
        "trajectory_decision": {
            "outcome": "NEGATIVE_UNDER_CONTRACT",
            "final": True,
            "decision_ref": f"experiments/{exp_name}/decision.md",
            "next_allowed_actions": ["CLOSE"],
            "reopen_conditions": [],
        },
        "role_use": {},
    }
    acceptance_bytes = (json.dumps(acceptance, indent=2) + "\n").encode()
    acceptance_path.write_bytes(acceptance_bytes)

    traj = {
        "schema": "molgap-trajectory-v1",
        "trajectory_id": traj_id,
        "record_mode": "prospective",
        "track": "B",
        "owner": "desktop",
        "family_id": f"F-{exp_name}",
        "question": f"Question for {traj_id}",
        "hypothesis": {
            "hypothesis_id": f"H-{traj_id}",
            "supporting_evidence_ids": ["ev-ref-1"],
            "alternative_explanations": ["noise"],
            "related_closed_family_ids": ["F-ref"],
            "observed_deficiency": "Deficiency observed",
            "changed_mechanism": "Changed mechanism",
            "cheapest_falsifier": "Falsifier",
            "expected_native_cost_ref": "cost-test-1",
            "decision_changed_if_positive": "Promote",
            "decision_changed_if_negative": "Close",
        },
        "state_at_start": {
            "source_commit": "1" * 40,
            "source_config_identity": f"cfg-{exp_name}",
            "contract_refs": [f"experiments/{exp_name}/contract.json"],
            "reference_ids": ["ev-ref-1"],
            "parent_trajectory_ids": [],
            "prior_evidence_ids": ["ev-ref-1"],
            "role_snapshot_refs": [f"experiments/{exp_name}/role_plan.json"],
            "budget_snapshot_ref": f"experiments/{exp_name}/budget.json",
        },
        "actions": [
            {
                "action_id": "act-1",
                "type": "TRAIN",
                "source_commit": "1" * 40,
                "run_ids": [run_id],
                "attempt_ids": ["att-1"],
                "evidence_refs": [f"experiments/{exp_name}/acceptance.json"],
                "cost_event_ids": ["cost-test-1"],
            }
        ],
        "result": {
            "evidence_ids": [],
            "evidence_refs": [],
        },
        "decision": {
            "outcome": "ACTIVE",
            "final": False,
            "decision_ref": f"experiments/{exp_name}/decision.md",
            "next_allowed_actions": ["CLOSE"],
            "reopen_conditions": [],
        },
    }
    traj_path = exp_dir / "trajectory.json"
    traj_path.write_bytes(json_bytes(traj))

    artifacts = [
        {
            "locator": f"experiments/{exp_name}/decision.md",
            "name": "decision",
            "availability": "durable_local_verified",
            "sha256": sha256_bytes(decision_bytes),
        },
        {
            "locator": f"experiments/{exp_name}/acceptance.json",
            "name": "acceptance",
            "availability": "durable_local_verified",
            "sha256": sha256_bytes(acceptance_bytes),
        },
    ]

    artifact_hashes = {
        f"experiments/{exp_name}/contract.json": sha256_bytes(contract_bytes),
        f"experiments/{exp_name}/role_plan.json": sha256_bytes(role_plan_bytes),
        f"experiments/{exp_name}/budget.json": sha256_bytes(budget_bytes),
        f"experiments/{exp_name}/decision.md": sha256_bytes(decision_bytes),
        f"experiments/{exp_name}/acceptance.json": sha256_bytes(acceptance_bytes),
    }

    trace_file_path = exp_dir / trace_relative_path
    if include_trace_artifact:
        raw_rows = [
            {
                "epoch": 0,
                "step": 100,
                "lr": 0.001,
                "train_mae_eV": 0.45,
                "development_mae_eV": 0.40,
                "elapsed_seconds": 15.0,
            },
            {
                "epoch": 1,
                "step": 200,
                "lr": 0.0005,
                "train_mae_eV": 0.35,
                "development_mae_eV": 0.32,
                "elapsed_seconds": 30.0,
            },
        ]
        raw_bytes = json_bytes({"rows": raw_rows})
        trace_digest = sha256_bytes(raw_bytes)

        if create_trace_file:
            trace_file_path.parent.mkdir(parents=True, exist_ok=True)
            trace_file_path.write_bytes(raw_bytes)

        trace_locator = f"experiments/{exp_name}/{trace_relative_path}"
        artifacts.append(
            {
                "locator": trace_locator,
                "name": trace_artifact_name,
                "availability": "durable_local_verified",
                "sha256": trace_digest,
            }
        )
        artifact_hashes[trace_locator] = trace_digest

    evidence = {
        "format": "molgap-v5-evidence-envelope-v1",
        "contract": "MOLGAP-COMMON-V5-FINAL",
        "evidence_id": ev_id,
        "track": "B",
        "scope": "100k",
        "legacy_contract": "molgap-test-contract",
        "outcome": evidence_outcome,
        "artifacts": artifacts,
        "authority": {
            "pointers": [
                f"experiments/{exp_name}/decision.md",
                f"experiments/{exp_name}/acceptance.json",
            ]
        },
        "role_use": {
            "official_validation": "untouched",
            "test_dev": "untouched",
            "test_challenge": "untouched",
        },
        "migration": {
            "migrated_at": "2026-09-21",
            "verification_scope": "Candidate testing",
            "training_executed": False,
            "inference_executed": False,
            "scientific_reinterpretation": False,
        },
    }

    terminal = {
        "format": "molgap-rml-terminal-package-v1",
        "trajectory_id": traj_id,
        "action_id": "act-1",
        "run_id": run_id,
        "finalized_at": "2026-09-21T15:00:00+09:00",
        "evidence": evidence,
        "acceptance_ref": f"experiments/{exp_name}/acceptance.json",
        "artifact_hashes": artifact_hashes,
        "decision": {
            "outcome": "NEGATIVE_UNDER_CONTRACT",
            "final": True,
            "decision_ref": f"experiments/{exp_name}/decision.md",
            "next_allowed_actions": ["CLOSE"],
            "reopen_conditions": [],
        },
        "role_use": {},
        "roles": [],
        "costs": [],
    }

    if manifest_in_terminal and include_trace_artifact:
        trace_record = canonicalize_trace(
            {
                "trajectory_id": traj_id,
                "run_id": run_id,
                "metric_semantics": {
                    "live_train_metric": {
                        "metric": "MAE",
                        "unit": "eV",
                        "target": "Gap",
                        "role_identity": "train",
                        "weights": "live",
                        "direction": "minimize",
                    },
                    "live_dev_metric": None,
                    "ema_dev_metric": {
                        "metric": "MAE",
                        "unit": "eV",
                        "target": "Gap",
                        "role_identity": "dev",
                        "weights": "ema",
                        "direction": "minimize",
                    },
                },
                "observations": [
                    {
                        "epoch_or_pass": 0,
                        "optimizer_step": 100,
                        "sample_presentations": None,
                        "learning_rate": 0.001,
                        "live_train_metric": 0.45,
                        "ema_dev_metric": 0.40,
                        "wall_time_seconds": 15.0,
                    }
                ],
            }
        )
        terminal["trace_manifest"] = build_default_trace_manifest(
            temp_dir, traj, terminal, trace_record
        )

    terminal_path = exp_dir / "terminal.json"
    terminal_path.write_bytes(json_bytes(terminal))

    return {
        "exp_dir": exp_dir,
        "traj_path": traj_path,
        "terminal_path": terminal_path,
        "trace_file_path": trace_file_path,
        "traj_id": traj_id,
        "run_id": run_id,
        "ev_id": ev_id,
    }


# =========================================================================
# Test A: Retained raw trace auto-resolves and finalizes available
# =========================================================================
def test_declared_trace_auto_resolves_and_finalizes_available(tmp_path, monkeypatch):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_auto_trace",
        "TB-auto-trace",
        "run-auto-1",
        "ev-auto-1",
        include_trace_artifact=True,
    )

    # An interrupted manifest publication must preserve a previous input and
    # clean its private staging file before any finalization can consume it.
    import os
    manifest_terminal = arm["exp_dir"] / "terminal_with_manifest_TB-auto-trace.json"
    previous_terminal = b"retained previous terminal input\n"
    manifest_terminal.write_bytes(previous_terminal)
    replace = os.replace
    interrupted_staging = []

    def interrupted_replace(source, destination):
        if Path(destination) == manifest_terminal:
            interrupted_staging.append(Path(source))
            raise OSError("interrupted terminal publication")
        return replace(source, destination)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "replace", interrupted_replace)
        with pytest.raises(OSError, match="interrupted terminal publication"):
            close_terminal_arm(tmp_path, arm["traj_path"], arm["terminal_path"])
    assert interrupted_staging
    assert not any(path.exists() for path in interrupted_staging)
    assert manifest_terminal.read_bytes() == previous_terminal
    assert not (arm["exp_dir"] / "rml_finalized").exists()

    def git(*args, input=None):
        return subprocess.run(["git", *args], cwd=tmp_path, input=input,
            check=True, capture_output=True).stdout

    git("config", "core.autocrlf", "true")
    decision = arm["exp_dir"] / "decision.md"
    relative = decision.relative_to(tmp_path).as_posix()
    overrides = arm["exp_dir"] / ".gitattributes"
    overrides.write_bytes(b"decision.md text eol=crlf\n")
    oid = git("hash-object", "-w", "--path=" + relative, "--stdin", input=decision.read_bytes()).decode().strip()
    assert git("cat-file", "--filters", "--path=" + relative, oid) != decision.read_bytes()
    with pytest.raises(ValueError, match="Git may transform hash-bound bytes"):
        close_terminal_arm(tmp_path, arm["traj_path"], arm["terminal_path"])
    assert not (arm["exp_dir"] / "rml_finalized").exists()
    info = tmp_path / ".git/info/attributes"
    info.write_bytes(b"* -text -filter -ident -working-tree-encoding\n")
    with pytest.raises(ValueError, match="Git info/attributes masks hash-bound path"):
        close_terminal_arm(tmp_path, arm["traj_path"], arm["terminal_path"])
    info.unlink()
    overrides.unlink()
    diagnostic = arm["exp_dir"] / "diagnostic.py"
    diagnostic.write_bytes(b"# Exact retained diagnostic source\r\n")
    package = load_json_object(arm["terminal_path"])
    package["artifact_hashes"][diagnostic.relative_to(tmp_path).as_posix()] = file_digest(diagnostic)
    arm["terminal_path"].write_bytes(json_bytes(package))

    # Caller omits trace entirely
    result = close_terminal_arm(
        repo_root=tmp_path,
        trajectory=arm["traj_path"],
        terminal=arm["terminal_path"],
        trace=None,
    )

    assert result["pipeline_status"] == "COMPLETE"
    assert result["finalization_status"] == "FINALIZED"

    # Verify published receipt
    finalized_dir = arm["exp_dir"] / "rml_finalized"
    assert finalized_dir.is_dir()
    receipt = verified_receipt(finalized_dir)
    assert receipt["trace_status"] == "available"
    assert (finalized_dir / "trace.json").is_file()
    assert (finalized_dir / "trace_manifest.json").is_file()

    retained = {p.relative_to(tmp_path).as_posix(): p.read_bytes()
        for p in (tmp_path / "experiments").rglob("*") if p.is_file()}
    git("add", "experiments")
    git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Accepted evidence")
    for autocrlf in ("true", "false"):
        with tempfile.TemporaryDirectory(prefix="git-restore-", dir=tmp_path.parent) as restored:
            git("-c", "core.autocrlf=" + autocrlf, "checkout-index", "--all", "--prefix=" + Path(restored).as_posix() + "/")
            for name, raw in retained.items():
                assert git("cat-file", "blob", "HEAD:" + name) == raw
                assert (Path(restored) / name).read_bytes() == raw
            assert verified_receipt(Path(restored) / finalized_dir.relative_to(tmp_path)) == receipt

    # Verify canonical trace content
    trace_obj = load_canonical_trace(finalized_dir / "trace.json")
    assert trace_obj["trajectory_id"] == "TB-auto-trace"
    assert trace_obj["run_id"] == "run-auto-1"
    assert len(trace_obj["observations"]) == 2
    assert trace_obj["observations"][0]["optimizer_step"] == 100
    from molgap.research_memory.finalize import current_finalized_directory, finalize, load_terminal_input
    amended = load_terminal_input(finalized_dir)
    pointer = (finalized_dir / "finalization.json").relative_to(tmp_path).as_posix()
    amended["supersedes_finalization_ref"] = pointer
    amended["artifact_hashes"][pointer] = file_digest(finalized_dir / "finalization.json")
    amended_path = arm["exp_dir"] / "qualified_terminal.json"
    amended_path.write_bytes(json_bytes(amended))
    original_bytes = (finalized_dir / "trace.json").read_bytes()
    lock = arm["exp_dir"] / "qualification_revisions/.publication.lock"
    lock.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        finalize(tmp_path, arm["traj_path"], amended_path, trace=finalized_dir / "trace.json")
    assert lock.is_dir()
    assert current_finalized_directory(tmp_path, arm["traj_path"]) == finalized_dir
    lock.rmdir()
    amended_result = close_terminal_arm(tmp_path, arm["traj_path"], amended_path,
        trace=finalized_dir / "trace.json")
    assert amended_result["pipeline_status"] == "COMPLETE", amended_result
    current = current_finalized_directory(tmp_path, arm["traj_path"])
    assert current != finalized_dir
    assert (current / "trace.json").read_bytes() == original_bytes
    assert (finalized_dir / "trace.json").read_bytes() == original_bytes
    next_pointer = (current / "finalization.json").relative_to(tmp_path).as_posix()
    amended["supersedes_finalization_ref"] = next_pointer
    amended["artifact_hashes"][next_pointer] = file_digest(current / "finalization.json")
    amended_path.write_bytes(json_bytes(amended))
    changed_trace = arm["exp_dir"] / "changed_trace.json"
    changed_trace.write_bytes(original_bytes + b"\n")
    with pytest.raises(ValueError, match="changed accepted trace bytes"):
        finalize(tmp_path, arm["traj_path"], amended_path, trace=changed_trace)
    amended["trace_manifest"]["comparison_role"] = "reference"
    amended_path.write_bytes(json_bytes(amended))
    with pytest.raises(ValueError, match="changed accepted trace semantics"):
        finalize(tmp_path, arm["traj_path"], amended_path, trace=current / "trace.json")


# =========================================================================
# Test B: Retention evidence declares trace, but file missing -> FAIL CLOSED
# =========================================================================
def test_declared_trace_missing_file_fails_closed(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_missing_trace",
        "TB-missing-trace",
        "run-missing-1",
        "ev-missing-1",
        include_trace_artifact=True,
        create_trace_file=False,  # declared in evidence, but file does not exist on disk
    )

    with pytest.raises(FileNotFoundError, match="FAIL CLOSED: declared retained trace file missing"):
        close_terminal_arm(
            repo_root=tmp_path,
            trajectory=arm["traj_path"],
            terminal=arm["terminal_path"],
            trace=None,
        )

    # Verify nothing was finalized
    assert not (arm["exp_dir"] / "rml_finalized").exists()


# =========================================================================
# Test C: Retained trace file digest mismatch -> FAIL CLOSED
# =========================================================================
def test_declared_trace_digest_mismatch_fails_closed(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_corrupt_trace",
        "TB-corrupt-trace",
        "run-corrupt-1",
        "ev-corrupt-1",
        include_trace_artifact=True,
    )

    # Corrupt trace file on disk
    arm["trace_file_path"].write_bytes(b'{"rows": [{"corrupt": true}]}')

    with pytest.raises(ValueError, match="FAIL CLOSED: retained trace file digest mismatch"):
        close_terminal_arm(
            repo_root=tmp_path,
            trajectory=arm["traj_path"],
            terminal=arm["terminal_path"],
            trace=None,
        )

    assert not (arm["exp_dir"] / "rml_finalized").exists()


# =========================================================================
# Test D: Genuine no-trace experiment legally unavailable
# =========================================================================
def test_genuine_no_trace_experiment_legally_unavailable(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_no_trace",
        "TB-no-trace",
        "run-notrace-1",
        "ev-notrace-1",
        include_trace_artifact=False,
    )

    result = close_terminal_arm(
        repo_root=tmp_path,
        trajectory=arm["traj_path"],
        terminal=arm["terminal_path"],
        trace=None,
    )

    assert result["pipeline_status"] == "COMPLETE"
    assert result["finalization_status"] == "FINALIZED"

    finalized_dir = arm["exp_dir"] / "rml_finalized"
    assert finalized_dir.is_dir()
    receipt = verified_receipt(finalized_dir)
    assert receipt["trace_status"] == "unavailable"
    assert not (finalized_dir / "trace.json").exists()
    assert not (finalized_dir / "trace_manifest.json").exists()


# =========================================================================
# Test E: Multi-arm independent closures (conditional-flow pattern)
# =========================================================================
def test_multi_arm_independent_finalizations(tmp_path, monkeypatch):
    setup_mock_repo(tmp_path)
    # A failing vault refresh is reported but never changes closure status.
    scripts = tmp_path / "vault" / "_scripts"
    scripts.mkdir(parents=True)
    (scripts / "refresh_vault.py").write_text(
        "import os, pathlib, sys\n"
        "pathlib.Path(__file__).with_name('seen').write_text(os.environ['MOLGAP_REPO_ROOT'])\n"
        "sys.exit('validate_vault.py exit 1: bad')\n")
    monkeypatch.setenv("MOLGAP_VAULT_AUTOREFRESH", "1")
    monkeypatch.setenv("MOLGAP_VAULT_ROOT", str(tmp_path / "vault"))

    # Create two arms: readback and recurrence
    arm1 = create_candidate_arm(
        tmp_path,
        "exp_multi_readback",
        "TB-cf-s42-readback",
        "run-cf-readback",
        "ev-cf-readback",
        include_trace_artifact=True,
        trace_artifact_name="conditional_pair_readback_trace",
        trace_relative_path="raw_trace_readback.json",
    )
    arm2 = create_candidate_arm(
        tmp_path,
        "exp_multi_recurrence",
        "TB-cf-s42-recurrence",
        "run-cf-recurrence",
        "ev-cf-recurrence",
        include_trace_artifact=True,
        trace_artifact_name="conditional_pair_recurrence_trace",
        trace_relative_path="raw_trace_recurrence.json",
    )

    multi_arms = [
        {
            "trajectory": arm1["traj_path"],
            "terminal": arm1["terminal_path"],
            "arm_identifier": "readback",
        },
        {
            "trajectory": arm2["traj_path"],
            "terminal": arm2["terminal_path"],
            "arm_identifier": "recurrence",
        },
    ]

    results = close_terminal_multi_arm(tmp_path, multi_arms)
    assert len(results) == 2
    assert results[0]["pipeline_status"] == "COMPLETE"
    assert results[1]["pipeline_status"] == "COMPLETE"
    assert results[0]["vault_refresh"].startswith("failed: validate_vault.py exit 1")
    assert (scripts / "seen").read_text() == str(tmp_path.resolve())

    # Verify Arm 1
    dir1 = arm1["exp_dir"] / "rml_finalized"
    assert dir1.is_dir()
    rec1 = verified_receipt(dir1)
    assert rec1["trace_status"] == "available"
    trace1 = load_canonical_trace(dir1 / "trace.json")
    assert trace1["trajectory_id"] == "TB-cf-s42-readback"
    assert trace1["run_id"] == "run-cf-readback"

    # Verify Arm 2
    dir2 = arm2["exp_dir"] / "rml_finalized"
    assert dir2.is_dir()
    rec2 = verified_receipt(dir2)
    assert rec2["trace_status"] == "available"
    trace2 = load_canonical_trace(dir2 / "trace.json")
    assert trace2["trajectory_id"] == "TB-cf-s42-recurrence"
    assert trace2["run_id"] == "run-cf-recurrence"


# =========================================================================
# Test F: Cross-arm trace mismatch fails closed
# =========================================================================
def test_cross_arm_trace_mismatch_fails_closed(tmp_path):
    setup_mock_repo(tmp_path)

    arm1 = create_candidate_arm(
        tmp_path,
        "exp_arm1",
        "TB-arm1",
        "run-arm1",
        "ev-arm1",
        include_trace_artifact=True,
    )
    arm2 = create_candidate_arm(
        tmp_path,
        "exp_arm2",
        "TB-arm2",
        "run-arm2",
        "ev-arm2",
        include_trace_artifact=True,
    )

    # First auto-resolve Arm 2's trace so we have a canonical trace
    _, arm2_trace = resolve_trace_for_terminal_arm(
        tmp_path, arm2["traj_path"], arm2["terminal_path"]
    )
    assert arm2_trace.is_file()

    # Attempt to feed Arm 2's trace into Arm 1
    with pytest.raises(ValueError, match="FAIL CLOSED:.*trajectory_id mismatch"):
        close_terminal_arm(
            repo_root=tmp_path,
            trajectory=arm1["traj_path"],
            terminal=arm1["terminal_path"],
            trace=arm2_trace,
        )


# =========================================================================
# Test G: CLI terminal-pipeline integration tests
# =========================================================================
def test_cli_terminal_pipeline_auto_resolves_trace(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_cli_auto",
        "TB-cli-auto",
        "run-cli-auto",
        "ev-cli-auto",
        include_trace_artifact=True,
    )

    # Invoke CLI terminal-pipeline without --trace
    cmd = [
        sys.executable,
        "-m",
        "molgap.research_memory",
        "--repo-root",
        str(tmp_path),
        "terminal-pipeline",
        "--trajectory",
        f"experiments/exp_cli_auto/trajectory.json",
        "--terminal",
        f"experiments/exp_cli_auto/terminal.json",
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT_PATH, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed: {res.stderr}\n{res.stdout}"
    out = json.loads(res.stdout)
    assert out["pipeline_status"] == "COMPLETE"
    assert out["finalization_status"] == "FINALIZED"

    # Verify receipt on disk
    finalized_dir = arm["exp_dir"] / "rml_finalized"
    rec = verified_receipt(finalized_dir)
    assert rec["trace_status"] == "available"


def test_cli_terminal_pipeline_missing_trace_exits_nonzero(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_cli_missing",
        "TB-cli-missing",
        "run-cli-missing",
        "ev-cli-missing",
        include_trace_artifact=True,
        create_trace_file=False,
    )

    cmd = [
        sys.executable,
        "-m",
        "molgap.research_memory",
        "--repo-root",
        str(tmp_path),
        "terminal-pipeline",
        "--trajectory",
        f"experiments/exp_cli_missing/trajectory.json",
        "--terminal",
        f"experiments/exp_cli_missing/terminal.json",
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT_PATH, capture_output=True, text=True)
    assert res.returncode != 0
    assert "FAIL CLOSED: declared retained trace file missing" in res.stderr
    assert not (arm["exp_dir"] / "rml_finalized").exists()


def test_cli_terminal_pipeline_genuine_no_trace(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_cli_notrace",
        "TB-cli-notrace",
        "run-cli-notrace",
        "ev-cli-notrace",
        include_trace_artifact=False,
    )

    cmd = [
        sys.executable,
        "-m",
        "molgap.research_memory",
        "--repo-root",
        str(tmp_path),
        "terminal-pipeline",
        "--trajectory",
        f"experiments/exp_cli_notrace/trajectory.json",
        "--terminal",
        f"experiments/exp_cli_notrace/terminal.json",
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT_PATH, capture_output=True, text=True)
    assert res.returncode == 0, f"CLI failed: {res.stderr}\n{res.stdout}"
    out = json.loads(res.stdout)
    assert out["pipeline_status"] == "COMPLETE"

    finalized_dir = arm["exp_dir"] / "rml_finalized"
    rec = verified_receipt(finalized_dir)
    assert rec["trace_status"] == "unavailable"


# =========================================================================
# Test H: Non-training traces excluded & semantic fields prioritized
# =========================================================================
def test_non_training_traces_are_excluded():
    for non_train in (
        "analysis_trace",
        "debug_trace",
        "inference_trace",
        "profile_trace",
        "eval_trace",
    ):
        assert not is_trace_artifact(
            {"name": non_train, "locator": f"experiments/exp/{non_train}.json"}
        )
        assert not is_trace_artifact(
            {"name": "trace", "locator": f"experiments/exp/{non_train}.json"}
        )
        assert not is_trace_artifact(
            {"name": "trace", "locator": "experiments/exp/trace.json", "purpose": non_train}
        )

    # Semantic fields prioritize training
    assert is_trace_artifact(
        {
            "name": "custom_log",
            "locator": "experiments/exp/custom.dat",
            "artifact_type": "training_trace",
        }
    )
    assert is_trace_artifact(
        {
            "name": "run_log",
            "locator": "experiments/exp/run.json",
            "purpose": "training_trace",
        }
    )


# =========================================================================
# Test I: Default trace manifest derives strictly from contract without guessing
# =========================================================================
def test_build_default_trace_manifest_derives_from_contract_without_guessing(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_manifest_test",
        "TB-manifest-test",
        "run-m-1",
        "ev-m-1",
        include_trace_artifact=True,
    )
    contract_file = tmp_path / "experiments/exp_manifest_test/contract.json"
    contract_file.write_text(
        json.dumps(
            {
                "format": "custom-contract-v1",
                "benchmark_id": "custom_pcqm_benchmark",
                "model_id": "custom_gptrans_model",
                "data_role_fingerprint": "fp_dataset_custom_123",
                "row_order_fingerprint": "fp_split_custom_456",
                "precision": "bf16",
                "optimizer": "adamw_custom",
            }
        ),
        encoding="utf-8",
    )

    traj_obj = json.loads(arm["traj_path"].read_text(encoding="utf-8"))
    term_obj = json.loads(arm["terminal_path"].read_text(encoding="utf-8"))
    trace_rec = {
        "trajectory_id": "TB-manifest-test",
        "run_id": "run-m-1",
        "observations": [
            {"optimizer_step": 10, "live_train_metric": 0.5, "ema_dev_metric": 0.4}
        ],
    }

    manifest = build_default_trace_manifest(tmp_path, traj_obj, term_obj, trace_rec)
    comp = manifest["comparability_identity"]
    assert comp["dataset_identity"] == "fp_dataset_custom_123"
    assert comp["row_split_identity"] == "fp_split_custom_456"
    assert comp["architecture_identity"] == "custom_gptrans_model"
    assert comp["precision_identity"] == "bf16"
    assert comp["optimizer_identity"] == "adamw_custom"
    assert comp["ema_semantics"] == "unknown"
    assert manifest["backtest_eligibility"]["eligible"] is False
    assert manifest["reference_id"] == "ev-ref-1"


@pytest.mark.parametrize("eligible,reasons,role", [
    (True, ["missing_frozen_reference"], "candidate"),
    (False, [], "candidate"),
    (False, [" "], "candidate"),
    (False, ["missing_frozen_reference"], "reference"),
])
def test_unreferenced_manifest_requires_explicit_ineligible_candidate(tmp_path, eligible, reasons, role):
    manifest = build_default_trace_manifest(
        tmp_path,
        {"trajectory_id": "TB-unreferenced", "state_at_start": {
            "contract_refs": ["contract.json"], "reference_ids": [],
        }},
        {"run_id": "run-unreferenced"},
        {"observations": []},
    )
    manifest["comparison_role"] = role
    manifest["backtest_eligibility"] = {"eligible": eligible, "exclusion_reasons": reasons}
    with pytest.raises(ValueError):
        validate_trace_manifest(manifest)


@pytest.mark.parametrize("reference", ["missing", ""])
def test_trace_manifest_still_requires_explicit_reference_field(tmp_path, reference):
    manifest = build_default_trace_manifest(
        tmp_path,
        {"trajectory_id": "TB-unreferenced", "state_at_start": {
            "contract_refs": ["contract.json"], "reference_ids": [],
        }},
        {"run_id": "run-unreferenced"},
        {"observations": []},
    )
    assert validate_trace_manifest(manifest)["reference_id"] is None
    if reference == "missing":
        del manifest["reference_id"]
    else:
        manifest["reference_id"] = reference
    with pytest.raises(ValueError):
        validate_trace_manifest(manifest)


def test_repository_validator_rejects_null_discarding_frozen_reference(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(tmp_path, "validate_null", "TB-validate-null", "run-null", "ev-null")
    manifest = build_default_trace_manifest(
        tmp_path, load_json_object(arm["traj_path"]), load_json_object(arm["terminal_path"]),
        {"observations": []},
    )
    manifest.update(reference_id=None,
                    trace_artifact_ref=arm["trace_file_path"].relative_to(tmp_path).as_posix(),
                    terminal_evidence_ref="experiments/ref_exp/v5_evidence.json")
    manifest["backtest_eligibility"]["exclusion_reasons"] = ["missing_frozen_reference"]
    (arm["exp_dir"] / "trace_manifest.json").write_bytes(json_bytes(manifest))
    with pytest.raises(ValueError, match="cannot discard a frozen reference"):
        validate_repository_records(tmp_path)


def test_unreferenced_two_arm_trace_custody_preserves_inputs_and_excludes_replay(tmp_path):
    setup_mock_repo(tmp_path)
    arms = []
    originals = []
    for index in range(2):
        arm = create_candidate_arm(
            tmp_path, f"unreferenced_{index}", f"TB-unreferenced-{index}",
            f"run-unreferenced-{index}", f"ev-unreferenced-{index}",
        )
        trajectory = load_json_object(arm["traj_path"])
        trajectory["state_at_start"]["reference_ids"] = []
        arm["traj_path"].write_bytes(json_bytes(trajectory))
        originals.append({path: path.read_bytes() for path in (
            arm["traj_path"], arm["terminal_path"], arm["trace_file_path"],
            arm["exp_dir"] / "contract.json",
        )})
        arms.append(arm)

    results = close_terminal_multi_arm(tmp_path, [
        {"trajectory": arm["traj_path"], "terminal": arm["terminal_path"]} for arm in arms
    ])
    assert all(result["pipeline_status"] == "COMPLETE" for result in results)
    validated = validate_repository_records(tmp_path)
    manifests = [record for _, record in validated["records"]["traces"]]
    assert len(manifests) == 2
    for arm, original, manifest in zip(arms, originals, sorted(manifests, key=lambda m: m["trajectory_id"])):
        assert all(path.read_bytes() == content for path, content in original.items())
        finalized = arm["exp_dir"] / "rml_finalized"
        assert verified_receipt(finalized)["trace_status"] == "available"
        canonical = load_canonical_trace(finalized / "trace.json")
        assert len(canonical["observations"]) == 2
        assert canonical["provenance"][0]["sha256"] == file_digest(arm["trace_file_path"])
        assert manifest["reference_id"] is None
        assert manifest["backtest_eligibility"]["eligible"] is False
        assert "missing_frozen_reference" in manifest["backtest_eligibility"]["exclusion_reasons"]
        evidence = load_json_object(finalized / "v5_evidence.json")
        assert evidence["outcome"]["comparison_status"] == "context_only"
        terminal_trajectory = load_json_object(finalized / "trajectory.json")
        assert terminal_trajectory["state_at_start"]["reference_ids"] == []
        assert "comparison_readiness_ref" not in terminal_trajectory
        retry = close_terminal_arm(tmp_path, arm["traj_path"], arm["terminal_path"])
        assert retry["finalization_status"] == "ALREADY_FINALIZED"

    outputs = {name: json.loads(payload) for name, payload in compile_research_memory(tmp_path).items()
               if name.endswith(".json")}
    screening = outputs["screening_backtest.json"]
    assert screening["included_comparable_groups"] == []
    assert all("missing_frozen_reference" in item["reasons"] for item in screening["excluded_traces"])
    assert outputs["replay_pool.json"]["entries"] == []
    assert outputs["replay_pool.json"]["action_entries"] == []

    # Even a caller bypassing schema validation cannot group null references.
    forged = copy.deepcopy(manifests)
    for manifest in forged:
        manifest["backtest_eligibility"] = {"eligible": True, "exclusion_reasons": []}
    forged[1]["comparison_role"] = "reference"
    assert build_screening_backtest(forged)["included_comparable_groups"] == []


def test_null_trace_reference_cannot_discard_frozen_reference(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(tmp_path, "discard_reference", "TB-discard", "run-discard", "ev-discard",
                               manifest_in_terminal=True)
    terminal = load_json_object(arm["terminal_path"])
    terminal["trace_manifest"]["reference_id"] = None
    terminal["trace_manifest"]["backtest_eligibility"]["exclusion_reasons"] = ["missing_frozen_reference"]
    arm["terminal_path"].write_bytes(json_bytes(terminal))
    with pytest.raises(ValueError, match="cannot discard a frozen reference"):
        close_terminal_arm(tmp_path, arm["traj_path"], arm["terminal_path"])
    assert not (arm["exp_dir"] / "rml_finalized").exists()


# =========================================================================
# Test J: Hardening Point 1 - Explicit canonical trace bypass prevention
# =========================================================================
def test_explicit_canonical_without_provenance_binding_fails_closed(tmp_path):
    """Declared raw trace in evidence + explicit canonical without provenance -> FAIL CLOSED."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_prov_fail",
        "TB-prov-fail",
        "run-pf-1",
        "ev-pf-1",
        include_trace_artifact=True,
    )
    unbound_canonical = arm["exp_dir"] / "unbound_canonical.json"
    trace_rec = canonicalize_trace(
        {
            "trajectory_id": "TB-prov-fail",
            "run_id": "run-pf-1",
            "metric_semantics": {
                "live_train_metric": {
                    "metric": "MAE",
                    "unit": "eV",
                    "target": "Gap",
                    "role_identity": "internal_train",
                    "weights": "live",
                    "direction": "minimize",
                },
                "live_dev_metric": None,
                "ema_dev_metric": None,
            },
            "observations": [
                {"sequence": 0, "event": "observation", "optimizer_step": 1, "live_train_metric": 0.5}
            ],
            "provenance": [
                {
                    "source": "some/other/path/raw.json",
                    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
                }
            ],
        }
    )
    unbound_canonical.write_bytes(json_bytes(trace_rec))

    with pytest.raises(
        ValueError,
        match="FAIL CLOSED: explicit canonical trace provenance does not bind to declared trace artifact",
    ):
        close_terminal_arm(
            repo_root=tmp_path,
            trajectory=arm["traj_path"],
            terminal=arm["terminal_path"],
            trace=unbound_canonical,
        )


def test_explicit_canonical_with_valid_provenance_binding_succeeds(tmp_path):
    """Declared raw trace in evidence + explicit canonical with matching provenance -> PASS."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_prov_pass",
        "TB-prov-pass",
        "run-pp-1",
        "ev-pp-1",
        include_trace_artifact=True,
    )
    raw_rel = arm["trace_file_path"].relative_to(tmp_path).as_posix()
    raw_sha = file_digest(arm["trace_file_path"])

    bound_canonical = arm["exp_dir"] / "bound_canonical.json"
    trace_rec = canonicalize_trace(
        {
            "trajectory_id": "TB-prov-pass",
            "run_id": "run-pp-1",
            "metric_semantics": {
                "live_train_metric": {
                    "metric": "MAE",
                    "unit": "eV",
                    "target": "Gap",
                    "role_identity": "internal_train",
                    "weights": "live",
                    "direction": "minimize",
                },
                "live_dev_metric": None,
                "ema_dev_metric": None,
            },
            "observations": [
                {"sequence": 0, "event": "observation", "optimizer_step": 1, "live_train_metric": 0.5}
            ],
            "provenance": [
                {
                    "source": raw_rel,
                    "sha256": raw_sha,
                }
            ],
        }
    )
    bound_canonical.write_bytes(json_bytes(trace_rec))

    result = close_terminal_arm(
        repo_root=tmp_path,
        trajectory=arm["traj_path"],
        terminal=arm["terminal_path"],
        trace=bound_canonical,
    )
    assert result["pipeline_status"] == "COMPLETE"
    receipt = verified_receipt(arm["exp_dir"] / "rml_finalized")
    assert receipt["trace_status"] == "available"


def test_explicit_canonical_declared_itself_matching_digest_succeeds(tmp_path):
    """Declared artifact in evidence is canonical trace + matching digest -> PASS."""
    setup_mock_repo(tmp_path)
    exp_dir = tmp_path / "experiments/exp_canon_self"
    exp_dir.mkdir(parents=True, exist_ok=True)
    canonical_file = exp_dir / "canonical_trace.json"
    trace_rec = canonicalize_trace(
        {
            "trajectory_id": "TB-canon-self",
            "run_id": "run-cs-1",
            "metric_semantics": {
                "live_train_metric": {
                    "metric": "MAE",
                    "unit": "eV",
                    "target": "Gap",
                    "role_identity": "internal_train",
                    "weights": "live",
                    "direction": "minimize",
                },
                "live_dev_metric": None,
                "ema_dev_metric": None,
            },
            "observations": [
                {"sequence": 0, "event": "observation", "optimizer_step": 1, "live_train_metric": 0.5}
            ],
        }
    )
    canonical_bytes = json_bytes(trace_rec)
    canonical_file.write_bytes(canonical_bytes)
    sha = sha256_bytes(canonical_bytes)

    arm = create_candidate_arm(
        tmp_path,
        "exp_canon_self",
        "TB-canon-self",
        "run-cs-1",
        "ev-cs-1",
        include_trace_artifact=True,
        trace_artifact_name="training_trace",
        trace_relative_path="canonical_trace.json",
        create_trace_file=False,
    )
    term_data = load_json_object(arm["terminal_path"])
    for a in term_data["evidence"]["artifacts"]:
        if a["name"] == "training_trace":
            a["sha256"] = sha
    term_data["artifact_hashes"]["experiments/exp_canon_self/canonical_trace.json"] = sha
    arm["terminal_path"].write_bytes(json_bytes(term_data))

    result = close_terminal_arm(
        repo_root=tmp_path,
        trajectory=arm["traj_path"],
        terminal=arm["terminal_path"],
        trace=canonical_file,
    )
    assert result["pipeline_status"] == "COMPLETE"
    receipt = verified_receipt(exp_dir / "rml_finalized")
    assert receipt["trace_status"] == "available"


def test_explicit_canonical_declared_itself_mismatched_digest_fails_closed(tmp_path):
    """Declared artifact in evidence is canonical trace + mismatched digest -> FAIL CLOSED."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_canon_mismatch",
        "TB-canon-mismatch",
        "run-cm-1",
        "ev-cm-1",
        include_trace_artifact=True,
        trace_artifact_name="training_trace",
        trace_relative_path="canonical_trace.json",
        create_trace_file=False,
    )
    canonical_file = arm["exp_dir"] / "canonical_trace.json"
    trace_rec = canonicalize_trace(
        {
            "trajectory_id": "TB-canon-mismatch",
            "run_id": "run-cm-1",
            "metric_semantics": {
                "live_train_metric": {
                    "metric": "MAE",
                    "unit": "eV",
                    "target": "Gap",
                    "role_identity": "internal_train",
                    "weights": "live",
                    "direction": "minimize",
                },
                "live_dev_metric": None,
                "ema_dev_metric": None,
            },
            "observations": [
                {"sequence": 0, "event": "observation", "optimizer_step": 1, "live_train_metric": 0.5}
            ],
        }
    )
    canonical_file.write_bytes(json_bytes(trace_rec))

    with pytest.raises(
        ValueError,
        match="FAIL CLOSED: explicit canonical trace digest mismatch with retention evidence",
    ):
        close_terminal_arm(
            repo_root=tmp_path,
            trajectory=arm["traj_path"],
            terminal=arm["terminal_path"],
            trace=canonical_file,
        )


# =========================================================================
# Test K: Hardening Point 2 - Scientific metric semantics & default manifest identity
# =========================================================================
def test_raw_trace_without_metric_semantics_fails_closed(tmp_path):
    """Raw trace without authoritative metric semantics anywhere -> FAIL CLOSED."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_no_semantics",
        "TB-no-semantics",
        "run-ns-1",
        "ev-ns-1",
        include_trace_artifact=True,
    )
    contract_path = arm["exp_dir"] / "contract.json"
    contract_path.write_bytes(b'{"schema": "contract-v1", "name": "c-no-sem"}\n')

    with pytest.raises(
        ValueError,
        match="FAIL CLOSED: cannot determine authoritative metric semantics for raw trace",
    ):
        close_terminal_arm(
            repo_root=tmp_path,
            trajectory=arm["traj_path"],
            terminal=arm["terminal_path"],
            trace=None,
        )


def test_raw_trace_with_contract_metric_semantics_succeeds(tmp_path):
    """Contract specifies metric semantics -> PASS and correctly propagated."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_contract_sem",
        "TB-contract-sem",
        "run-cs-1",
        "ev-cs-1",
        include_trace_artifact=True,
    )
    contract_path = arm["exp_dir"] / "contract.json"
    c_bytes = (
        json.dumps(
            {
                "schema": "contract-v1",
                "metric_semantics": {
                    "live_train_metric": {
                        "metric": "MSE",
                        "unit": "eV^2",
                        "target": "HOMO",
                        "role_identity": "train_role_x",
                        "weights": "live",
                        "direction": "minimize",
                    },
                    "live_dev_metric": None,
                    "ema_dev_metric": {
                        "metric": "MSE",
                        "unit": "eV^2",
                        "target": "HOMO",
                        "role_identity": "dev_role_x",
                        "weights": "ema",
                        "direction": "minimize",
                    },
                },
            }
        ).encode()
        + b"\n"
    )
    contract_path.write_bytes(c_bytes)
    term_data = load_json_object(arm["terminal_path"])
    term_data["artifact_hashes"]["experiments/exp_contract_sem/contract.json"] = sha256_bytes(c_bytes)
    arm["terminal_path"].write_bytes(json_bytes(term_data))

    result = close_terminal_arm(
        repo_root=tmp_path,
        trajectory=arm["traj_path"],
        terminal=arm["terminal_path"],
        trace=None,
    )
    assert result["pipeline_status"] == "COMPLETE"
    finalized_trace = load_canonical_trace(arm["exp_dir"] / "rml_finalized/trace.json")
    assert (
        finalized_trace["metric_semantics"]["live_train_metric"]["metric"] == "MSE"
    )
    assert (
        finalized_trace["metric_semantics"]["live_train_metric"]["target"] == "HOMO"
    )


def test_raw_trace_with_recovery_spec_succeeds(tmp_path):
    """Raw trace with explicit recovery_spec metric semantics -> PASS."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_rec_spec",
        "TB-rec-spec",
        "run-rs-1",
        "ev-rs-1",
        include_trace_artifact=True,
    )
    contract_path = arm["exp_dir"] / "contract.json"
    c_bytes = b'{"schema": "contract-v1", "name": "c-no-sem"}\n'
    contract_path.write_bytes(c_bytes)
    term_data = load_json_object(arm["terminal_path"])
    term_data["artifact_hashes"]["experiments/exp_rec_spec/contract.json"] = sha256_bytes(c_bytes)
    arm["terminal_path"].write_bytes(json_bytes(term_data))

    rec_spec = {
        "metric_semantics": {
            "live_train_metric": {
                "metric": "MAE",
                "unit": "eV",
                "target": "LUMO",
                "role_identity": "train_lumo",
                "weights": "live",
                "direction": "minimize",
            },
            "live_dev_metric": None,
            "ema_dev_metric": {
                "metric": "MAE",
                "unit": "eV",
                "target": "LUMO",
                "role_identity": "dev_lumo",
                "weights": "ema",
                "direction": "minimize",
            },
        }
    }

    result = close_terminal_arm(
        repo_root=tmp_path,
        trajectory=arm["traj_path"],
        terminal=arm["terminal_path"],
        trace=None,
        recovery_spec=rec_spec,
    )
    assert result["pipeline_status"] == "COMPLETE"
    finalized_trace = load_canonical_trace(arm["exp_dir"] / "rml_finalized/trace.json")
    assert (
        finalized_trace["metric_semantics"]["live_train_metric"]["target"] == "LUMO"
    )


def test_build_default_trace_manifest_unspecified_when_missing_contract(tmp_path):
    """When contract lacks identities, manifest fields are 'unspecified_in_contract' without guessing."""
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(
        tmp_path,
        "exp_manifest_unspecified",
        "TB-manifest-unspecified",
        "run-mu-1",
        "ev-mu-1",
        include_trace_artifact=True,
    )
    contract_file = tmp_path / "experiments/exp_manifest_unspecified/contract.json"
    contract_file.write_text("{}", encoding="utf-8")

    traj_obj = json.loads(arm["traj_path"].read_text(encoding="utf-8"))
    term_obj = json.loads(arm["terminal_path"].read_text(encoding="utf-8"))
    trace_rec = {
        "trajectory_id": "TB-manifest-unspecified",
        "run_id": "run-mu-1",
        "observations": [
            {"optimizer_step": 10, "live_train_metric": 0.5}
        ],
    }

    manifest = build_default_trace_manifest(tmp_path, traj_obj, term_obj, trace_rec)
    comp = manifest["comparability_identity"]
    assert comp["dataset_identity"] == "unspecified_in_contract"
    assert comp["row_split_identity"] == "unspecified_in_contract"
    assert comp["architecture_identity"] == "unspecified_in_contract"
    assert comp["precision_identity"] == "unspecified_in_contract"
    assert comp["optimizer_identity"] == "unspecified_in_contract"


# =========================================================================
# Test L: Hardening Point 3 - Multi-arm binding without string-guessing
# =========================================================================
def test_single_trace_auto_resolves_without_arm_identifier():
    """Single declared trace artifact resolves automatically when arm_identifier is None."""
    ev = {
        "artifacts": [
            {"name": "training_trace", "locator": "path/to/trace.json", "sha256": "abc"}
        ]
    }
    decl, art = inspect_trace_retention_evidence(ev, arm_identifier=None)
    assert decl is True
    assert art["locator"] == "path/to/trace.json"


def test_multi_trace_without_arm_identifier_fails_closed():
    """Multi-trace evidence without arm_identifier -> FAIL CLOSED (no string guessing)."""
    ev = {
        "artifacts": [
            {"name": "readback_trace", "locator": "path/arm1/trace.json", "sha256": "abc"},
            {"name": "recurrence_trace", "locator": "path/arm2/trace.json", "sha256": "def"},
        ]
    }
    with pytest.raises(
        ValueError,
        match="FAIL CLOSED: ambiguous multi-arm evidence \\(2 traces declared\\); explicit arm_identifier is required",
    ):
        inspect_trace_retention_evidence(ev, arm_identifier=None)


def test_multi_trace_with_explicit_arm_identifier_succeeds():
    """Multi-trace evidence with explicit arm_identifier selects the matching arm trace."""
    ev = {
        "artifacts": [
            {"name": "readback_trace", "locator": "path/readback/trace.json", "sha256": "abc"},
            {"name": "recurrence_trace", "locator": "path/recurrence/trace.json", "sha256": "def"},
        ]
    }
    decl, art = inspect_trace_retention_evidence(ev, arm_identifier="readback")
    assert decl is True
    assert art["name"] == "readback_trace"

    decl2, art2 = inspect_trace_retention_evidence(ev, arm_identifier="recurrence")
    assert decl2 is True
    assert art2["name"] == "recurrence_trace"


def test_multi_trace_with_unknown_arm_identifier_fails_closed():
    """Multi-trace evidence with unknown arm_identifier -> FAIL CLOSED."""
    ev = {
        "artifacts": [
            {"name": "readback_trace", "locator": "path/readback/trace.json", "sha256": "abc"},
            {"name": "recurrence_trace", "locator": "path/recurrence/trace.json", "sha256": "def"},
        ]
    }
    with pytest.raises(
        ValueError,
        match="FAIL CLOSED: retention evidence declares 2 traces, but none matched arm identifier",
    ):
        inspect_trace_retention_evidence(ev, arm_identifier="nonexistent")


def test_multi_trace_with_ambiguous_arm_identifier_fails_closed():
    """Multi-trace evidence with ambiguous arm_identifier matching multiple -> FAIL CLOSED."""
    ev = {
        "artifacts": [
            {"name": "arm_variant_1_trace", "locator": "path/arm1/trace.json", "sha256": "abc"},
            {"name": "arm_variant_2_trace", "locator": "path/arm2/trace.json", "sha256": "def"},
        ]
    }
    with pytest.raises(
        ValueError,
        match="FAIL CLOSED: ambiguous trace retention evidence for arm",
    ):
        inspect_trace_retention_evidence(ev, arm_identifier="arm_variant")



def test_batch_rebuild_once_preserves_independent_terminal_outcomes(tmp_path, monkeypatch):
    setup_mock_repo(tmp_path)
    from molgap.research_memory import pipeline
    arms = [create_candidate_arm(tmp_path, f"lean_{label}", f"T-lean-{label}", f"run-lean-{label}",
                                 f"ev-lean-{label}", include_trace_artifact=False) for label in "ab"]
    rebuild = pipeline.rebuild_research_memory
    calls = []
    def counted(root):
        calls.append(root)
        return rebuild(root)
    monkeypatch.setattr(pipeline, "rebuild_research_memory", counted)
    results = close_terminal_multi_arm(tmp_path, [
        {"trajectory": arms[0]["traj_path"], "terminal": arms[0]["terminal_path"]},
        {"trajectory": "experiments/missing/trajectory.json", "terminal": "missing.json"},
        {"trajectory": arms[1]["traj_path"], "terminal": arms[1]["terminal_path"]},
    ])
    assert [item["pipeline_status"] for item in results] == ["COMPLETE", "FINALIZATION_FAILED", "COMPLETE"]
    assert len(calls) == 1
    payloads = compile_research_memory(tmp_path)
    assert all((tmp_path / "research_memory/derived" / name).read_bytes() == raw for name, raw in payloads.items())
    assert all(verified_receipt(arm["exp_dir"] / "rml_finalized")["outcome"] != "ACTIVE" for arm in arms)


def test_derived_failure_recovers_from_receipts_without_finalizing_again(tmp_path, monkeypatch):
    setup_mock_repo(tmp_path)
    from molgap.research_memory import pipeline
    arm = create_candidate_arm(tmp_path, "lean_recovery", "T-lean-recovery", "run-lean-recovery",
                               "ev-lean-recovery", include_trace_artifact=False)
    rebuild = pipeline.rebuild_research_memory
    monkeypatch.setattr(pipeline, "rebuild_research_memory", lambda root: (_ for _ in ()).throw(OSError("synthetic disk failure")))
    result = close_terminal_multi_arm(tmp_path, [{"trajectory": arm["traj_path"], "terminal": arm["terminal_path"]}])[0]
    assert result["pipeline_status"] == "DERIVED_UPDATE_FAILED"
    assert result["canonical_finalization_preserved"] is True
    directory = arm["exp_dir"] / "rml_finalized"
    before = {path.name: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    monkeypatch.setattr(pipeline, "rebuild_research_memory", rebuild)
    monkeypatch.setattr(pipeline, "finalize", lambda *args, **kwargs: pytest.fail("recovery must not re-finalize or submit"))
    recovered = pipeline.recover_terminal_derived(tmp_path, [arm["traj_path"]])
    assert recovered[0]["pipeline_status"] == "COMPLETE"
    assert recovered[0]["finalization_status"] == "ALREADY_FINALIZED"
    assert before == {path.name: path.read_bytes() for path in directory.rglob("*") if path.is_file()}


@pytest.mark.parametrize("omitted", [(), ("costs",), ("roles",), ("costs", "roles")])
def test_compact_terminal_inputs_reconstruct_exact_legacy_package(tmp_path, omitted):
    setup_mock_repo(tmp_path)
    from molgap.research_memory.finalize import load_terminal_input, prospective_bytes
    arm = create_candidate_arm(tmp_path, "lean_package", "T-lean-package", "run-lean-package",
                               "ev-lean-package", include_trace_artifact=False)
    original = load_json_object(arm["terminal_path"])
    for key in omitted:
        original.pop(key)
    arm["terminal_path"].write_bytes(json_bytes(original))
    close_terminal_arm(tmp_path, arm["traj_path"], arm["terminal_path"])
    directory = arm["exp_dir"] / "rml_finalized"
    receipt = verified_receipt(directory)
    assert receipt["format"] == "molgap-rml-finalization-v2"
    assert not (directory / "prospective_snapshot.json").exists()
    assert load_terminal_input(directory) == original
    assert prospective_bytes(directory) == Path(arm["traj_path"]).read_bytes()
    compact = load_json_object(directory / "terminal_input.json")
    assert "evidence" not in compact and "decision" not in compact
    for key in ("costs", "roles"):
        assert (key in compact["published_components"]) == (key in original)
        if key in original:
            assert compact["published_components"][key] == []
    expected_digest = sha256_bytes(json_bytes({
        "trajectory_sha256": file_digest(arm["traj_path"]),
        "terminal": original,
        "trace_sha256": None,
    }))
    assert receipt["source_artifact_digest"] == expected_digest
    from molgap.research_memory.finalize import finalize
    assert finalize(tmp_path, arm["traj_path"], arm["terminal_path"])["status"] == "ALREADY_FINALIZED"
    # The same immutable scientific records remain readable through v1 receipt semantics.
    (directory / "prospective_snapshot.json").write_bytes(prospective_bytes(directory))
    (directory / "terminal_input.json").write_bytes(json_bytes(original))
    receipt["format"] = "molgap-rml-finalization-v1"
    receipt["finalizer_version"] = "1"
    receipt.pop("prospective_ref")
    receipt.pop("prospective_sha256")
    receipt["published_hashes"]["prospective_snapshot.json"] = file_digest(directory / "prospective_snapshot.json")
    receipt["published_hashes"]["terminal_input.json"] = file_digest(directory / "terminal_input.json")
    (directory / "finalization.json").write_bytes(json_bytes(receipt))
    assert verified_receipt(directory)["source_artifact_digest"] == receipt["source_artifact_digest"]
    assert load_terminal_input(directory) == original
    if not omitted:
        from molgap.research_memory.finalize import current_finalized_directory
        from molgap.research_memory.discovery import discover_records
        before = {p.relative_to(directory).as_posix():p.read_bytes()
                  for p in directory.rglob("*") if p.is_file()}
        amended = copy.deepcopy(original)
        old_ref = (directory / "finalization.json").relative_to(tmp_path).as_posix()
        amended["supersedes_finalization_ref"] = old_ref
        amended["artifact_hashes"][old_ref] = file_digest(directory / "finalization.json")
        amended["qualification_note"] = "Additional retained qualification review; science is unchanged."
        amended_path = arm["exp_dir"] / "qualification_terminal.json"
        amended_path.write_bytes(json_bytes(amended))
        result = close_terminal_arm(tmp_path, arm["traj_path"], amended_path)
        assert result["pipeline_status"] == "COMPLETE", result
        current = current_finalized_directory(tmp_path, arm["traj_path"])
        assert current.parent.parent == arm["exp_dir"] / "qualification_revisions"
        assert current != directory
        assert before == {p.relative_to(directory).as_posix():p.read_bytes()
                          for p in directory.rglob("*") if p.is_file()}
        discovered = discover_records(tmp_path)
        assert current / "trajectory.json" in discovered.trajectories
        assert directory / "trajectory.json" not in discovered.trajectories
        assert directory / "v5_evidence.json" not in discovered.evidence
        assert finalize(tmp_path, arm["traj_path"], amended_path)["status"] == "ALREADY_FINALIZED"
        stale = copy.deepcopy(amended)
        stale["qualification_note"] = "A second writer used the old receipt."
        amended_path.write_bytes(json_bytes(stale))
        with pytest.raises(ValueError, match="unique current finalization"):
            finalize(tmp_path, arm["traj_path"], amended_path)
        for field in ("decision", "metrics", "outcome", "authority", "role_use", "costs", "roles", "acceptance_ref"):
            changed = copy.deepcopy(amended)
            pointer = (current / "finalization.json").relative_to(tmp_path).as_posix()
            changed["supersedes_finalization_ref"] = pointer
            changed["artifact_hashes"][pointer] = file_digest(current / "finalization.json")
            if field == "decision":
                changed["decision"]["next_allowed_actions"] = ["ALTERED"]
            elif field in {"costs", "roles", "acceptance_ref"}:
                changed[field] = {"changed": True}
            else:
                changed["evidence"][field] = {"changed": True}
            amended_path.write_bytes(json_bytes(changed))
            with pytest.raises(ValueError, match="changed accepted"):
                finalize(tmp_path, arm["traj_path"], amended_path)
        fork = current.parent.parent / "competing_writer" / "rml_finalized"
        shutil.copytree(current, fork)
        with pytest.raises(ValueError, match="fork"):
            current_finalized_directory(tmp_path, arm["traj_path"])
        with pytest.raises(ValueError, match="fork"):
            discover_records(tmp_path)


@pytest.mark.parametrize("malformed", ["missing_action_id", "nonhashable_action_id", "missing_trajectory"])
@pytest.mark.parametrize("already_finalized", [False, True])
def test_malformed_middle_arm_preserves_batch_publication_and_rebuild(
    tmp_path, monkeypatch, malformed, already_finalized,
):
    setup_mock_repo(tmp_path)
    from molgap.research_memory import pipeline
    from molgap.research_memory.finalize import finalize
    arms = [create_candidate_arm(
        tmp_path, f"malformed_{label}", f"T-malformed-{label}", f"run-malformed-{label}",
        f"ev-malformed-{label}", include_trace_artifact=False,
    ) for label in "abc"]
    if already_finalized:
        finalize(tmp_path, arms[0]["traj_path"], arms[0]["terminal_path"])
    inputs = [{"trajectory": arm["traj_path"], "terminal": arm["terminal_path"]} for arm in arms]
    if malformed == "missing_trajectory":
        inputs[1].pop("trajectory")
    else:
        terminal = load_json_object(arms[1]["terminal_path"])
        if malformed == "missing_action_id":
            terminal.pop("action_id")
        else:
            terminal["action_id"] = []
        arms[1]["terminal_path"].write_bytes(json_bytes(terminal))
    rebuild = pipeline.rebuild_research_memory
    calls = []

    def counted(root):
        calls.append(root)
        return rebuild(root)

    monkeypatch.setattr(pipeline, "rebuild_research_memory", counted)
    results = close_terminal_multi_arm(tmp_path, inputs)
    assert [item["pipeline_status"] for item in results] == ["COMPLETE", "FINALIZATION_FAILED", "COMPLETE"]
    assert results[0]["finalization_status"] == ("ALREADY_FINALIZED" if already_finalized else "FINALIZED")
    assert results[2]["finalization_status"] == "FINALIZED"
    assert results[1]["error"]
    assert len(calls) == 1
    assert not (arms[1]["exp_dir"] / "rml_finalized").exists()
    for arm, result in ((arms[0], results[0]), (arms[2], results[2])):
        receipt = verified_receipt(arm["exp_dir"] / "rml_finalized")
        assert receipt["finalization_id"] == result["finalization_id"]
        assert result["validation_status"] == "VALID"
    payloads = compile_research_memory(tmp_path)
    assert all((tmp_path / "research_memory/derived" / name).read_bytes() == raw for name, raw in payloads.items())


def test_unreadable_unrelated_record_does_not_block_closing_a_new_arm(tmp_path):
    setup_mock_repo(tmp_path)
    from molgap.research_memory.finalize import finalize
    bystander, new = (create_candidate_arm(tmp_path, f"isolation_{label}", f"T-isolation-{label}",
        f"run-isolation-{label}", f"ev-isolation-{label}", include_trace_artifact=False) for label in "ab")
    # An unrelated historical trajectory that no longer parses must not stop this closure.
    bystander["traj_path"].write_bytes(b"{not json")
    assert finalize(tmp_path, new["traj_path"], new["terminal_path"])["status"] != "ALREADY_FINALIZED"


def test_legacy_terminal_package_closes_through_terminal_pipeline(tmp_path):
    setup_mock_repo(tmp_path)
    arm = create_candidate_arm(tmp_path, "exp_legacy", "TB-legacy", "run-legacy:1", "ev-legacy-1", include_trace_artifact=False)
    exp = arm["exp_dir"]
    (exp / "retrieved").mkdir()
    (exp / "retrieved" / "summary.json").write_text('{"mae": 0.1}\n')
    protected = {"official_validation": "untouched", "test_dev": "untouched", "test_challenge": "untouched"}
    (exp / "decision_in.json").write_text(json.dumps({
        "evidence_id": "ev-legacy-1", "scope": "500k", "finalized_at": "2026-11-28T09:00:00+09:00",
        "v5_outcome": {k: "x" for k in ("execution_status", "artifact_status", "comparison_status", "scientific_status",
                                         "transfer_status", "budget_decision", "full_handoff_status")},
        "outcome": "INCONCLUSIVE", "decision_ref": "experiments/exp_legacy/decision.md", "next_allowed_actions": [],
        "reopen_conditions": ["new authority"], "facts": {"effect_meV": -1.0, "ci_meV": [-2.0, 0.5], "failure_mode": None,
                                                           "search_terms": ["legacy"], "source": "experiments/exp_legacy/retrieved/summary.json"}}))
    (exp / "roles_in.json").write_text(json.dumps({"role_use": protected, "events": []}))
    args = dict(root=tmp_path, trajectory=arm["traj_path"], action_id="act-1", run_id="run-legacy:1",
                decision_file=exp / "decision_in.json", evidence_dirs=["experiments/exp_legacy/retrieved"],
                roles_file=exp / "roles_in.json", out="experiments/exp_legacy/legacy_out")
    for bad, message in ((dict(action_id="act-9"), "not frozen"), (dict(evidence_dirs=["experiments/exp_legacy/none"]), "need evidence")):
        with pytest.raises(ValueError, match=message):
            legacy_terminal(**{**args, **bad})
    (exp / "roles_in.json").write_text(json.dumps({"role_use": {"test_dev": "untouched"}, "events": []}))
    with pytest.raises(ValueError, match="protected role"):
        legacy_terminal(**args)
    (exp / "roles_in.json").write_text(json.dumps({"role_use": protected, "events": []}))
    made = legacy_terminal(**args)
    with pytest.raises(ValueError, match="new directory"):  # a closed package is never overwritten
        legacy_terminal(**args)
    result = close_terminal_arm(repo_root=tmp_path, trajectory=arm["traj_path"], terminal=tmp_path / made["terminal"])
    assert result["pipeline_status"] == "COMPLETE"
    assert verified_receipt(exp / "rml_finalized")["trace_status"] == "unavailable"
