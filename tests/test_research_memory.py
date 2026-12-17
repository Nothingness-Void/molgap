from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from types import MappingProxyType

import pytest

from molgap.research_memory.backtest import build_screening_backtest
from molgap.research_memory.compiler import compile_research_memory
from molgap.research_memory.cost import build_cost_ledger
from molgap.research_memory.derived import EXPECTED_FORMATS, validate_derived_outputs
from molgap.research_memory.discovery import DiscoveredRecords
from molgap.research_memory.portability import (
    committed_head_differences,
    missing_locally_claimed_artifacts,
)
from molgap.research_memory.ready import build_ready_package
from molgap.research_memory.schemas import validate_id, validate_trajectory
from molgap.research_memory.summary import render_summary_markdown
from molgap.research_memory.validate import validate_repository_records


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def compiled_payloads():
    try:
        return MappingProxyType(compile_research_memory(REPO_ROOT))
    except ValueError as error:
        missing = str(error).partition("required repository pointer is missing: ")[2]
        if missing == "platforms/ims/v4_submit/dataset_registry.json" and not (REPO_ROOT / "platforms/ims").exists():
            pytest.skip(f"historical evidence requires the uninstalled IMS registry: {missing}")
        if not missing or subprocess.run(["git", "check-ignore", "-q", missing], cwd=REPO_ROOT).returncode:
            raise  # only a git-ignored file (model weights) may be absent from a checkout
        pytest.skip(f"this checkout lacks an uncommitted artifact: {missing}")


def test_k1_reference_raw_source_is_losslessly_restored():
    owner = REPO_ROOT / "experiments/v5_legacy_evidence_migration/k1_v4_100k_reference"
    binding = json.loads((owner / "trace_migration.json").read_text(encoding="utf-8"))
    original = REPO_ROOT / binding["retained_source_ref"]
    raw = original.read_bytes()
    pin = "a86d940044f0e591f5c4ac2978b1b32194d35f1bac19592195cacead1d024923"
    assert binding["source_trace_sha256"] == hashlib.sha256(raw).hexdigest() == pin
    attributes = subprocess.run(
        ["git", "check-attr", "text", "--", binding["retained_source_ref"]],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    assert attributes.stdout.rstrip().endswith(": text: unset")
    canonical = json.loads((owner / "trace.json").read_text(encoding="utf-8"))
    mapping = json.loads((owner / "trace_recovery_spec.json").read_text(encoding="utf-8"))["field_mapping"]
    source = json.loads(raw)
    assert set(source) == {"epochs"}
    assert len(source["epochs"]) == len(canonical["observations"]) == 40
    best = float("inf")
    for row, observation in zip(source["epochs"], canonical["observations"]):
        assert all(row[source_field] == observation[canonical_field]
                   for canonical_field, source_field in mapping.items())
        assert row["improved"] is (row["development_gap_mae_eV"] < best)
        best = min(best, row["development_gap_mae_eV"])


def _cost_event(
    event_id: str,
    device_status: str,
    device_value: float | None,
    *,
    cpu_status: str = "measurement_missing",
    cpu_value: float | None = None,
) -> dict:
    return {
        "cost_event_id": event_id,
        "trajectory_id": "TB-cost",
        "category": "training",
        "hardware": "T4",
        "measurement": {
            "device_hours": {"value": device_value, "status": device_status},
            "cpu_hours": {"value": cpu_value, "status": cpu_status},
            "wall_hours": {"value": None, "status": "measurement_missing"},
            "queue_hours": {"value": None, "status": "measurement_missing"},
        },
    }


def _ready_fixture() -> tuple[dict, dict, dict]:
    candidate_id = "ev-candidate"
    reference_id = "ev-reference"
    trajectory = {
        "schema": "molgap-trajectory-v1",
        "trajectory_id": "TB-ready-test",
        "record_mode": "prospective",
        "track": "B",
        "owner": "server",
        "family_id": "family-ready",
        "question": "Should the qualified candidate be transferred?",
        "hypothesis": {
            "hypothesis_id": "hyp-ready",
            "supporting_evidence_ids": [candidate_id],
            "alternative_explanations": ["run noise"],
            "related_closed_family_ids": ["closed-family"],
            "observed_deficiency": "The reference remains above the target MAE.",
            "changed_mechanism": "One frozen mechanism.",
            "cheapest_falsifier": "The frozen paired comparison.",
            "expected_native_cost_ref": "cost-ready",
            "decision_changed_if_positive": "Transfer.",
            "decision_changed_if_negative": "Close.",
        },
        "state_at_start": {
            "source_commit": "a" * 40,
            "source_config_identity": "source-config-v1",
            "contract_refs": ["contract.json"],
            "reference_ids": [reference_id],
            "parent_trajectory_ids": [],
            "prior_evidence_ids": [reference_id],
            "role_snapshot_refs": ["roles.json"],
            "budget_snapshot_ref": "budget.json",
        },
        "actions": [
            {
                "action_id": "action-ready",
                "type": "TRAIN",
                "source_commit": "a" * 40,
                "run_ids": ["run-1"],
                "attempt_ids": ["attempt-1"],
                "evidence_refs": ["comparison.json"],
                "cost_event_ids": ["cost-ready"],
            }
        ],
        "result": {
            "evidence_ids": [candidate_id],
            "evidence_refs": ["comparison.json"],
        },
        "decision": {
            "outcome": "READY_FOR_DESKTOP",
            "final": True,
            "decision_ref": "decision.md",
            "next_allowed_actions": ["TRANSFER"],
            "reopen_conditions": [],
        },
        "readiness": {
            "candidate_evidence_id": candidate_id,
            "qualification_100k_evidence_ids": [candidate_id],
            "qualification_500k_evidence_ids": [candidate_id],
            "funnel_requires_500k": True,
            "compatible_reference_id": reference_id,
            "candidate_contract_identity": "contract-v5",
            "reference_contract_identity": "contract-v5",
            "source_config_identity": "source-config-v1",
            "paired_comparison_ref": "comparison.json",
            "role_history_refs": ["roles.json"],
            "native_cost_event_ids": ["cost-ready"],
            "known_limitations": ["single seed"],
            "full_scale_question": "Does this exact candidate retain its gain at full scale?",
        },
    }
    evidence = {
        candidate_id: {
            "evidence_id": candidate_id,
            "legacy_contract": "contract-v5",
            "outcome": {
                "transfer_status": "qualified",
                "comparison_status": "complete",
            },
            "artifacts": [
                {
                    "name": "checkpoint",
                    "locator": "external://checkpoint",
                    "sha256": "b" * 64,
                    "availability": "durable_remote_verified",
                }
            ],
        },
        reference_id: {
            "evidence_id": reference_id,
            "legacy_contract": "contract-v5",
            "outcome": {},
            "artifacts": [],
        },
    }
    costs = {
        "cost-ready": {
            "cost_event_id": "cost-ready",
            "measurement": {
                "device_hours": {"value": 2.0, "status": "measured"},
                "cpu_hours": {"value": None, "status": "not_applicable"},
            },
        }
    }
    return trajectory, evidence, costs


def test_dangling_evidence_is_rejected_with_source_and_field(tmp_path, monkeypatch):
    pointer = tmp_path / "pointer.txt"
    pointer.write_text("fixture", encoding="utf-8")
    evidence_path = tmp_path / "v5_evidence.json"
    evidence_path.write_text(json.dumps({"evidence_id": "ev-known"}), encoding="utf-8")
    trajectory_path = tmp_path / "trajectory.json"
    trajectory = {
        "schema": "molgap-trajectory-v1",
        "trajectory_id": "TB-dangling",
        "record_mode": "retrospective_partial",
        "track": "B",
        "owner": "historical",
        "family_id": "family",
        "question": "Historical record.",
        "hypothesis": {
            "hypothesis_id": "hyp-dangling",
            "supporting_evidence_ids": [],
            "alternative_explanations": [],
            "related_closed_family_ids": [],
        },
        "state_at_start": {
            "source_commit": "unknown_retrospective",
            "contract_refs": [],
            "reference_ids": [],
            "parent_trajectory_ids": [],
            "prior_evidence_ids": [],
            "role_snapshot_refs": [],
        },
        "actions": [],
        "result": {
            "evidence_ids": ["ev-missing"],
            "evidence_refs": [],
        },
        "decision": {
            "outcome": "CLOSED",
            "decision_ref": pointer.name,
            "next_allowed_actions": [],
            "reopen_conditions": [],
        },
    }
    trajectory_path.write_text(json.dumps(trajectory), encoding="utf-8")
    discovered = DiscoveredRecords(
        evidence=(evidence_path,),
        trajectories=(trajectory_path,),
        costs=(),
        roles=(),
        traces=(),
        ready=(),
    )
    monkeypatch.setattr(
        "molgap.research_memory.validate.discover_records", lambda _: discovered
    )
    monkeypatch.setattr(
        "molgap.research_memory.validate.validate_v5_evidence_envelope",
        lambda record, repo_root: record,
    )
    with pytest.raises(ValueError, match=r"trajectory\.json:result\.evidence_ids.*ev-missing"):
        validate_repository_records(tmp_path)
    with pytest.raises(ValueError, match=r"trajectory\.json:result\.evidence_ids.*ev-missing"):
        validate_repository_records(tmp_path, verify_comparison_artifacts=False)


def test_portability_check_detects_uncommitted_pointer_closure(tmp_path):
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")

    source = tmp_path / "experiments" / "trace_manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text("{}", encoding="utf-8")
    contract = tmp_path / "contract.json"
    contract.write_text("{}", encoding="utf-8")
    sidecar = source.parent / "trace_migration.json"
    sidecar.write_text(
        json.dumps({"source_trace_ref": "source_trace.json"}), encoding="utf-8"
    )
    (tmp_path / "source_trace.json").write_text("{}", encoding="utf-8")
    evidence = tmp_path / "v5_evidence.json"
    evidence.write_text(
        json.dumps(
            {
                "authority": {"pointers": ["contract.json"]},
                "artifacts": [
                    {
                        "locator": "remote_only.pt",
                        "availability": "durable_remote_verified",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    git("add", "experiments/trace_manifest.json", "contract.json")
    git("commit", "-qm", "fixture")

    records = {
        "traces": [(source, {"contract_ref": "contract.json"})],
        "evidence": [
            (
                evidence,
                {
                    **json.loads(evidence.read_text(encoding="utf-8")),
                    "artifacts": [
                        {
                            "locator": "remote_only.pt",
                            "availability": "durable_remote_verified",
                        },
                        {
                            "locator": "locally_retained.pt",
                            "availability": "durable_local_verified",
                        },
                    ],
                },
            )
        ],
    }
    assert missing_locally_claimed_artifacts(tmp_path, records) == [
        f"{evidence}: locally_retained.pt"
    ]
    (tmp_path / "locally_retained.pt").write_bytes(b"artifact")
    assert missing_locally_claimed_artifacts(tmp_path, records) == []


def test_portability_check_rejects_dirty_runtime_and_derived_outputs(tmp_path):
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")

    paths = [
        "pyproject.toml",
        "src/molgap/__init__.py",
        "src/molgap/constants.py",
        "src/molgap/comparison_readiness.py",
        "src/molgap/evidence_pointers.py",
        "src/molgap/v5_common.py",
        "src/molgap/research_memory/__init__.py",
        "src/molgap/research_memory/cli.py",
        "research_memory/schemas/trajectory.json",
        "research_memory/policies/registry.json",
        "experiments/trajectory.json",
        "experiments/contract.json",
    ]
    from molgap.research_memory.compiler import DERIVED_FILENAMES

    paths.extend(f"research_memory/derived/{name}" for name in DERIVED_FILENAMES)
    for relative in paths:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "baseline")

    source = tmp_path / "experiments/trajectory.json"
    records = {
        "trajectories": [(source, {"contract_ref": "experiments/contract.json"})]
    }
    assert committed_head_differences(tmp_path, records) == {
        "missing_from_head": [],
        "changed_from_head": [],
    }

    (tmp_path / "src/molgap/research_memory/cli.py").write_text(
        "# local runtime change\n", encoding="utf-8"
    )
    (tmp_path / "research_memory/derived/research_summary.json").write_text(
        '{"stale": true}\n', encoding="utf-8"
    )
    untracked_module = tmp_path / "src/molgap/research_memory/new_module.py"
    untracked_module.write_text("# untracked runtime module\n", encoding="utf-8")

    assert committed_head_differences(tmp_path, records) == {
        "missing_from_head": ["src/molgap/research_memory/new_module.py"],
        "changed_from_head": [
            "research_memory/derived/research_summary.json",
            "src/molgap/research_memory/cli.py",
        ],
    }


def test_ready_rejects_retrospective():
    trajectory, evidence, costs = _ready_fixture()
    trajectory["record_mode"] = "retrospective_partial"
    with pytest.raises(ValueError, match="retrospective"):
        build_ready_package(trajectory, evidence, costs)


def test_ready_rejects_missing_reference():
    trajectory, evidence, costs = _ready_fixture()
    evidence.pop("ev-reference")
    with pytest.raises(ValueError, match="dangling evidence"):
        build_ready_package(trajectory, evidence, costs)


def test_ready_rejects_unreferenced_frozen_state_even_with_qualified_evidence():
    trajectory, evidence, costs = _ready_fixture()
    trajectory["state_at_start"]["reference_ids"] = []
    with pytest.raises(ValueError, match="compatible reference is absent from trajectory state"):
        build_ready_package(trajectory, evidence, costs)


def test_ready_rejects_empty_role_history():
    trajectory, evidence, costs = _ready_fixture()
    trajectory["readiness"]["role_history_refs"] = []
    with pytest.raises(ValueError, match="role history"):
        build_ready_package(trajectory, evidence, costs)


def test_ready_rejects_missing_artifact_sha():
    trajectory, evidence, costs = _ready_fixture()
    evidence["ev-candidate"]["artifacts"][0]["sha256"] = None
    with pytest.raises(ValueError, match="lacks SHA256"):
        build_ready_package(trajectory, evidence, costs)


def test_ready_rejects_unknown_native_cost():
    trajectory, evidence, costs = _ready_fixture()
    costs["cost-ready"]["measurement"]["device_hours"] = {
        "value": None,
        "status": "measurement_missing",
    }
    with pytest.raises(ValueError, match="measured native"):
        build_ready_package(trajectory, evidence, costs)


def test_cost_ledger_separates_measured_estimated_missing_and_not_applicable():
    ledger = build_cost_ledger(
        [
            _cost_event(
                "cost-m",
                "measured",
                2.0,
                cpu_status="not_applicable",
            ),
            _cost_event(
                "cost-e",
                "estimated",
                3.0,
                cpu_status="not_applicable",
            ),
        ]
    )
    device = ledger["totals_by_hardware"]["T4"]["device_hours"]
    assert device["measured"] == {"known_total": 2.0, "known_records": 1}
    assert device["estimated"] == {"known_total": 3.0, "known_records": 1}
    assert "total" not in device
    assert ledger["totals_by_hardware"]["T4"]["cpu_hours"]["not_applicable_records"] == 2
    assert ledger["totals_by_hardware"]["T4"]["wall_hours"]["unknown_records"] == 2
    assert ledger["cross_hardware_total"] is None


def test_edge_state_gpu_cost_preserves_unknown_cpu_accounting():
    record = json.loads(
        (
            REPO_ROOT
            / "experiments/pcqm_edge_state_full/costs/"
            "cost-TB-edgestate-rich-full-training.json"
        ).read_text(encoding="utf-8")
    )
    assert record["hardware"] == "IMS_GPU_UNSPECIFIED"
    assert record["measurement"]["cpu_hours"] == {
        "value": None,
        "status": "measurement_missing",
    }


def test_real_cost_completeness_separates_absent_and_incomplete_events(compiled_payloads):
    payloads = compiled_payloads
    report = json.loads(payloads["completeness_report.json"])
    trajectories = json.loads(payloads["trajectory_index.json"])["trajectories"]
    assert {record["trajectory_id"] for record in trajectories} >= {
        "TB-edgestate-rich-full-v1",
        "TB-geometry-transfer-500k-context",
        "TB-gine-1m-gap-specialist-v7",
        "TB-gptrans-noisy-nodes-100k-s42",
        "TB-gptrans-noisy-nodes-500k-s42",
        "TB-gptrans-noisy-pair-norm-100k-s42",
        "TB-gptrans-noisy-pair-norm-500k-s42",
        "TB-gptrans-t-100k-v4-reference",
        "TB-gptrans-t-500k-bridge",
        "TB-k1-gptrans-full-fusion-r3",
        "TB-k1-residual-reconciliation",
        "TB-matched-500k-v4-three-arm",
        "TB-pcqm-scale-transfer-attribution",
        "TB-pcqm-scale-transfer-diagnostic",
        "TB-recurrent-graph-state-100k-seed42",
        "TB-route-b-four-encoder-specialist",
        "TC-gptrans-flow-ablation-100k-s42",
        "TH-gptrans-conditional-flow-100k-s42-conditional_pair_readback",
        "TH-gptrans-conditional-flow-100k-s42-conditional_pair_recurrence",
    }
    costs = report["cost_completeness"]
    assert costs["trajectories_total"] == len(trajectories)
    assert costs["with_cost_event"] + costs["without_cost_event"] == len(trajectories)
    assert (costs["with_complete_native_measurement"]
            + costs["with_incomplete_native_measurement"] == costs["with_cost_event"])
    assert costs["with_complete_native_measurement"] >= 4
    issues = {item["code"]: item["count"] for item in report["issues"]}
    assert issues["missing_cost_event"] == costs["without_cost_event"]
    assert issues["incomplete_native_cost_measurement"] == costs["with_incomplete_native_measurement"]
    assert "missing_native_cost" not in issues


def test_local_desktop_records_have_v5_evidence_and_explicit_roles(compiled_payloads):
    payloads = compiled_payloads
    report = json.loads(payloads["completeness_report.json"])
    summary = json.loads(payloads["research_summary.json"])
    trajectories = {
        record["trajectory_id"]: record
        for record in json.loads(payloads["trajectory_index.json"])["trajectories"]
    }

    assert summary["evidence"]["validated"] >= 22
    assert summary["roles"]["explicit_events"] >= 30
    no_evidence_trajectories = next(
        (item["items"] for item in report["issues"] if item["code"] == "trajectory_without_v5_evidence"),
        [],
    )
    # NO_TRAIN and infrastructure attempts retain their own empty bindings;
    # retry3's terminal envelopes do not retroactively supply their evidence.
    input_init_gaps = {
        "TB-gptrans-input-init-100k-s42": "NO_TRAIN",
        "TB-gptrans-input-init-100k-t4-s42": "NO_TRAIN",
        "TB-gptrans-input-init-k1pair-candidate-100k-s42": "INCONCLUSIVE",
        "TB-gptrans-input-init-k1pair-reference-100k-s42": "INCONCLUSIVE",
        "TB-gptrans-input-init-k1pair-candidate-100k-s42-r2": "NO_TRAIN",
        "TB-gptrans-input-init-k1pair-reference-100k-s42-r2": "NO_TRAIN",
    }
    # These attempts have terminal evidence even though they never trained.
    for attempt in ("", "-v2", "-r2"):
        for arm in ("joint_norm", "separate_norm"):
            run = f"pcqm-gptrans-triplet-norm-100k-20261104-s42{attempt}-{arm}"
            item = trajectories["T-" + run]
            assert item["outcome"] == "NO_TRAIN"
            assert item["result_evidence_ids"] == ["ev-terminal-" + run]
    assert set(no_evidence_trajectories) == {
        "TB-gptrans-100k-transfer-control-local-20260925",
        "TB-gptrans-centered-logits-100k-s42",
        "TB-gptrans-frozen-transfer-probe-100k-to-500k",
        "TH-gptrans-conditional-flow-100k-s42-conditional_pair_readback",
        "TH-gptrans-conditional-flow-100k-s42-conditional_pair_recurrence",
    } | set(input_init_gaps)
    closed = trajectories["TB-pcqm-k1-single-true-ema-100k"]
    canonical = json.loads((REPO_ROOT / closed["record_path"]).read_bytes())
    assert canonical["decision"]["outcome"] == closed["outcome"] == "NEGATIVE_UNDER_CONTRACT"
    assert canonical["result"]["evidence_ids"] == closed["result_evidence_ids"] == [
        "pcqm-k1-single-true-ema-100k-closure"]
    # Saved-array reconciliation did not recover immutable executed source or
    # prospective chronology, so it remains context-only without a V5 envelope.
    frozen = trajectories["TB-gptrans-frozen-transfer-probe-100k-to-500k"]
    frozen_path = REPO_ROOT / frozen["record_path"]
    frozen_canonical = json.loads(frozen_path.read_text(encoding="utf-8"))
    assert frozen_canonical["record_mode"] == "retrospective_partial"
    assert frozen_canonical["comparison_class"] == "CONTEXT_ONLY"
    assert frozen_canonical["decision"]["outcome"] == "INCONCLUSIVE"
    assert frozen_canonical["result"]["evidence_ids"] == []
    assert frozen["result_evidence_ids"] == []
    assert not (frozen_path.parent / "v5_evidence.json").exists()
    for trajectory_id, outcome in input_init_gaps.items():
        indexed = trajectories[trajectory_id]
        canonical_path = REPO_ROOT / indexed["record_path"]
        canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
        assert canonical["trajectory_id"] == trajectory_id
        assert canonical["record_mode"] == "prospective"
        assert canonical["owner"] == "desktop"
        assert canonical["decision"]["outcome"] == outcome
        assert canonical["decision"]["next_allowed_actions"] == []
        assert canonical["result"] == {"evidence_ids": [], "evidence_refs": []}
        assert indexed["result_evidence_ids"] == []
        assert not (canonical_path.parent / "v5_evidence.json").exists()

    for arm, outcome in (("reference", "CLOSED"), ("candidate", "NEGATIVE_UNDER_CONTRACT")):
        trajectory_id = f"TB-gptrans-input-init-k1pair-{arm}-100k-s42-r3"
        evidence_id = f"pcqm-gptrans-input-init-k1pair-{arm}-100k-s42-r3"
        indexed = trajectories[trajectory_id]
        canonical_path = REPO_ROOT / indexed["record_path"]
        canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
        envelope_path = canonical_path.parent / "v5_evidence.json"
        envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
        assert canonical["record_mode"] == "prospective"
        assert canonical["result"]["evidence_ids"] == [evidence_id]
        assert envelope_path.relative_to(REPO_ROOT).as_posix() in canonical["result"]["evidence_refs"]
        assert envelope["evidence_id"] == evidence_id
        assert envelope["outcome"]["scientific_status"] == outcome
        assert envelope["outcome"]["comparison_status"] == "paired_endpoint_only_not_strict"
        assert envelope["outcome"]["transfer_status"] == "not_ready"
        assert indexed["result_evidence_ids"] == [evidence_id]
        assert indexed["outcome"] == outcome
        assert indexed["completeness_status"] == "complete"
        assert trajectory_id not in no_evidence_trajectories
    for arm in ("reference", "joint"):
        trajectory_id = f"TB-gptrans-100k-local-{arm}-control-20260925"
        assert trajectories[trajectory_id]["completeness_status"] == "complete"
        assert trajectory_id not in no_evidence_trajectories
    assert trajectories["TB-gptrans-centered-logits-100k-s42"]["outcome"] == "INCONCLUSIVE"
    assert trajectories["TB-gptrans-centered-logits-100k-s42"]["result_evidence_ids"] == []
    assert trajectories["TB-gptrans-noisy-pair-norm-500k-s42"]["completeness_status"] == "complete"
    assert trajectories["TB-gptrans-noisy-pair-norm-500k-s42"]["outcome"] == "NEGATIVE_UNDER_CONTRACT"
    assert trajectories["TB-gptrans-pair-norm-500k-s42"]["outcome"] == "NEGATIVE_UNDER_CONTRACT"
    pair_norm_replay = [
        entry for entry in json.loads(payloads["replay_pool.json"])["entries"]
        if entry["trajectory_id"] == "TB-gptrans-pair-norm-500k-s42"
    ]
    assert len(pair_norm_replay) == 1
    assert pair_norm_replay[0]["capability"] == "complete"
    assert pair_norm_replay[0]["exclusion_reasons"] == []
    assert trajectories["TB-matched-500k-v4-three-arm"]["result_evidence_ids"] == [
        "pcqm-matched-500k-v4-three-arm"
    ]
    assert trajectories["TB-k1-residual-reconciliation"]["result_evidence_ids"] == [
        "pcqm-k1-residual-reconciliation"
    ]
    assert trajectories["TB-pcqm-scale-transfer-attribution"]["result_evidence_ids"] == [
        "pcqm-scale-transfer-attribution-no-train"
    ]
    assert trajectories["TB-k1-full-convergence-20260919"]["outcome"] == "CLOSED"
    assert trajectories["TB-gptrans-full-convergence-20260919"]["outcome"] == "INCONCLUSIVE"
    assert trajectories["TC-k1-pair-value-decoupled-100k-s42"]["outcome"] == "INCONCLUSIVE"
    assert trajectories["TB-gptrans-feature-denoise-full-atom-100k-s42"]["outcome"] == "INCONCLUSIVE"
    assert trajectories["TB-gptrans-feature-denoise-full-atom-bond-100k-s42"]["outcome"] == "INCONCLUSIVE"
    assert trajectories["TB-distance-angle-triangle-500k-20260911"]["outcome"] == "POSITIVE_UNDER_CONTRACT"
    assert trajectories["TB-xian-determinism-audit-20260915"]["outcome"] == "NEGATIVE_UNDER_CONTRACT"


def test_empty_numeric_basis_serializes_as_null():
    ledger = build_cost_ledger(
        [_cost_event("cost-missing", "measurement_missing", None)]
    )
    measured = ledger["totals_by_hardware"]["T4"]["device_hours"]["measured"]
    assert measured == {"known_total": None, "known_records": 0}


def test_measured_zero_remains_real_zero():
    ledger = build_cost_ledger([_cost_event("cost-zero", "measured", 0.0)])
    measured = ledger["totals_by_hardware"]["T4"]["device_hours"]["measured"]
    assert measured == {"known_total": 0.0, "known_records": 1}


def test_not_applicable_only_is_not_zero_or_unknown():
    ledger = build_cost_ledger(
        [
            _cost_event(
                "cost-na",
                "not_applicable",
                None,
                cpu_status="not_applicable",
            )
        ]
    )
    device = ledger["totals_by_hardware"]["T4"]["device_hours"]
    assert device["measured"]["known_total"] is None
    assert device["estimated"]["known_total"] is None
    assert device["unknown_records"] == 0
    assert device["not_applicable_records"] == 1


def test_estimated_only_does_not_create_measured_zero():
    ledger = build_cost_ledger([_cost_event("cost-est", "estimated", 1.25)])
    device = ledger["totals_by_hardware"]["T4"]["device_hours"]
    assert device["measured"] == {"known_total": None, "known_records": 0}
    assert device["estimated"] == {"known_total": 1.25, "known_records": 1}


def _summary_with_bucket(bucket: dict) -> dict:
    return {
        "evidence": {"validated": 0, "without_trajectory": 0},
        "trajectories": {"outcomes": {}},
        "transfer": {"ready_valid": 0, "ready_blocked": 0, "missing_references": 0},
        "roles": {"explicit_events": 0, "coarse_historical": 0, "repeatedly_selected": 0},
        "cost": {
            "totals_by_hardware": {"T4": {"device_hours": bucket}},
            "unknown_events": 1,
            "completeness": {
                "trajectories_total": 1,
                "with_cost_event": 1,
                "without_cost_event": 0,
                "with_complete_native_measurement": 0,
                "with_incomplete_native_measurement": 1,
            },
        },
        "backtest": {"status": "insufficient_evidence", "eligible": 0, "excluded": 0},
        "memory_gaps": [],
    }


def test_markdown_points_to_json_for_hardware_cost():
    bucket = build_cost_ledger(
        [_cost_event("cost-missing", "measurement_missing", None)]
    )["totals_by_hardware"]["T4"]["device_hours"]
    markdown = render_summary_markdown(_summary_with_bucket(bucket))
    assert "1 hardware/unit rows over 1 hardware ids" in markdown and "T4" not in markdown


def test_all_derived_json_schemas_match_generated_top_level_contracts(compiled_payloads):
    payloads = compiled_payloads
    for output_name in EXPECTED_FORMATS:
        output = json.loads(payloads[output_name])
        schema_name = output_name.replace("_", "-").replace(
            ".json", "-v1.schema.json"
        )
        schema = json.loads(
            (REPO_ROOT / "research_memory/schemas" / schema_name).read_text(
                encoding="utf-8"
            )
        )
        assert set(schema["required"]) == set(output), output_name
        assert set(schema["properties"]) == set(output), output_name
        assert schema["additionalProperties"] is False

    ledger_schema = json.loads(
        (
            REPO_ROOT / "research_memory/schemas/cost-ledger-v1.schema.json"
        ).read_text(encoding="utf-8")
    )
    assert "estimated_event_count" in ledger_schema["required"]
    assert set(ledger_schema["$defs"]["basis"]["properties"]["known_total"]["type"]) == {
        "number",
        "null",
    }


def test_prospective_missing_hypothesis_field_is_rejected():
    trajectory, _, _ = _ready_fixture()
    del trajectory["hypothesis"]["cheapest_falsifier"]
    with pytest.raises(ValueError, match="cheapest_falsifier"):
        validate_trajectory(trajectory)


def test_hand_added_cpu_test_flag_is_checked_as_a_normal_trajectory():
    trajectory, _, _ = _ready_fixture()
    trajectory["hypothesis"]["supporting_evidence_ids"] = []
    with pytest.raises(ValueError, match="supporting evidence"):
        validate_trajectory({**trajectory, "cpu_test": True})
    trajectory["trajectory_id"] = "T-cpu-test-infra-cpu-test-x"  # the id closure_prep writes
    trajectory["hypothesis"]["related_closed_family_ids"], trajectory["state_at_start"]["prior_evidence_ids"] = [], []
    validate_trajectory({**trajectory, "cpu_test": True})


@pytest.mark.parametrize("value", ["bad id", "../x", "a/b", "a\\b", "x\ny", " C:"])
def test_malformed_ids_are_rejected(value):
    with pytest.raises(ValueError):
        validate_id(value, "fixture.id")


def _trace(run_id, role, optimizer):
    return {
        "trajectory_id": f"TB-{run_id}",
        "run_id": run_id,
        "reference_id": "ev-reference",
        "comparison_role": role,
        "x_axis": "optimizer_steps",
        "backtest_eligibility": {"eligible": True, "exclusion_reasons": []},
        "exposure": {"optimizer_steps": 100, "sample_presentations": 12800},
        "comparability_identity": {
            "scientific_contract": "v5",
            "dataset_identity": "100k",
            "row_split_identity": "rows-v1",
            "architecture_identity": "arch",
            "optimizer_identity": optimizer,
            "lr_schedule_identity": "cosine",
            "target_transform_identity": "direct-gap",
            "precision_identity": "fp32",
            "ema_semantics": "none",
            "evaluation_role_identity": "development",
            "selection_role_identity": "development",
            "x_axis_semantics": "optimizer_steps",
            "terminal_endpoint_identity": "step-100",
            "matched_architecture_required": False,
        },
    }


def test_incompatible_traces_remain_insufficient():
    result = build_screening_backtest(
        [_trace("candidate", "candidate", "adamw"), _trace("reference", "reference", "sgd")]
    )
    assert result["status"] == "insufficient_evidence"
    assert result["recommended_early_stop"] is None
    assert result["false_stop_count"] is None
    assert result["native_cost_saved"] is None
    assert result["policy_activated"] is False
    # Equal missing values never establish a comparison, even with one reference.
    traces = [_trace("candidate", "candidate", "adamw"), _trace("reference", "reference", "adamw")]
    for trace in traces:
        trace["comparability_identity"]["dataset_identity"] = "unspecified_in_contract"
    result = build_screening_backtest(traces)
    assert result["included_comparable_groups"] == []
    assert all("missing_comparability_identity:dataset_identity" in row["reasons"]
               for row in result["excluded_traces"])


def test_invalid_derived_output_is_rejected(compiled_payloads):
    payloads = compiled_payloads
    outputs = {
        name: json.loads(payload)
        for name, payload in payloads.items()
        if name.endswith(".json")
    }
    outputs["cost_ledger.json"]["cross_hardware_total"] = 0
    with pytest.raises(ValueError, match="must not aggregate across hardware"):
        validate_derived_outputs(outputs)


def test_cards_filter_by_outcome_and_term(tmp_path):
    from molgap.research_memory.cards import _keywords, select

    assert _keywords("training mean of all two atom pair norm", "pcqm-k1-sam-100k") == ["norm", "pair", "sam"]
    cards = [
        {"outcome": "NEGATIVE_UNDER_CONTRACT", "mechanism": "sharpness-aware step", "keywords": ["sharpness"]},
        {"outcome": "POSITIVE_UNDER_CONTRACT", "mechanism": "pair norm", "keywords": ["pair"]},
    ]
    assert select(cards, outcome="NEGATIVE_UNDER_CONTRACT", term="SHARPNESS") == cards[:1]
    assert select(cards, term="sharp") == []  # whole words only: "SAM" must not match "same"/"sample"
    assert select(cards, term="PAIR") == cards[1:]
    assert select(cards, term="pair NORM") == select(cards, term=["pair", "norm"]) == cards[1:]  # every word
    assert select(cards, term="pair sharpness") == [] and select(cards, term="pair nor") == []
    assert select(cards) == cards


def test_card_effect_is_own_run_against_closed_reference(tmp_path, capsys):
    from molgap.research_memory.cards import build_cards

    def put(rel, value):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(json.dumps(value), encoding="utf-8")
        return rel

    rows = []
    # Two runs share the arm name "pretrained"; run "lever" has two lever arms (reference closes NEGATIVE).
    for run, delta, ref_outcome in (("a", 0.001, "CLOSED"), ("b", 0.002, "CLOSED"), ("lever", -0.0008, "NEGATIVE_UNDER_CONTRACT")):
        pa = put(f"experiments/x/{run}/pretrained/paired_analysis.json",
                 {"mean_delta_eV": delta, "lower_95_eV": delta - 1e-4, "upper_95_eV": delta + 1e-4})
        ready = put(f"experiments/x/{run}/ready.json", {"reference_id": f"ev-{run}-ref",
                    "candidate_artifact_bindings": {"paired_analysis": {"ref": pa}}})
        for arm, outcome, record in (("ref", ref_outcome, {}), ("pretrained", "NEGATIVE_UNDER_CONTRACT",
                                                             {"comparison_readiness_ref": ready})):
            rows.append({"trajectory_id": f"T-{run}-{arm}", "family_id": "f", "outcome": outcome,
                         "result_evidence_ids": [f"ev-{run}-{arm}"],
                         "record_path": put(f"experiments/x/{run}/{arm}.json", record)})
    put("research_memory/derived/trajectory_index.json", {"trajectories": rows})
    effects = {c["trajectory_id"]: c["effect_meV"] for c in build_cards(tmp_path)}
    assert effects == {"T-a-ref": None, "T-a-pretrained": pytest.approx(1.0), "T-b-ref": None,
                       "T-b-pretrained": pytest.approx(2.0), "T-lever-ref": None, "T-lever-pretrained": None}

    # --ref: another revision's committed cards join the local ones, each naming its source; local wins an id.
    from molgap.research_memory.cli import main

    def cards(*extra):
        main(["--repo-root", str(tmp_path), "cards", *extra])
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    before = cards()
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    other = [rows[0], {**rows[3], "outcome": "INCONCLUSIVE"}, {**rows[1], "trajectory_id": "T-other"}]
    put("research_memory/derived/trajectory_index.json", {"trajectories": other})
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "other"], ["tag", "other"]):
        subprocess.run(git + args, check=True)
    put("research_memory/derived/trajectory_index.json", {"trajectories": rows})
    assert cards() == before and all("source" not in c for c in before)
    merged = {c["trajectory_id"]: c for c in cards("--ref", "other")}
    assert len(merged) == len(rows) + 1 and merged["T-b-pretrained"]["outcome"] == "NEGATIVE_UNDER_CONTRACT"
    assert merged["T-b-pretrained"]["source"]["ref"] == "local"
    assert merged["T-other"]["source"]["ref"] == "other" and merged["T-other"]["source"]["last_commit"]
    assert merged["T-other"]["source"]["record_path"] == rows[1]["record_path"]
    assert merged["T-other"]["effect_meV"] == pytest.approx(1.0)  # same projection, read from git objects
    with pytest.raises(SystemExit) as failed:
        cards("--ref", "missing")
    assert failed.value.code not in (0, None)


def test_lookup_and_gaps_are_read_only_views():
    from molgap.research_memory.cards import _search_terms, gaps, lookup

    def card(fam, outcome, effect=None):
        return {"trajectory_id": fam, "family_id": fam, "outcome": outcome, "mechanism": "norm", "keywords": ["norm"],
                "failure_mode": None,
                "falsifier": "f", "reopen_conditions": None, "effect_meV": effect, "search_terms": []}

    cards = [card("a-100k", "NEGATIVE_UNDER_CONTRACT", 1.0), card("b-100k", "NEGATIVE_UNDER_CONTRACT"),
             card("b-500k", "POSITIVE_UNDER_CONTRACT")]
    cards[1]["decision_ref"] = "experiments/b/terminal_decision.md"
    found = lookup(cards, mechanism="norm")
    assert [u["family_id"] for u in found["unfalsified"]] == ["b-100k", "b-500k"]
    assert [u["negative_without_effect"] for u in found["unfalsified"]] == [
        [{"trajectory_id": "b-100k", "decision_ref": cards[1]["decision_ref"]}], []]
    assert lookup(cards, family="a-")["matches"] == cards[:1]
    assert lookup(cards, mechanism="B-5")["matches"] == cards[2:]  # also the family id, case-insensitive
    assert lookup(cards, mechanism="NOR")["matches"] == cards  # case-insensitive substring
    cards[0]["failure_mode"] = "below_gate"
    assert lookup(cards, mechanism="below")["matches"] == cards[:1]  # and the failure_mode
    assert lookup(cards, mechanism="ensemble")["matches"] == []
    assert _search_terms({"mechanism": "lower-peak-lr", "family_id": "pcqm-k1-sam-100k", "failure_mode": "below_gate",
                          "search_terms": ["sharpness"]}) == ["sharpness", "below_gate", "lower", "peak", "sam"]
    many = "-".join(f"w{c}{c}" for c in "abcdefghi")
    assert _search_terms({"mechanism": "Free prose norm.", "family_id": many, "failure_mode": None,
                          "search_terms": []}) == many.split("-")[:8]  # prose is not tokenized; capped at 8
    assert lookup(cards, term="1.0", mechanism="norm")["matches"] == cards[:1]
    assert lookup(cards, mechanism="nor B-")["matches"] == cards[1:]  # several substrings, all required
    assert lookup(cards, mechanism="norm ensemble")["matches"] == []
    from molgap.research_memory.cli import main
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()) as out:  # CLI: several words per flag, one call
        main(["--repo-root", str(REPO_ROOT), "lookup", "--term", "initialization", "noise",
              "--mechanism", "init", "seed", "--compact"])
    rows = out.getvalue().splitlines()
    assert rows[:-1] and all("initialization-seed-noise" in row for row in rows[:-1])
    flagged = gaps(cards)["contradictions"]  # same arm "b" across scales; "a" has no 500K partner
    assert [(f["key"], f["a"]["scale_k"], f["b"]["scale_k"]) for f in flagged] == [("b", 100, 500)]
    assert flagged[0]["kind"] == "outcome_differs_across_scale_needs_review"
    from molgap.research_memory.cards import compact_line, levers
    assert compact_line(cards[0]) == "a-100k | NEGATIVE_UNDER_CONTRACT | a-100k | norm | +1.00 | below_gate"
    assert compact_line(cards[1]).endswith("| null (see experiments/b/terminal_decision.md) | -")
    assert levers(cards, "b-100k")[1:] == [
        "b-100k | b-100k | NEGATIVE_UNDER_CONTRACT | null (see experiments/b/terminal_decision.md) | - | norm"]
    assert [row.split(" | ")[0] for row in levers(cards, "*-100k")[1:]] == ["a-100k", "b-100k"]
    from molgap.research_memory.cards import gaps_compact
    assert gaps_compact(gaps(cards)) == [
        "sparse | a-100k | n=1 with_effect=1", "sparse | b-100k | n=1 with_effect=0",
        "sparse | b-500k | n=1 with_effect=0",
        "contradiction | b | b-100k 100k NEGATIVE_UNDER_CONTRACT null vs b-500k 500k POSITIVE_UNDER_CONTRACT null"]


def test_levers_lists_every_tested_k1_100k_lever_from_real_cards():
    from molgap.research_memory.cards import build_cards, levers
    rows = levers(build_cards(REPO_ROOT), "pcqm-k1-*-100k")
    families = {row.split(" | ")[0] for row in rows[1:]}
    for lever in ("lr2e4", "lr8e4-warmup", "wd5e2", "init-noise", "sam", "extremal-readout", "initial-residual"):
        assert f"pcqm-k1-{lever}-100k" in families
    lr = [row for row in rows if row.startswith("pcqm-k1-lr2e4-100k |")]
    assert lr and all("null (see experiments/pcqm_k1_lr2e4_100k/terminal_decision.md)" in row for row in lr)
    # Uncarded historical trajectories surface as one pointer line, never as cards.
    from molgap.research_memory.cards import historical_pointer
    cards = build_cards(REPO_ROOT)
    degree = historical_pointer(REPO_ROOT, cards, mechanism="degree")
    assert degree.startswith("# not in cards: 2 historical trajectories match in "
                             "experiments/pcqm_k1_complete_local_audit/historical_evidence.md")
    assert "TC-k1-degree-balance-100k-s42 POSITIVE_BELOW_GATE" in degree
    assert historical_pointer(REPO_ROOT, cards, family="pcqm-k1-*-100k").startswith("# not in cards: 37 ")
    assert historical_pointer(REPO_ROOT, cards, term="degree") and not historical_pointer(REPO_ROOT, cards)
    assert historical_pointer(REPO_ROOT, cards, mechanism="no-such-mechanism") is None
    assert historical_pointer(REPO_ROOT, cards, mechanism="degree balance") == historical_pointer(
        REPO_ROOT, cards, mechanism="balance") and historical_pointer(REPO_ROOT, cards, term="degree no-such") is None


def test_erratum_scope_comes_from_the_bound_file_and_its_experiment(tmp_path):
    from molgap.research_memory.validate import _load_errata

    real = "experiments/pcqm_k1_init_noise_100k/terminal_decision.md"
    assert sorted(key[0] for key in _load_errata(REPO_ROOT)) == [
        "experiments/pcqm_h1_heldout_budget/decision.md", real]
    base = json.loads((REPO_ROOT / "experiments/pcqm_k1_init_noise_100k/errata/terminal_decision_hash.json").read_text("utf-8"))
    run = "experiments/pcqm_k1_init_noise_100k/runs/x/"
    for home, target in [("pcqm_k1_init_noise_100k", run + "paired_analysis.json"),  # result
                         ("pcqm_k1_init_noise_100k", run + "cost_records.json"),  # contract
                         ("other_experiment", real),  # erratum filed in another experiment
                         ("pcqm_k1_init_noise_100k", real.replace("/", "\\"))]:  # locator must match exactly
        errata = tmp_path / "experiments" / home / "errata"
        errata.mkdir(parents=True, exist_ok=True)
        (errata / "e.json").write_text(json.dumps({**base, "target_locator": target}), encoding="utf-8")
        with pytest.raises(ValueError, match="erratum may only excuse"):
            _load_errata(tmp_path)
        (errata / "e.json").unlink()


def test_crlf_tolerance_needs_head_roles_normalize_and_closure_numbers_are_finite(tmp_path):
    from molgap.research_memory.paths import verify_bound_artifact
    from molgap.research_memory.saved_analysis import run
    from molgap.research_memory.schemas import validate_closure_facts

    (tmp_path / "note.md").write_bytes(b"a\r\nb\r\n")
    lf_sha = hashlib.sha256(b"a\nb\n").hexdigest()
    for args in (["init", "-q"], ["add", "note.md"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    with pytest.raises(ValueError, match="SHA mismatch"):  # staged only, not in HEAD
        verify_bound_artifact(tmp_path, "note.md", lf_sha)
    subprocess.run(["git", "-c", "user.email=t@e.invalid", "-c", "user.name=t", "commit", "-qm", "x"], cwd=tmp_path, check=True)
    verify_bound_artifact(tmp_path, "note.md", lf_sha)
    for role in ("Official_Validation", "official_validation ", "test-dev", "test dev", " Test \t Challenge"):
        with pytest.raises(ValueError, match="protected"):
            run("paired", [], role_id=role)
    facts = {"format": "molgap-closure-facts-v1"}
    for bad in ({"effect_meV": float("nan")}, {"effect_meV": float("inf")}, {"ci_meV": [0.0, float("-inf")]}):
        with pytest.raises(ValueError, match="closure facts"):
            validate_closure_facts({**facts, **bad})
    assert validate_closure_facts({**facts, "effect_meV": -1.5, "ci_meV": [-2, 0.5]})["effect_meV"] == -1.5


def test_rml_git_helpers_decode_utf8_in_a_chinese_path(tmp_path, monkeypatch):
    """N1: git prints UTF-8; a console-code-page decode made the root and log text mojibake, so queries saw nothing."""
    from molgap.research_memory import cards
    from molgap.research_memory.cli import _root
    repo = tmp_path / "中文仓库"
    repo.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "--allow-empty", "-m", "研究记录")
    monkeypatch.chdir(repo)
    assert _root(None) == repo.resolve()
    assert cards._git(repo, "log", "-1", "--format=%s").strip() == "研究记录"


def test_archived_records_skip_artifact_checks_and_are_listed(tmp_path):
    """U11: an archived record's missing files are skipped and named; any other missing file still fails."""
    from molgap.research_memory.paths import resolve_repo_pointer, tolerate_archived_records, verify_bound_artifact
    from molgap.research_memory.portability import missing_locally_claimed_artifacts
    (tmp_path / "research_memory").mkdir()
    (tmp_path / "research_memory/archived_artifacts.json").write_text(json.dumps({"archived": ["experiments/old/"]}), encoding="utf-8")
    gone, other = "experiments/old/w.pt", "experiments/new/w.pt"
    claim = lambda loc: {"artifacts": [{"availability": "local", "locator": loc}]}  # noqa: E731
    records = {"evidence": [(tmp_path / "e.json", claim(gone)), (tmp_path / "f.json", claim(other))]}
    for check in (lambda p: resolve_repo_pointer(tmp_path, p), lambda p: verify_bound_artifact(tmp_path, p, "0" * 64)):
        with pytest.raises(ValueError):
            check(gone)  # never tolerated outside the check's own scope
    with tolerate_archived_records() as skipped:
        assert resolve_repo_pointer(tmp_path, gone) == (tmp_path / gone).resolve()
        verify_bound_artifact(tmp_path, gone, "0" * 64)
        for check in (lambda p: resolve_repo_pointer(tmp_path, p), lambda p: verify_bound_artifact(tmp_path, p, "0" * 64)):
            with pytest.raises(ValueError):
                check(other)  # not registered
        assert [m.split(": ")[1] for m in missing_locally_claimed_artifacts(tmp_path, records)] == [other]
    assert set(skipped) == {gone}
