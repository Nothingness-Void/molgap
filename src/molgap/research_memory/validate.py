"""RML validation and repository-pointer safety."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from molgap.evidence_pointers import (load_json_object as load_json)
from molgap.common.io import read_memo
from .paths import resolve_repo_pointer, verify_bound_artifact
from .published import reference_trajectory
from .schemas import pair_binding
from molgap.v5_common import validate_v5_evidence_envelope

from .discovery import DiscoveredRecords, discover_records
from .schemas import (validate_id, validate_cost_event, validate_role_event,
    validate_trace_manifest, validate_trajectory)
from molgap.common.spec import require


def _validate_pointers(root: Path, pointers: Iterable[str]) -> None:
    for pointer in pointers:
        require(not (not isinstance(pointer, str) or not pointer.strip()), "record pointer must be non-empty text")
        resolve_repo_pointer(root, pointer)


def _trajectory_pointers(record: Mapping[str, Any]) -> list[str]:
    state = record["state_at_start"]
    pointers = [*state["contract_refs"], *state["role_snapshot_refs"]]
    decision_state = record.get("decision_state", {})
    if decision_state.get("schema") == "molgap-decision-state-v2":
        pointers.append(decision_state["snapshot_ref"])
    paired = pair_binding(record)
    if paired is not None:
        pointers.append(paired["reference_trajectory_ref"])
    budget_ref = state.get("budget_snapshot_ref")
    if isinstance(budget_ref, str) and budget_ref:
        pointers.append(budget_ref)
    for action in record["actions"]:
        pointers.extend(action["evidence_refs"])
    pointers.extend(record["result"]["evidence_refs"])
    pointers.append(record["decision"]["decision_ref"])
    readiness = record.get("readiness")
    if isinstance(readiness, Mapping):
        comparison_ref = readiness.get("paired_comparison_ref")
        if isinstance(comparison_ref, str) and comparison_ref:
            pointers.append(comparison_ref)
        role_refs = readiness.get("role_history_refs")
        if isinstance(role_refs, list):
            pointers.extend(role_refs)
    comparison_readiness_ref = record.get("comparison_readiness_ref")
    if isinstance(comparison_readiness_ref, str) and comparison_readiness_ref:
        pointers.append(comparison_readiness_ref)
    return pointers


def sealed_bundle_ids(root: Path, *, verify: bool = False) -> set[str]:
    """Reference-bundle ids of the closed comparison records sealed at git tag strict-route-final.

    The full validator passed at that tag and left with the route; the files themselves must not change.
    """
    path = root / "research_memory/sealed_comparisons.json"
    rows = load_json(path)["records"] if path.is_file() else []
    if verify:
        for row in rows:
            source = root / row["path"]
            require(not source.is_file()  # an archived experiment leaves this checkout; its bytes stay at the tag
                    or hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == row["sha256_lf"],
                    f"sealed comparison record changed: {row['path']}")
    return {row["id"] for row in rows if row["kind"] == "reference_bundles"}


@read_memo()
def validate_repository_records(repo_root: str | Path, *,
                                discovered: DiscoveredRecords | None = None) -> dict[str, Any]:
    """Validate schemas, identities, references, canonical traces and the sealed comparison records."""
    root = Path(repo_root).resolve()
    discovered = discover_records(root) if discovered is None else discovered
    records: dict[str, list[tuple[Path, dict[str, Any]]]] = {"evidence": [], "trajectories": [], "costs": [],
        "roles": [], "traces": []}
    ids: dict[str, dict[str, Path]] = {"evidence_id": {}, "trajectory_id": {}, "hypothesis_id": {}, "cost_event_id": {},
        "role_event_id": {}}

    def unique(kind: str, value: str, path: Path) -> None:
        prior = ids[kind].get(value)
        require(prior is None, f"duplicate {kind} {value}: {prior} and {path}")
        ids[kind][value] = path

    for path in discovered.evidence:
        record = load_json(path)
        validate_v5_evidence_envelope(record, repo_root=root)
        validate_id(record["evidence_id"], f"{path}:evidence_id")
        unique("evidence_id", record["evidence_id"], path)
        records["evidence"].append((path, record))
    for path in discovered.trajectories:
        from .plan import resolve_decision_state
        record = validate_trajectory(resolve_decision_state(root, load_json(path)))
        unique("trajectory_id", record["trajectory_id"], path)
        unique("hypothesis_id", record["hypothesis"]["hypothesis_id"], path)
        _validate_pointers(root, _trajectory_pointers(record))
        records["trajectories"].append((path, record))
    for path in discovered.costs:
        record = validate_cost_event(load_json(path))
        unique("cost_event_id", record["cost_event_id"], path)
        _validate_pointers(root, [record["evidence_ref"]])
        records["costs"].append((path, record))
    for path in discovered.roles:
        record = validate_role_event(load_json(path))
        unique("role_event_id", record["role_event_id"], path)
        _validate_pointers(root, [record["evidence_ref"]])
        records["roles"].append((path, record))
    for path in discovered.traces:
        record = validate_trace_manifest(load_json(path))
        _validate_pointers(root, [record["contract_ref"], record["presentation_semantics_ref"],
            record["trace_artifact_ref"], record["terminal_evidence_ref"]])
        records["traces"].append((path, record))
        if "trace_artifact_sha256" in record:
            from .trace import load_canonical_trace, validate_manifest_trace
            verify_bound_artifact(root, record["trace_artifact_ref"], record["trace_artifact_sha256"])
            validate_manifest_trace(record, load_canonical_trace(resolve_repo_pointer(root, record["trace_artifact_ref"])))
    reference_bundle_ids = sealed_bundle_ids(root, verify=True)

    trajectory_by_id = {record["trajectory_id"]: record for _, record in records["trajectories"]}
    evidence_ids = {record["evidence_id"] for _, record in records["evidence"]}
    action_ids = {record["trajectory_id"]: {action["action_id"] for action in record["actions"]} for _,
        record in records["trajectories"]}
    def require_ids(path: Path, field: str, values: Iterable[str], known: set[str]) -> None:
        missing = sorted(set(values) - known)
        require(not missing, f"{path}:{field} contains missing IDs: {missing}")

    cost_ids = {record["cost_event_id"] for _, record in records["costs"]}
    for path, record in records["trajectories"]:
        if pair_binding(record) is not None:
            reference_trajectory(root, record)
        reference_bundle_id = record.get("reference_bundle_id")
        if (reference_bundle_id is not None and reference_bundle_id not in reference_bundle_ids):
            raise ValueError(f"{path}:reference_bundle_id references missing ID: " f"{reference_bundle_id}")
        missing_parents = sorted(set(record["state_at_start"]["parent_trajectory_ids"]) - set(trajectory_by_id))
        require(not missing_parents, f"{path}:state_at_start.parent_trajectory_ids contains missing IDs: " f"{missing_parents}")
        require_ids(path, "state_at_start.prior_trajectory_ids",
            record["state_at_start"].get("prior_trajectory_ids", []), set(trajectory_by_id))
        require_ids(path, "hypothesis.supporting_evidence_ids", record["hypothesis"]["supporting_evidence_ids"],
            evidence_ids)
        require_ids(path, "state_at_start.prior_evidence_ids", record["state_at_start"]["prior_evidence_ids"],
            evidence_ids)
        require_ids(path, "state_at_start.reference_ids", record["state_at_start"]["reference_ids"], evidence_ids)
        require_ids(path, "result.evidence_ids", record["result"]["evidence_ids"], evidence_ids)
        for action in record["actions"]:
            require_ids(path, f"actions.{action['action_id']}.cost_event_ids", action["cost_event_ids"], cost_ids)
        readiness = record.get("readiness")
        if isinstance(readiness, Mapping):
            require_ids(path, "readiness.candidate_evidence_id", [readiness["candidate_evidence_id"]], evidence_ids)
            require_ids(path, "readiness.compatible_reference_id", [readiness["compatible_reference_id"]], evidence_ids)
            require_ids(path, "readiness.qualification_100k_evidence_ids", readiness["qualification_100k_evidence_ids"],
                evidence_ids)
            require_ids(path, "readiness.qualification_500k_evidence_ids", readiness["qualification_500k_evidence_ids"],
                evidence_ids)
            require_ids(path, "readiness.native_cost_event_ids", readiness["native_cost_event_ids"], cost_ids)
        if record["record_mode"] == "prospective":
            expected_cost = record["hypothesis"]["expected_native_cost_ref"]
            validate_id(expected_cost, f"{path}:hypothesis.expected_native_cost_ref")
            require_ids(path, "hypothesis.expected_native_cost_ref", [expected_cost], cost_ids)
    for kind in ("costs", "roles"):
        for path, record in records[kind]:
            trajectory_id = record["trajectory_id"]
            require(trajectory_id in trajectory_by_id, f"{path}:trajectory_id references missing ID: {trajectory_id}")
            if record["action_id"] not in action_ids[trajectory_id]:
                raise ValueError(
                    f"{path}:action_id references missing action: "
                    f"{trajectory_id}:{record['action_id']}"
                )
    for path, record in records["traces"]:
        if record["trajectory_id"] not in trajectory_by_id:
            raise ValueError(f"{path}:trajectory_id references missing ID: {record['trajectory_id']}")
        if record["reference_id"] is None:
            trajectory = trajectory_by_id[record["trajectory_id"]]
            if trajectory["state_at_start"]["reference_ids"] or pair_binding(trajectory) is not None:
                raise ValueError(f"{path}:unreferenced trace cannot discard a frozen reference or same-run binding")
        elif record["reference_id"] not in evidence_ids:
            raise ValueError(f"{path}:reference_id references missing ID: {record['reference_id']}")
    return {"root": root, "discovered": discovered, "records": records}
