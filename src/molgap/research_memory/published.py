"""Read published finalizations and frozen same-run peers; imports nothing above this package."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from molgap.common.io import memoized_read
from molgap.common.spec import require
from molgap.evidence_pointers import load_json_object
from .paths import repo_local_path, resolve_repo_pointer, verify_bound_artifact
from .schemas import pair_binding, validate_pair_observation, validate_trajectory
from .trace import file_digest, json_bytes


def prospective_bytes(directory: Path, receipt: dict[str, Any] | None = None) -> bytes:
    receipt = receipt or load_json_object(directory / "finalization.json")
    if receipt.get("format") == "molgap-rml-finalization-v1":
        return (directory / "prospective_snapshot.json").read_bytes()
    # The original prospective input remains canonical; bind it instead of copying it.
    root = next(parent for parent in directory.parents if (parent / "experiments").is_dir())
    path = repo_local_path(root, receipt["prospective_ref"])
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == receipt["prospective_sha256"], "prospective input changed after finalization")
    return raw


def load_terminal_input(directory: Path) -> dict[str, Any]:
    """Read legacy embedded inputs or v2 pointers to the same published records."""
    package = load_json_object(directory / "terminal_input.json")
    if package.get("format") != "molgap-rml-terminal-input-v2":
        return package
    bindings = package.pop("published_components")
    package["format"] = "molgap-rml-terminal-package-v1"
    for key, entries in bindings.items():
        require(key in {"evidence", "decision", "costs", "roles"}, "unsupported terminal component")
        values = []
        for binding in entries:
            path = repo_local_path(directory, binding["ref"])
            require(file_digest(path) == binding["sha256"], "terminal component hash mismatch")
            value = load_json_object(path)
            if key == "decision":
                value = value["decision"]
            values.append(value)
        require(not (key in {"evidence", "decision"} and len(values) != 1), "terminal input requires one evidence and decision")
        package[key] = values[0] if key in {"evidence", "decision"} else values
    require({"evidence", "decision"} <= package.keys(), "incomplete terminal components")
    return package


def verified_receipt(directory: Path) -> dict[str, Any]:
    return copy.deepcopy(memoized_read("receipt", Path(directory) / "finalization.json",  # once per read_memo pass
                                       lambda: _verified_receipt(directory)))


def _verified_receipt(directory: Path) -> dict[str, Any]:
    receipt = load_json_object(repo_local_path(directory, "finalization.json"))
    require(receipt.get("format") in {"molgap-rml-finalization-v1", "molgap-rml-finalization-v2"}, "unsupported finalization receipt")
    actual_files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    require(actual_files == set(receipt["published_hashes"]) | {"finalization.json"}, "finalized directory inventory differs from receipt")
    require(set(receipt["replacements"]) <= set(receipt["published_hashes"]), "replacement is not a published record")
    for relative, digest in receipt["published_hashes"].items():
        path = repo_local_path(directory, relative)
        require(file_digest(path) == digest, f"finalized package changed: {relative}")
    required = {"trajectory.json", "v5_evidence.json", "terminal_input.json"}
    if receipt["format"] == "molgap-rml-finalization-v1":
        required.add("prospective_snapshot.json")
    require(required <= set(receipt["published_hashes"]), "incomplete finalization publication")
    source_digest = hashlib.sha256(json_bytes({"trajectory_sha256": hashlib.sha256(prospective_bytes(directory,
        receipt)).hexdigest(), "terminal": load_terminal_input(directory),
        "trace_sha256": file_digest(directory / "trace.json") if "trace.json" in receipt["published_hashes"] else None,
        })).hexdigest()
    require(source_digest == receipt["source_artifact_digest"], "finalization source digest mismatch")
    return receipt


def _qualification_amendment(root: Path, previous: Path, frozen_bytes: bytes,
                             package: dict, trace_bytes: bytes | None) -> None:
    """Requalification may add proof, never revise the accepted scientific result."""
    receipt = verified_receipt(previous)
    old = load_terminal_input(previous)
    require(prospective_bytes(previous, receipt) == frozen_bytes, "qualification revision changed the original prospective bytes")
    for field in ("trajectory_id", "run_id", "action_id", "decision", "acceptance_ref", "roles", "costs", "role_use"):
        if package.get(field) != old.get(field):
            raise ValueError("qualification revision changed accepted " + field)
    for field in (old["evidence"].keys() | package["evidence"].keys()) - {"artifacts"}:
        if package["evidence"].get(field) != old["evidence"].get(field):
            raise ValueError("qualification revision changed accepted evidence " + field)
    for field in ("artifacts",):
        if any(item not in package["evidence"].get(field, []) for item in old["evidence"].get(field, [])):
            raise ValueError("qualification revision removed accepted evidence artifacts")
    if any(package["artifact_hashes"].get(pointer) != digest for pointer, digest in old["artifact_hashes"].items()):
        raise ValueError("qualification revision changed accepted artifact bindings")
    old_manifest, new_manifest = old.get("trace_manifest"), package.get("trace_manifest")
    if old_manifest is not None or new_manifest is not None:
        if not isinstance(old_manifest, dict) or not isinstance(new_manifest, dict) or any(
                old_manifest.get(field) != new_manifest.get(field)
                for field in (old_manifest.keys() | new_manifest.keys()) - {"backtest_eligibility"}):
            raise ValueError("qualification revision changed accepted trace semantics")
    old_trace = (previous / "trace.json").read_bytes() if receipt["trace_status"] == "available" else None
    require(trace_bytes == old_trace, "qualification revision changed accepted trace bytes")


def current_finalized_directory(repo_root: str | Path, trajectory_or_directory: str | Path) -> Path:
    """Resolve the unique append-only qualification tip; forks never pick a winner."""
    root = Path(repo_root).resolve()
    path = repo_local_path(root, trajectory_or_directory)
    if path.is_file():
        path = path.parent
    if path.name == "rml_finalized":
        receipt = verified_receipt(path)
        owner = (repo_local_path(root, receipt["prospective_ref"]).parent
                 if receipt.get("prospective_ref") else path.parent)
    else:
        owner = path
    original = repo_local_path(root, owner / "rml_finalized")
    revisions = sorted((owner / "qualification_revisions").glob("*/rml_finalized"))
    if not original.is_dir():
        require(not revisions, "qualification revision has no original finalization")
        return original
    initial = verified_receipt(original)
    frozen = prospective_bytes(original, initial)
    directories = {original, *revisions}
    children = {}
    for directory in revisions:
        directory = repo_local_path(root, directory)
        receipt = verified_receipt(directory)
        package = load_terminal_input(directory)
        pointer = package.get("supersedes_finalization_ref")
        if not isinstance(pointer, str) or pointer not in package.get("artifact_hashes", {}):
            raise ValueError("qualification revision requires a hash-bound superseded receipt")
        parent = repo_local_path(root, pointer)
        if parent.name != "finalization.json" or parent.parent not in directories:
            raise ValueError("qualification revision parent is outside its prospective chain")
        verify_bound_artifact(root, pointer, package["artifact_hashes"][pointer])
        if (receipt["trajectory_id"] != initial["trajectory_id"] or prospective_bytes(directory, receipt) != frozen):
            raise ValueError("qualification revision changed its prospective identity")
        _qualification_amendment(root, parent.parent, frozen, package,
            (directory / "trace.json").read_bytes() if receipt["trace_status"] == "available" else None)
        require(parent.parent not in children, "qualification finalization fork requires explicit reconciliation")
        children[parent.parent] = directory
    current, visited = original, {original}
    while current in children:
        current = children[current]
        require(current not in visited, "qualification finalization chain contains a cycle")
        visited.add(current)
    require(visited == directories, "qualification finalization chain has an unreachable revision")
    return current


def reference_trajectory(root: Path, trajectory: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the frozen peer without using a later, unbound reference name."""
    binding = pair_binding(trajectory)
    require(binding is not None, "trajectory has no same-run replay binding")
    path = resolve_repo_pointer(root, binding["reference_trajectory_ref"])
    require(not (path is None or not path.is_file()), "same-run reference trajectory is not locally retained")
    reference = validate_trajectory(load_json_object(path))
    other = pair_binding(reference)
    require(not (other is None or other["comparison_role"] != "reference"), "same-run peer is not a frozen reference arm")
    if reference["trajectory_id"] != binding["reference_trajectory_id"] or (
        other["spec_identity"], other["logical_run_id"], other["reference_trajectory_ref"], other["arm_id"]
    ) != (binding["spec_identity"], binding["logical_run_id"], binding["reference_trajectory_ref"], binding["reference_arm_id"]):
        raise ValueError("same-run peer binding differs from frozen candidate binding")
    require(reference["state_at_start"]["source_commit"] == trajectory["state_at_start"]["source_commit"], "same-run peer source commit differs")
    return reference


def terminal_reference_evidence(root: Path, trajectory: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Bind a completed same-run control, including one excluded from trace replay."""
    binding = pair_binding(trajectory)
    require(binding is not None, "trajectory has no same-run replay binding")
    reference = reference_trajectory(root, trajectory)
    reference_path = resolve_repo_pointer(root, binding["reference_trajectory_ref"])
    assert reference_path is not None
    destination = current_finalized_directory(root, reference_path)

    require((destination / "finalization.json").is_file(), "same-run reference is not yet terminally accepted")
    verified_receipt(destination)
    require(prospective_bytes(destination) == reference_path.read_bytes(), "same-run reference prospective snapshot changed")
    finalized = load_json_object(destination / "trajectory.json")
    if (finalized["trajectory_id"] != reference["trajectory_id"]
            or finalized["state_at_start"] != reference["state_at_start"]
            or len(finalized["result"]["evidence_ids"]) != 1):
        raise ValueError("same-run reference has no unique accepted result")
    evidence = load_json_object(destination / "v5_evidence.json")
    evidence_id = finalized["result"]["evidence_ids"][0]
    if evidence["evidence_id"] != evidence_id or evidence["outcome"]["execution_status"] != "complete":
        raise ValueError("same-run reference evidence is incomplete")
    observation = validate_pair_observation(load_terminal_input(destination).get("same_run_observation"))
    if (observation["spec_identity"], observation["logical_run_id"], observation["source_commit"]) != (
        binding["spec_identity"], binding["logical_run_id"], reference["state_at_start"]["source_commit"]
    ):
        raise ValueError("same-run reference observation differs from frozen plan")
    return evidence_id, finalized


def accepted_reference_evidence(root: Path, trajectory: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return a replay-eligible control after its immutable finalization."""
    evidence_id, finalized = terminal_reference_evidence(root, trajectory)
    binding = pair_binding(trajectory)
    assert binding is not None
    reference_path = resolve_repo_pointer(root, binding["reference_trajectory_ref"])
    assert reference_path is not None
    destination = current_finalized_directory(root, reference_path)
    manifest_path = destination / "trace_manifest.json"
    require(manifest_path.is_file(), "same-run reference has no canonical trace manifest")
    manifest = load_json_object(manifest_path)
    if manifest["comparison_role"] != "reference" or manifest["reference_id"] != evidence_id or (
        not manifest["backtest_eligibility"]["eligible"] or manifest["backtest_eligibility"]["exclusion_reasons"]
    ):
        raise ValueError("same-run reference trace is not eligible")
    return evidence_id, finalized
