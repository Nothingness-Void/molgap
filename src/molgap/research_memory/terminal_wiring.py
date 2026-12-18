"""Terminal-side trace closure and orchestration contract.

Enforces that experiments with retained training trace evidence cannot silently
finalize with trace_status=unavailable.  Maintains RML core 1:1 finalization model:
1 trajectory + 1 terminal artifact + 0 or 1 canonical trace = 1 RML finalization.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from molgap.evidence_pointers import load_json_object
from molgap.common.io import publish_immutable_bytes
from .paths import artifact_locator, bound_artifact_path, repo_local_path
from .pipeline import finalize_rebuild_backtest
from .recovery import recover_trace
from .trace import atomic_write, canonicalize_trace, file_digest, json_bytes, load_canonical_trace
from molgap.common.spec import require

_UNSPECIFIED = "unspecified_in_contract"
_TRAINING_KINDS = {"training_trace", "train_trace", "training_log", "training_history"}
_NON_TRAINING = ("analysis", "debug", "inference", "profile", "eval")
_TRACE_NAMES = {"trace", "training_trace", "raw_trace", "train_trace", "train_log"}
_TRACE_SUFFIXES = ("/trace.json", "\\trace.json", "trace.json", "/trace.csv", "\\trace.csv", "trace.csv", "train_log.csv")
# Raw training-log row keys: the first present key wins, in canonical observation order.
_RAW_ROW_KEYS = {"epoch_or_pass": ("epoch", "epoch_or_pass"), "optimizer_step": ("optimizer_step", "step"),
                 "sample_presentations": ("sample_presentations",), "learning_rate": ("learning_rate", "lr"),
                 "live_train_metric": ("train_mae_eV", "train_loss", "live_train_metric"),
                 "live_dev_metric": ("live_dev_metric",),
                 "ema_dev_metric": ("development_mae_eV", "dev_mae_eV", "ema_dev_metric"),
                 "wall_time_seconds": ("elapsed_seconds", "wall_time_seconds")}


def _generated_metadata_refs(trajectory: Mapping[str, Any]) -> list[str]:
    """Return only generated JSON pointers already frozen by the trajectory."""
    state = trajectory.get("state_at_start", {})
    readiness = trajectory.get("readiness")
    readiness = readiness if isinstance(readiness, Mapping) else {}
    values = [*state.get("contract_refs", []), *state.get("role_snapshot_refs", []), state.get("budget_snapshot_ref"),
              *(ref for action in trajectory.get("actions", []) for ref in action.get("evidence_refs", [])),
              *trajectory.get("result", {}).get("evidence_refs", []), trajectory.get("decision", {}).get("decision_ref"),
              readiness.get("paired_comparison_ref"), *readiness.get("role_history_refs", []),
              trajectory.get("comparison_readiness_ref")]
    result = []
    for value in values:
        if (isinstance(value, str) and value not in result and value.lower().endswith(".json")
                and "generated" in value.replace("\\", "/").split("/")):
            result.append(value)
    return result


def _restore_frozen_generated_metadata(root: Path, trajectory: Mapping[str, Any], package_dir: str | Path | None, *,
        _verification=None) -> dict[str, str]:
    """Restore missing generated JSON pins without replacing existing bytes."""
    if package_dir is None:
        return {}
    from molgap.experiment_package import (_PackageVerification, read_packaged_text, verify_experiment_source_package)

    package = Path(package_dir).absolute()
    verification = _verification or _PackageVerification()
    manifest = verify_experiment_source_package(package, _verification=verification)
    source_commit = trajectory.get("state_at_start", {}).get("source_commit")
    require(manifest.get("source_commit") == source_commit, "Frozen source package differs from trajectory source commit")
    # V2 packages carry immutable generated-record pins in the verified manifest. The V1 fallback reads only
    # the small sidecar and never reparses the source archive.
    pins = dict(manifest.get("generated_records") or {})
    if not pins:
        inventory = json.loads((package / "SOURCE_FILES.json").read_text(encoding="utf-8"))
        pins = {entry["path"]: entry["sha256"] for entry in inventory.get("files", [])}
    allowlist = set(manifest.get("relative_allowlist", []))
    restored = {}
    for relative in _generated_metadata_refs(trajectory):
        require(relative in allowlist, "Frozen package does not contain generated metadata: " + relative)
        expected = pins.get(relative)
        require(isinstance(expected, str), "Generated metadata is not pinned by the frozen package: " + relative)
        raw = read_packaged_text(package, relative, _verification=verification).encode("utf-8")
        require(hashlib.sha256(raw).hexdigest() == expected, "Frozen generated metadata hash mismatch: " + relative)
        target = repo_local_path(root, relative)
        if target.exists():
            require(target.read_bytes() == raw, "Existing generated metadata differs from its frozen pin: " + relative)
        else:
            publish_immutable_bytes(target, raw)
        restored[relative] = expected
    return restored


def is_trace_artifact(artifact: Mapping[str, Any]) -> bool:
    """Check whether a V5 evidence artifact declares a retained training trace.

    Semantic fields decide first; non-training traces (analysis, debug, inference, profile, eval) are excluded
    explicitly, and filename heuristics remain only as a backward-compatible fallback.
    """
    if not isinstance(artifact, Mapping):
        return False
    name, locator = (str(artifact.get(key, "")).lower() for key in ("name", "locator"))
    for key in ("artifact_type", "kind", "role", "category", "purpose"):
        value = str(artifact.get(key, "")).lower()
        if value in _TRAINING_KINDS:
            return True
        if any(marker in value for marker in (*_NON_TRAINING, "test")):
            return False
    if any(marker in text for marker in (*_NON_TRAINING, "test_trace") for text in (name, locator)):
        return False
    return name in _TRACE_NAMES or name.endswith("_trace") or locator.endswith(_TRACE_SUFFIXES)


def inspect_trace_retention_evidence(evidence: Mapping[str, Any],
        arm_identifier: str | None = None) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(trace_declared, matching_artifact_or_None)`` from V5 evidence artifacts, failing closed on ambiguity."""
    artifacts = evidence.get("artifacts", [])
    if not isinstance(artifacts, Sequence) or isinstance(artifacts, (str, bytes)):
        return False, None
    traces = [dict(a) for a in artifacts if is_trace_artifact(a)]
    if not traces:
        return False, None
    arm = arm_identifier.lower().replace("-", "_") if arm_identifier else None
    locators = lambda items: [a.get("locator") for a in items]
    mentions = lambda a: any(arm in str(a.get(key, "")).lower().replace("-", "_") for key in ("name", "locator"))
    if len(traces) == 1:
        # An arm identifier must not conflict with sibling artifacts of that arm.
        if arm and not mentions(traces[0]) and any(mentions(a) for a in artifacts):
            raise ValueError(f"FAIL CLOSED: arm identifier '{arm_identifier}' does not match "
                             f"the single declared trace artifact '{traces[0].get('locator')}'")
        return True, traces[0]
    if not arm:
        raise ValueError(f"FAIL CLOSED: ambiguous multi-arm evidence ({len(traces)} traces declared); "
                         f"explicit arm_identifier is required: {locators(traces)}")
    matched = [a for a in traces if mentions(a)]
    if len(matched) == 1:
        candidate = matched[0]
        # Sibling provenance: other artifacts of this arm must agree with the candidate trace.
        if any(mentions(a) and not is_trace_artifact(a) for a in artifacts):
            parent = Path(candidate["locator"]).parent.as_posix().lower()
            if arm not in parent and arm not in str(candidate.get("name", "")).lower():
                raise ValueError(f"FAIL CLOSED: candidate trace '{candidate['locator']}' does not match "
                                 f"sibling arm artifact provenance for arm '{arm_identifier}'")
        return True, candidate
    if not matched:
        raise ValueError(f"FAIL CLOSED: retention evidence declares {len(traces)} traces, "
                         f"but none matched arm identifier '{arm_identifier}': {locators(traces)}")
    raise ValueError(f"FAIL CLOSED: ambiguous trace retention evidence for arm '{arm_identifier}': {locators(matched)}")


def _frozen_contract(root: Path, ref: str) -> dict[str, Any]:
    """Load the frozen contract named by ``ref``; an absent or unreadable contract is empty."""
    if ref:
        path = repo_local_path(root, ref)
        if path.is_file():
            try:
                return load_json_object(path)
            except Exception:
                pass
    return {}


def _live_semantics(holder: Any) -> dict[str, Any] | None:
    semantics = holder.get("metric_semantics") if isinstance(holder, Mapping) else None
    return dict(semantics) if isinstance(semantics, Mapping) and semantics.get("live_train_metric") else None


def resolve_metric_semantics(repo_root: str | Path, trajectory_obj: Mapping[str, Any], terminal_obj: Mapping[str, Any],
        raw_data: Mapping[str, Any], recovery_spec: Mapping[str, Any] | None = None,
        has_ema_metric: bool = False) -> dict[str, Any]:
    """Resolve authoritative metric semantics without guessing scientific defaults.

    Sources checked in order: ``recovery_spec``, ``raw_data``, terminal evidence, the frozen contract's
    ``metric_semantics``, then the contract's explicit target/metric/unit declarations.
    """
    root = Path(repo_root).resolve()
    evidence = terminal_obj.get("evidence", {}) if isinstance(terminal_obj, Mapping) else {}
    for holder in (recovery_spec, raw_data, evidence):
        if (found := _live_semantics(holder)) is not None:
            return found
    state = trajectory_obj.get("state_at_start", {}) if isinstance(trajectory_obj, Mapping) else {}
    contract_refs = state.get("contract_refs", [])
    contract = _frozen_contract(root, contract_refs[0] if contract_refs else "")
    if (found := _live_semantics(contract)) is not None:
        return found
    target, metric, unit = (contract.get(key) for key in ("target", "metric", "unit"))
    if target and metric and unit:
        def declared(role: str, weights: str) -> dict[str, str]:
            return {"metric": str(metric), "unit": str(unit), "target": str(target), "role_identity": str(role),
                    "weights": weights, "direction": str(contract.get("direction", "minimize"))}
        return {"live_train_metric": declared(contract.get("train_role", "internal_train"), "live"),
                "live_dev_metric": None,
                "ema_dev_metric": declared(contract.get("development_role", "internal_development"), "ema")
                if has_ema_metric else None}
    raise ValueError(
        "FAIL CLOSED: cannot determine authoritative metric semantics for raw trace "
        "(missing metric/unit/target in recovery_spec, raw trace, evidence, or contract). "
        "Please provide an explicit recovery_spec or authoritative contract metric semantics."
    )


def _check_trace_identity(record: Mapping[str, Any], trajectory_id: str, run_id: str, label: str, where: str = "") -> None:
    """Fail closed when a canonical trace belongs to another trajectory or terminal run."""
    for field, expected, owner in (("trajectory_id", trajectory_id, "trajectory"), ("run_id", run_id, "terminal run_id")):
        require(record.get(field) == expected, f"FAIL CLOSED: {label} {field} mismatch{where}: "
                f"trace has '{record.get(field)}', but arm {owner if field == 'run_id' else 'trajectory'} is '{expected}'")


def _bind_canonical_to_declared(root: Path, path: Path, record: Mapping[str, Any], declared: Mapping[str, Any]) -> None:
    """Enforce provenance and digest binding of a caller-supplied canonical trace to its retention evidence."""
    decl_loc = str(declared.get("locator", "")).replace("\\", "/")
    decl_sha = str(declared.get("sha256", ""))
    if artifact_locator(root, path) == decl_loc or (decl_loc.endswith(".json") and path.name == Path(decl_loc).name):
        actual = file_digest(path)
        require(not decl_sha or actual == decl_sha, "FAIL CLOSED: explicit canonical trace digest mismatch "
                f"with retention evidence: expected {decl_sha}, got {actual}")
        return
    # The declared artifact is a raw trace (or another artifact): the canonical trace must prove it binds to it.
    provenance = record.get("provenance", [])
    require(isinstance(provenance, Sequence) and not isinstance(provenance, (str, bytes)),
            "FAIL CLOSED: explicit canonical trace missing valid provenance array "
            f"to bind against declared trace artifact '{decl_loc}'")

    def binds(prov: Mapping[str, Any]) -> bool:
        source = str(prov.get("source", "")).replace("\\", "/")
        return ((source == decl_loc or source.endswith(decl_loc) or decl_loc.endswith(source))
                and (not decl_sha or str(prov.get("sha256", "")).lower() == decl_sha.lower()))

    require(any(isinstance(prov, Mapping) and binds(prov) for prov in provenance),
            "FAIL CLOSED: explicit canonical trace provenance does not bind to declared trace artifact "
            f"'{decl_loc}' with SHA256 '{decl_sha}'")


def resolve_trace_for_terminal_arm(repo_root: str | Path, trajectory: str | Path | Mapping[str, Any],
        terminal: str | Path | Mapping[str, Any], *, arm_identifier: str | None = None,
        trace_source: str | Path | None = None, canonical_trace: str | Path | None = None,
        canonical_trace_output: str | Path | None = None,
        recovery_spec: dict[str, Any] | None = None) -> tuple[bool, Path | None]:
    """Resolve and validate the canonical trace for an arm based on retention evidence.

    Returns:
        (trace_required, canonical_trace_path_or_None)
    """
    root = Path(repo_root).resolve()
    load = lambda value: load_json_object(repo_local_path(root, value)) if isinstance(value, (str, Path)) else dict(value)
    traj_data, term_data = load(trajectory), load(terminal)
    trajectory_id, run_id = traj_data["trajectory_id"], term_data["run_id"]
    declared_ok, declared = inspect_trace_retention_evidence(term_data.get("evidence", {}), arm_identifier=arm_identifier)
    if not (declared_ok or trace_source is not None or canonical_trace is not None):
        return False, None

    if canonical_trace is not None:  # Step 1: the caller supplied the canonical trace
        path = bound_artifact_path(root, canonical_trace)
        if not path.is_file():
            raise FileNotFoundError(f"FAIL CLOSED: declared canonical trace file does not exist: {path}")
        record = load_canonical_trace(path)
        _check_trace_identity(record, trajectory_id, run_id, "canonical trace")
        if declared is not None:
            _bind_canonical_to_declared(root, path, record, declared)
        return True, path

    # Step 2: resolve the raw trace source
    if trace_source is not None:
        source_path = bound_artifact_path(root, trace_source)
    else:
        require(declared is not None, "FAIL CLOSED: training trace is required by retention evidence, "
                "but no trace source path could be resolved.")
        source_path = bound_artifact_path(root, declared["locator"])
    if not source_path.is_file():
        raise FileNotFoundError(f"FAIL CLOSED: declared retained trace file missing: {source_path}")
    if declared and declared.get("sha256"):
        current = file_digest(source_path)
        require(current == declared["sha256"], f"FAIL CLOSED: retained trace file digest mismatch for {source_path}: "
                f"expected {declared['sha256']}, got {current}")

    # Step 3: the source may already be a canonical trace
    try:
        existing = load_canonical_trace(source_path)
        is_canonical = existing.get("schema") == "molgap-trace-v1"
    except Exception:
        is_canonical = False
    if is_canonical:
        _check_trace_identity(existing, trajectory_id, run_id, "trace", f" for {source_path}")
        return True, source_path

    # Step 4: canonicalize the raw trace
    if canonical_trace_output is not None:
        output_path = repo_local_path(root, canonical_trace_output)
    else:
        require(source_path.is_relative_to(root), "External raw trace recovery requires explicit repository-local canonical_trace_output")
        output_path = repo_local_path(root, source_path.parent / f"canonical_trace_{trajectory_id}.json")
    if recovery_spec is not None and "field_mapping" in recovery_spec:
        spec = dict(recovery_spec)
        for key, value in (("trajectory_id", trajectory_id), ("run_id", run_id), ("rows_key", "rows")):
            spec.setdefault(key, value)
        recover_trace([source_path], spec, output_path, repo_root=root)
    else:
        raw_data = json.loads(source_path.read_text(encoding="utf-8"))
        rows = raw_data.get("rows") if isinstance(raw_data, dict) else raw_data
        require(isinstance(rows, list), f"FAIL CLOSED: raw trace {source_path} has unknown structure (no rows array)")
        pick = lambda row, keys, default=None: next((row[key] for key in keys if key in row), default)
        observations = [{"sequence": idx, "event": "observation",
                         **{field: pick(row, keys, idx if field == "epoch_or_pass" else None)
                            for field, keys in _RAW_ROW_KEYS.items()}} for idx, row in enumerate(rows)]
        metric_semantics = resolve_metric_semantics(repo_root=root, trajectory_obj=traj_data, terminal_obj=term_data,
            raw_data=raw_data if isinstance(raw_data, dict) else {}, recovery_spec=recovery_spec,
            has_ema_metric=any(o["ema_dev_metric"] is not None for o in observations))
        trace_record = canonicalize_trace({"trajectory_id": trajectory_id, "run_id": run_id,
            "metric_semantics": metric_semantics, "observations": observations,
            "provenance": [{"source": artifact_locator(root, source_path), "sha256": file_digest(source_path),
                            "recovered_at_terminal_closure": True}]})
        atomic_write(output_path, json_bytes(trace_record))
    validated = load_canonical_trace(output_path)
    require(validated.get("trajectory_id") == trajectory_id, f"FAIL CLOSED: canonicalized trace trajectory_id mismatch for {output_path}")
    require(validated.get("run_id") == run_id, f"FAIL CLOSED: canonicalized trace run_id mismatch for {output_path}")
    return True, output_path


def build_default_trace_manifest(repo_root: str | Path, trajectory: Mapping[str, Any], terminal: Mapping[str, Any],
        trace_record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a default trace manifest when terminal package omitted one.

    Derives facts strictly from frozen contract, prospective trajectory, terminal package,
    and mechanical trace observations. Never synthesizes speculative training/dataset provenance.
    """
    root = Path(repo_root).resolve()
    state = trajectory.get("state_at_start", {})
    contract_refs = state.get("contract_refs", [])
    contract_ref = contract_refs[0] if contract_refs else ""
    reference_id = state["reference_ids"][0] if state.get("reference_ids") else None
    contract = _frozen_contract(root, contract_ref)
    # Identities come only from authoritative sources, never from guesses.
    model_identity = contract.get("model_id") or contract.get("model_identity") or _UNSPECIFIED
    scientific_contract = contract.get("benchmark_id") or contract.get("format") or contract_ref or _UNSPECIFIED
    observations = trace_record.get("observations", [])
    seen = lambda field: any(o.get(field) is not None for o in observations)
    has_step, has_samples, has_ema = seen("optimizer_step"), seen("sample_presentations"), seen("ema_dev_metric")
    max_steps = max((o["optimizer_step"] for o in observations if o.get("optimizer_step") is not None), default=None)
    max_samples = max((o["sample_presentations"] for o in observations if o.get("sample_presentations") is not None),
                      default=None)
    x_axis = "optimizer_steps" if has_step else ("presentations" if has_samples else "epochs")
    return {
        "schema": "molgap-trace-manifest-v1", "trajectory_id": trajectory["trajectory_id"], "run_id": terminal["run_id"],
        "comparison_role": "candidate", "reference_id": reference_id, "contract_ref": contract_ref,
        "terminal_evidence_ref": "pending", "model_identity": str(model_identity),
        "evaluation_role_identity": "internal_development", "selection_semantics": "best_development_metric",
        "weight_semantics": "ema_and_live" if has_ema else "live", "metric_semantics": "Gap MAE in eV",
        "presentation_semantics_ref": contract_ref, "trace_artifact_ref": "pending", "x_axis": x_axis,
        "exposure": {"optimizer_steps": max_steps, "sample_presentations": max_samples},
        "comparability_identity": {
            "scientific_contract": str(scientific_contract),
            "dataset_identity": str(contract.get("data_role_fingerprint") or contract.get("dataset_identity")
                                    or _UNSPECIFIED),
            "row_split_identity": str(contract.get("row_order_fingerprint") or contract.get("row_split_identity")
                                      or _UNSPECIFIED),
            "architecture_identity": str(model_identity),
            **{f"{field}_identity": str(contract.get(field, _UNSPECIFIED))
               for field in ("optimizer", "lr_schedule", "target_transform", "precision")},
            # Missing EMA metrics do not mean EMA tracking was disabled. Strict
            # replay derives configuration and selected weights from bound V5.
            "ema_semantics": str(contract.get("ema_semantics", "unknown")),
            "evaluation_role_identity": "internal_development", "selection_role_identity": "best_development_metric",
            "terminal_endpoint_identity": f"endpoint_{max_steps or len(observations)}",
            "matched_architecture_required": False, "x_axis_semantics": x_axis,
        },
        "backtest_eligibility": {
            "eligible": False,
            "exclusion_reasons": ["closure_synthesized_manifest_not_prelaunch_calibrated"]
            + (["missing_frozen_reference"] if reference_id is None else []),
        },
        "trace_fields": {
            "epoch_or_pass": True, "optimizer_step": has_step, "sample_presentations": has_samples,
            "learning_rate": True, "live_train_metric": True, "live_dev_metric": seen("live_dev_metric"),
            "ema_dev_metric": has_ema, "checkpoint_identity": seen("checkpoint_identity"),
        },
    }


def close_terminal_arm(repo_root: str | Path, trajectory: str | Path, terminal: str | Path, *,
        trace: str | Path | None = None, arm_identifier: str | None = None, trace_source: str | Path | None = None,
        canonical_trace_output: str | Path | None = None, recovery_spec: dict[str, Any] | None = None,
        _defer_derived: bool = False) -> dict[str, Any]:
    """Execute terminal trace closure and invoke terminal-pipeline with strict fail-closed guard."""
    root = Path(repo_root).resolve()
    term_obj = load_json_object(repo_local_path(root, terminal))
    trace_required, auto_trace = resolve_trace_for_terminal_arm(root, trajectory, terminal,
        arm_identifier=arm_identifier, trace_source=trace_source, canonical_trace=trace,
        canonical_trace_output=canonical_trace_output, recovery_spec=recovery_spec)

    terminal_to_use, final_trace = terminal, trace
    if trace_required:
        # Strict guard: caller must not supply None or fail to resolve canonical trace
        final_trace = trace or (artifact_locator(root, auto_trace) if auto_trace is not None else None)
        require(final_trace is not None, "FAIL CLOSED: retained training trace is required by evidence, "
                "but no canonical trace was provided or resolved. "
                "Refusing silent finalization with trace_status=unavailable.")
        # Verify trace identity and validity before passing to pipeline
        trace_rec = load_canonical_trace(bound_artifact_path(root, final_trace))
        traj_obj = load_json_object(repo_local_path(root, trajectory))
        for field, owner in (("trajectory_id", traj_obj), ("run_id", term_obj)):
            require(trace_rec.get(field) == owner.get(field),
                    f"FAIL CLOSED: trace {field} mismatch: '{trace_rec.get(field)}' != '{owner.get(field)}'")
        if term_obj.get("trace_manifest") is None:
            with_manifest = {**copy.deepcopy(term_obj),
                             "trace_manifest": build_default_trace_manifest(root, traj_obj, term_obj, trace_rec)}
            terminal_to_use = repo_local_path(root, terminal).parent / f"terminal_with_manifest_{traj_obj['trajectory_id']}.json"
            atomic_write(terminal_to_use, json_bytes(with_manifest))

    if _defer_derived:
        from .finalize import finalize
        from .pipeline import terminal_handoff
        result = terminal_handoff(finalize(root, trajectory, terminal_to_use, final_trace))
    else:
        result = finalize_rebuild_backtest(root, trajectory, terminal_to_use, trace=final_trace)

    if trace_required:
        if not _defer_derived and result.get("pipeline_status") != "COMPLETE":
            raise RuntimeError(f"FAIL CLOSED: terminal-pipeline failed for required trace: {result.get('error')}")
        # Verify durable receipt has trace_status = available
        from .finalize import current_finalized_directory
        receipt_path = current_finalized_directory(root, repo_local_path(root, trajectory)) / "finalization.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("trace_status") != "available":
                raise RuntimeError(f"FAIL CLOSED: trace was required but final receipt recorded "
                                   f"trace_status='{receipt.get('trace_status')}'")
    return result


def close_terminal_multi_arm(repo_root: str | Path, arms: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Execute terminal closure independently across multiple arms of an experiment.

    Each arm maintains its own 1 trajectory : 0/1 trace finalization transaction.
    """
    root = Path(repo_root).resolve()
    results = []
    for arm in arms:
        try:
            result = close_terminal_arm(repo_root=root, trajectory=arm["trajectory"], terminal=arm["terminal"],
                trace=arm.get("trace"), arm_identifier=arm.get("arm_identifier") or arm.get("arm"),
                trace_source=arm.get("trace_source") or arm.get("raw_trace_path"),
                canonical_trace_output=arm.get("canonical_trace_output"), recovery_spec=arm.get("recovery_spec"),
                _defer_derived=True)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
            # One invalid arm cannot erase another arm's durable terminal result.
            trajectory = arm.get("trajectory") if isinstance(arm, Mapping) else None
            result = {"pipeline_status": "FINALIZATION_FAILED", "trajectory": str(trajectory),
                      "error": str(exc), "next_decision": "SOL_REQUIRED"}
        results.append(result)
    from .pipeline import rebuild_terminal_handoffs
    return rebuild_terminal_handoffs(root, results)
