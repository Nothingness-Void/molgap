"""Fail-closed V5 comparison readiness and reusable-reference semantics.

The helpers in this module are machine-neutral.  They classify existing or
planned evidence; they never launch training, read a protected role, or infer a
missing historical fact.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from .common.spec import require


COMPARISON_READINESS_FORMAT = "molgap-comparison-readiness-v1"
COMPARISON_PRELAUNCH_FORMAT = "molgap-comparison-prelaunch-v1"
REFERENCE_BUNDLE_FORMAT = "molgap-reference-bundle-v1"
TARGET_TRANSFORM_FORMAT = "molgap-target-transform-asset-v1"
PRELAUNCH_STRICT_STATUS = "PRELAUNCH_STRICT_PLANNED"


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


COMPARISON_CLASSES = _names("STRICT_CAUSAL PAIRED_ENDPOINT MATCHED_PREFIX CONTEXT_ONLY NO_COMPARISON")
HISTORICAL_COMPARISON_CLASSES = _names(
    "STRICT_CAUSAL_UNDER_ORIGINAL_CONTRACT PAIRED_ENDPOINT_UNDER_ORIGINAL_CONTRACT "
    "MATCHED_PREFIX_UNDER_ORIGINAL_CONTRACT CONTEXT_ONLY_UNDER_ORIGINAL_EVIDENCE NO_COMPARISON")
PROSPECTIVE_REUSE_STATUSES = _names("READY INCOMPLETE_RECOVERABLE NOT_COMPATIBLE UNAVAILABLE")

# Every field is explicit so a fingerprint cannot conceal a scientific
# difference.  ``architecture_config_identity`` may differ only when it is a
# predeclared intervention; all other differences remain confounders.
STRICT_IDENTITY_FIELDS = tuple(
    """benchmark_identity dataset_identity data_role_identity row_membership_identity row_order_identity
    feature_identity target_identity seed precision tf32_enabled deterministic_algorithms
    physical_batch_per_device gradient_accumulation_steps tail_batch_policy optimizer_identity optimizer_mode
    optimizer_fused schedule_identity loss_identity target_transform_identity target_transform_asset_sha256
    sample_presentations optimizer_steps checkpoint_selection_identity evaluation_role_identity
    selection_role_identity architecture_config_identity runtime_certificate_scope weight_semantics
    ema_enabled ema_decay ema_update_frequency evaluation_weight_source""".split())

REQUIRED_REFERENCE_ARTIFACTS = _names(
    """checkpoint runtime_certificate prediction_manifest row_manifest target_manifest trace_manifest
    role_history target_transform_asset cost_records acceptance decision""")
REQUIRED_CANDIDATE_ONLY_ARTIFACTS = _names("paired_analysis")
REQUIRED_OBSERVED_BINDINGS = REQUIRED_REFERENCE_ARTIFACTS | _names("source_config")
REQUIRED_CANDIDATE_OBSERVED_BINDINGS = REQUIRED_OBSERVED_BINDINGS | REQUIRED_CANDIDATE_ONLY_ARTIFACTS

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMPLETE = _names("complete accepted available")

CAUSAL_REQUIRED_ROLE_KINDS = _names(
    "training_membership prediction_input labels_read metric_computed selection_used")
ROLE_EVENT_KINDS = CAUSAL_REQUIRED_ROLE_KINDS | _names("external_submission")
ROLE_APPLICABILITY_STATES = _names("applicable not_applicable")
CAUSAL_REQUIRED_TRACE_FIELDS = _names(
    """optimizer_step sample_presentations epoch_or_pass learning_rate live_train_metric live_dev_metric
    checkpoint_identity""")
TRACE_FIELD_DECLARATIONS = CAUSAL_REQUIRED_TRACE_FIELDS | _names("ema_dev_metric")

INTERVENTION_FIELDS_BY_PURPOSE = {
    "initialization_comparison": _names("initialization_identity"),
    "architecture_comparison": _names("architecture_config_identity"),
    "mechanism_comparison": _names("architecture_config_identity"),
    "optimizer_comparison": _names("optimizer_identity optimizer_mode optimizer_fused"),
    "ema_comparison": _names("ema_enabled ema_decay ema_update_frequency weight_semantics evaluation_weight_source"),
    "schedule_comparison": _names("schedule_identity"),
}
NONCAUSAL_PURPOSES = _names("diagnostic transfer_study delivery_experiment contextual_experiment NO_TRAIN")
_SIDES = ("candidate", "reference")
_RERUN_BLOCKERS = _names("SCIENTIFIC_CONTRACT_MISMATCH DECLARED_INTERVENTION_NOT_OBSERVED TERMINAL_ENDPOINT_UNAVAILABLE")


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    require(isinstance(value, Mapping), f"{label} must be an object")
    return value


def _text(value: Any, label: str) -> str:
    require(isinstance(value, str) and value.strip(), f"{label} must be non-empty text")
    return value


def _texts(value: Any, label: str) -> list[str]:
    require(isinstance(value, Sequence) and not isinstance(value, (str, bytes)), f"{label} must be an array")
    require(all(isinstance(item, str) and item.strip() for item in value), f"{label} must contain non-empty text")
    return list(value)


def _sha(value: Any, label: str) -> str:
    require(isinstance(value, str) and _SHA256.fullmatch(value), f"{label} must be a lowercase SHA-256")
    return value


def _is_int(value: Any, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _check_fields(check: Callable, record: Mapping[str, Any], fields: str, prefix: str) -> None:
    """Apply one leaf validator to several named fields of ``record``."""
    for field in fields.split():
        check(record.get(field), f"{prefix}.{field}")


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _comparison_identity_fields(
    experiment_purpose: str | None, *identities: Mapping[str, Any]
) -> tuple[str, ...]:
    # Frozen v1 records predate initialization identity. Initialization questions
    # require it; once supplied it must never disappear from a pair.
    initialization_required = (experiment_purpose == "initialization_comparison"
                               or any("initialization_identity" in identity for identity in identities))
    for identity in identities:
        if "initialization_identity" in identity:
            _sha(identity["initialization_identity"], "initialization_identity")
    return STRICT_IDENTITY_FIELDS + (("initialization_identity",) if initialization_required else ())


def _compare_identity(fields, candidate: Mapping[str, Any], reference: Mapping[str, Any]):
    """Split identity fields into matched, mismatched and missing (``side.field``) entries."""
    matched: dict[str, Any] = {}
    mismatched: dict[str, Any] = {}
    missing: list[str] = []
    for field in fields:
        missing += [f"{side}.{field}" for side, identity in zip(_SIDES, (candidate, reference)) if field not in identity]
        if field in candidate and field in reference:
            if candidate[field] == reference[field]:
                matched[field] = candidate[field]
            else:
                mismatched[field] = {"candidate": candidate[field], "reference": reference[field]}
    return matched, mismatched, missing


def _validate_intervention_scope(
    *,
    experiment_purpose: str,
    intervention_group_id: str,
    mechanism_id: str | None,
    declared_intervention_fields: Sequence[str],
    require_nonempty: bool,
) -> list[str]:
    purpose = _text(experiment_purpose, "experiment purpose")
    _text(intervention_group_id, "intervention group ID")
    declared = _texts(declared_intervention_fields, "declared intervention fields")
    require(len(declared) == len(set(declared)), "declared intervention fields must be unique")
    allowed = INTERVENTION_FIELDS_BY_PURPOSE.get(purpose)
    if allowed is None and purpose in NONCAUSAL_PURPOSES:
        allowed = frozenset()
    require(allowed is not None, f"unsupported causal experiment purpose: {purpose}")
    disallowed = sorted(set(declared) - allowed)
    require(not disallowed,
            f"{purpose} cannot declare intervention fields outside one logical group: {disallowed}")
    require(not (require_nonempty and purpose in INTERVENTION_FIELDS_BY_PURPOSE and not declared),
            f"{purpose} requires one declared intervention group")
    if purpose == "mechanism_comparison" or mechanism_id is not None:
        _text(mechanism_id, "mechanism ID")
    return declared


def validate_role_applicability_plan(
    value: Any, *, experiment_purpose: str | None = None
) -> dict[str, str]:
    plan = _mapping(value, "role applicability plan")
    require(set(plan) == set(ROLE_EVENT_KINDS), "role applicability plan must explicitly declare every role kind")
    invalid = {kind: state for kind, state in plan.items() if state not in ROLE_APPLICABILITY_STATES}
    require(not invalid, f"invalid role applicability states: {invalid}")
    if experiment_purpose in INTERVENTION_FIELDS_BY_PURPOSE:
        missing_required = sorted(kind for kind in CAUSAL_REQUIRED_ROLE_KINDS if plan[kind] != "applicable")
        require(not missing_required, f"causal comparison requires applicable role kinds: {missing_required}")
    return {kind: str(plan[kind]) for kind in sorted(plan)}


def validate_observed_role_events(
    role_applicability_plan: Mapping[str, Any],
    observed_event_kinds: Sequence[str],
    *,
    experiment_purpose: str | None = None,
) -> dict[str, Any]:
    """Require events only for applicable roles and forbid fabricated ones."""

    plan = validate_role_applicability_plan(role_applicability_plan, experiment_purpose=experiment_purpose)
    observed = _texts(observed_event_kinds, "observed role event kinds")
    require(len(observed) == len(set(observed)), "observed role event kinds must be unique")
    unknown = sorted(set(observed) - set(ROLE_EVENT_KINDS))
    require(not unknown, f"unknown observed role event kinds: {unknown}")
    unexpected = sorted(kind for kind in observed if plan[kind] == "not_applicable")
    require(not unexpected, f"not-applicable role kinds cannot have events: {unexpected}")
    missing = sorted(kind for kind, applicability in plan.items()
                     if applicability == "applicable" and kind not in observed)
    return {
        "status": "complete" if not missing else "incomplete",
        "missing_applicable_event_kinds": missing,
        "observed_event_kinds": sorted(observed),
    }


def validate_trace_plan(
    value: Any,
    *,
    experiment_purpose: str | None = None,
    ema_enabled: bool | None = None,
    evaluation_weight_source: str | None = None,
) -> dict[str, bool]:
    plan = _mapping(value, "trace plan")
    require(set(plan) == set(TRACE_FIELD_DECLARATIONS), "trace plan must explicitly declare every trace field")
    require(all(isinstance(item, bool) for item in plan.values()), "trace plan declarations must be boolean")
    if experiment_purpose in INTERVENTION_FIELDS_BY_PURPOSE:
        required = set(CAUSAL_REQUIRED_TRACE_FIELDS)
        # Tracked EMA is training identity even when the frozen endpoint uses
        # Live weights exclusively. Unknown evaluation sources retain the
        # conservative historical requirement.
        if isinstance(evaluation_weight_source, str) and evaluation_weight_source.lower() in {"ema", "clean-ema"}:
            required.discard("live_dev_metric")
            required.add("ema_dev_metric")
        elif ema_enabled is True and evaluation_weight_source != "live":
            required.add("ema_dev_metric")
        missing_required = sorted(field for field in required if plan[field] is not True)
        require(not missing_required, f"causal comparison requires trace fields: {missing_required}")
    return {field: bool(plan[field]) for field in sorted(plan)}


def _trace_plan_for(plan: Any, purpose: str | None, identity: Mapping[str, Any]) -> dict[str, bool]:
    """Validate a trace plan against the EMA facts carried by one side's identity."""
    return validate_trace_plan(plan, experiment_purpose=purpose, ema_enabled=identity.get("ema_enabled"),
                               evaluation_weight_source=identity.get("evaluation_weight_source"))


def validate_artifact_bindings(
    value: Any, *, required: frozenset[str], label: str
) -> dict[str, dict[str, str]]:
    """Validate immutable post-run artifact references and their digests."""

    bindings = _mapping(value, label)
    require(set(bindings) == set(required),
            f"{label} binding keys differ; missing={sorted(set(required) - set(bindings))}, "
            f"extra={sorted(set(bindings) - set(required))}")
    validated: dict[str, dict[str, str]] = {}
    for artifact in sorted(required):
        binding = _mapping(bindings[artifact], f"{label}.{artifact}")
        require(set(binding) == {"ref", "sha256"}, f"{label}.{artifact} must contain exactly ref and sha256")
        validated[artifact] = {"ref": _text(binding.get("ref"), f"{label}.{artifact}.ref"),
                               "sha256": _sha(binding.get("sha256"), f"{label}.{artifact}.sha256")}
    refs = [item["ref"] for item in validated.values()]
    require(len(refs) == len(set(refs)), f"{label} must use one distinct reference per artifact")
    return validated


def validate_runtime_qualification_plan(value: Any) -> dict[str, Any]:
    plan = _mapping(value, "runtime qualification plan")
    require(plan.get("status") == "declared", "runtime qualification plan status must be declared")
    require(plan.get("runtime_certificate_required") is True,
            "runtime qualification plan must require a runtime certificate")
    _text(plan.get("qualification_scope"), "runtime qualification scope")
    return dict(plan)


def validate_historical_comparison_metadata(value: Any) -> dict[str, Any]:
    """Keep original-contract validity independent from future V5 reuse."""

    record = _mapping(value, "historical comparison metadata")
    require(record.get("historical_comparison_class") in HISTORICAL_COMPARISON_CLASSES,
            "invalid historical comparison class")
    require(record.get("prospective_reuse_status") in PROSPECTIVE_REUSE_STATUSES, "invalid prospective reuse status")
    require(isinstance(record.get("requires_new_prospective_experiment"), bool),
            "requires_new_prospective_experiment must be boolean")
    return dict(record)


def target_transform_asset_digest(record: Mapping[str, Any]) -> str:
    """Hash the canonical transform payload without its self-identifying digest."""

    return _canonical_digest({key: value for key, value in record.items() if key != "asset_sha256"})


def reference_bundle_digest(record: Mapping[str, Any]) -> str:
    """Hash canonical bundle content so an ID cannot stand in for the bundle."""

    return _canonical_digest(record)


def validate_target_transform_asset(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a portable target transform rather than a local reduction."""

    record = _mapping(record, "target transform asset")
    require(record.get("format") == TARGET_TRANSFORM_FORMAT, "unsupported target-transform asset format")
    _check_fields(_text, record, "asset_id target_identity variance_convention", "target transform asset")
    for field in ("mean", "std"):
        value = record.get(field)
        require(isinstance(value, (int, float)) and not isinstance(value, bool),
                f"target transform asset.{field} must be numeric")
    require(not record["std"] <= 0, "target transform asset.std must be positive")
    require(_is_int(record.get("ddof"), 0), "target transform asset.ddof must be a non-negative integer")
    _check_fields(_sha, record, "source_row_manifest_sha256 target_sha256 asset_sha256", "target transform asset")
    require(record["asset_sha256"] == target_transform_asset_digest(record),
            "target transform asset.asset_sha256 does not match canonical payload")
    return dict(record)


def validate_reference_bundle(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one complete, reusable comparator bundle.

    A scalar metric is deliberately insufficient: aligned prediction, row, and
    target identities are mandatory.
    """

    record = _mapping(record, "reference bundle")
    require(record.get("format") == REFERENCE_BUNDLE_FORMAT, "unsupported reference-bundle format")
    _check_fields(_text, record, "reference_bundle_id reference_id contract_ref architecture_config_identity "
                  "source_commit_or_archive checkpoint_identity runtime_certificate_ref row_manifest_ref "
                  "target_manifest_ref trace_manifest_ref role_history_ref target_transform_asset_ref "
                  "cost_records_ref acceptance_ref decision_ref", "reference bundle")

    prefix = "reference bundle.prediction_manifest"
    prediction = _mapping(record.get("prediction_manifest"), prefix)
    _check_fields(_sha, prediction, "prediction_sha256 source_idx_sha256 target_sha256", prefix)
    _check_fields(_text, prediction, "ordering_semantics evaluation_role_identity", prefix)
    for field in ("row_count", "unique_source_idx"):
        require(_is_int(prediction.get(field), 1), f"{prefix}.{field} must be positive")
    require(prediction["unique_source_idx"] == prediction["row_count"],
            "reference prediction source_idx values are not unique")

    identity = _mapping(record.get("comparison_identity"), "reference bundle.comparison_identity")
    _comparison_identity_fields(None, identity)
    missing = [field for field in STRICT_IDENTITY_FIELDS if field not in identity]
    require(not missing, f"reference comparison identity is incomplete: {missing}")
    validate_stochasticity(record.get("stochasticity"))
    return dict(record)


def validate_stochasticity(value: Any) -> dict[str, Any]:
    """Keep row uncertainty and repeat-run stochasticity separate."""

    record = _mapping(value, "stochasticity")
    row = _mapping(record.get("row_bootstrap_uncertainty"), "row bootstrap uncertainty")
    training = _mapping(record.get("training_stochasticity"), "training stochasticity")
    require(row.get("status") in {"measured", "unavailable", "not_requested"}, "invalid row-bootstrap status")
    require(training.get("status") in {"measured", "unavailable", "historical_estimate"},
            "invalid training-stochasticity status")
    method = str(training.get("estimation_method", "")).lower()
    require("bootstrap" not in method and training.get("source") != "row_bootstrap_uncertainty",
            "row bootstrap cannot establish training stochasticity")
    repeats = training.get("same_contract_repeat_ids")
    require(isinstance(repeats, list) and all(isinstance(x, str) for x in repeats),
            "training stochasticity repeat IDs must be an array")
    n_repeats = training.get("n_repeats")
    require(_is_int(n_repeats, 0), "training stochasticity n_repeats must be non-negative")
    require(n_repeats == len(repeats), "training stochasticity repeat count is inconsistent")
    floor = training.get("stochasticity_floor_eV")
    if training["status"] == "measured":
        require(n_repeats >= 2 and isinstance(floor, (int, float)) and not floor < 0,
                "measured training stochasticity requires repeats and a floor")
    require(not (floor is not None and training["status"] == "unavailable"),
            "unavailable training stochasticity cannot have a numeric floor")
    return {"row_bootstrap_uncertainty": dict(row), "training_stochasticity": dict(training)}


def _artifact_state(side: Mapping[str, Any]) -> tuple[set[str], list[str]]:
    artifacts = side.get("artifacts", {})
    if not isinstance(artifacts, Mapping):
        return set(), ["artifacts"]
    complete = {name for name, status in artifacts.items() if str(status).lower() in _COMPLETE}
    return complete, sorted(REQUIRED_REFERENCE_ARTIFACTS - complete)


def _observed_role_complete(side: Mapping[str, Any], *, experiment_purpose: str) -> bool:
    plan, observed = side.get("role_applicability_plan"), side.get("observed_role_event_kinds")
    return (plan is not None and observed is not None and validate_observed_role_events(
        plan, observed, experiment_purpose=experiment_purpose)["status"] == "complete")


def _observed_trace_complete(side: Mapping[str, Any], *, experiment_purpose: str, identity: Mapping[str, Any]) -> bool:
    availability = side.get("trace_field_availability")
    if availability is None:
        return False
    _trace_plan_for(availability, experiment_purpose, identity)
    return side.get("trace_status") == "complete"


def _identity_from_comparison_maps(record: Mapping[str, Any], *, side: str, label: str) -> dict[str, Any]:
    identity: dict[str, Any] = dict(record["matched_fields"])
    for field, values in record["mismatched_fields"].items():
        values = _mapping(values, f"{label}.mismatched_fields.{field}")
        require(side in values, f"{label} mismatch {field} lacks {side} identity")
        identity[field] = values[side]
    return identity


def _validate_initialization_identity_maps(record: Mapping[str, Any]) -> None:
    matched, mismatched = record["matched_fields"], record["mismatched_fields"]
    field = "initialization_identity"
    if field in matched:
        _sha(matched[field], field)
        require(field not in mismatched, "initialization_identity cannot be both matched and mismatched")
    if field in mismatched:
        values = _mapping(mismatched[field], "initialization identity mismatch")
        require(set(values) == set(_SIDES), "initialization identity mismatch requires candidate and reference")
        for side, value in values.items():
            _sha(value, f"{side}.{field}")
        require(values["candidate"] != values["reference"],
                "initialization identity mismatch must contain different identities")


def _require_accounted(record, purpose, candidate_identity, reference_identity, message: str) -> None:
    accounted = set(record["matched_fields"]) | set(record["mismatched_fields"])
    require(accounted == set(_comparison_identity_fields(purpose, candidate_identity, reference_identity)), message)


def _require_declared_mismatches(record, declared, undeclared_message: str, missing_message: str) -> None:
    undeclared = set(record["mismatched_fields"]) - set(declared)
    require(not undeclared, f"{undeclared_message}: {sorted(undeclared)}")
    missing = set(declared) - set(record["mismatched_fields"])
    require(not missing, f"{missing_message}: {sorted(missing)}")


def assess_comparison_readiness(
    *,
    candidate_id: str,
    candidate: Mapping[str, Any],
    reference_id: str | None,
    reference: Mapping[str, Any] | None,
    declared_intervention_fields: Sequence[str] = (),
    experiment_purpose: str = "architecture_comparison",
    intervention_group_id: str = "architecture-config",
    mechanism_id: str | None = None,
    prefix_aligned: bool = False,
    scalar_context_available: bool = False,
) -> dict[str, Any]:
    """Classify observed post-run evidence without inferring absent facts."""

    _text(candidate_id, "candidate_id")
    candidate = _mapping(candidate, "candidate")
    declared = _validate_intervention_scope(
        experiment_purpose=experiment_purpose,
        intervention_group_id=intervention_group_id,
        mechanism_id=mechanism_id,
        declared_intervention_fields=declared_intervention_fields,
        require_nonempty=experiment_purpose in INTERVENTION_FIELDS_BY_PURPOSE,
    )
    unknown_declared = sorted(set(declared) - set(_comparison_identity_fields(experiment_purpose)))
    require(not unknown_declared, f"unknown declared intervention fields: {unknown_declared}")

    base = {
        "format": COMPARISON_READINESS_FORMAT,
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "reference_bundle_id": None,
        "reference_bundle_sha256": None,
        "strict_ready": False,
        "strict_status": "PENDING",
        "experiment_purpose": experiment_purpose,
        "intervention_group_id": intervention_group_id,
        "mechanism_id": mechanism_id,
        "declared_intervention_fields": declared,
        "matched_fields": {},
        "mismatched_fields": {},
        "missing_fields": [],
        "missing_artifacts": [],
        "reference_prediction_status": "unavailable",
        **{key: str(candidate.get(key, "unknown")) for key in (
            "row_alignment_status", "runtime_certificate_status", "role_status", "trace_status",
            "stochasticity_status")},
        "candidate_role_applicability_plan": candidate.get("role_applicability_plan"),
        "candidate_observed_role_event_kinds": candidate.get("observed_role_event_kinds"),
        "reference_role_applicability_plan": None,
        "reference_observed_role_event_kinds": None,
        "candidate_trace_field_availability": candidate.get("trace_field_availability"),
        "reference_trace_field_availability": None,
        "candidate_artifact_bindings": candidate.get("artifact_bindings"),
        "reference_artifact_bindings": None,
        "blocker_codes": [],
        "decision_scope": [],
        "forbidden_claims": [],
        "recoverable_without_training": [],
        "rerun_required_blockers": [],
    }
    if reference is None or reference_id is None:
        base.update(
            comparison_class="NO_COMPARISON",
            blocker_codes=["REFERENCE_UNAVAILABLE"],
            decision_scope=["candidate-only description"],
            forbidden_claims=["comparative claim", "causal architecture claim"],
            recoverable_without_training=["locate or assemble an existing reference bundle"],
        )
        return base

    reference = _mapping(reference, "reference")
    base.update(
        reference_role_applicability_plan=reference.get("role_applicability_plan"),
        reference_observed_role_event_kinds=reference.get("observed_role_event_kinds"),
        reference_trace_field_availability=reference.get("trace_field_availability"),
        reference_artifact_bindings=reference.get("artifact_bindings"),
        reference_bundle_id=reference.get("reference_bundle_id"),
        reference_bundle_sha256=reference.get("reference_bundle_sha256"),
    )
    candidate_identity, reference_identity = (
        i if isinstance(i, Mapping) else {}
        for i in (candidate.get("comparison_identity", {}), reference.get("comparison_identity", {})))
    matched, mismatched, missing_fields = _compare_identity(
        _comparison_identity_fields(experiment_purpose, candidate_identity, reference_identity),
        candidate_identity, reference_identity)

    candidate_missing = _artifact_state(candidate)[1]
    candidate_artifacts = candidate.get("artifacts", {})
    if not isinstance(candidate_artifacts, Mapping):
        candidate_artifacts = {}
    candidate_missing += sorted(artifact for artifact in REQUIRED_CANDIDATE_ONLY_ARTIFACTS
                                if str(candidate_artifacts.get(artifact, "")).lower() not in _COMPLETE)
    missing_artifacts = [f"candidate.{x}" for x in candidate_missing]
    missing_artifacts += [f"reference.{x}" for x in _artifact_state(reference)[1]]
    prediction_status = str(reference.get("prediction_status", "unavailable"))
    predictions_complete = (prediction_status in _COMPLETE
                            and str(candidate.get("prediction_status", "unavailable")) in _COMPLETE)
    row_alignment = str(candidate.get("row_alignment_status", "unknown"))
    terminal_complete = bool(candidate.get("terminal_complete")) and bool(reference.get("terminal_complete"))
    runtime_status = ("accepted" if candidate.get("runtime_certificate_status") == "accepted"
                      and reference.get("runtime_certificate_status") == "accepted" else "incomplete")
    role_complete = all(_observed_role_complete(side, experiment_purpose=experiment_purpose)
                        for side in (candidate, reference))
    trace_complete = all(_observed_trace_complete(side, experiment_purpose=experiment_purpose, identity=identity)
                         for side, identity in ((candidate, candidate_identity), (reference, reference_identity)))
    try:
        validate_artifact_bindings(candidate.get("artifact_bindings"), required=REQUIRED_CANDIDATE_OBSERVED_BINDINGS,
                                   label="candidate artifact bindings")
        validate_artifact_bindings(reference.get("artifact_bindings"), required=REQUIRED_OBSERVED_BINDINGS,
                                   label="reference artifact bindings")
        bindings_complete = True
    except ValueError:
        bindings_complete = False
    non_intervention_mismatch = sorted(set(mismatched) - set(declared))
    blockers = [code for code, active in (
        ("MISSING_IDENTITY_FIELDS", missing_fields),
        ("SCIENTIFIC_CONTRACT_MISMATCH", non_intervention_mismatch),
        ("DECLARED_INTERVENTION_NOT_OBSERVED", set(declared) - set(mismatched)),
        ("MISSING_REQUIRED_ARTIFACTS", missing_artifacts),
        ("MISSING_ALIGNED_PREDICTIONS", not predictions_complete),
        ("ROW_ALIGNMENT_NOT_CONFIRMED", row_alignment != "aligned"),
        ("RUNTIME_CERTIFICATE_INCOMPLETE", runtime_status != "accepted"),
        ("ROLE_HISTORY_INCOMPLETE", not role_complete),
        ("TRACE_INCOMPLETE", not trace_complete),
        ("OBSERVED_ARTIFACT_BINDINGS_INCOMPLETE", not bindings_complete),
        ("TERMINAL_ENDPOINT_UNAVAILABLE", not terminal_complete),
    ) if active]

    strict_ready = experiment_purpose in INTERVENTION_FIELDS_BY_PURPOSE and not blockers
    if strict_ready:
        comparison_class, strict_status = "STRICT_CAUSAL", "READY"
        scope = ["causal claim limited to declared intervention fields", "paired endpoint analysis"]
        forbidden = ["claim about any undeclared mechanism"]
    elif not terminal_complete and prefix_aligned and not missing_fields and not non_intervention_mismatch:
        comparison_class, strict_status = "MATCHED_PREFIX", "PENDING_TERMINAL"
        scope = ["futility decision", "STOP_FOR_COST", "matched-prefix trajectory comparison"]
        forbidden = ["terminal architecture superiority", "terminal paired endpoint claim"]
    elif terminal_complete and row_alignment == "aligned" and predictions_complete:
        comparison_class, strict_status = "PAIRED_ENDPOINT", "NOT_STRICT"
        scope = ["paired endpoint prediction comparison", "row bootstrap", "ensemble analysis"]
        forbidden = ["causal attribution to architecture or mechanism"]
    else:
        comparison_class, strict_status = "CONTEXT_ONLY", "PENDING"
        scope = ["historical context"] if scalar_context_available else ["evidence-gap accounting"]
        forbidden = ["strict causal claim", "paired statistical claim"]

    base.update(
        comparison_class=comparison_class,
        strict_ready=strict_ready,
        strict_status=strict_status,
        matched_fields=matched,
        mismatched_fields=mismatched,
        missing_fields=sorted(missing_fields),
        missing_artifacts=sorted(missing_artifacts),
        reference_prediction_status=prediction_status,
        row_alignment_status=row_alignment,
        runtime_certificate_status=runtime_status,
        role_status="complete" if role_complete else "incomplete",
        trace_status="complete" if trace_complete else "incomplete",
        blocker_codes=sorted(set(blockers)),
        decision_scope=scope,
        forbidden_claims=forbidden,
        recoverable_without_training=sorted(set(blockers) - _RERUN_BLOCKERS),
        rerun_required_blockers=sorted(set(blockers) & _RERUN_BLOCKERS),
    )
    return base


def validate_comparison_readiness(
    record: Mapping[str, Any],
    *,
    evidence_verifier: Callable[[str, str], None] | None = None,
    metadata_only: bool = False,
) -> dict[str, Any]:
    """Validate post-run metadata; the default also verifies retained payloads.

    Catalog transactions may explicitly use metadata_only without granting new
    comparison qualification. Runtime/strict acceptance keeps the default.
    """

    require(type(metadata_only) is bool, "metadata_only must be an explicit boolean")

    record = _mapping(record, "comparison readiness")
    require(record.get("format") == COMPARISON_READINESS_FORMAT, "unsupported comparison-readiness format")
    _text(record.get("candidate_id"), "comparison readiness.candidate_id")
    if record.get("reference_id") is not None:
        _text(record.get("reference_id"), "comparison readiness.reference_id")
    comparison_class = record.get("comparison_class")
    require(comparison_class in COMPARISON_CLASSES, "invalid comparison class")
    require(isinstance(record.get("strict_ready"), bool), "comparison readiness.strict_ready must be boolean")
    declared = _validate_intervention_scope(
        experiment_purpose=record.get("experiment_purpose"),
        intervention_group_id=record.get("intervention_group_id"),
        mechanism_id=record.get("mechanism_id"),
        declared_intervention_fields=record.get("declared_intervention_fields"),
        require_nonempty=bool(record["strict_ready"]),
    )
    _check_fields(_texts, record, "missing_fields missing_artifacts blocker_codes decision_scope forbidden_claims "
                  "recoverable_without_training rerun_required_blockers", "comparison readiness")
    _check_fields(_mapping, record, "matched_fields mismatched_fields", "comparison readiness")
    _validate_initialization_identity_maps(record)
    _check_fields(_text, record, "strict_status reference_prediction_status row_alignment_status "
                  "runtime_certificate_status role_status trace_status stochasticity_status",
                  "comparison readiness")
    if record["strict_ready"]:
        purpose = record["experiment_purpose"]
        require(comparison_class == "STRICT_CAUSAL", "strict_ready requires STRICT_CAUSAL")
        require(purpose in INTERVENTION_FIELDS_BY_PURPOSE, "STRICT_CAUSAL requires a causal comparison purpose")
        require(not (record["missing_fields"] or record["missing_artifacts"] or record["blocker_codes"]),
                "strict_ready cannot contain missing evidence or blockers")
        identities = {side: _identity_from_comparison_maps(record, side=side, label="comparison readiness")
                      for side in _SIDES}
        _require_accounted(record, purpose, identities["candidate"], identities["reference"],
                           "strict_ready must account for every strict identity field")
        _require_declared_mismatches(record, declared, "strict_ready contains undeclared mismatches",
                                     "strict_ready declared interventions were not observed as differences")
        required_statuses = {
            "strict_status": "READY",
            "reference_prediction_status": "complete",
            "row_alignment_status": "aligned",
            "runtime_certificate_status": "accepted",
            "role_status": "complete",
            "trace_status": "complete",
        }
        bad_statuses = {field: {"expected": expected, "actual": record.get(field)}
                        for field, expected in required_statuses.items() if record.get(field) != expected}
        require(not bad_statuses, f"strict_ready status is incomplete: {bad_statuses}")
        require(record.get("reference_id") is not None, "strict_ready requires a reference_id")
        _text(record.get("reference_bundle_id"), "comparison readiness.reference_bundle_id")
        _sha(record.get("reference_bundle_sha256"), "comparison readiness.reference_bundle_sha256")
        roles = [validate_observed_role_events(record.get(f"{side}_role_applicability_plan"),
                                               record.get(f"{side}_observed_role_event_kinds"),
                                               experiment_purpose=purpose) for side in _SIDES]
        require(all(item["status"] == "complete" for item in roles),
                "strict_ready requires complete applicable role events")
        for side in _SIDES:
            _trace_plan_for(record.get(f"{side}_trace_field_availability"), purpose, identities[side])
        bindings = [validate_artifact_bindings(record.get(f"{side}_artifact_bindings"), required=required,
                                               label=f"{side} artifact bindings")
                    for side, required in zip(_SIDES, (REQUIRED_CANDIDATE_OBSERVED_BINDINGS, REQUIRED_OBSERVED_BINDINGS))]
        require(evidence_verifier is not None or metadata_only,
                "strict observed readiness requires an artifact evidence verifier")
        if not metadata_only:
            for binding in (item for side_bindings in bindings for item in side_bindings.values()):
                evidence_verifier(binding["ref"], binding["sha256"])
    else:
        require(comparison_class != "STRICT_CAUSAL", "STRICT_CAUSAL must be strict_ready")
    return dict(record)


def assess_comparison_prelaunch(
    *,
    candidate_id: str,
    candidate_plan: Mapping[str, Any],
    reference_id: str | None,
    reference_bundle: Mapping[str, Any] | None,
    experiment_purpose: str,
    intervention_group_id: str,
    declared_intervention_fields: Sequence[str],
    role_applicability_plan: Mapping[str, Any],
    trace_plan: Mapping[str, Any],
    runtime_qualification_plan: Mapping[str, Any],
    mechanism_id: str | None = None,
) -> dict[str, Any]:
    """Assess planned comparability without demanding future terminal artifacts."""

    _text(candidate_id, "candidate ID")
    candidate_plan = _mapping(candidate_plan, "candidate plan")
    declared = _validate_intervention_scope(
        experiment_purpose=experiment_purpose,
        intervention_group_id=intervention_group_id,
        mechanism_id=mechanism_id,
        declared_intervention_fields=declared_intervention_fields,
        require_nonempty=experiment_purpose in INTERVENTION_FIELDS_BY_PURPOSE,
    )
    candidate_identity = candidate_plan.get("comparison_identity", {})
    if not isinstance(candidate_identity, Mapping):
        candidate_identity = {}
    roles = validate_role_applicability_plan(role_applicability_plan, experiment_purpose=experiment_purpose)
    trace = _trace_plan_for(trace_plan, experiment_purpose, candidate_identity)
    runtime = validate_runtime_qualification_plan(runtime_qualification_plan)
    source_status = str(candidate_plan.get("source_config_status", "unknown"))
    source_identity = candidate_plan.get("source_commit_or_archive")

    blockers: list[str] = []
    if source_status != "frozen" or not isinstance(source_identity, str) or not source_identity:
        blockers.append("CANDIDATE_SOURCE_CONFIG_NOT_FROZEN")

    reference_identity: Mapping[str, Any] = {}
    reference_bundle_id = reference_bundle_sha256 = None
    causal = experiment_purpose in INTERVENTION_FIELDS_BY_PURPOSE
    if reference_bundle is None or reference_id is None:
        if causal:
            blockers.append("REFERENCE_BUNDLE_UNAVAILABLE")
    else:
        validated_reference = validate_reference_bundle(reference_bundle)
        require(validated_reference["reference_id"] == reference_id,
                "reference bundle identity does not match reference_id")
        reference_bundle_id = validated_reference["reference_bundle_id"]
        reference_bundle_sha256 = reference_bundle_digest(validated_reference)
        reference_identity = validated_reference["comparison_identity"]

    matched, mismatched, missing_fields = _compare_identity(
        _comparison_identity_fields(experiment_purpose, candidate_identity, reference_identity),
        candidate_identity, reference_identity)
    if not reference_identity:  # only the candidate side can be incomplete without a reference
        missing_fields = [item for item in missing_fields if item.startswith("candidate.")]
    if any(item.startswith("candidate.") for item in missing_fields):
        blockers.append("PLANNED_IDENTITY_INCOMPLETE")
    if set(mismatched) - set(declared):
        blockers.append("PLANNED_SCIENTIFIC_CONTRACT_MISMATCH")
    if causal and set(declared) - set(mismatched):
        blockers.append("PLANNED_INTERVENTION_NOT_REFLECTED_IN_IDENTITY")
    if any(item.startswith("reference.") for item in missing_fields):
        blockers.append("REFERENCE_IDENTITY_INCOMPLETE")

    prelaunch_ready = not blockers
    planned_status = ("PRELAUNCH_BLOCKED" if not prelaunch_ready
                      else PRELAUNCH_STRICT_STATUS if causal else "PRELAUNCH_NONCAUSAL_PLANNED")
    return {
        "format": COMPARISON_PRELAUNCH_FORMAT,
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "reference_bundle_id": reference_bundle_id,
        "reference_bundle_sha256": reference_bundle_sha256,
        "experiment_purpose": experiment_purpose,
        "intervention_group_id": intervention_group_id,
        "mechanism_id": mechanism_id,
        "planned_status": planned_status,
        "prelaunch_ready": prelaunch_ready,
        "declared_intervention_fields": declared,
        "matched_fields": matched,
        "mismatched_fields": mismatched,
        "missing_fields": sorted(set(missing_fields)),
        "blocker_codes": sorted(set(blockers)),
        "candidate_source_config_status": source_status,
        "candidate_source_commit_or_archive": source_identity,
        "role_applicability_plan": roles,
        "trace_plan": trace,
        "runtime_qualification_plan": runtime,
        "terminal_candidate_artifacts_required": False,
    }


def validate_comparison_prelaunch(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate planned comparability while keeping it distinct from post-run evidence."""

    record = _mapping(record, "comparison prelaunch")
    require(record.get("format") == COMPARISON_PRELAUNCH_FORMAT, "unsupported comparison-prelaunch format")
    _text(record.get("candidate_id"), "comparison prelaunch.candidate_id")
    for field in ("reference_id", "reference_bundle_id"):
        if record.get(field) is not None:
            _text(record[field], f"comparison prelaunch.{field}")
    if record.get("reference_bundle_sha256") is not None:
        _sha(record["reference_bundle_sha256"], "comparison prelaunch.reference_bundle_sha256")
    require(isinstance(record.get("prelaunch_ready"), bool), "comparison prelaunch.prelaunch_ready must be boolean")
    require(record.get("terminal_candidate_artifacts_required") is False,
            "prelaunch must not require terminal candidate artifacts")
    purpose = record.get("experiment_purpose")
    declared = _validate_intervention_scope(
        experiment_purpose=purpose,
        intervention_group_id=record.get("intervention_group_id"),
        mechanism_id=record.get("mechanism_id"),
        declared_intervention_fields=record.get("declared_intervention_fields"),
        require_nonempty=bool(record["prelaunch_ready"]),
    )
    _check_fields(_mapping, record, "matched_fields mismatched_fields", "comparison prelaunch")
    _validate_initialization_identity_maps(record)
    _check_fields(_texts, record, "missing_fields blocker_codes", "comparison prelaunch")
    planned_identity = _identity_from_comparison_maps(record, side="candidate", label="comparison prelaunch")
    validate_role_applicability_plan(record.get("role_applicability_plan"), experiment_purpose=purpose)
    _trace_plan_for(record.get("trace_plan"), purpose, planned_identity)
    validate_runtime_qualification_plan(record.get("runtime_qualification_plan"))
    _text(record.get("candidate_source_config_status"), "candidate source/config status")
    source_identity = record.get("candidate_source_commit_or_archive")
    if source_identity is not None:
        _text(source_identity, "candidate source commit or archive")
    _text(record.get("planned_status"), "planned comparison status")

    if record["prelaunch_ready"]:
        causal = purpose in INTERVENTION_FIELDS_BY_PURPOSE
        require(record["planned_status"] == (PRELAUNCH_STRICT_STATUS if causal else "PRELAUNCH_NONCAUSAL_PLANNED"),
                "prelaunch ready status is inconsistent with experiment purpose")
        require(not (record["missing_fields"] or record["blocker_codes"]),
                "prelaunch_ready cannot contain missing fields or blockers")
        require(record["candidate_source_config_status"] == "frozen",
                "prelaunch_ready requires frozen candidate source/config")
        _text(source_identity, "candidate source commit or archive")
        if causal:
            require(None not in (record.get("reference_id"), record.get("reference_bundle_id"),
                                 record.get("reference_bundle_sha256")),
                    "prelaunch_ready requires a reusable reference bundle")
            reference_identity = _identity_from_comparison_maps(record, side="reference", label="comparison prelaunch")
            _require_accounted(record, purpose, planned_identity, reference_identity,
                               "prelaunch_ready must account for every planned identity field")
        _require_declared_mismatches(record, declared, "prelaunch contains undeclared mismatches",
                                     "prelaunch declared interventions are not reflected in planned identity")
    else:
        require(record["planned_status"] == "PRELAUNCH_BLOCKED", "an unready prelaunch record must be PRELAUNCH_BLOCKED")
    return dict(record)
