"""Canonical RML record validation without optional runtime dependencies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any
from molgap.common.spec import require


TRAJECTORY_SCHEMA = "molgap-trajectory-v1"
COST_SCHEMA = "molgap-cost-event-v1"
ROLE_SCHEMA = "molgap-role-event-v1"
TRACE_SCHEMA = "molgap-trace-manifest-v1"
READY_SCHEMA = "molgap-ready-for-desktop-v1"
COMPARISON_CLASSES = frozenset({"STRICT_CAUSAL", "PAIRED_ENDPOINT", "MATCHED_PREFIX", "CONTEXT_ONLY", "NO_COMPARISON"})

TRAJECTORY_OUTCOMES = frozenset({"ACTIVE", "NO_TRAIN", "POSITIVE_UNDER_CONTRACT", "POSITIVE_BELOW_GATE",
    "NEGATIVE_UNDER_CONTRACT", "INCONCLUSIVE", "STOP_FOR_COST", "DUPLICATE_EVIDENCE", "INFRASTRUCTURE_ONLY",
    "READY_FOR_DESKTOP", "CLOSED"})
COST_CATEGORIES = frozenset({"preflight", "cache_build", "training", "inference", "acceptance", "audit",
    "infrastructure_failure", "retry", "other"})
ROLE_ACCESS_KINDS = frozenset({"training_membership", "prediction_input", "labels_read", "metric_computed",
    "selection_used", "external_submission"})
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
MEASUREMENT_STATUSES = frozenset({"measured", "estimated", "measurement_missing", "not_applicable"})
CLOSURE_FACTS_FORMAT = "molgap-closure-facts-v1"
FAILURE_MODES = frozenset({"infra_failure", "gate_or_cost_stop", "lost_at_scale", "early_gain_fades", "endpoint_regression",
    "below_gate", "confounded_change", "comparator_missing", "discriminator_missing", "boundary_pass"})


_SHARED_FIELDS = frozenset({"known_trajectory_ids", "known_evidence_ids", "source_commit",
                            "source_hashes", "policy_sha256", "policy_snapshot"})
PAIR_SCHEMA = "molgap-same-run-replay-binding-v1"
PAIR_OBSERVATION_SCHEMA = "molgap-same-run-observation-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def validate_pair_binding(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping) or set(value) != {"schema", "spec_identity", "logical_run_id", "arm_id",
            "comparison_role", "reference_arm_id", "reference_trajectory_id", "reference_trajectory_ref"}:
        raise ValueError("same-run replay binding fields are incomplete or unknown")
    binding = dict(value)
    if binding["schema"] != PAIR_SCHEMA or not isinstance(binding["spec_identity"], str) or not _SHA256.fullmatch(binding["spec_identity"]):
        raise ValueError("invalid same-run replay binding identity")
    for field in ("logical_run_id", "arm_id", "reference_arm_id", "reference_trajectory_id", "reference_trajectory_ref"):
        require(not (not isinstance(binding[field], str) or not binding[field].strip()), f"missing same-run replay binding {field}")
    require(binding["comparison_role"] in {"candidate", "reference"}, "same-run replay binding role must be candidate or reference")
    if binding["comparison_role"] == "reference" and (binding["arm_id"] != binding["reference_arm_id"]):
        raise ValueError("same-run reference arm identity mismatch")
    pointer = binding["reference_trajectory_ref"]
    parts = pointer.split("/")
    if (not pointer.startswith("experiments/") or not pointer.endswith("/trajectory.json")
            or "\\" in pointer or ":" in pointer or any(part in {"", ".", ".."} for part in parts)):
        raise ValueError("same-run reference must name a prospective experiment trajectory")
    return binding


def pair_binding(trajectory: Mapping[str, Any]) -> dict[str, str] | None:
    value = trajectory["state_at_start"].get("same_run_replay")
    return validate_pair_binding(value) if value is not None else None


def validate_pair_observation(value: Any) -> dict[str, str]:
    required = {"schema", "spec_identity", "logical_run_id", "platform_name", "platform_run_reference", "attempt_id",
        "source_commit", "source_package_sha256"}
    require(not (not isinstance(value, Mapping) or set(value) != required), "same-run observation fields are incomplete or unknown")
    observation = dict(value)
    require(observation["schema"] == PAIR_OBSERVATION_SCHEMA, "unsupported same-run observation schema")
    for field in ("spec_identity", "source_package_sha256"):
        require(not (not isinstance(observation[field], str) or not _SHA256.fullmatch(observation[field])), f"invalid same-run observation {field}")
    if not isinstance(observation["source_commit"], str) or not _COMMIT.fullmatch(observation["source_commit"]):
        raise ValueError("invalid same-run observation source_commit")
    for field in ("logical_run_id", "platform_name", "platform_run_reference", "attempt_id"):
        require(not (not isinstance(observation[field], str) or not observation[field].strip()), f"missing same-run observation {field}")
    return observation


def validate_decision_state(state: dict[str, Any]) -> None:
    if state.get("schema") == "molgap-decision-state-v2":
        require(not (not isinstance(state.get("snapshot_ref"), str) or not state["snapshot_ref"]), "decision state requires shared snapshot_ref")
        require(SHA256_PATTERN.fullmatch(str(state.get("snapshot_sha256", ""))), "decision state requires shared snapshot_sha256")
        if "known_evidence_ids" not in state:
            require(not (_SHARED_FIELDS & state.keys()), "compact decision state cannot override shared knowledge")
            # Validate arm fields structurally; repository readers validate the resolved view.
            probe = {**state, "known_trajectory_ids": [], "known_evidence_ids": state.get("active_reference_ids", []),
                     "source_commit": "shared-snapshot"}
            probe.pop("schema")
            validate_decision_state(probe)
            return
    elif "schema" in state:
        raise ValueError("unsupported decision state schema")
    for key in ("known_trajectory_ids", "known_evidence_ids", "active_reference_ids",
                "available_actions", "role_snapshot_refs"):
        values = state.get(key)
        if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
            raise ValueError(f"decision_state.{key} must be a string array")
        require(len(set(values)) == len(values), f"duplicate decision_state.{key}")
    for key in ("chosen_action", "policy_id", "policy_version", "budget_snapshot_ref",
                "state_timestamp", "source_commit"):
        require(not (not isinstance(state.get(key), str) or not state[key]), f"missing decision_state.{key}")
    require(state["chosen_action"] in state["available_actions"], "chosen action unavailable at decision time")
    require(set(state["active_reference_ids"]) <= set(state["known_evidence_ids"]), "reference unknown at decision time")


def validate_closure_facts(facts: Any) -> dict[str, Any]:
    """Optional per-arm closure facts: interpretation by enum, numbers only from a measured file."""
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) < float("inf")  # no NaN/inf
    ci = _mapping(facts, "closure_facts").get("ci_meV")
    if (facts.get("format") != CLOSURE_FACTS_FORMAT or facts.get("failure_mode") not in FAILURE_MODES | {None}
            or set(facts) - {"format", "failure_mode", "search_terms", "effect_meV", "ci_meV", "source"}
            or facts.get("search_terms") is not None and len(_texts(facts, "search_terms", "closure_facts")) > 8
            or not (facts.get("effect_meV") is None or num(facts["effect_meV"]))
            or not (ci is None or isinstance(ci, list) and len(ci) == 2 and all(map(num, ci)))
            or not isinstance(facts.get("source"), (str, type(None)))):
        raise ValueError(f"closure facts must be {CLOSURE_FACTS_FORMAT}: known failure_mode, <= 8 search_terms, numbers")
    return dict(facts)

def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    require(isinstance(value, Mapping), f"{label} must be an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    require(not (not isinstance(value, Sequence) or isinstance(value, (str, bytes))), f"{label} must be an array")
    return value


def _text(record: Mapping[str, Any], field: str, label: str) -> str:
    value = record.get(field)
    require(not (not isinstance(value, str) or not value.strip()), f"{label}.{field} must be non-empty text")
    return value


def validate_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must match {ID_PATTERN.pattern!r}; received {value!r}")
    return value


def _id(record: Mapping[str, Any], field: str, label: str) -> str:
    return validate_id(record.get(field), f"{label}.{field}")


def _texts(record: Mapping[str, Any], field: str, label: str) -> list[str]:
    values = _sequence(record.get(field), f"{label}.{field}")
    require(not any(not isinstance(value, str) or not value.strip() for value in values), f"{label}.{field} must contain non-empty text")
    return list(values)


def _measurement(value: Any, label: str) -> dict[str, Any]:
    value = _mapping(value, label)
    require(set(value) == {"value", "status"}, f"{label} must contain exactly value and status")
    status = value.get("status")
    number = value.get("value")
    require(status in MEASUREMENT_STATUSES, f"{label}.status is invalid")
    if status in {"measured", "estimated"}:
        if not isinstance(number, (int, float)) or isinstance(number, bool) or number < 0:
            raise ValueError(f"{label}.value must be non-negative for {status}")
    elif number is not None:
        raise ValueError(f"{label}.value must be null for {status}")
    return dict(value)


def validate_trajectory(record: Mapping[str, Any]) -> dict[str, Any]:
    record = _mapping(record, "trajectory")
    if "decision_state" in record:
        validate_decision_state(record["decision_state"])
    require(record.get("schema") == TRAJECTORY_SCHEMA, "unsupported trajectory schema")
    _id(record, "trajectory_id", "trajectory")
    for field in ("track", "owner", "family_id", "question"):
        _text(record, field, "trajectory")
    require(record.get("record_mode") in {"prospective", "retrospective_partial"}, "invalid trajectory.record_mode")
    require(record.get("owner") in {"server", "desktop", "shared", "historical"}, "invalid trajectory.owner")

    hypothesis = _mapping(record.get("hypothesis"), "trajectory.hypothesis")
    _id(hypothesis, "hypothesis_id", "trajectory.hypothesis")
    for field in ("supporting_evidence_ids", "alternative_explanations", "related_closed_family_ids"):
        _texts(hypothesis, field, "trajectory.hypothesis")

    state = _mapping(record.get("state_at_start"), "trajectory.state_at_start")
    _text(state, "source_commit", "trajectory.state_at_start")
    for field in ("contract_refs", "reference_ids", "parent_trajectory_ids", "prior_evidence_ids", "role_snapshot_refs"):
        _texts(state, field, "trajectory.state_at_start")
    prior_trajectory_ids = (_texts(state, "prior_trajectory_ids", "trajectory.state_at_start")
                            if "prior_trajectory_ids" in state else [])
    if "same_run_replay" in state:
        binding = validate_pair_binding(state["same_run_replay"])
        require(record["record_mode"] == "prospective", "same-run replay requires a prospective trajectory")
        if binding["comparison_role"] == "reference" and binding["reference_trajectory_id"] != record["trajectory_id"]:
            raise ValueError("same-run reference trajectory identity mismatch")

    action_ids: set[str] = set()
    for action in _sequence(record.get("actions"), "trajectory.actions"):
        action = _mapping(action, "trajectory.action")
        action_id = _id(action, "action_id", "trajectory.action")
        require(action_id not in action_ids, f"duplicate action_id within trajectory: {action_id}")
        action_ids.add(action_id)
        _text(action, "type", "trajectory.action")
        _text(action, "source_commit", "trajectory.action")
        for field in ("run_ids", "attempt_ids", "evidence_refs", "cost_event_ids"):
            _texts(action, field, "trajectory.action")

    result = _mapping(record.get("result"), "trajectory.result")
    _texts(result, "evidence_ids", "trajectory.result")
    _texts(result, "evidence_refs", "trajectory.result")
    decision = _mapping(record.get("decision"), "trajectory.decision")
    _text(decision, "decision_ref", "trajectory.decision")
    outcome = _text(decision, "outcome", "trajectory.decision")
    require(outcome in TRAJECTORY_OUTCOMES, f"unsupported trajectory outcome: {outcome}")
    _texts(decision, "next_allowed_actions", "trajectory.decision")
    _texts(decision, "reopen_conditions", "trajectory.decision")
    if "facts" in decision: validate_closure_facts(decision["facts"])

    for field in ("supporting_evidence_ids",):
        for value in hypothesis[field]:
            validate_id(value, f"trajectory.hypothesis.{field}")
    for field in ("reference_ids", "parent_trajectory_ids", "prior_evidence_ids"):
        for value in state[field]:
            validate_id(value, f"trajectory.state_at_start.{field}")
    for value in prior_trajectory_ids:
        validate_id(value, "trajectory.state_at_start.prior_trajectory_ids")
    for action in record["actions"]:
        for value in action["cost_event_ids"]:
            validate_id(value, "trajectory.action.cost_event_ids")
    for value in result["evidence_ids"]:
        validate_id(value, "trajectory.result.evidence_ids")
    readiness = record.get("readiness")
    if readiness is not None:
        readiness = _mapping(readiness, "trajectory.readiness")
        for field in ("candidate_evidence_id", "compatible_reference_id"):
            _id(readiness, field, "trajectory.readiness")
        for field in ("qualification_100k_evidence_ids", "qualification_500k_evidence_ids", "native_cost_event_ids"):
            for value in _texts(readiness, field, "trajectory.readiness"):
                validate_id(value, f"trajectory.readiness.{field}")

    comparison_fields = ("comparison_class", "comparison_readiness_ref", "comparison_blockers", "reference_bundle_id")
    present_comparison_fields = [field for field in comparison_fields if field in record]
    if present_comparison_fields and len(present_comparison_fields) != len(comparison_fields):
        raise ValueError("trajectory comparison metadata must be complete when present")
    if present_comparison_fields:
        require(record["comparison_class"] in COMPARISON_CLASSES, "invalid trajectory comparison_class")
        _text(record, "comparison_readiness_ref", "trajectory")
        _texts(record, "comparison_blockers", "trajectory")
        reference_bundle_id = record["reference_bundle_id"]
        if reference_bundle_id is not None:
            validate_id(reference_bundle_id, "trajectory.reference_bundle_id")

    if record["record_mode"] == "prospective":
        for field in ("observed_deficiency", "changed_mechanism", "cheapest_falsifier", "expected_native_cost_ref",
                      "decision_changed_if_positive", "decision_changed_if_negative"):
            _text(hypothesis, field, "prospective trajectory.hypothesis")
        route_test = record.get("cpu_test") is True and str(record.get("trajectory_id", "")).startswith("T-cpu-test-infra-cpu-test-")  # only closure_prep's id shape (infra_cpu_test_* experiments): a hand-added flag is checked as a normal trajectory
        require(hypothesis["supporting_evidence_ids"] or route_test, "prospective trajectory requires supporting evidence")
        require(hypothesis["alternative_explanations"], "prospective trajectory requires an alternative explanation")
        require(hypothesis["related_closed_family_ids"] or route_test, "prospective trajectory requires related closed-route state")
        _text(state, "source_config_identity", "prospective trajectory.state_at_start")
        require(not state["source_commit"].startswith("unknown"), "prospective trajectory requires a known source commit")
        require(state["contract_refs"], "prospective trajectory requires contract identity")
        require(state["prior_evidence_ids"] or route_test, "prospective trajectory requires prior evidence state")
        require(state["role_snapshot_refs"], "prospective trajectory requires role state")
        _text(state, "budget_snapshot_ref", "prospective trajectory.state_at_start")
        require(not (not record["actions"] and outcome != "NO_TRAIN"), "prospective trajectory requires an action or NO_TRAIN")
    return dict(record)


def validate_cost_event(record: Mapping[str, Any]) -> dict[str, Any]:
    record = _mapping(record, "cost event")
    require(record.get("schema") == COST_SCHEMA, "unsupported cost-event schema")
    for field in ("cost_event_id", "trajectory_id", "action_id"):
        _id(record, field, "cost event")
    for field in ("run_id", "attempt_id", "platform", "hardware", "evidence_ref"):
        _text(record, field, "cost event")
    require(record.get("category") in COST_CATEGORIES, "unsupported cost-event category")
    measurement = _mapping(record.get("measurement"), "cost event.measurement")
    require(set(measurement) == {"device_hours", "cpu_hours", "wall_hours", "queue_hours"}, "cost measurement fields are incomplete or unknown")
    for field, value in measurement.items():
        _measurement(value, f"cost event.measurement.{field}")
    return dict(record)


def validate_role_event(record: Mapping[str, Any]) -> dict[str, Any]:
    record = _mapping(record, "role event")
    require(record.get("schema") == ROLE_SCHEMA, "unsupported role-event schema")
    for field in ("role_event_id", "trajectory_id", "action_id"):
        _id(record, field, "role event")
    for field in ("run_id", "dataset_identity", "row_manifest_hash", "role_name", "evidence_ref"):
        _text(record, field, "role event")
    require(record.get("access_kind") in ROLE_ACCESS_KINDS, "unsupported role access_kind")
    require(isinstance(record.get("selection_used"), bool), "role event.selection_used must be boolean")
    return dict(record)


TRACE_MANIFEST_PLAN_FIELDS = frozenset({"model_identity", "presentation_semantics_ref", "weight_semantics",
    "metric_semantics", "evaluation_role_identity", "selection_semantics", "x_axis", "comparability_identity",
    "trace_fields"})


def validate_trace_manifest_plan(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate frozen trace semantics without promising future replay eligibility."""
    record = _mapping(record, "trace manifest plan")
    require(set(record) == TRACE_MANIFEST_PLAN_FIELDS, "trace manifest plan requires exactly the declared semantic fields")
    require(record["x_axis"] in {"optimizer_steps", "presentations", "epochs"}, "trace manifest plan has an unsupported x_axis")
    validate_trace_manifest({**record, "schema": TRACE_SCHEMA, "trajectory_id": "T-plan",
        "run_id": "planned-run", "reference_id": None, "comparison_role": "candidate",
        "contract_ref": "planned-contract", "trace_artifact_ref": "pending",
        "terminal_evidence_ref": "pending", "exposure": {"optimizer_steps": 1, "sample_presentations": 1},
        "backtest_eligibility": {"eligible": False, "exclusion_reasons": ["prospective_plan_only"]}})
    return dict(record)


def validate_trace_manifest(record: Mapping[str, Any]) -> dict[str, Any]:
    record = _mapping(record, "trace manifest")
    if "trace_artifact_sha256" in record and not SHA256_PATTERN.fullmatch(str(record["trace_artifact_sha256"])):
        raise ValueError("invalid canonical trace artifact SHA256")
    require(record.get("schema") == TRACE_SCHEMA, "unsupported trace-manifest schema")
    _id(record, "trajectory_id", "trace manifest")
    require("reference_id" in record, "trace manifest.reference_id is required")
    if record["reference_id"] is not None:
        _id(record, "reference_id", "trace manifest")
    require(record.get("comparison_role") in {"candidate", "reference"}, "trace manifest.comparison_role must be candidate or reference")
    for field in ("run_id", "contract_ref", "model_identity", "x_axis", "presentation_semantics_ref", "weight_semantics",
                  "metric_semantics", "evaluation_role_identity", "selection_semantics", "trace_artifact_ref",
                  "terminal_evidence_ref"):
        _text(record, field, "trace manifest")
    eligibility = _mapping(record.get("backtest_eligibility"), "trace manifest.backtest_eligibility")
    require(isinstance(eligibility.get("eligible"), bool), "trace backtest eligibility must be boolean")
    reasons = _texts(eligibility, "exclusion_reasons", "trace manifest.backtest_eligibility")
    if record["reference_id"] is None and (
        eligibility["eligible"] or not reasons or record["comparison_role"] != "candidate"
    ):
        raise ValueError("unreferenced trace requires an explicitly ineligible candidate with exclusion reasons")
    identity = _mapping(record.get("comparability_identity"), "trace manifest.comparability_identity")
    for field in ("scientific_contract", "dataset_identity", "row_split_identity", "architecture_identity",
                  "optimizer_identity", "lr_schedule_identity", "target_transform_identity", "precision_identity",
                  "ema_semantics", "evaluation_role_identity", "selection_role_identity", "x_axis_semantics",
                  "terminal_endpoint_identity"):
        _text(identity, field, "trace manifest.comparability_identity")
    if not isinstance(identity.get("matched_architecture_required"), bool):
        raise ValueError("trace manifest.comparability_identity.matched_architecture_required " "must be boolean")
    exposure = _mapping(record.get("exposure"), "trace manifest.exposure")
    for field in ("optimizer_steps", "sample_presentations"):
        value = exposure.get(field)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            raise ValueError(f"trace manifest.exposure.{field} must be null or positive integer")
    require(record["x_axis"] == identity["x_axis_semantics"], "trace manifest x-axis identity is inconsistent")
    if record["x_axis"] == "optimizer_steps" and exposure["optimizer_steps"] is None:
        raise ValueError("optimizer-step trace requires optimizer_steps exposure")
    if record["x_axis"] == "presentations" and exposure["sample_presentations"] is None:
        raise ValueError("presentation trace requires sample_presentations exposure")
    if "checkpoint_identity" in record:
        _text(record, "checkpoint_identity", "trace manifest")
    if "trace_fields" in record:
        fields = _mapping(record["trace_fields"], "trace manifest.trace_fields")
        expected = {"optimizer_step", "sample_presentations", "epoch_or_pass", "learning_rate", "live_train_metric",
            "live_dev_metric", "ema_dev_metric", "checkpoint_identity"}
        if set(fields) != expected or any(not isinstance(value, bool) for value in fields.values()):
            raise ValueError("trace manifest.trace_fields must explicitly mark every future trace field")
    return dict(record)


def validate_ready_package(record: Mapping[str, Any]) -> dict[str, Any]:
    record = _mapping(record, "READY package")
    require(record.get("schema") == READY_SCHEMA, "unsupported READY package schema")
    for field in ("package_id", "trajectory_id", "candidate_evidence_id"):
        _id(record, field, "READY package")
    for field in ("source_commit", "cost_summary_ref", "transfer_status", "desktop_question",
            "candidate_contract_identity", "reference_contract_identity", "source_config_identity"):
        _text(record, field, "READY package")
    for field in ("contract_refs", "reference_ids", "comparison_refs", "role_history_refs", "artifact_refs",
            "known_limitations", "qualification_100k_evidence_ids", "qualification_500k_evidence_ids",
            "native_cost_event_ids"):
        _texts(record, field, "READY package")
    require(record.get("transfer_status") == "qualified", "READY package transfer_status must be qualified")
    for field in ("reference_ids", "qualification_100k_evidence_ids", "qualification_500k_evidence_ids",
            "native_cost_event_ids"):
        for value in record[field]:
            validate_id(value, f"READY package.{field}")
    for field in ("contract_refs", "reference_ids", "comparison_refs", "role_history_refs", "artifact_refs",
            "qualification_100k_evidence_ids", "native_cost_event_ids"):
        require(record[field], f"READY package.{field} must not be empty")
    requires_500k = record.get("funnel_requires_500k")
    require(isinstance(requires_500k, bool), "READY package.funnel_requires_500k must be boolean")
    require(not (requires_500k and not record["qualification_500k_evidence_ids"]), "READY package requires 500K qualification evidence")
    artifact_hashes = _mapping(record.get("artifact_hashes"), "READY package.artifact_hashes")
    require(set(artifact_hashes) == set(record["artifact_refs"]), "READY package artifact hashes must exactly cover artifact refs")
    for locator, digest in artifact_hashes.items():
        require(not (not isinstance(locator, str) or not locator.strip()), "READY package artifact hash locator is invalid")
        require(not (not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest)), f"READY package artifact SHA256 is invalid: {locator}")
    return dict(record)
