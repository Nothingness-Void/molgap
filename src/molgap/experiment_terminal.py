"""Versioned descriptor translation into existing RML closure inputs.

Validation reads metadata and bound artifact bytes only. Execution delegates
explicitly to terminal_wiring; this module owns neither acceptance nor finalization.
"""
from __future__ import annotations

from .common.paths import validate_relative_path as _path

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common.io import _safe_local, read_memo
from .experiment_family_workflow import RunContext, _artifact_path, _finite_number, inspect_terminal_output, terminal_attempt_id
from .experiment_spec import (
    ExperimentSpec, SCHEMA_VERSION_V2, TERMINAL_PROTOCOL, _canonical, _digest, _identifier,
    _text, _unique_object,
)
from .screen_policy import canonical_fingerprint
from .common import paths as _common_paths
from .common.paths import artifact_locator, bound_artifact_path, repo_local_path
from .research_memory.paths import verify_bound_artifact
from .research_memory.schemas import validate_id, validate_trajectory
from .research_memory.trace import FIELDS, validate_canonical_trace
from .common.spec import require


_TOP = frozenset({"schema_version", "spec_identity", "experiment_id", "logical_run_id", "arms"})
_ARM = frozenset({"arm_id", "arm_identity", "trajectory_id", "run_id", "trajectory", "terminal", "observed"})
_OPTIONAL = frozenset({"trace", "trace_source", "canonical_trace_output", "recovery_spec"})


def _fields(value: Any, required: frozenset, optional: frozenset, label: str) -> None:
    if type(value) is not dict or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError(f"{label}: missing or unknown fields")




def _fact(value: Any, label: str, validator) -> None:
    """Unknown observations have a reason, never a fabricated default."""
    _fields(value, frozenset({"value", "missing_reason"}), frozenset(), label)
    if value["value"] is None:
        _text(value["missing_reason"], label + ".missing_reason")
    else:
        require(value['missing_reason'] is None, f"{label}: observed value cannot have missing_reason")
        validator(value["value"], label)


def _matches(value: Any, expected: Any, label: str) -> None:
    require(_canonical(value) == _canonical(expected), f"{label}: identity mismatch")


def _commit(value: Any, label: str) -> None:
    if type(value) is not str or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value):
        raise ValueError(f"{label}: expected lowercase full source commit")


def _progress(value: Any, label: str) -> None:
    require(not (type(value) is not int or value < 0), f"{label}: expected nonnegative integer")


def _status(value: Any, label: str) -> None:
    require(not (type(value) is not str or value not in {'complete', 'failed', 'cancelled', 'interrupted'}), f"{label}: unsupported terminal status")


def _observed(arm: dict, expected: dict, declaration: dict, spec_identity: str) -> None:
    observed = arm["observed"]
    _fields(observed, frozenset({"identity", "terminal", "artifacts", "progress", "costs", "missing_evidence"}),
            frozenset(), "observed")
    identity = observed["identity"]
    bindings = {
        "experiment_id": declaration["experiment_id"], "logical_run_id": declaration["logical_run_id"],
        "arm_id": arm["arm_id"], "spec_identity": spec_identity,
    }
    references = {
        "family": expected["family"],
        "recipe_identity": canonical_fingerprint(expected["training"]["recipe"]),
        "data_identity": canonical_fingerprint(expected["data"]),
        "split_identity": canonical_fingerprint({"split": expected["data"]["split"], "roles": expected["data"]["roles"]}),
        "feature_identity": expected["data"]["feature_sha256"], "target": expected["data"]["target"],
        "initialization_identity": canonical_fingerprint(expected["initialization"]),
    }
    _fields(identity, frozenset(bindings.keys() | references.keys() | {
        "attempt_id", "platform", "source_commit", "source_package_sha256",
    }), frozenset(), "observed.identity")
    for field, value in bindings.items():
        _matches(identity[field], value, "observed.identity." + field)
    for field, value in references.items():
        _fact(identity[field], "observed.identity." + field,
              lambda observed_value, label, expected_value=value: _matches(observed_value, expected_value, label))
    for field, validator in (("attempt_id", _identifier), ("source_commit", _commit), ("source_package_sha256", _digest)):
        _fact(identity[field], "observed.identity." + field, validator)
    platform = identity["platform"]
    _fields(platform, frozenset({"name", "run_reference"}), frozenset(), "observed.identity.platform")
    _matches(platform["name"], declaration["platform"]["name"], "observed.identity.platform.name")
    _fact(platform["run_reference"], "observed.identity.platform.run_reference", _text)
    terminal = observed["terminal"]
    _fields(terminal, frozenset({"status", "exit_reason"}), frozenset(), "observed.terminal")
    _fact(terminal["status"], "observed.terminal.status", _status)
    _fact(terminal["exit_reason"], "observed.terminal.exit_reason", _text)
    artifacts = observed["artifacts"]
    _fields(artifacts, frozenset({"metrics", "predictions", "checkpoint", "trace"}), frozenset(), "observed.artifacts")
    for name, artifact in artifacts.items():
        label = "observed.artifacts." + name
        _fields(artifact, frozenset({"status", "locator", "sha256", "missing_reason"}), frozenset(), label)
        if artifact["locator"] is not None:
            _artifact_locator(artifact["locator"])
        if artifact["status"] == "available":
            _artifact_locator(artifact["locator"])
            _digest(artifact["sha256"], label + ".sha256")
            require(artifact['missing_reason'] is None, f"{label}: available artifact cannot have missing_reason")
        elif artifact["status"] == "missing":
            require(artifact['sha256'] is None, f"{label}: missing artifact must have null sha256")
            _text(artifact["missing_reason"], label + ".missing_reason")
        else:
            raise ValueError(f"{label}: unsupported artifact status")
    progress = observed["progress"]
    _fields(progress, frozenset({"epoch", "step", "samples"}), frozenset(), "observed.progress")
    for field, value in progress.items():
        _fact(value, "observed.progress." + field, _progress)
    costs = observed["costs"]
    require(not (type(costs) is not list or not costs), "observed.costs: expected nonempty array; declare missing measurements")
    seen = set()
    for cost in costs:
        _fields(cost, frozenset({"metric", "unit", "value", "status", "reason"}), frozenset(), "observed.cost")
        _identifier(cost["metric"], "observed.cost.metric")
        require(cost['metric'] not in seen, "duplicate cost metric")
        seen.add(cost["metric"])
        if cost["unit"] is not None:
            _text(cost["unit"], "observed.cost.unit")
        if cost["status"] == "measurement_missing":
            require(cost['value'] is None, "missing cost measurement must have null value")
            _text(cost["reason"], "observed.cost.reason")
        elif cost["status"] in ("measured", "estimated"):
            _text(cost["unit"], "observed.cost.unit")
            value = cost["value"]
            if type(value) not in (int, float) or value < 0 or (type(value) is float and not math.isfinite(value)):
                raise ValueError("cost value must be finite and nonnegative")
            if cost["status"] == "estimated":
                _text(cost["reason"], "observed.cost.estimate_basis")
            elif cost["reason"] is not None:
                raise ValueError("measured cost must have null reason")
        else:
            raise ValueError("unsupported cost status")
    reasons = observed["missing_evidence"]
    require(type(reasons) is list, "missing_evidence must be an array of reasons")
    for reason in reasons:
        _text(reason, "missing_evidence reason")


def _validate(spec: ExperimentSpec, payload: dict) -> dict:
    require(type(spec) is ExperimentSpec, "a validated ExperimentSpec is required")
    _fields(payload, _TOP, frozenset(), "descriptor")
    require(payload['schema_version'] == TERMINAL_PROTOCOL, "unsupported terminal descriptor protocol")
    declaration = spec.to_dict()
    _digest(payload["spec_identity"], "spec_identity")
    require(payload['spec_identity'] == spec.identity, "descriptor spec identity mismatch")
    for field in ("experiment_id", "logical_run_id"):
        require(payload[field] == declaration[field], f"descriptor {field} mismatch")
    arms = payload["arms"]
    require(not (type(arms) is not list or not arms), "descriptor arms must be a nonempty array")
    expected = {arm["arm_id"]: arm for arm in declaration["arms"]}
    prospective = ({entry["arm_id"]: entry for entry in declaration["prospective"]["arms"]}
                   if declaration["schema_version"] == SCHEMA_VERSION_V2 else None)
    seen: set[str] = set()
    trajectories: set[str] = set()
    inputs: set[str] = set()
    for arm in arms:
        _fields(arm, _ARM, _OPTIONAL, "descriptor arm")
        _identifier(arm["arm_id"], "arm_id")
        key = arm["arm_id"]
        require(not (key not in expected or key in seen), "unknown or duplicate descriptor arm")
        seen.add(key)
        _digest(arm["arm_identity"], "arm_identity")
        require(arm['arm_identity'] == canonical_fingerprint(expected[key]), "descriptor arm identity mismatch")
        _observed(arm, expected[key], declaration, spec.identity)
        for field in ("trajectory_id", "run_id"):
            validate_id(arm[field], field)
        if prospective is not None and arm["trajectory_id"] != prospective[key]["trajectory_id"]:
            raise ValueError("descriptor prospective trajectory identity mismatch")
        require(arm['trajectory_id'] not in trajectories, "duplicate trajectory identity; expected 1:1 mapping")
        trajectories.add(arm["trajectory_id"])
        for field in ("trajectory", "terminal", *sorted(_OPTIONAL & arm.keys())):
            (_artifact_locator if field in {"trace", "trace_source"} else _path)(arm[field])
        for field in ("trajectory", "terminal"):
            require(arm[field] not in inputs, "duplicate trajectory/terminal path; expected 1:1 mapping")
            inputs.add(arm[field])
    require(seen == expected.keys(), "missing descriptor arms")
    return payload


@dataclass(frozen=True, init=False)
class TerminalDescriptor:
    """Immutable declaration snapshot; construction does not read or write files."""

    _canonical_json: str

    def __init__(self, spec: ExperimentSpec, payload: dict):
        object.__setattr__(self, "_canonical_json", _canonical(_validate(spec, payload)))

    @classmethod
    def from_json(cls, spec: ExperimentSpec, text: str) -> TerminalDescriptor:
        return cls(spec, json.loads(text, object_pairs_hook=_unique_object))

    def to_json(self) -> str:
        return self._canonical_json

    def to_dict(self) -> dict:
        return json.loads(self._canonical_json)


def _read(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    require(type(value) is dict, f"metadata must be a JSON object: {path}")
    # Reject non-standard NaN/Infinity even in fields owned by downstream RML.
    _canonical(value)
    return value


def _artifact_locator(value: str) -> None:
    if type(value) is str and value.startswith("external://"):
        bound_artifact_path(Path.cwd(), value)
    else:
        _path(value)


def _recovery(value: dict, arm: dict) -> dict:
    _fields(value, frozenset({"metric_semantics"}), frozenset({
        "trajectory_id", "run_id", "rows_key", "field_mapping", "device_time_semantics",
    }), "recovery_spec")
    for field in ("trajectory_id", "run_id"):
        require(not (field in value and value[field] != arm[field]), f"recovery {field} mismatch")
    if "rows_key" in value:
        _text(value["rows_key"], "recovery rows_key")
    if "field_mapping" in value:
        mapping = value["field_mapping"]
        require(not (type(mapping) is not dict or mapping.keys() - set(FIELDS)), "recovery mapping uses unknown canonical fields")
        for column in mapping.values():
            _text(column, "recovery source column")
    semantics = value["metric_semantics"]
    if type(semantics) is dict:
        for definition in semantics.values():
            if definition is not None:
                _fields(definition, frozenset({
                    "metric", "unit", "target", "role_identity", "weights", "direction",
                }), frozenset(), "recovery metric semantics")
    require(value.get('device_time_semantics') in (None, 'sum_over_devices'), "unsupported recovery device time semantics")
    # Reuse the trace validator for semantics without recovering observations or
    # supplying this temporary validation envelope as evidence to the closure.
    validate_canonical_trace({
        "schema": "molgap-trace-v1", "trajectory_id": arm["trajectory_id"],
        "run_id": arm["run_id"], "metric_semantics": semantics, "observations": [],
    })
    return value


def translate_terminal_descriptor(
    repo_root: str | Path, spec: ExperimentSpec, descriptor: TerminalDescriptor,
) -> list[dict[str, Any]]:
    """Read-only binding checks; return exactly the close_terminal_multi_arm arms.

    The descriptor keeps recovery_spec's path; the closure API requires its parsed
    object. All other explicit paths retain their original spelling. Omitted
    optional fields stay omitted. This is not a terminal acceptance dry run.
    """
    require(type(descriptor) is TerminalDescriptor, "a validated TerminalDescriptor is required")
    payload = _validate(spec, descriptor.to_dict())
    root = Path(repo_root).resolve()
    declaration = spec.to_dict()
    expected = {arm["arm_id"]: arm for arm in declaration["arms"]}
    from .research_memory.schemas import pair_binding, validate_pair_observation
    from .research_memory.paired import validate_terminal_continuation
    v2 = declaration["schema_version"] == SCHEMA_VERSION_V2
    resolved = []
    paired_observations = []
    inputs: set[Path] = set()
    destinations: set[Path] = set()
    outputs: set[Path] = set()
    # Resolve every declared path before opening metadata, including outputs that
    # do not yet exist; aliases must not collapse independent RML transactions.
    for arm in payload["arms"]:
        paths = {field: (bound_artifact_path if field in {"trace", "trace_source"} else repo_local_path)(root, arm[field])
                 for field in ("trajectory", "terminal", *sorted(_OPTIONAL & arm.keys()))}
        for field, path in paths.items():
            if field == "canonical_trace_output":
                require(path not in outputs, "duplicate canonical trace output")
                outputs.add(path)
            else:
                if not path.is_file():
                    raise ValueError(f"missing descriptor input file: {arm[field]}")
                require(not (field in {'trajectory', 'terminal'} and path in inputs), "aliased trajectory/terminal mapping")
                inputs.add(path)
        destination = repo_local_path(root, paths["trajectory"].parent / "rml_finalized")
        require(destination not in destinations, "trajectories share an RML finalization directory")
        destinations.add(destination)
        resolved.append(paths)
        for artifact in arm["observed"]["artifacts"].values():
            # Even a known locator for missing evidence must stay inside the repo.
            if artifact["locator"] is not None:
                artifact_path = bound_artifact_path(root, artifact["locator"])
                inputs.add(artifact_path)
            if artifact["status"] == "available":
                if not artifact_path.is_file():
                    raise ValueError(f"missing available artifact: {artifact['locator']}")
                verify_bound_artifact(root, artifact["locator"], artifact["sha256"])
    require(not outputs & inputs, "canonical trace output aliases an input")

    translated = []
    for arm, paths in zip(payload["arms"], resolved):
        trajectory = validate_trajectory(_read(paths["trajectory"]))
        terminal = _read(paths["terminal"])
        if trajectory["record_mode"] != "prospective" or trajectory["owner"] not in {"desktop", "server"}:
            raise ValueError("closure requires a desktop/server prospective trajectory")
        require(terminal.get('format') == 'molgap-rml-terminal-package-v1', "unsupported existing RML terminal package")
        if trajectory["trajectory_id"] != arm["trajectory_id"] or terminal.get("trajectory_id") != arm["trajectory_id"]:
            raise ValueError("trajectory/terminal identity mismatch")
        if (v2 and trajectory["state_at_start"]["source_config_identity"]
                != canonical_fingerprint(expected[arm["arm_id"]])):
            raise ValueError("prospective trajectory arm identity mismatch")
        paired = pair_binding(trajectory)
        if paired is not None:
            same_run = declaration["prospective"].get("same_run_replay") if v2 else None
            if (same_run is None or paired["reference_arm_id"] != same_run["reference_arm_id"]
                    or (arm["arm_id"] != same_run["reference_arm_id"]
                        and arm["arm_id"] not in same_run["candidate_arm_ids"])):
                raise ValueError("same-run replay was not declared by the frozen ExperimentSpec")
            prospective = {entry["arm_id"]: entry for entry in declaration["prospective"]["arms"]}
            reference = prospective[paired["reference_arm_id"]]
            if (paired["spec_identity"], paired["logical_run_id"], paired["arm_id"],
                    paired["comparison_role"], paired["reference_trajectory_id"], paired["reference_trajectory_ref"]) != (
                    spec.identity, declaration["logical_run_id"], arm["arm_id"],
                    expected[arm["arm_id"]]["scientific_role"], reference["trajectory_id"],
                    reference["output"] + "/trajectory.json"):
                raise ValueError("same-run replay binding differs from frozen ExperimentSpec")
            manifest = terminal.get("trace_manifest")
            if isinstance(manifest, dict) and manifest.get("backtest_eligibility", {}).get("eligible") is True:
                observed = arm["observed"]["identity"]
                observation = validate_pair_observation(terminal.get("same_run_observation"))
                expected_observation = {
                    "schema": observation["schema"], "spec_identity": spec.identity,
                    "logical_run_id": declaration["logical_run_id"],
                    "platform_name": observed["platform"]["name"],
                    "platform_run_reference": observed["platform"]["run_reference"]["value"],
                    "attempt_id": observed["attempt_id"]["value"],
                    "source_commit": observed["source_commit"]["value"],
                    "source_package_sha256": observed["source_package_sha256"]["value"],
                }
                require(observation == expected_observation, "same-run terminal observation differs from descriptor evidence")
                if terminal.get("continuation_ref") is not None:
                    validate_terminal_continuation(root, terminal, require_strict=True)
                # Replay eligibility binds the current physical attempt across
                # arms. The continuation validator's origin is useful for
                # custody, but cannot stand in for this observed job identity.
                paired_observations.append(observation)
        require(terminal.get('run_id') == arm['run_id'], "terminal run identity mismatch")
        if not any(action["action_id"] == terminal.get("action_id") and arm["run_id"] in action["run_ids"]
                   for action in trajectory["actions"]):
            raise ValueError("terminal run/action was not frozen in trajectory")
        action = next(action for action in trajectory["actions"]
                      if action["action_id"] == terminal["action_id"] and arm["run_id"] in action["run_ids"])
        identity = arm["observed"]["identity"]
        attempt = identity["attempt_id"]["value"]
        if attempt is not None and attempt not in action["attempt_ids"]:
            # Continuation preserves the prospective action, rather than editing
            # its original attempt after training. Retained state and an exact
            # trace prefix must independently bind the physical successor.
            require(terminal.get('continuation_ref') is not None, "observed attempt identity mismatch with frozen action")
            origin = validate_terminal_continuation(root, terminal)
            continued = validate_pair_observation(terminal.get("same_run_observation"))
            expected_continued = {
                "schema": continued["schema"], "spec_identity": spec.identity,
                "logical_run_id": declaration["logical_run_id"],
                "platform_name": identity["platform"]["name"],
                "platform_run_reference": identity["platform"]["run_reference"]["value"],
                "attempt_id": attempt, "source_commit": identity["source_commit"]["value"],
                "source_package_sha256": identity["source_package_sha256"]["value"],
            }
            if (origin["attempt_id"] not in action["attempt_ids"]
                    or origin["source_commit"] != action["source_commit"]
                    or continued != expected_continued):
                raise ValueError("continuation attempt identity mismatch with frozen action or descriptor")
        commit = identity["source_commit"]["value"]
        require(not (commit is not None and commit != action['source_commit']), "observed source commit identity mismatch with frozen action")
        if "trace" in paths:
            trace = validate_canonical_trace(_read(paths["trace"]))
            require(not any((trace[field] != arm[field] for field in ('trajectory_id', 'run_id'))), "trace identity mismatch")
        item = {"arm_identifier": arm["arm_id"], "trajectory": arm["trajectory"], "terminal": arm["terminal"]}
        item.update({field: arm[field] for field in sorted(_OPTIONAL & arm.keys())})
        if "recovery_spec" in paths:
            item["recovery_spec"] = _recovery(_read(paths["recovery_spec"]), arm)
        translated.append(item)
    if paired_observations and any(row != paired_observations[0] for row in paired_observations[1:]):
        raise ValueError("same-run arms have inconsistent observed platform jobs")
    return translated


def execute_terminal_descriptor(
    repo_root: str | Path, spec: ExperimentSpec, descriptor: TerminalDescriptor,
) -> list[dict[str, Any]]:
    """Explicitly run the existing fail-closed closure, including its side effects."""
    from .research_memory.terminal_wiring import close_terminal_multi_arm

    translated = translate_terminal_descriptor(repo_root, spec, descriptor)
    from .research_memory.schemas import pair_binding

    if not any(pair_binding(validate_trajectory(_read(repo_local_path(Path(repo_root).resolve(), arm["trajectory"]))))
               is not None for arm in translated):
        return close_terminal_multi_arm(repo_root, translated)
    roles = {arm["arm_id"]: arm["scientific_role"] for arm in spec.to_dict()["arms"]}
    ordered = sorted(translated, key=lambda item: 0 if roles[item["arm_identifier"]] == "reference" else 1)
    results = close_terminal_multi_arm(repo_root, ordered)
    by_arm = {arm["arm_identifier"]: result for arm, result in zip(ordered, results)}
    return [by_arm[arm["arm_identifier"]] for arm in translated]


def close_verified_outputs(repo_root: Path, spec: ExperimentSpec, descriptor, *, outputs: dict,
                           execute: bool = False, _reports: dict | None = None) -> dict:
    """Reinspect every arm, then delegate the unchanged terminal/RML transaction.

    outputs maps arm_id to {context, output_dir, expected}. Descriptor artifact
    paths and SHA must agree with the inspected raw files before any RML write.
    """
    require(type(execute) is bool, "Expected explicit boolean execution switch")
    arms = spec.to_dict()["arms"]
    require(set(outputs) == {a["arm_id"] for a in arms}, "Closure requires independent output inputs for every arm")
    # Execution translates immediately before the RML transaction. A dry run
    # needs the same binding checks here, without a second full artifact scan.
    if not execute:
        translate_terminal_descriptor(repo_root, spec, descriptor)
    reports = {}
    for arm in descriptor.to_dict()["arms"]:
        item = outputs[arm["arm_id"]]
        report = inspect_terminal_output(item) if _reports is None else _reports[arm["arm_id"]]
        reports[arm["arm_id"]] = report
        if report["status"] == "BLOCKED":
            continue
        ctx = item["context"]
        expected_arm = next(a for a in arms if a["arm_id"] == ctx.arm_id)
        require(ctx.spec_identity == spec.identity and ctx.arm_identity == canonical_fingerprint(expected_arm), "Verified output/Spec mismatch")
        identity = arm["observed"]["identity"]
        for key, value in (("source_commit", ctx.source_commit), ("source_package_sha256", ctx.source_archive_sha256)):
            require(identity[key]["value"] == value, "Descriptor/verified source identity mismatch")
        require(identity["platform"]["run_reference"]["value"] == ctx.run_reference, "Descriptor/verified physical run mismatch")
        for role, output_role in (("predictions", "predictions"), ("checkpoint", "selected_model"), ("trace", "trace")):
            binding = arm["observed"]["artifacts"][role]
            checked = report["observed"]["artifacts"][output_role]
            require(binding["sha256"] == checked["sha256"], "Descriptor/verified artifact mismatch: " + role)
            inspected_path = _artifact_path(Path(item["output_dir"]).absolute(), checked["path"])
            require(_common_paths.bound_artifact_path(repo_root, binding["locator"]) == inspected_path, "Descriptor/verified artifact path mismatch: " + role)
            require(role != "trace" or "trace" in arm and _common_paths.bound_artifact_path(repo_root, arm["trace"]) == inspected_path, "Descriptor closure trace differs from the inspected trace")
        pass_counter = "completed_passes" if "completed_passes" in report["observed"]["progress"] else "epochs"
        for field, counter in (("epoch", pass_counter), ("step", "optimizer_steps"), ("samples", "sample_presentations")):
            require(arm["observed"]["progress"][field]["value"] == report["observed"]["progress"][counter], "Descriptor/verified progress mismatch")
    if any(r["status"] == "BLOCKED" for r in reports.values()):
        return {"status": "BLOCKED", "arms": reports, "executed": False}
    if not execute:
        return {"status": "MECHANICALLY_VERIFIED", "arms": reports, "executed": False}
    results = execute_terminal_descriptor(repo_root, spec, descriptor)
    complete = all(r.get("pipeline_status") == "COMPLETE" for r in results)
    return {"status": "COMPLETE" if complete else "INCOMPLETE",
            "arms": reports, "results": results, "executed": True, "closure_complete": complete}


@read_memo()
def prepare_terminal_outputs(spec: ExperimentSpec, repo_root: Path, supplied: dict, *,
                             receipt_path: Path, package_dir: Path,
                             expected_package_identity: str, _verification=None) -> dict:
    """Confine CLI output inputs in the owning core, keeping CLI dispatch thin."""
    require(type(supplied) is dict and set(supplied) == {a["arm_id"] for a in spec.to_dict()["arms"]}, "Expected every independent Spec arm")
    outputs = {}
    for arm_id, item in supplied.items():
        require(type(item) is dict and set(item) == {"output_dir", "expected"}, "Expected per-arm output_dir/expected inputs")
        output_dir = Path(item["output_dir"])
        output_dir = output_dir if output_dir.is_absolute() else Path(repo_root) / output_dir
        _safe_local(output_dir.absolute())
        outputs[arm_id] = {
            "context": RunContext.from_launch(spec, receipt_path, package_dir,
                expected_package_identity=expected_package_identity, arm_id=arm_id,
                **({"_verification": _verification} if _verification is not None else {})),
            "expected": item["expected"], "output_dir": output_dir.absolute()}
    return outputs


def build_verified_terminal_descriptor(repo_root: Path, spec: ExperimentSpec, *, outputs: dict,
                                       locations: dict, _reports: dict | None = None):
    """Translate mechanical observations without per-experiment evidence glue.

    locations supplies existing trajectory, terminal, canonical trace and run ID.
    Scientific acceptance/V5/cost/role records remain the owning pipeline inputs;
    this helper neither invents nor rewrites their decisions.
    """
    root = Path(repo_root).resolve()
    declaration = spec.to_dict()
    ids = {a["arm_id"] for a in declaration["arms"]}
    require(set(outputs) == ids and set(locations) == ids, "Descriptor requires every independently inspected arm")
    entries = []
    fact = lambda value: {"value": value, "missing_reason": None}
    for arm in declaration["arms"]:
        arm_id = arm["arm_id"]
        item = outputs[arm_id]
        ctx = item["context"]
        require(ctx.spec_identity == spec.identity and ctx.arm_identity == canonical_fingerprint(arm), "Output/Spec arm binding mismatch")
        report = inspect_terminal_output(item) if _reports is None else _reports[arm_id]
        if report["status"] != "MECHANICALLY_VERIFIED":
            raise ValueError("Output inspection blocked: " + "; ".join(report["blockers"]))
        where = locations[arm_id]
        require(set(where) == {"trajectory_id", "run_id", "trajectory", "terminal", "trace"}, "Expected existing per-arm trajectory/terminal/trace locations")
        observation = report["observed"]
        def binding(role):
            entry = observation["artifacts"][role]
            path = _artifact_path(Path(item["output_dir"]).absolute(), entry["path"])
            relative = artifact_locator(root, path)
            return {"status": "available", "locator": relative, "sha256": entry["sha256"], "missing_reason": None}
        progress = observation["progress"]
        identity = _terminal_identity(spec, ctx)
        # A contract binding is a declaration. Completion has independent file,
        # shape and exposure checks above; causal validity is still unevaluated.
        costs = [{"metric": c["metric"], "unit": c["unit"], "value": c["value"],
                  "status": "measurement_missing" if c["status"] == "missing" else c["status"],
                  "reason": None if c["status"] == "measured" else c.get("reason",
                      "Producer retained no native " + c["hardware"] + " " + c["metric"] + " measurement (" + c["semantics"] + ")")}
                 for c in observation["costs"]]
        missing = ["runtime_qualification_not_evaluated", "scientific_comparison_not_evaluated"]
        if observation.get("producer_platform_version") is None:
            missing.append("producer_platform_version_not_observed")
        metrics = {"status": "missing", "locator": None, "sha256": None,
                   "missing_reason": "Owning scientific metric record is separate from mechanical inspection"}
        entry = {"arm_id": arm_id, "arm_identity": ctx.arm_identity, **where,
                 "observed": {"identity": identity,
                    "terminal": {"status": fact("complete"), "exit_reason": fact("verified_outputs_complete")},
                    "artifacts": {"metrics": metrics, "predictions": binding("predictions"),
                                  "checkpoint": binding("selected_model"), "trace": binding("trace")},
                    "progress": {"epoch": fact(progress["completed_passes"] if "completed_passes" in progress else progress["epochs"]), "step": fact(progress["optimizer_steps"]),
                                 "samples": fact(progress["sample_presentations"])},
                    "costs": costs, "missing_evidence": missing}}
        require(_common_paths.bound_artifact_path(root, where["trace"]) == _common_paths.bound_artifact_path(root, entry["observed"]["artifacts"]["trace"]["locator"]), "Descriptor closure trace differs from the inspected trace")
        entries.append(entry)
    descriptor = _descriptor(spec, entries)
    translate_terminal_descriptor(root, spec, descriptor)
    return descriptor


def _descriptor(spec, entries):
    declaration = spec.to_dict()
    return TerminalDescriptor(spec, {"schema_version": TERMINAL_PROTOCOL, "spec_identity": spec.identity,
        "experiment_id": declaration["experiment_id"], "logical_run_id": declaration["logical_run_id"], "arms": entries})


def _terminal_identity(spec, context):
    """One translator owns identity fields for complete and incomplete runs."""
    arm = next(a for a in spec.to_dict()["arms"] if a["arm_id"] == context.arm_id)
    require(context.spec_identity == spec.identity and context.arm_identity == canonical_fingerprint(arm), "Terminal context/Spec mismatch")
    fact = lambda value: {"value": value, "missing_reason": None}
    return {
        "experiment_id": context.experiment_id, "logical_run_id": context.logical_run_id,
        "arm_id": context.arm_id, "spec_identity": context.spec_identity,
        "family": fact(arm["family"]),
        "recipe_identity": fact(canonical_fingerprint(arm["training"]["recipe"])),
        "data_identity": fact(canonical_fingerprint(arm["data"])),
        "split_identity": fact(canonical_fingerprint({"split": arm["data"]["split"], "roles": arm["data"]["roles"]})),
        "feature_identity": fact(arm["data"]["feature_sha256"]), "target": fact(arm["data"]["target"]),
        "initialization_identity": fact(canonical_fingerprint(arm["initialization"])),
        "source_commit": fact(context.source_commit), "source_package_sha256": fact(context.source_archive_sha256),
        "attempt_id": fact(terminal_attempt_id(spec, context.arm_id, context.platform_version)) if context.platform_version else
            {"value": None, "missing_reason": "Platform attempt version not observed"},
        "platform": {"name": context.platform, "run_reference": fact(context.run_reference)},
    }


def build_incomplete_terminal_descriptor(spec: ExperimentSpec, *, contexts: dict,
                                         locations: dict, observations: dict):
    """Build the existing descriptor for truthful failures/cancellation/interrupts.

    The caller supplies scheduler observations and existing canonical terminal
    inputs. Missing progress/cost/artifacts stay unknown; zero requires an
    explicit observation. This never fabricates acceptance or finalizes RML.
    """
    ids = {a["arm_id"] for a in spec.to_dict()["arms"]}
    require(not any((set(mapping) != ids for mapping in (contexts, locations, observations))), "Incomplete closure requires every independent arm")
    entries = []
    fact = lambda value, reason: {"value": value, "missing_reason": reason if value is None else None}
    for arm in spec.to_dict()["arms"]:
        arm_id = arm["arm_id"]
        observed, where = observations[arm_id], locations[arm_id]
        require(type(observed) is dict and {"status", "exit_reason"} <= set(observed) and not (set(observed) - {"status", "exit_reason", "progress", "costs", "artifacts", "missing_evidence"}), "Expected terminal status/exit_reason and optional observed progress/cost/artifacts")
        require(observed["status"] in {"failed", "cancelled", "interrupted"}, "Complete runs require independently verified family outputs")
        require(set(where) in ({"trajectory_id", "run_id", "trajectory", "terminal"},
                              {"trajectory_id", "run_id", "trajectory", "terminal", "trace"}), "Expected existing canonical terminal locations")
        progress = observed.get("progress", {})
        require(type(progress) is dict and (not set(progress) - {"epoch", "step", "samples"}), "Unsupported observed progress counters")
        artifacts = observed.get("artifacts", {})
        require(type(artifacts) is dict and not (set(artifacts) - {"metrics", "predictions", "checkpoint", "trace"}), "Unsupported terminal artifact roles")
        missing_artifact = {"status": "missing", "locator": None, "sha256": None,
                            "missing_reason": "Not retained for this incomplete attempt"}
        costs = observed.get("costs", [{"metric": "wall_seconds", "unit": "seconds", "value": None,
            "status": "measurement_missing", "reason": "No retained native cost measurement for this attempt"}])
        entries.append({"arm_id": arm_id, "arm_identity": contexts[arm_id].arm_identity, **where,
            "observed": {"identity": _terminal_identity(spec, contexts[arm_id]),
                "terminal": {"status": fact(observed["status"], "Terminal state not observed"),
                             "exit_reason": fact(observed["exit_reason"], "Exit reason not retained")},
                "artifacts": {role: artifacts.get(role, dict(missing_artifact)) for role in
                              ("metrics", "predictions", "checkpoint", "trace")},
                "progress": {key: fact(progress.get(key), "Progress counter not retained")
                             for key in ("epoch", "step", "samples")},
                "costs": costs, "missing_evidence": observed.get("missing_evidence", ["incomplete_attempt"])} })
    return _descriptor(spec, entries)


def incomplete_observations_from_execution(spec: ExperimentSpec, state: dict) -> dict:
    """Translate retained failed orchestration facts; no scientific disposition."""
    ids = {a["arm_id"] for a in spec.to_dict()["arms"]}
    from .platform_registry import get
    declaration = spec.to_dict()
    platform = get(declaration["platform"]["name"])
    require("execution_format" in platform and state.get("format") == platform["execution_format"] and state.get("spec_identity") == spec.identity and state.get("status") == "failed" and type(state.get("arms")) is dict and set(state["arms"]) == ids, "Expected the exact failed execution state for every arm")
    model = platform["device_model"]
    hardware = state.get("hardware")
    count = declaration["platform"]["device_count"]
    require(type(hardware) is list and len(hardware) == count and not any(type(name) is not str or model not in name for name in hardware), f"Missing matching observed {model} allocation")
    devices = [arm.get("device") for arm in state["arms"].values()]
    require(not any(type(device) is not int or not 0 <= device < count for device in devices) and len(set(devices)) == len(devices), "Missing distinct observed arm device assignment")
    observations = {}
    for arm_id, arm in state["arms"].items():
        require(type(arm.get("training_started")) is bool, "Training-start state is unknown")
        status = arm.get("terminal_status")
        require(status in {"failed", "cancelled", "interrupted"}, "Completed/unknown arms require their owning artifact inspection")
        seconds = arm.get("worker_wall_seconds")
        require(type(seconds) in (float, int) and _finite_number(seconds), "Missing retained worker allocation window")
        observations[arm_id] = {"status": status, "exit_reason": arm["exit_reason"],
            "progress": {key: None if arm["training_started"] else 0 for key in ("epoch", "step", "samples")},
            "costs": [{"metric": "wall_seconds", "unit": "seconds", "value": seconds,
                       "status": "measured", "reason": None},
                      {"metric": "device_seconds", "unit": "seconds", "value": seconds,
                       "status": "measured", "reason": None}],
            "missing_evidence": ["training_progress_not_retained"] if arm["training_started"] else ["formal_training_not_started"]}
    return observations
