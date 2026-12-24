"""Synthetic descriptor binding tests; no models, protected roles or remote work."""
import copy
import hashlib
import json
import re
from unittest.mock import Mock

import pytest

from molgap.experiment_spec import ExperimentSpec, SCHEMA_VERSION_V2, TERMINAL_PROTOCOL
from molgap.experiment_terminal import (
    TerminalDescriptor, execute_terminal_descriptor, translate_terminal_descriptor,
)
from molgap.research_memory import terminal_wiring
from molgap.research_memory.paired import PAIR_OBSERVATION_SCHEMA, PAIR_SCHEMA
from molgap.research_memory.trace import canonicalize_trace
from molgap.screen_policy import canonical_fingerprint
from test_experiment_spec import payload
from test_terminal_trace_closure import create_candidate_arm


def fact(value=None, reason="Not retained by synthetic fixture"):
    return {"value": value, "missing_reason": reason if value is None else None}


def observations(spec, arm):
    declaration = spec.to_dict()
    return {
        "identity": {
            "experiment_id": declaration["experiment_id"], "logical_run_id": declaration["logical_run_id"],
            "arm_id": arm["arm_id"], "spec_identity": spec.identity,
            "attempt_id": fact("att-1"),
            "platform": {"name": declaration["platform"]["name"], "run_reference": fact()},
            "family": fact(copy.deepcopy(arm["family"])),
            "recipe_identity": fact(canonical_fingerprint(arm["training"]["recipe"])),
            "source_commit": fact("1" * 40), "source_package_sha256": fact(),
            "data_identity": fact(canonical_fingerprint(arm["data"])),
            "split_identity": fact(canonical_fingerprint({"split": arm["data"]["split"], "roles": arm["data"]["roles"]})),
            "feature_identity": fact(arm["data"]["feature_sha256"]), "target": fact(arm["data"]["target"]),
            "initialization_identity": fact(canonical_fingerprint(arm["initialization"])),
        },
        "terminal": {"status": fact(), "exit_reason": fact()},
        "artifacts": {name: {"status": "missing", "locator": None, "sha256": None,
                             "missing_reason": "Not bound in synthetic descriptor"}
                      for name in ("metrics", "predictions", "checkpoint", "trace")},
        "progress": {name: fact() for name in ("epoch", "step", "samples")},
        "costs": [{"metric": "device_time", "unit": None, "value": None,
                   "status": "measurement_missing", "reason": "No measurement retained"}],
        "missing_evidence": ["Synthetic fixture has no runtime observation receipt"],
    }


@pytest.fixture
def case(tmp_path, payload):
    spec = ExperimentSpec(payload)
    arms = []
    for index, arm in enumerate(payload["arms"]):
        trajectory_id, run_id = f"TB-descriptor-{index}", f"descriptor-run-{index}"
        folder = f"descriptor_{index}"
        create_candidate_arm(tmp_path, folder, trajectory_id, run_id, f"ev-descriptor-{index}")
        arms.append({
            "arm_id": arm["arm_id"], "arm_identity": canonical_fingerprint(arm),
            "trajectory_id": trajectory_id, "run_id": run_id,
            "trajectory": f"experiments/{folder}/trajectory.json",
            "terminal": f"experiments/{folder}/terminal.json",
            "observed": observations(spec, arm),
        })
    return spec, {
        "schema_version": TERMINAL_PROTOCOL, "spec_identity": spec.identity,
        "experiment_id": payload["experiment_id"], "logical_run_id": payload["logical_run_id"],
        "arms": arms,
    }


def translate(tmp_path, case):
    spec, data = case
    return translate_terminal_descriptor(tmp_path, spec, TerminalDescriptor(spec, data))


def rewrite(path, mutate):
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_valid_translation_is_exact_and_keeps_descriptor_order(tmp_path, case):
    case[1]["arms"].reverse()
    assert translate(tmp_path, case) == [
        {"arm_identifier": arm["arm_id"], "trajectory": arm["trajectory"], "terminal": arm["terminal"]}
        for arm in case[1]["arms"]
    ]


def test_same_run_terminal_closes_reference_first_and_preserves_result_order(tmp_path, case, monkeypatch):
    declaration = case[0].to_dict()
    declaration["schema_version"] = SCHEMA_VERSION_V2
    declaration["arms"][1]["scientific_role"] = "candidate"
    data = copy.deepcopy(case[1])
    declaration["prospective"] = {"arms": [
        {"arm_id": arm["arm_id"], "trajectory_id": arm["trajectory_id"],
         "plan_spec_ref": f"inputs/{arm['arm_id']}.json", "plan_spec_sha256": "a" * 64,
         "output": f"experiments/descriptor_{index}"}
        for index, arm in enumerate(data["arms"])
    ], "same_run_replay": {
        "reference_arm_id": data["arms"][0]["arm_id"],
        "candidate_arm_ids": [data["arms"][1]["arm_id"]],
    }}
    spec = ExperimentSpec(declaration)
    data["spec_identity"] = spec.identity
    reference = data["arms"][0]
    for arm in data["arms"]:
        expected = next(value for value in declaration["arms"] if value["arm_id"] == arm["arm_id"])
        arm["arm_identity"] = canonical_fingerprint(expected)
        identity = arm["observed"]["identity"]
        identity["spec_identity"] = spec.identity
        identity["platform"]["run_reference"] = fact("one-platform-job")
        identity["source_package_sha256"] = fact("f" * 64)
        path = tmp_path / arm["trajectory"]
        def freeze(record):
            record["state_at_start"]["source_config_identity"] = canonical_fingerprint(expected)
            record["state_at_start"]["same_run_replay"] = {
                "schema": PAIR_SCHEMA, "spec_identity": spec.identity,
                "logical_run_id": declaration["logical_run_id"], "arm_id": arm["arm_id"],
                "comparison_role": expected["scientific_role"],
                "reference_arm_id": reference["arm_id"],
                "reference_trajectory_id": reference["trajectory_id"],
                "reference_trajectory_ref": reference["trajectory"],
            }
        rewrite(path, freeze)
        terminal_path = tmp_path / arm["terminal"]
        def observe(record):
            record["trace_manifest"] = {"backtest_eligibility": {"eligible": True}}
            record["same_run_observation"] = {
                "schema": PAIR_OBSERVATION_SCHEMA,
                "spec_identity": spec.identity,
                "logical_run_id": declaration["logical_run_id"],
                "platform_name": declaration["platform"]["name"],
                "platform_run_reference": "one-platform-job",
                "attempt_id": "att-1",
                "source_commit": "1" * 40,
                "source_package_sha256": "f" * 64,
            }
        rewrite(terminal_path, observe)
    data["arms"].reverse()
    data["arms"][0]["observed"]["identity"]["platform"]["run_reference"] = fact("another-job")
    with pytest.raises(ValueError, match="same-run terminal observation differs from descriptor evidence"):
        translate_terminal_descriptor(tmp_path, spec, TerminalDescriptor(spec, data))
    data["arms"][0]["observed"]["identity"]["platform"]["run_reference"] = fact("one-platform-job")
    close = Mock(return_value=[{"arm": "reference"}, {"arm": "candidate"}])
    monkeypatch.setattr(terminal_wiring, "close_terminal_multi_arm", close)
    result = execute_terminal_descriptor(tmp_path, spec, TerminalDescriptor(spec, data))
    assert [arm["arm_identifier"] for arm in close.call_args.args[1]] == [reference["arm_id"], data["arms"][0]["arm_id"]]
    assert result == [{"arm": "candidate"}, {"arm": "reference"}]

    # Eligible continuation evidence must compare current attempts across arms;
    # matching v1 origins cannot make a v3 candidate a same-run pair with v1.
    candidate_arm = next(arm for arm in data["arms"] if arm["arm_id"] != reference["arm_id"])
    candidate_arm["observed"]["identity"]["attempt_id"] = fact("att-3")
    candidate_terminal_path = tmp_path / candidate_arm["terminal"]
    candidate_terminal = json.loads(candidate_terminal_path.read_text(encoding="utf-8"))
    candidate_terminal["same_run_observation"]["attempt_id"] = "att-3"
    continuation_ref = candidate_arm["terminal"].rsplit("/", 1)[0] + "/continuation.json"
    continuation_path = tmp_path / continuation_ref
    continuation_path.write_bytes(b"synthetic continuation boundary")
    candidate_terminal["continuation_ref"] = continuation_ref
    candidate_terminal["artifact_hashes"][continuation_ref] = hashlib.sha256(
        continuation_path.read_bytes()).hexdigest()
    candidate_terminal_path.write_text(json.dumps(candidate_terminal), encoding="utf-8")

    import importlib
    paired_module = importlib.import_module("molgap.research_memory.paired")
    origin = json.loads((tmp_path / reference["terminal"]).read_text(encoding="utf-8"))["same_run_observation"]
    monkeypatch.setattr(paired_module, "validate_terminal_continuation",
        lambda _root, _terminal, **_kwargs: origin)
    close.reset_mock()
    with pytest.raises(ValueError, match="same-run arms have inconsistent observed platform jobs"):
        execute_terminal_descriptor(tmp_path, spec, TerminalDescriptor(spec, data))
    close.assert_not_called()


def test_canonical_roundtrip_and_detachment(case):
    spec, data = case
    descriptor = TerminalDescriptor(spec, data)
    canonical = descriptor.to_json()
    assert canonical == json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert TerminalDescriptor.from_json(spec, json.dumps(data, indent=4)) == descriptor
    assert TerminalDescriptor(spec, dict(reversed(list(data.items())))) == descriptor
    descriptor.to_dict()["arms"].clear()
    data["arms"].clear()
    assert descriptor.to_json() == canonical


def _arm(data, index=0):
    return data["arms"][index]


def _identity(data):
    return data["arms"][0]["observed"]["identity"]


def _observed(data):
    return data["arms"][0]["observed"]


def _put(target, key, value):
    target[key] = value


def _cost(data, **values):
    _observed(data)["costs"][0].update(values)


def _at(value, path):
    for field in path:
        value = value[field]
    return value


ESTIMATE = {"status": "estimated", "value": 1, "unit": "seconds", "reason": "Estimate basis"}
NESTED = [("identity",), ("identity", "family", "value"), ("identity", "platform", "run_reference"),
          ("terminal",), ("artifacts", "metrics"), ("progress", "step"), ("costs", 0), ()]
# Every row must be refused when the descriptor is built, before any file is read.
INVALID_DESCRIPTORS = {
    "extra top field": (lambda d: _put(d, "ready_for_desktop", True), "missing or unknown fields"),
    "extra arm hook": (lambda d: _put(_arm(d), "executor", "arbitrary.module:call"), "missing or unknown fields"),
    "callable field": (lambda d: _put(_arm(d), "callback", print), "missing or unknown fields"),
    **{f"extra observed {path}": (lambda d, path=path: _put(_at(_observed(d), path), "ready", True), "")
       for path in NESTED},
    **{f"missing observed {path}": (
        lambda d, path=path: _at(_observed(d), path).pop(next(iter(_at(_observed(d), path)))), "")
       for path in NESTED},
    **{f"wrong {name}": (lambda d, name=name: _put(d, name, "0" * 64 if name == "spec_identity" else "wrong"), "")
       for name in ("schema_version", "spec_identity", "experiment_id", "logical_run_id")},
    "arm missing": (lambda d: d["arms"].pop(), ""),
    "arm repeated": (lambda d: _put(d["arms"], 1, copy.deepcopy(_arm(d))), ""),
    "arm unknown": (lambda d: _put(_arm(d), "arm_id", "unknown"), ""),
    "arm digest": (lambda d: _put(_arm(d), "arm_identity", "0" * 64), ""),
    **{f"shared {name}": (lambda d, name=name: _put(_arm(d, 1), name, _arm(d)[name]), "duplicate")
       for name in ("trajectory_id", "trajectory", "terminal")},
    **{f"path {path!r}": (lambda d, path=path: _put(_arm(d), "trajectory", path), "") for path in (
        "../outside.json", "experiments/../outside.json", "experiments\\..\\outside.json",
        "/tmp/outside.json", "C:/outside.json", "C:outside.json", "//host/file.json",
        "https://example.com/file.json", "experiments/file.json:stream", "./local.json",
        "experiments//local.json", "experiments/NUL", "experiments/file. ", None)},
    **{f"escaping {name}": (lambda d, name=name: _put(_arm(d), name, "../outside.json"), "") for name in (
        "terminal", "trace", "trace_source", "canonical_trace_output", "recovery_spec")},
    **{f"locator {path}": (lambda d, path=path: _put(_observed(d)["artifacts"]["trace"], "locator", path), "")
       for path in ("../escape", "C:/escape", "https://host/file", "a\\b", "a/../b")},
    **{f"bound {name}": (lambda d, name=name: _put(_identity(d), name, "wrong"), "identity mismatch")
       for name in ("experiment_id", "logical_run_id", "arm_id", "spec_identity")},
    **{f"spec {name}": (lambda d, name=name: _put(_identity(d), name, fact("A" * 64)), "identity mismatch")
       for name in ("family", "recipe_identity", "data_identity", "split_identity", "feature_identity",
                    "target", "initialization_identity")},
    **{f"spec value {value!r}": (lambda d, value=value: _put(_identity(d), "target", fact(value)),
                                 "identity mismatch")
       for value in ("wrong", True, {"name": "gptrans_t", "version": "1"})},
    **{f"syntax {name} {value}": (lambda d, name=name, value=value: _put(_identity(d), name, fact(value)), "")
       for name, value in (("attempt_id", "../attempt"), ("source_commit", "ABCDEF"),
                           ("source_commit", "A" * 40), ("source_commit", "1" * 39),
                           ("source_package_sha256", "A" * 64), ("source_package_sha256", "1" * 63))},
    "platform name": (lambda d: _put(_identity(d)["platform"], "name", "ims"), "identity mismatch"),
    "swapped observations": (lambda d: (lambda a, b: (_put(_arm(d), "observed", b), _put(_arm(d, 1), "observed", a)))(
        _arm(d)["observed"], _arm(d, 1)["observed"]), "identity mismatch"),
    **{f"reason {value}": (lambda d, value=value: _put(_observed(d)["progress"], "step", value), "")
       for value in (fact(None, ""), fact(None, None), {"value": 1, "missing_reason": "Unknown"})},
    **{f"status {value!r}": (lambda d, value=value: _put(_observed(d)["terminal"], "status", fact(value)), "")
       for value in ("ready", "running", "unknown", True, 0)},
    **{f"missing artifact {name}": (
        lambda d, name=name, value=value: _put(_observed(d)["artifacts"]["metrics"], name, value), "")
       for name, value in (("status", "ready"), ("sha256", "a" * 64), ("missing_reason", None))},
    **{f"progress {name} {value!r}": (
        lambda d, name=name, value=value: _put(_observed(d)["progress"], name, fact(value)), "")
       for name, value in zip(("epoch", "step", "samples") * 2, (-1, True, 1.5, "2", float("nan"), float("inf")))},
    **{f"unknown cost {name}={value!r}": (lambda d, name=name, value=value: _cost(d, **{name: value}), "")
       for name, value in (("value", 0), ("value", False), ("reason", None), ("reason", ""), ("status", "unknown"))},
    **{f"{status} cost {value!r}": (lambda d, status=status, value=value: _cost(
        d, status=status, value=value, unit="s", reason=None if status == "measured" else "Basis"), "")
       for status in ("measured", "estimated") for value in (None, -1, True, "1", float("nan"), float("inf"))},
    "no costs": (lambda d: _observed(d)["costs"].clear(), ""),
    "repeated cost": (lambda d: _observed(d)["costs"].append(copy.deepcopy(_observed(d)["costs"][0])), ""),
    "cost without unit": (lambda d: _cost(d, **{**ESTIMATE, "unit": None}), ""),
    "estimate without basis": (lambda d: _cost(d, **{**ESTIMATE, "reason": None}), ""),
    **{f"evidence reasons {value!r}": (lambda d, value=value: _put(_observed(d), "missing_evidence", value), "")
       for value in (None, "missing", [None], [""], [{}])},
}


@pytest.mark.parametrize("name", INVALID_DESCRIPTORS)
def test_invalid_descriptor_is_refused(case, name):
    spec, data = case
    mutate, message = INVALID_DESCRIPTORS[name]
    TerminalDescriptor(spec, data)  # the unchanged descriptor is valid
    mutate(data)
    with pytest.raises(ValueError, match=message or None):
        TerminalDescriptor(spec, data)


@pytest.mark.parametrize("token", ["spec_identity", "arm_id", "epoch"])
def test_duplicate_json_fields_rejected(case, token):
    spec, data = case
    text, count = re.subn(f'"{token}": ', f'"{token}": null, "{token}": ', json.dumps(data), count=1)
    assert count == 1
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        TerminalDescriptor.from_json(spec, text)


def test_descriptor_cannot_be_reused_with_changed_spec(tmp_path, case):
    spec, data = case
    descriptor = TerminalDescriptor(spec, data)
    changed = spec.to_dict()
    changed["prospective"]["stop_rule"] = "A different stop rule"
    with pytest.raises(ValueError, match="spec identity"):
        translate_terminal_descriptor(tmp_path, ExperimentSpec(changed), descriptor)


@pytest.mark.parametrize("field", ["trajectory_id", "run_id", "action_id"])
def test_terminal_cross_links_rejected(tmp_path, case, field):
    path = tmp_path / case[1]["arms"][0]["terminal"]
    rewrite(path, lambda value: value.update({field: "wrong"}))
    with pytest.raises(ValueError, match="identity mismatch|not frozen"):
        translate(tmp_path, case)


def test_swapped_arm_files_rejected(tmp_path, case):
    arms = case[1]["arms"]
    arms[0]["terminal"], arms[1]["terminal"] = arms[1]["terminal"], arms[0]["terminal"]
    with pytest.raises(ValueError, match="identity mismatch"):
        translate(tmp_path, case)


def test_existing_trajectory_schema_is_enforced(tmp_path, case):
    rewrite(tmp_path / case[1]["arms"][0]["trajectory"], lambda value: value.pop("hypothesis"))
    with pytest.raises(ValueError):
        translate(tmp_path, case)


def test_symlink_escape_rejected(tmp_path, case):
    outside = tmp_path.parent / (tmp_path.name + "_outside.json")
    outside.write_text("{}", encoding="utf-8")
    link = tmp_path / "linked.json"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this host")
    case[1]["arms"][0]["trace_source"] = "linked.json"
    with pytest.raises(ValueError, match="escapes repository"):
        translate(tmp_path, case)


def test_finalization_directory_collision_rejected(tmp_path, case):
    arms = case[1]["arms"]
    path = arms[0]["trajectory"].replace("trajectory.json", "second_trajectory.json")
    (tmp_path / path).write_bytes((tmp_path / arms[1]["trajectory"]).read_bytes())
    arms[1]["trajectory"] = path
    with pytest.raises(ValueError, match="share an RML finalization directory"):
        translate(tmp_path, case)


@pytest.mark.parametrize("field", ["trajectory", "terminal", "trace", "trace_source", "recovery_spec"])
def test_explicit_missing_inputs_rejected(tmp_path, case, field):
    case[1]["arms"][0][field] = "experiments/missing.json"
    with pytest.raises(ValueError, match="missing descriptor input file"):
        translate(tmp_path, case)


def add_optional_files(tmp_path, case):
    arm = case[1]["arms"][0]
    folder = arm["terminal"].rsplit("/", 1)[0]
    arm.update(trace=folder + "/canonical_trace.json", trace_source=folder + "/raw_trace.json",
               canonical_trace_output=folder + "/recovered_trace.json", recovery_spec=folder + "/recovery.json")
    trace = canonicalize_trace({"trajectory_id": arm["trajectory_id"], "run_id": arm["run_id"]})
    recovery = {"metric_semantics": trace["metric_semantics"], "field_mapping": {"optimizer_step": "step"}}
    (tmp_path / arm["trace"]).write_text(json.dumps(trace), encoding="utf-8")
    (tmp_path / arm["recovery_spec"]).write_text(json.dumps(recovery), encoding="utf-8")
    return arm, recovery


def test_optional_paths_and_unknown_evidence_preserved(tmp_path, case):
    arm, recovery = add_optional_files(tmp_path, case)
    descriptor = TerminalDescriptor(case[0], case[1])
    result = translate_terminal_descriptor(tmp_path, case[0], descriptor)
    for field in ("trace", "trace_source", "canonical_trace_output"):
        assert result[0][field] == arm[field]
    assert result[0]["recovery_spec"] == recovery
    assert descriptor.to_dict()["arms"][0]["recovery_spec"] == arm["recovery_spec"]
    assert result[0]["recovery_spec"]["metric_semantics"]["ema_dev_metric"] is None
    assert "trajectory_id" not in result[0]["recovery_spec"]
    assert not (tmp_path / arm["canonical_trace_output"]).exists()


@pytest.mark.parametrize("field", ["trajectory_id", "run_id"])
def test_cross_arm_canonical_trace_rejected(tmp_path, case, field):
    arm, _ = add_optional_files(tmp_path, case)
    rewrite(tmp_path / arm["trace"], lambda value: value.update({field: "wrong"}))
    with pytest.raises(ValueError, match="trace identity mismatch"):
        translate(tmp_path, case)


@pytest.mark.parametrize("change", ["unknown", "identity", "mapping", "duplicate", "nan"])
def test_recovery_spec_is_strict(tmp_path, case, change):
    arm, recovery = add_optional_files(tmp_path, case)
    path = tmp_path / arm["recovery_spec"]
    if change == "unknown":
        recovery["parser"] = "arbitrary.module:call"
    elif change == "identity":
        recovery["run_id"] = "wrong"
    elif change == "mapping":
        recovery["field_mapping"]["unknown"] = "column"
    elif change == "nan":
        recovery["field_mapping"]["optimizer_step"] = float("nan")
    text = json.dumps(recovery)
    if change == "duplicate":
        text = text.replace('"field_mapping":', '"field_mapping": {}, "field_mapping":')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        translate(tmp_path, case)


def test_output_cannot_overwrite_input(tmp_path, case):
    arm = case[1]["arms"][0]
    arm["canonical_trace_output"] = arm["terminal"]
    with pytest.raises(ValueError, match="aliases an input"):
        translate(tmp_path, case)


def test_translation_never_executes_or_changes_files(tmp_path, case, monkeypatch):
    forbidden = Mock(side_effect=AssertionError("validation executed a mutating workflow"))
    for name in ("close_terminal_multi_arm", "close_terminal_arm", "resolve_trace_for_terminal_arm",
                 "finalize_rebuild_backtest", "recover_trace", "build_default_trace_manifest"):
        monkeypatch.setattr(terminal_wiring, name, forbidden)
    before = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    translate(tmp_path, case)
    after = {path.relative_to(tmp_path): path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert before == after
    forbidden.assert_not_called()


def test_execution_is_only_existing_multi_arm_call(tmp_path, case, monkeypatch):
    expected = translate(tmp_path, case)
    results = [{"pipeline_status": "EXISTING_API_RESULT"}]
    close = Mock(return_value=results)
    monkeypatch.setattr(terminal_wiring, "close_terminal_multi_arm", close)
    assert execute_terminal_descriptor(tmp_path, case[0], TerminalDescriptor(*case)) is results
    close.assert_called_once_with(tmp_path, expected)


def test_existing_retained_trace_guard_still_fails_closed(tmp_path, case):
    # Omitting the descriptor trace does not waive retained evidence obligations.
    raw = tmp_path / "experiments/descriptor_0/raw_trace.json"
    raw.unlink()
    descriptor = TerminalDescriptor(*case)
    translate_terminal_descriptor(tmp_path, case[0], descriptor)
    results = execute_terminal_descriptor(tmp_path, case[0], descriptor)
    assert len(results) == 2
    failed = {result["trajectory"]: result for result in results}
    trace_failure = failed["experiments/descriptor_0/trajectory.json"]
    assert trace_failure["pipeline_status"] == "FINALIZATION_FAILED"
    assert "FAIL CLOSED: declared retained trace file missing" in trace_failure["error"]
    assert not list(tmp_path.rglob("rml_finalized"))


@pytest.mark.parametrize("field,value", [("attempt_id", "other"), ("source_commit", "2" * 40)])
def test_observed_action_identity_mismatch(tmp_path, case, field, value):
    case[1]["arms"][0]["observed"]["identity"][field] = fact(value)
    with pytest.raises(ValueError, match="identity mismatch with frozen action"):
        translate(tmp_path, case)


def test_unknown_identity_and_terminal_remain_unknown(tmp_path, case):
    observed = case[1]["arms"][0]["observed"]
    for name in ("attempt_id", "family", "recipe_identity", "source_commit", "source_package_sha256",
                 "data_identity", "split_identity", "feature_identity", "target", "initialization_identity"):
        observed["identity"][name] = fact()
    descriptor = TerminalDescriptor(*case)
    assert descriptor.to_dict()["arms"][0]["observed"] == observed
    result = translate_terminal_descriptor(tmp_path, case[0], descriptor)
    assert set(result[0]) == {"arm_identifier", "trajectory", "terminal"}
    assert descriptor.to_dict()["arms"][0]["observed"]["terminal"]["status"]["value"] is None


@pytest.mark.parametrize("status", ["complete", "failed", "cancelled", "interrupted"])
def test_explicit_terminal_observations_preserved(case, status):
    observed = case[1]["arms"][0]["observed"]
    observed["terminal"] = {"status": fact(status), "exit_reason": fact("Observed scheduler exit")}
    assert TerminalDescriptor(*case).to_dict()["arms"][0]["observed"]["terminal"] == observed["terminal"]


def available_artifact(tmp_path, case, name):
    locator = "experiments/descriptor_0/observed_" + name + ".bin"
    content = b"synthetic artifact bytes"
    (tmp_path / locator).write_bytes(content)
    artifact = {"status": "available", "locator": locator,
                "sha256": hashlib.sha256(content).hexdigest(), "missing_reason": None}
    case[1]["arms"][0]["observed"]["artifacts"][name] = artifact
    return artifact


@pytest.mark.parametrize("name", ["metrics", "predictions", "checkpoint", "trace"])
def test_available_artifact_bytes_bound_read_only(tmp_path, case, name):
    artifact = available_artifact(tmp_path, case, name)
    before = (tmp_path / artifact["locator"]).read_bytes()
    translate(tmp_path, case)
    assert (tmp_path / artifact["locator"]).read_bytes() == before
    (tmp_path / artifact["locator"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA mismatch"):
        translate(tmp_path, case)


@pytest.mark.parametrize("change", ["missing_file", "uppercase", "short_sha", "null_sha", "reason", "null_locator"])
def test_invalid_available_artifact(tmp_path, case, change):
    artifact = available_artifact(tmp_path, case, "metrics")
    if change == "missing_file":
        (tmp_path / artifact["locator"]).unlink()
    elif change == "uppercase":
        artifact["sha256"] = "A" * 64
    elif change == "short_sha":
        artifact["sha256"] = "a" * 63
    elif change == "null_sha":
        artifact["sha256"] = None
    elif change == "reason":
        artifact["missing_reason"] = "Contradiction"
    else:
        artifact["locator"] = None
    with pytest.raises(ValueError):
        translate(tmp_path, case)


def test_explicit_missing_artifacts_not_required(tmp_path, case):
    artifact = case[1]["arms"][0]["observed"]["artifacts"]["checkpoint"]
    artifact["locator"] = "experiments/not_retained.pt"
    translate(tmp_path, case)
    assert not (tmp_path / artifact["locator"]).exists()


def test_output_cannot_overwrite_observed_artifact(tmp_path, case):
    artifact = available_artifact(tmp_path, case, "metrics")
    case[1]["arms"][0]["canonical_trace_output"] = artifact["locator"]
    with pytest.raises(ValueError, match="aliases an input"):
        translate(tmp_path, case)


@pytest.mark.parametrize("status", ["measured", "estimated", "measurement_missing"])
def test_native_cost_and_zero_progress_preserved(case, status):
    observed = case[1]["arms"][0]["observed"]
    observed["progress"]["step"] = fact(0)
    cost = {"metric": "device_time", "unit": "DCU-hours", "status": status,
            "value": None if status == "measurement_missing" else 0,
            "reason": None if status == "measured" else "Explicit measurement absence or estimate basis"}
    observed["costs"] = [cost]
    restored = TerminalDescriptor(*case).to_dict()["arms"][0]["observed"]
    assert restored["costs"] == [cost]
    assert restored["progress"]["step"] == fact(0)
    assert restored["progress"]["epoch"]["value"] is None


@pytest.mark.parametrize("status", ["available", "missing"])
def test_observed_artifact_symlink_escape_rejected(tmp_path, case, status):
    outside = tmp_path.parent / (tmp_path.name + "_artifact.bin")
    outside.write_bytes(b"outside")
    link = tmp_path / "linked_artifact.bin"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this host")
    case[1]["arms"][0]["observed"]["artifacts"]["metrics"] = {
        "status": status, "locator": "linked_artifact.bin",
        "sha256": hashlib.sha256(b"outside").hexdigest() if status == "available" else None,
        "missing_reason": None if status == "available" else "Not retained",
    }
    with pytest.raises(ValueError, match="escapes repository"):
        translate(tmp_path, case)


def test_complete_does_not_supply_unknown_exit_or_progress(tmp_path, case):
    observed = case[1]["arms"][0]["observed"]
    observed["terminal"]["status"] = fact("complete")
    descriptor = TerminalDescriptor(*case)
    translate_terminal_descriptor(tmp_path, case[0], descriptor)
    restored = descriptor.to_dict()["arms"][0]["observed"]
    assert restored == observed
    assert restored["terminal"]["exit_reason"]["value"] is None
    assert restored["progress"]["step"]["value"] is None
    assert restored["costs"][0]["status"] == "measurement_missing"
