"""Synthetic declaration tests; no protected data or model imports."""
import copy
import json

import pytest

from molgap.experiment_spec import (
    ExperimentSpec, FAMILIES, SCHEMA_VERSION, TERMINAL_PROTOCOL,
)


def ref(name):
    return {"name": name, "version": "1", "sha256": "a" * 64}


def addon(name):
    return {"name": name, "version": "1", "config": {}, "source_sha256": "b" * 64}


def test_seed43_is_bounded_to_explicit_k1_screen_replication(payload):
    value = copy.deepcopy(payload)
    candidate = value["arms"][1]
    contract = FAMILIES[("neural_atom_k1", "2")]
    candidate["family"]["version"] = "2"
    candidate["data"]["roles"] = [dict(candidate["data"]["roles"][0], role=role)
                                   for role in contract.roles]
    candidate["training"]["recipe"] = ref(contract.recipe)
    candidate["training"]["transform"] = ref(contract.transform)
    candidate["training"]["sampler"] = ref("seed43-python-epoch-shuffle-v4")
    candidate["initialization"]["seed"] = 43
    assert ExperimentSpec(value).to_dict()["arms"][1]["initialization"]["seed"] == 43
    candidate["training"]["sampler"] = ref(contract.sampler)
    with pytest.raises(ValueError):
        ExperimentSpec(value)
    candidate["training"]["sampler"] = ref("seed43-python-epoch-shuffle-v4")
    candidate["initialization"]["seed"] = 44
    with pytest.raises(ValueError, match="seed 42"):
        ExperimentSpec(value)
    value = copy.deepcopy(payload)
    value["arms"][0]["initialization"]["seed"] = 43
    with pytest.raises(ValueError, match="seed 42"):
        ExperimentSpec(value)


def arm(family="gptrans_t", version="2", arm_id=None):
    contract = FAMILIES[(family, version)]
    return {
        "arm_id": arm_id or family, "scientific_role": "reference",
        "family": {"name": family, "version": version}, "base": ref("synthetic-base"),
        "initialization": {"kind": "frozen_state", "seed": 42, "state_sha256": "c" * 64},
        "data": {
            "dataset": ref("pcqm4mv2"), "split": ref("synthetic-split"),
            "roles": [
                {"role": role, "membership_sha256": "d" * 64,
                 "row_order_sha256": "e" * 64, "usage_sha256": "f" * 64}
                for role in contract.roles
            ],
            "feature_schema": contract.feature_schema, "feature_sha256": "a" * 64,
            "target": "pcqm4mv2-gap-eV-direct",
        },
        "training": {
            "recipe": ref(contract.recipe), "overrides": {},
            "objective": ref("normalized-gap-l1"), "sampler": ref(contract.sampler),
            "transform": ref(contract.transform),
        },
        "addons": [], "addon_semantics": "baseline",
    }


@pytest.fixture
def payload():
    return {
        "schema_version": SCHEMA_VERSION, "experiment_id": "synthetic-question",
        "logical_run_id": "synthetic-run", "arms": [arm("gptrans_t", "2", "gptrans_t"), arm("gptrans_t", "2", "gptrans_b")],
        "platform": {
            "name": "local", "accelerator": "synthetic-device", "device_count": 1,
            "cpu_cores": 4, "memory_gib": 32, "atomic_checkpoints": True,
            "retrievable_chunks": True,
        },
        "prospective": {
            "trajectory_id": "synthetic-trajectory", "hypothesis": "A declared question",
            "cheapest_falsifier": "A synthetic diagnostic", "stop_rule": "Stop at budget",
            "budget_sha256": "a" * 64,
        },
        "evidence": {"policy": ref("molgap-v5"), "required_artifacts": [
            "v5_evidence", "costs", "roles", "trace_manifest", "terminal_artifact",
        ]},
        "terminal_protocol": TERMINAL_PROTOCOL,
    }


def test_canonical_round_trip_and_detachment(payload):
    spec = ExperimentSpec(payload)
    assert ExperimentSpec.from_json(spec.to_json()) == spec
    assert ExperimentSpec(dict(reversed(list(payload.items())))).identity == spec.identity
    assert spec.family_contract("neural_atom_k1").source_module == "molgap.qm9_neural_atom"
    payload["logical_run_id"] = "changed"
    exported = spec.to_dict()
    exported["arms"].clear()
    assert spec.to_dict()["logical_run_id"] == "synthetic-run"
    assert len(spec.to_dict()["arms"]) == 2


@pytest.mark.parametrize("device_count", [1, 2, 4])
def test_positive_device_count_declaration_accepted(payload, device_count):
    """Schema acceptance for two synthetic arms, not real device execution."""
    payload["platform"]["device_count"] = device_count
    spec = ExperimentSpec(payload)
    exported = ExperimentSpec.from_json(spec.to_json()).to_dict()
    assert exported["platform"]["device_count"] == device_count
    assert len(exported["arms"]) == 2


@pytest.mark.parametrize("device_count", [0, -1, 1.0, 2.5, "2", True, False, None, [], {}])
def test_invalid_device_count_declaration_rejected(payload, device_count):
    payload["platform"]["device_count"] = device_count
    with pytest.raises(ValueError, match=r"platform\.device_count: expected integer >= 1"):
        ExperimentSpec(payload)


@pytest.mark.parametrize("location", [
    (), ("arms", 0), ("arms", 0, "family"), ("arms", 0, "base"),
    ("arms", 0, "initialization"), ("arms", 0, "data"),
    ("arms", 0, "data", "roles", 0), ("arms", 0, "training"),
    ("arms", 0, "training", "recipe"), ("platform",), ("prospective",), ("evidence",),
])
@pytest.mark.parametrize("field", ["unexpected", "replay_ready", "ready_for_desktop"])
def test_unknown_fields_and_authority_rejected(payload, location, field):
    target = payload
    for key in location:
        target = target[key]
    target[field] = True
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


@pytest.mark.parametrize("field,value", [("name", "unknown"), ("version", "99")])
def test_unknown_family(payload, field, value):
    payload["arms"][0]["family"][field] = value
    with pytest.raises(ValueError, match="Unknown family"):
        ExperimentSpec(payload)


@pytest.mark.parametrize("extensions", [
    [addon("unknown")], [dict(addon("pair_prenorm"), version="99")],
    [addon("pair_prenorm"), addon("centered_logits")],
    [addon("pair_prenorm"), addon("pair_prenorm")],
])
def test_unknown_or_incompatible_addons(payload, extensions):
    payload["arms"][0].update(addons=extensions, addon_semantics="ordered")
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


def test_addon_family_and_config(payload):
    payload["arms"][1].update(addons=[addon("pair_prenorm")], addon_semantics="ordered")
    with pytest.raises(ValueError, match="Incompatible"):
        ExperimentSpec(payload)
    payload["arms"].pop()
    payload["arms"][0].update(addons=[addon("pair_prenorm")], addon_semantics="ordered")
    ExperimentSpec(payload)
    payload["arms"][0]["addons"][0]["config"]["replay_ready"] = True
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


@pytest.mark.parametrize("role", ["official_validation", "test_dev", "test_challenge", "unknown"])
def test_invalid_role(payload, role):
    payload["arms"][0]["data"]["roles"][0]["role"] = role
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


def test_empty_addon_has_explicit_baseline_semantics(payload):
    spec = ExperimentSpec.from_json(ExperimentSpec(payload).to_json())
    assert spec.to_dict()["arms"][0]["addons"] == []
    assert spec.to_dict()["arms"][0]["addon_semantics"] == "baseline"
    payload["arms"][0]["addon_semantics"] = "ordered"
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


@pytest.mark.parametrize("path,value", [
    (("logical_run_id",), "different-run"),
    (("arms", 0, "base", "sha256"), "b" * 64),
    (("arms", 0, "initialization", "state_sha256"), "b" * 64),
    (("arms", 0, "data", "split", "sha256"), "b" * 64),
    (("arms", 0, "training", "recipe", "sha256"), "b" * 64),
    (("arms", 0, "training", "objective", "sha256"), "b" * 64),
    (("arms", 0, "training", "sampler", "sha256"), "b" * 64),
    (("arms", 0, "training", "transform", "sha256"), "b" * 64),
    (("platform", "memory_gib"), 64),
    (("platform", "device_count"), 2),
    (("prospective", "stop_rule"), "Different stop rule"),
])
def test_meaningful_changes_change_identity(payload, path, value):
    original = ExperimentSpec(payload).identity
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert ExperimentSpec(payload).identity != original


def test_arm_order_and_addon_identity(payload):
    original = ExperimentSpec(payload).identity
    payload["arms"].reverse()
    assert ExperimentSpec(payload).identity != original
    payload["arms"].reverse()
    payload["arms"][0].update(addons=[addon("pair_prenorm")], addon_semantics="ordered")
    extended = ExperimentSpec(payload).identity
    assert extended != original
    payload["arms"][0]["addons"][0]["name"] = "centered_logits"
    assert ExperimentSpec(payload).identity != extended


@pytest.mark.parametrize("override", ["seed", "learning_rate", "epochs", "replay_ready"])
def test_no_unapproved_overrides(payload, override):
    payload["arms"][0]["training"]["overrides"][override] = 1
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


@pytest.mark.parametrize("mutation", [
    lambda p: p["arms"][0]["initialization"].update(seed=43),
    lambda p: p["arms"][0]["initialization"].update(seed=True),
    lambda p: p["platform"].update(device_count=True),
    lambda p: p["platform"].update(atomic_checkpoints=False),
    lambda p: p["arms"].append(copy.deepcopy(p["arms"][0])),
    lambda p: p["arms"][0]["data"]["roles"].pop(),
    lambda p: p["evidence"]["required_artifacts"].pop(),
    lambda p: p.update(schema_version="unknown"),
    lambda p: p.update(terminal_protocol="unknown"),
    lambda p: p["arms"][0]["training"]["objective"].update(name="unknown"),
    lambda p: p["arms"][0]["base"].update(sha256="not-a-digest"),
])
def test_malformed_contracts(payload, mutation):
    mutation(payload)
    with pytest.raises(ValueError):
        ExperimentSpec(payload)


def test_duplicate_json_keys_fail_closed(payload):
    text = json.dumps(payload)
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        ExperimentSpec.from_json('{"experiment_id":"hidden",' + text[1:])


def test_k1_addon_roundtrip_and_identity(payload):
    baseline = ExperimentSpec(payload)
    candidate = copy.deepcopy(payload["arms"][1])
    candidate.update(
        arm_id="k1-candidate", scientific_role="candidate",
        addons=[addon("k1_pair_value")], addon_semantics="ordered",
    )
    payload["arms"].append(candidate)
    spec = ExperimentSpec(payload)
    assert spec.identity != baseline.identity
    assert ExperimentSpec.from_json(spec.to_json()) == spec
    assert spec.to_dict()["arms"][1]["addons"] == []
    assert spec.to_dict()["arms"][2]["addons"] == [addon("k1_pair_value")]
    candidate["addons"][0]["source_sha256"] = "c" * 64
    assert ExperimentSpec(payload).identity != spec.identity


@pytest.mark.parametrize("family,names", [
    ("gptrans_t", ["k1_pair_value"]),
    ("neural_atom_k1", ["pair_prenorm"]),
    ("neural_atom_k1", ["centered_logits"]),
    ("neural_atom_k1", ["k1_pair_value", "k1_pair_value"]),
    ("neural_atom_k1", ["k1_pair_value", "pair_prenorm"]),
])
def test_k1_addon_family_exclusivity(payload, family, names):
    selected = arm(family)
    selected.update(addons=[addon(name) for name in names], addon_semantics="ordered")
    payload["arms"] = [selected]
    with pytest.raises(ValueError, match="Incompatible"):
        ExperimentSpec(payload)


@pytest.mark.parametrize("config", [{"width": 32}, {"replay_ready": True}, [], None, ""])
def test_k1_addon_requires_empty_object_config(payload, config):
    extension = addon("k1_pair_value")
    extension["config"] = config
    payload["arms"][1].update(addons=[extension], addon_semantics="ordered")
    with pytest.raises(ValueError, match="addon.config"):
        ExperimentSpec(payload)
