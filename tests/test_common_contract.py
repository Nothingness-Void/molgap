"""Portable common-contract regressions; synthetic CPU/files only."""
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace

import pytest

from molgap.common import paths, spec as common_spec
from molgap import experiment_spec
from test_experiment_spec import payload
from test_research_memory_plan_batch import _item, planning_root, plan_module


def test_compatibility_spec_remains_frozen_and_wire_only(payload, monkeypatch):
    value = experiment_spec.ExperimentSpec(payload)
    assert set(vars(value)) == {"_canonical_json"}
    for name, replacement in (("_canonical_json", "{}"), ("extra", "mutable")):
        with pytest.raises(FrozenInstanceError):
            setattr(value, name, replacement)
    monkeypatch.setattr(experiment_spec, "FAMILIES", {})
    with pytest.raises(KeyError):
        value.family_contract("gptrans_b")
    with pytest.raises(ValueError, match="Unknown family"):
        experiment_spec.ExperimentSpec(payload)


def test_common_parser_takes_explicit_catalog_without_registering_it(payload):
    declaration = deepcopy(payload)
    arm = declaration["arms"][1]
    arm["family"]["name"] = "portable_k1"
    families = dict(experiment_spec.FAMILIES)
    families[("portable_k1", "2")] = replace(
        families[("gptrans_t", "2")], name="portable_k1")
    before = deepcopy(declaration)
    value = common_spec.ExperimentSpec(
        declaration, families=families, addons=experiment_spec.ADDONS)
    assert declaration == before
    families.clear()
    assert value.family_contract("gptrans_b").name == "portable_k1"
    with pytest.raises(ValueError, match="Unknown family"):
        experiment_spec.ExperimentSpec(declaration)


def test_spec_publication_is_atomic_idempotent_and_never_overwrites(payload, tmp_path):
    value = experiment_spec.ExperimentSpec(payload)
    target = tmp_path / "spec.json"
    value.write(target)
    value.write(target)
    assert target.read_bytes() == value.to_json().encode("utf-8")
    changed = deepcopy(payload)
    changed["logical_run_id"] = "another-run"
    with pytest.raises(ValueError, match="conflict"):
        experiment_spec.ExperimentSpec(changed).write(target)
    assert target.read_bytes() == value.to_json().encode("utf-8")


@pytest.mark.parametrize("value", [
    "", " ../x", "../x", "/x", "x//y", "x/./y", "x/../y", "C:/x",
    "x\\y", "x/CON", "x/file.", "x/file ", "x/key:stream", "x/?", None, True,
])
def test_common_path_validation_rejects_nonportable_spellings(value):
    with pytest.raises(ValueError):
        paths.validate_relative_path(value)


def test_common_path_validation_accepts_portable_repository_path():
    assert paths.validate_relative_path("experiments/example/trace.json") is None


@pytest.mark.parametrize("owner", ["desktop", "server"])
def test_single_plan_validation_has_explicit_owner_and_no_publication(planning_root, owner):
    root, _ = planning_root
    item = _item("a")
    item["spec"]["trajectory"]["owner"] = owner
    def tree():  # Git byte-preservation qualification may add an empty-tree object to .git.
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*")
                if p.is_file() and ".git" not in p.relative_to(root).parts}
    before = tree()
    result = plan_module.plan(root, item["spec"], item["output"], validate_only=True)
    assert result["status"] == "VALIDATED"
    assert before == tree()
    assert not (root / "research_memory/.staging").exists()


@pytest.mark.parametrize("owner", [None, "historical", "auto"])
def test_single_plan_never_infers_owner(planning_root, owner):
    root, _ = planning_root
    item = _item("a")
    if owner is None:
        item["spec"]["trajectory"].pop("owner")
    else:
        item["spec"]["trajectory"]["owner"] = owner
    with pytest.raises(plan_module.PlanBatchError, match="explicit desktop/server owner"):
        plan_module.plan(root, item["spec"], item["output"], validate_only=True)
    assert not (root / "experiments/arm-a").exists()


def test_invalid_validation_batch_retains_error_index_and_publishes_nothing(planning_root):
    root, _ = planning_root
    second = _item("b")
    second["spec"]["costs"][0]["measurement"]["device_hours"] = {
        "value": 1.0, "status": "measured"}
    with pytest.raises(plan_module.PlanBatchError) as caught:
        plan_module.plan_many(root, [_item("a"), second], validate_only=True)
    assert caught.value.failed_index == 1
    assert caught.value.completed_results == ()
    assert not (root / "experiments/arm-a").exists()
    assert not (root / "experiments/arm-b").exists()


def test_explicit_complete_clip_sequence_preserves_default_update():
    import torch
    from molgap.family_training_core import optimizer_update
    reference = torch.nn.Linear(2, 1)
    candidate = deepcopy(reference)
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.1)
                  for model in (reference, candidate)]
    for model, optimizer, parameters in (
        (reference, optimizers[0], None),
        (candidate, optimizers[1], tuple(candidate.parameters())),
    ):
        optimizer_update(model, optimizer, lambda: (model(torch.ones(2, 2)).sum(), None),
                         clip_norm=0.5, check_finite=True, clip_parameters=parameters)
    assert all(torch.equal(a, b) for a, b in zip(reference.parameters(), candidate.parameters()))
