"""Executable capabilities follow the one active catalog, not old snapshots."""
from dataclasses import replace

from molgap import experiment_spec
from molgap.experiment_catalog import ADDONS, FAMILIES


def test_execution_registry_is_derived_from_the_catalog(monkeypatch):
    assert set(experiment_spec.TRAINING_ADAPTERS) == {key for key, c in FAMILIES.items() if c.execution is not None}
    for key, adapter in experiment_spec.TRAINING_ADAPTERS.items():
        assert adapter.module == FAMILIES[key].execution.module
        expected = {(name, version, mode) for (name, version), c in ADDONS.items()
                    for family_version, mode in c.execution_modes if c.family == key[0] and family_version == key[1]}
        assert {(a.name, a.version, a.mode) for a in adapter.addons} == expected
    contract = replace(ADDONS[("demol_cin_droppath", "1")], exclusive_group="independent-fixture")
    monkeypatch.setattr(experiment_spec, "ADDONS", {**ADDONS, ("new_fixture", "1"): contract})
    assert len(experiment_spec.catalog_addons(("gptrans_t", "2"))) == len(
        experiment_spec.TRAINING_ADAPTERS[("gptrans_t", "2")].addons) + 1
