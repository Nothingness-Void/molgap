"""Executable capabilities follow the one active catalog, not old snapshots."""
from dataclasses import replace
import pytest

from molgap import experiment_execution as execution
from molgap import experiment_spec
from molgap.experiment_catalog import ADDONS,FAMILIES


def test_shared_recipe_owners_follow_catalog_metadata_and_reject_ambiguous_versions(monkeypatch):
    adapter = experiment_spec.TRAINING_ADAPTERS[("gptrans_t", "2")]
    changed = replace(adapter, family=("gptrans_t", "4"), artifact_adapter="fixture-session")
    monkeypatch.setattr(experiment_spec, "TRAINING_ADAPTERS", {changed.family: changed})
    projected = execution.shared_training_adapters()
    assert projected["gptrans_t"] is changed
    with pytest.raises(TypeError):
        projected["other"] = changed
    monkeypatch.setattr(experiment_spec, "TRAINING_ADAPTERS",
                        {changed.family: changed, adapter.family: adapter})
    with pytest.raises(ValueError, match="Ambiguous"):
        execution.shared_training_adapters()


def test_shared_recipe_projection_excludes_factory_and_historical_owners():
    projected = execution.shared_training_adapters()
    assert {name: adapter.family for name, adapter in projected.items()} == {
        "gptrans_t": ("gptrans_t", "2")}

def test_execution_projection_tracks_the_current_catalog_not_a_historical_capability_lock():
    assert set(experiment_spec.TRAINING_ADAPTERS)=={key for key,c in FAMILIES.items() if c.execution is not None}
    for key,adapter in experiment_spec.TRAINING_ADAPTERS.items():
        entry=FAMILIES[key].execution
        assert adapter.module==entry.module and adapter.artifact_adapter==entry.artifact_adapter
        expected={(name,version,mode) for (name,version),c in ADDONS.items()
                  for family_version,mode in c.execution_modes
                  if c.family==key[0] and family_version==key[1]}
        assert {(a.name,a.version,a.mode) for a in adapter.addons}==expected


def test_ordinary_addon_execution_is_derived_from_its_one_catalog_entry(monkeypatch):
    original=ADDONS[("gptrans_readout_scale","1")]
    contract=replace(original,exclusive_group="independent-fixture")
    monkeypatch.setattr(experiment_spec,"ADDONS",{**ADDONS,("new_fixture_scale","1"):contract})
    derived=experiment_spec._catalog_training_adapters()[("gptrans_t","2")]
    addon=derived.addon("new_fixture_scale")
    assert addon.apply_hook==contract.apply_hook and addon.mode=="composed"
    assert len(derived.addons)==len(experiment_spec.TRAINING_ADAPTERS[("gptrans_t","2")].addons)+1


def test_legacy_declaration_only_families_are_not_implicitly_promoted():
    execution.validate_training_registry()
    assert ("gptrans_t", "2") in experiment_spec.TRAINING_ADAPTERS
    assert ("gptrans_t", "1") not in experiment_spec.TRAINING_ADAPTERS
    assert ("neural_atom_k1", "3") not in experiment_spec.TRAINING_ADAPTERS
    assert ("neural_atom_k1", "1") not in experiment_spec.TRAINING_ADAPTERS
    assert ("edge_state_gps", "1") not in experiment_spec.TRAINING_ADAPTERS


def test_catalog_cli_marks_compiler_runnable_entries_from_the_same_registry(capsys):
    import json
    from molgap import experiment_cli as cli
    assert cli.main(["catalog"]) == 0
    value = json.loads(capsys.readouterr().out)
    addons = {a["name"]: a for a in value["addons"]}
    families = {(f["name"], f["version"]): f for f in value["families"]}
    assert "k1_pair_value" not in addons
    compiler = {a.family: {(x.name, x.version) for x in a.addons} for a in execution.shared_training_adapters().values()}
    assert {k for k, f in families.items() if f["runnable_via_compiler"]} == set(compiler)
    assert {(a["name"], a["version"]) for a in value["addons"] if a["runnable_via_compiler"]} == set().union(*compiler.values())
    assert cli.main(["catalog", "--compact"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == len(FAMILIES) + len(ADDONS)
    assert any(line.startswith("addon gptrans_readout_scale/1 (gptrans_t) runnable=true |") for line in lines)
    purpose = {line.split()[1]: line.rsplit(" | ", 1)[1] for line in lines if line.startswith("addon ")}
    # Purpose comes from catalog data; a shared trainer docstring is never presented as an addon's purpose.
    assert purpose["gptrans_node_scale/1"].startswith("slot-node; slot pre_message; modes 2:composed")
    assert purpose["gptrans_readout_scale/1"] != purpose["gptrans_node_scale/1"]


def test_desktop_replication_seed_and_addon_policy_survive_catalog_projection():
    assert FAMILIES[("gptrans_t", "2")].allow_any_seed
    entry = experiment_spec.TRAINING_ADAPTERS[("gptrans_t", "2")].addon("gptrans_degree_bond_local")
    assert entry.mode == "degree_bond_local_ema999"
    assert entry.policy_hook == "molgap.gptrans_bond_local:policy"
    for historical in ("k1_fused_layout", "k1_initialized_layout"):
        assert (historical, "1") not in ADDONS
