"""Editable references freeze through old identities; no real authority or API."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from molgap.experiment_input import freeze_experiment_input, locate_run
from molgap.experiment_spec import ExperimentSpec
from test_experiment_spec import payload


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


@pytest.fixture
def editable(tmp_path,payload):
    import sys
    repo=tmp_path/"checkout";repo.mkdir()
    write(repo/"spec.json",payload)
    write(repo/"workflow.json",{"spec_identity":ExperimentSpec(payload).identity,
        "source_files":["src/molgap/old_model.py","recipes/frozen.json"]})
    write(repo/"authority.json",{"fixture_only":True})
    profile=tmp_path/"machine.json"
    write(profile,{"format":"molgap-machine-paths-v1","python":sys.executable,
        **{name:str(tmp_path/name) for name in ("data_root","artifact_root","scratch_root")}})
    value={"format":"molgap-experiment-input-v1","spec_ref":"spec.json","workflow_ref":"workflow.json",
        "machine_profile":str(profile),"authority_ref":"authority.json",
        "monitor_paths":["experiments/question/STATUS.md"],"attempt_id":"v1"}
    path=repo/"experiment.json";write(path,value)
    return SimpleNamespace(repo=repo,path=path,value=value,payload=payload)


def test_normal_json_freeze_is_canonical_idempotent_and_outside_worktree(editable):
    a=freeze_experiment_input(editable.path,editable.repo)
    b=freeze_experiment_input(editable.path,editable.repo)
    assert a==b and not a["submitted"] and a["scientific_acceptance"]=="NOT_EVALUATED"
    frozen=Path(a["run_directory"])/"inputs"
    assert not frozen.is_relative_to(editable.repo)
    assert (frozen/"experiment_spec.json").read_bytes()==ExperimentSpec(editable.payload).to_json().encode()
    plan=json.loads((frozen/"workflow_plan.json").read_bytes())
    assert "source_files" not in plan and plan["source_profile"]=="runtime-v1"
    assert plan["source_records"]==["authority.json","recipes/frozen.json"]
    assert not (editable.repo/"research_memory").exists()


def test_locate_run_reuses_frozen_ids_without_fabricating_receipt_or_predictions(editable):
    frozen=freeze_experiment_input(editable.path,editable.repo)
    run=Path(frozen["run_directory"])
    before={str(p):p.read_bytes() for p in run.rglob("*") if p.is_file()}
    report=locate_run(editable.value["machine_profile"],editable.repo,"synthetic-run","v1")
    assert report["status"]=="RUN_LOCATED_ONLY" and report["receipt"] is None
    assert report["package_identity"] is None and not report["network_accessed"]
    assert report["files"]["operations/launch_receipt.json"] is None
    assert report["files"]["inputs/experiment_spec.json"]["sha256"]
    assert before=={str(p):p.read_bytes() for p in run.rglob("*") if p.is_file()}
    with pytest.raises(FileNotFoundError):
        locate_run(editable.value["machine_profile"],editable.repo,"missing-run","v1")
    with pytest.raises(ValueError):
        locate_run(editable.value["machine_profile"],editable.repo,"../outside","v1")


@pytest.mark.parametrize("fault",["input_identity","format","authority_ref","monitor_paths","source_commit"])
def test_locate_run_rejects_damaged_original_binding(editable,fault):
    frozen=freeze_experiment_input(editable.path,editable.repo)
    path=Path(frozen["run_directory"])/"inputs/input_binding.json"
    binding=json.loads(path.read_bytes())
    binding[fault] = {"input_identity":"not-a-digest","format":"unknown",
        "authority_ref":"../escape.json","monitor_paths":["../escape.md"],
        "source_commit":"not-a-commit"}[fault]
    write(path,binding)
    with pytest.raises(ValueError):
        locate_run(editable.value["machine_profile"],editable.repo,"synthetic-run","v1")


@pytest.mark.parametrize("change",["unknown","duplicate","nonfinite","authority","workflow","monitor","ambiguous"])
def test_input_errors_fail_before_publication(editable,change):
    value=editable.value
    if change=="unknown":value["user_authorized"]=True
    elif change=="authority":value["authority_ref"]="missing.json"
    elif change=="monitor":value["monitor_paths"]=[{},"../outside"]
    elif change in {"workflow","ambiguous"}:
        plan=json.loads((editable.repo/"workflow.json").read_text())
        if change=="workflow":plan["spec_identity"]="0"*64
        else:plan["source_profile"]="runtime-v1"
        write(editable.repo/"workflow.json",plan)
    write(editable.path,value)
    if change=="duplicate":editable.path.write_text('{"format":1,"format":2}')
    if change=="nonfinite":editable.path.write_text('{"format":NaN}')
    with pytest.raises((ValueError,TypeError)):
        freeze_experiment_input(editable.path,editable.repo)
    assert not (editable.repo.parent/"artifact_root").exists()


def test_changed_reference_cannot_overwrite_frozen_run(editable):
    freeze_experiment_input(editable.path,editable.repo)
    editable.payload["prospective"]["hypothesis"]="A different hypothesis"
    write(editable.repo/"spec.json",editable.payload)
    plan=json.loads((editable.repo/"workflow.json").read_text())
    plan["spec_identity"]=ExperimentSpec(editable.payload).identity;write(editable.repo/"workflow.json",plan)
    with pytest.raises(ValueError,match="[Ii]mmutable|overwrite|[Cc]onflict"):
        freeze_experiment_input(editable.path,editable.repo)
