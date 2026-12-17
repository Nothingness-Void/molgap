"""Editable references freeze through old identities; no real authority or API."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

@pytest.fixture
def platform_entry():
    path=Path(__file__).resolve().parents[1]/"submit_workflow.py"
    spec=importlib.util.spec_from_file_location("reform_platform_entry",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_new_platform_entry_has_no_post_without_execute(platform_entry,monkeypatch,capsys):
    prep=Mock(return_value={"status":"PREPARED_FOR_PLATFORM","submitted":False,
        "package_identity":"a"*64,"full_owner_detail":{"retained":True}})
    backend=Mock(side_effect=AssertionError("no POST or SDK on preparation"))
    monkeypatch.setattr("molgap.experiment_input.prepare_experiment_input",prep)
    monkeypatch.setattr(platform_entry,"submit_prepared_workflow",backend)
    assert platform_entry.main(["--experiment","experiment.json"])==0
    compact=json.loads(capsys.readouterr().out)
    assert not compact["submitted"] and compact["package_identity"]=="a"*64
    assert "full_owner_detail" not in compact
    assert platform_entry.main(["--experiment","experiment.json","--verbose"])==0
    assert json.loads(capsys.readouterr().out)==prep.return_value
    backend.assert_not_called();assert prep.call_count==2
    blocker={"check":"family_recipes","error_type":"ValueError",
             "message":"Family validator was imported from another checkout"}
    prep.return_value={"status":"BLOCKED","stage":"workflow_readiness","blockers":[blocker],
                       "prepared":"uncreated-preparation","submitted":False}
    assert platform_entry.main(["--experiment","experiment.json"])==1
    blocked=json.loads(capsys.readouterr().out)
    assert blocked["blockers"]==[blocker]
    assert "report" not in blocked
    backend.assert_not_called()


def test_execute_requires_credentials_before_any_preparation(platform_entry,monkeypatch):
    prep=Mock(side_effect=AssertionError("preparation without credentials"))
    monkeypatch.setattr("molgap.experiment_input.prepare_experiment_input",prep)
    assert platform_entry.main(["--experiment","experiment.json","--execute"])==2
    prep.assert_not_called()


def test_execute_delegates_exact_frozen_bindings_to_original_journal(platform_entry,monkeypatch):
    from molgap.experiment_package import _PackageVerification
    verification = _PackageVerification()
    monkeypatch.setattr("molgap.experiment_package._PackageVerification", lambda: verification)
    values={"status":"PREPARED_FOR_PLATFORM","prepared":"prepared","operations":"operations",
        "authority_ref":"authority.json","monitor_paths":["STATUS.md"]}
    prepare=Mock(return_value=values)
    monkeypatch.setattr("molgap.experiment_input.prepare_experiment_input",prepare)
    backend=Mock(return_value={"status":"SUBMISSION_BOUND"})
    monkeypatch.setattr(platform_entry,"submit_prepared_workflow",backend)
    assert platform_entry.main(["--experiment","experiment.json","--credentials","private.json","--execute"])==0
    prepare.assert_called_once_with(Path("experiment.json"),Path.cwd(),_verification=verification)
    backend.assert_called_once_with(Path("prepared"),Path("private.json"),Path("operations"),
        authority_ref="authority.json",monitor_paths=["STATUS.md"],execute=True,
        recovery_authority=None,recovery_authority_sha256=None,source_version=1,kernel_version=1,
        _verification=verification)


def test_local_missing_initialization_is_actionable_and_exception_secrets_are_not_echoed(platform_entry,monkeypatch,capsys):
    monkeypatch.setattr("molgap.experiment_input.prepare_experiment_input",Mock(side_effect=ValueError("Missing frozen initialization file")))
    assert platform_entry.main(["--experiment","fixture.json"])==2
    value=json.loads(capsys.readouterr().out)
    assert value["stage"]=="local_preparation" and value["field"]=="arms.initial_state"
    assert "missing" in value["reason"]
    monkeypatch.setattr("molgap.experiment_input.prepare_experiment_input",Mock(side_effect=ValueError("Bearer untrusted-secret-token")))
    platform_entry.main(["--experiment","fixture.json"])
    assert "untrusted-secret-token" not in capsys.readouterr().out
