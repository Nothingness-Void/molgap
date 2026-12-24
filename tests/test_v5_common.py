from __future__ import annotations

import importlib
from pathlib import Path
import sys

import pytest

from molgap.v5_common import (
    OUTCOME_FIELDS,
    V5_CONTRACT_ID,
    V5_EVIDENCE_FORMAT,
    validate_v5_evidence_envelope,
)


def _envelope(pointer: str) -> dict:
    return {
        "format": V5_EVIDENCE_FORMAT,
        "contract": V5_CONTRACT_ID,
        "evidence_id": "evidence-common-test",
        "track": "C",
        "scope": "unit-test",
        "legacy_contract": "fixture-v1",
        "outcome": {field: "not_evaluated" for field in OUTCOME_FIELDS},
        "authority": {"pointers": [pointer]},
        "role_use": {
            "official_validation": "untouched",
            "test_dev": "untouched",
            "test_challenge": "untouched",
        },
        "artifacts": [
            {
                "name": "fixture",
                "locator": "external://fixture",
                "availability": "durable_remote_verified",
                "sha256": "a" * 64,
            }
        ],
        "migration": {
            "migrated_at": "2026-09-19",
            "verification_scope": "schema-only",
            "training_executed": False,
            "inference_executed": False,
            "scientific_reinterpretation": False,
        },
    }


def test_shared_validator_is_desktop_independent(tmp_path, monkeypatch):
    pointer = tmp_path / "authority.json"
    pointer.write_text("{}", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "molgap.v5_desktop", None)
    module = importlib.reload(importlib.import_module("molgap.research_memory.validate"))
    checked = module.validate_v5_evidence_envelope(
        _envelope(pointer.name), repo_root=tmp_path
    )
    assert checked["valid"] is True


def test_shared_validator_rejects_escape_and_overloaded_acceptance(tmp_path):
    escaped = _envelope("../outside.json")
    with pytest.raises(ValueError, match="escapes repository"):
        validate_v5_evidence_envelope(escaped, repo_root=tmp_path)

    overloaded = _envelope("authority.json")
    overloaded["accepted"] = True
    with pytest.raises(ValueError, match="separate outcome dimensions"):
        validate_v5_evidence_envelope(overloaded)


QM9_SCREEN = Path(__file__).resolve().parents[1] / "experiments" / "top20_architecture_qm9"
_QM9_ARMS = ("edge_state_jk_readout_r5", "edge_conditioned_r6", "graph_token_r7",
             "multihop_edge_state_r8", "directed_edge_state_r10", "sparse_path_attention_r9")
QM9_SCREEN_SCRIPTS = (
    *(f"kaggle_{arm}/gpu_validation/run_validation.py" for arm in _QM9_ARMS),
    *(f"accept_{arm}.py" for arm in _QM9_ARMS),
    "kaggle_multihop_edge_state_r8/cpu_prep/run_prep.py",
    "accept_multihop_edge_state_r8_prep.py",
)


@pytest.mark.parametrize("script", QM9_SCREEN_SCRIPTS)
def test_qm9_r5_to_r10_scripts_never_read_the_test_split(script):
    source = (QM9_SCREEN / script).read_text(encoding="utf-8")
    assert '"test_role_read": False' in source
    assert '"test_role_read": True' not in source
    assert "split.test" not in source and "evaluate_test=True" not in source
    if script.endswith("run_validation.py"):
        assert "evaluate_test=False" in source
