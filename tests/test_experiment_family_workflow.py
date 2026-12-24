"""Synthetic family output validation; no model, protected role, or remote run."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import random
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import molgap.experiment_launch as launch
from molgap.experiment_family_workflow import (
    FamilyOutputSession,
    RunContext,
    StageRecorder,
    TargetIdentityBinding,
    check_acceptance_plan,
    inspect_terminal_output,
    inspect_output,
    tensor_digest,
    write_resume_state,
    write_output_manifest,
    write_selected_state,
)
from molgap.experiment_terminal import build_verified_terminal_descriptor, close_verified_outputs
from molgap.experiment_package import (
    verify_experiment_source_package,
)
from molgap.experiment_spec import ExperimentSpec
from molgap.comparison_readiness import REQUIRED_REFERENCE_ARTIFACTS
from molgap.research_memory.compiler import frozen_differences
from molgap.research_memory.finalize import verified_receipt
from molgap.research_memory.trace import (
    canonicalize_trace, file_digest, json_bytes, load_canonical_trace,
)
from molgap.screen_policy import canonical_fingerprint
from test_experiment_workflow import _write_strict_retained_reference_plan
from test_terminal_trace_closure import create_candidate_arm, setup_mock_repo
from test_experiment_package import FIXED_COMMIT_DATES, packed, repo  # Synthetic local Git/package fixtures.
from test_experiment_spec import screen_payload as payload


FAMILY_CASES = [
    ("gptrans_t", "gptrans-v1", "ema"),
    ("neural_atom_k1", "k1-v1", "live"),
]


def known(value):
    return {"value": value, "missing_reason": None}


def unknown(reason="not_observed"):
    return {"value": None, "missing_reason": reason}


def metric(weight, role):
    return {
        "metric": "MAE",
        "unit": "eV",
        "target": "Gap",
        "role_identity": role,
        "weights": weight,
        "direction": "minimize",
    }


def _metric_semantics(development_role_identity="dev"):
    return {
        "live_train_metric": metric("live", "train"),
        "live_dev_metric": metric("live", development_role_identity),
        "ema_dev_metric": metric("ema", development_role_identity),
    }


METRIC_SEMANTICS = _metric_semantics()

SOURCE_IDX = torch.tensor([101, 103, 108], dtype=torch.int64)
TARGET = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)


def _expected_requirements():
    return {
        "epochs": 2,
        "optimizer_steps": 4,
        "sample_presentations": 8,
        "development_rows": 3,
        "source_idx_sha256": tensor_digest(SOURCE_IDX, role="source_idx"),
        "target_sha256": tensor_digest(TARGET, role="target"),
        "precision": "fp32",
    }


def _recipe(family_name, *, development_role_identity="dev", expected=None):
    recipe = {
        "format": "synthetic-family-recipe-v1",
        "family": {"name": family_name, "version": "1"},
        "acceptance_requirements": copy.deepcopy(expected or _expected_requirements()),
    }
    if development_role_identity is not None:
        recipe["development_role_identity"] = development_role_identity
    return recipe


def _target_identity_plan(repo, spec, expected, recipes, *, encoding):
    return repo / _write_strict_retained_reference_plan(
        repo, spec, expected, recipes, encoding=encoding,
        adapters={"gptrans_t": "gptrans-v1", "neural_atom_k1": "k1-v1"})


def _target_identity_case(repo, launch_contexts, target, *, encoding):
    old_spec, _, _, _, old_contexts = launch_contexts
    target_bytes = target.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
    expected = _expected_requirements()
    expected["target_sha256"] = hashlib.sha256(target_bytes).hexdigest()

    declaration = old_spec.to_dict()
    recipes = {}
    recipe_hashes = {}
    for arm in declaration["arms"]:
        family_name = arm["family"]["name"]
        recipe = _recipe(family_name, expected=expected)
        recipe_path = repo / "recipes" / f"{family_name}-target-identity.json"
        recipe_path.parent.mkdir(parents=True, exist_ok=True)
        recipe_bytes = json_bytes(recipe)
        recipe_path.write_bytes(recipe_bytes)
        recipe_hash = hashlib.sha256(recipe_bytes).hexdigest()
        arm["training"]["recipe"]["sha256"] = recipe_hash
        recipes[arm["arm_id"]] = recipe_path.relative_to(repo).as_posix()
        recipe_hashes[arm["arm_id"]] = recipe_hash
    spec = ExperimentSpec(declaration)
    contexts = {}
    for arm in spec.to_dict()["arms"]:
        old_context = old_contexts[arm["arm_id"]]
        contexts[arm["arm_id"]] = replace(
            old_context,
            arm_identity=canonical_fingerprint(arm),
            spec_identity=spec.identity,
            training_recipe_sha256=recipe_hashes[arm["arm_id"]],
        )
    plan_path = _target_identity_plan(repo, spec, expected, recipes, encoding=encoding)
    binding = TargetIdentityBinding.from_acceptance_plan(
        spec, repo, plan_path.relative_to(repo).as_posix(),
        plan_sha256=file_digest(plan_path),
    )
    return spec, expected, contexts, plan_path, binding


def _context_for_recipe(context, *, development_role_identity):
    recipe = _recipe(
        context.family_name,
        development_role_identity=development_role_identity,
    )
    return replace(
        context,
        training_recipe_sha256=hashlib.sha256(json_bytes(recipe)).hexdigest(),
    )


_LAUNCH: dict = {}


def _copy_repo(source, target):
    keep = lambda a, b: b if os.path.exists(b) and ".git" in b else shutil.copy2(a, b)
    shutil.copytree(source, target, dirs_exist_ok=True, copy_function=keep)


def _build_launch(root, repo, payload):
    """Commit the recipes into `repo`, pack it and reconcile one synthetic launch under `root`."""
    recipes = []
    for arm in payload["arms"]:
        family_name = arm["family"]["name"]
        recipe_path = repo / "recipes" / f"{family_name}.json"
        recipe_path.parent.mkdir(exist_ok=True)
        recipe_bytes = json_bytes(_recipe(family_name))
        recipe_path.write_bytes(recipe_bytes)
        arm["training"]["recipe"]["sha256"] = hashlib.sha256(recipe_bytes).hexdigest()
        recipes.append(recipe_path.relative_to(repo).as_posix())
    subprocess.run(["git", "add", "recipes"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-m", "Synthetic family recipes"],
        cwd=repo, check=True, capture_output=True, env={**os.environ, **FIXED_COMMIT_DATES},
    )
    spec = ExperimentSpec(payload)
    package_dir = packed(spec, repo, ["src/example.py", "README.md", *recipes], root / "family-package")
    package_identity = verify_experiment_source_package(package_dir)["package_identity"]
    binding = launch.build_launch_receipt(
        spec, package_dir, expected_package_identity=package_identity
    )["binding"]
    arm_ids = [arm["arm_id"] for arm in spec.to_dict()["arms"]]
    canonical_reference = "synthetic-account/workload-1"
    response = {
        "format": launch.RESPONSE_FORMAT,
        "version": launch.VERSION,
        "mode": "observed",
        "outcome": "accepted",
        "conflict_kind": None,
        "binding": binding,
        "canonical_platform_reference": known(canonical_reference),
        "platform_version": known("synthetic-platform-v1"),
        "physical_runs": known([{
            "run_identity": "synthetic-physical-run",
            "canonical_reference": canonical_reference,
            "platform_version": known("synthetic-platform-v1"),
            "arm_ids": arm_ids,
        }]),
        "timestamp": unknown(),
        "monitor_paths": unknown(),
    }
    receipt_json = launch.canonical_json(launch.reconcile_platform_response(
        spec, package_dir, launch.canonical_json(response),
        expected_package_identity=package_identity,
    ))
    (root / "launch-receipts").mkdir()
    receipt_path = launch.write_launch_receipt(
        receipt_json, root / "launch-receipts", spec, package_dir,
        expected_package_identity=package_identity,
    )
    contexts = {
        arm_id: RunContext.from_launch(
            spec, receipt_path, package_dir,
            expected_package_identity=package_identity, arm_id=arm_id,
        )
        for arm_id in arm_ids
    }
    return spec, package_dir, package_identity, receipt_path, contexts


@pytest.fixture
def launch_contexts(tmp_path_factory, repo, payload):
    if not _LAUNCH:
        root = tmp_path_factory.mktemp("launch")
        _LAUNCH["value"] = _build_launch(root, repo, payload)
        _LAUNCH["repo"] = root / "repo"
        shutil.copytree(repo, _LAUNCH["repo"])
    else:
        _copy_repo(_LAUNCH["repo"], repo)
    return _LAUNCH["value"]


def _runtime(context, *, precision="fp32", **overrides):
    value = {
        "platform": context.platform,
        "account": context.account,
        "precision": precision,
        "source_commit": context.source_commit,
        "source_archive_sha256": context.source_archive_sha256,
    }
    value.update(overrides)
    return value


def _costs(*, status="measured"):
    return [{
        "metric": "wall_seconds",
        "unit": "seconds",
        "value": 12.0,
        "status": status,
        "semantics": "process_wall",
        "hardware": "synthetic-cpu",
    }]


def _write_trace(path, context, *, partial=False, metric_semantics=None):
    trajectory_id = f"{context.experiment_id}-{context.arm_id}"
    run_id = f"{context.logical_run_id}:{context.arm_id}:downstream"
    semantics = copy.deepcopy(metric_semantics or METRIC_SEMANTICS)
    if partial:
        trace = canonicalize_trace({
            "trajectory_id": trajectory_id,
            "run_id": run_id,
            "metric_semantics": semantics,
            "observations": [{
                "epoch_or_pass": 1,
                "optimizer_step": None,
                "sample_presentations": 4,
                "live_train_metric": 1.1,
                "live_dev_metric": 1.0,
                "ema_dev_metric": 1.0,
            }],
        })
        path.write_bytes(json_bytes(trace))
        return

    recorder = StageRecorder(path, context, "downstream", semantics)
    recorder.observe(
        optimizer_step=2,
        sample_presentations=4,
        epoch_or_pass=1,
        learning_rate=0.001,
        live_train_metric=1.2,
        live_dev_metric=2.0,
        ema_dev_metric=2.0,
    )
    recorder.observe(
        optimizer_step=4,
        sample_presentations=8,
        epoch_or_pass=2,
        learning_rate=0.0005,
        live_train_metric=1.1,
        live_dev_metric=1.0,
        ema_dev_metric=1.0,
    )


def _write_output(
    tmp_path,
    context,
    adapter,
    *,
    variant=None,
    runtime_overrides=None,
    progress_overrides=None,
    resume_missing=None,
    selected_overrides=None,
    costs=None,
    publish=True,
    development_role_identity="dev",
    metric_semantics=None,
    target_tensor=None,
    expected_override=None,
):
    root = tmp_path / f"output-{context.arm_id}"
    root.mkdir()

    source_idx = torch.tensor([101, 103, 108], dtype=torch.int64)
    target = (torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
              if target_tensor is None else target_tensor.clone())
    prediction = target.double() + 1.0
    protected = {}
    if variant == "wrong_rows":
        source_idx = source_idx + 1
    elif variant == "wrong_targets":
        target = target + 1.0
    elif variant == "nan_target":
        target[0] = float("nan")
    elif variant == "nan_prediction":
        prediction[0] = float("nan")
    elif variant == "wrong_shape":
        prediction = prediction[:2]
    elif variant == "duplicate_rows":
        source_idx[1] = source_idx[0]
    elif variant == "protected_role":
        protected["official_validation_used"] = True

    prediction_path = root / "predictions.pt"
    torch.save({
        "context": context.to_dict(),
        "source_idx": source_idx,
        "target_eV": target,
        "prediction_eV": prediction,
        **protected,
    }, prediction_path)
    expected = copy.deepcopy(expected_override or _expected_requirements())
    (root / "contract.json").write_bytes(json_bytes(_recipe(
        context.family_name,
        development_role_identity=development_role_identity,
        expected=expected,
    )))

    selected_weights = "ema" if adapter == "gptrans-v1" else "live"
    selected = {
        "epoch": 2,
        "optimizer_step": 4,
        "weights": selected_weights,
        "development_mae_eV": 1.0,
    }
    if selected_overrides:
        selected.update(selected_overrides)
    selected_path = root / "selected_model.pt"
    if selected["weights"] in {"live", "ema"}:
        write_selected_state(
            selected_path,
            context,
            model_state={"weight": torch.tensor([0.5])},
            epoch=selected["epoch"],
            optimizer_step=selected["optimizer_step"],
            weights=selected["weights"],
            development_mae_eV=selected["development_mae_eV"],
        )
    else:
        torch.save({
            "context": context.to_dict(),
            "model": {"weight": torch.tensor([0.5])},
            **selected,
        }, selected_path)

    resume = {
        "context": context.to_dict(),
        "model": {"weight": torch.tensor([0.5])},
        "optimizer": {"state": {}, "param_groups": [{"params": [0], "lr": 0.001}]},
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": [],
        },
        "optimizer_step": 4,
        "sample_presentations": 8,
        "cursor": {
            "epoch": 2,
            "next_batch": 0,
            "sampler_order_sha256": "a" * 64,
        },
    }
    if adapter == "k1-v1":
        resume["scheduler"] = {"last_epoch": 2}
    else:
        resume["ema"] = {"weight": torch.tensor([0.5])}
    resume_path = root / "resume.pt"
    write_resume_state(
        resume_path,
        context,
        adapter=adapter,
        model_state=resume["model"],
        optimizer_state=resume["optimizer"],
        rng_state=resume["rng_state"],
        cursor=resume["cursor"],
        optimizer_step=resume["optimizer_step"],
        sample_presentations=resume["sample_presentations"],
        scheduler_state=resume.get("scheduler"),
        ema_state=resume.get("ema"),
    )
    if resume_missing:
        saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        for key in resume_missing:
            saved.pop(key, None)
        torch.save(saved, resume_path)

    trace_path = root / "trace.json"
    _write_trace(
        trace_path,
        context,
        partial=(variant == "partial_trace"),
        metric_semantics=metric_semantics,
    )
    artifacts = {
        "contract": "contract.json",
        "predictions": "predictions.pt",
        "selected_model": "selected_model.pt",
        "resume": "resume.pt",
        "trace": "trace.json",
    }
    progress = {
        "epochs": 2,
        "optimizer_steps": 4,
        "sample_presentations": 8,
    }
    if progress_overrides:
        progress.update(progress_overrides)
    if publish:
        write_output_manifest(
            root,
            context,
            adapter=adapter,
            artifacts=artifacts,
            progress=progress,
            runtime=_runtime(context, **(runtime_overrides or {})),
            costs=_costs() if costs is None else costs,
        )
    return root, expected, artifacts, progress


@pytest.mark.parametrize("arm_id,adapter,_weights", FAMILY_CASES)
def test_verified_output_is_bound_to_launch_arm_and_source(
    tmp_path, launch_contexts, arm_id, adapter, _weights
):
    context = launch_contexts[4][arm_id]
    root, expected, _, _ = _write_output(tmp_path, context, adapter)

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "MECHANICALLY_VERIFIED", result
    assert result["blockers"] == []
    assert result["context"] == context.to_dict()
    assert result["scientific_acceptance"] == "NOT_EVALUATED"
    assert result["replay_readiness"] == "NOT_EVALUATED"
    assert "target_identity" not in result["observed"]
    assert result["observed"]["progress"] == {
        "epochs": 2,
        "optimizer_steps": 4,
        "sample_presentations": 8,
    }


FLOAT32 = "little-endian-float32-contiguous-raw-bytes"


def _inspect_float32(tmp_path, repo, launch_contexts, *, encoding=FLOAT32, bind=True, change=None, **output):
    target = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    spec, expected, contexts, plan_path, binding = _target_identity_case(
        repo, launch_contexts, target, encoding=encoding)
    plan = json.loads(plan_path.read_bytes())
    entry = next(row for row in plan["arms"] if row["arm_id"] == "gptrans_t")
    if change == "manifest":
        pointer = entry["reference_artifacts"]["target_manifest"]
        (repo / pointer["path"]).write_bytes(json_bytes({"development_target_sha256": expected["target_sha256"],
                                                         "target_encoding": FLOAT32, "changed": True}))
    elif change == "plan_expectations":
        entry["expected"]["target_sha256"] = "f" * 64
        plan_path.write_bytes(json_bytes(plan))
        binding = TargetIdentityBinding(repo, plan_path.relative_to(repo).as_posix(), file_digest(plan_path))
    lossy = output.pop("lossy", False)
    root, _, _, _ = _write_output(tmp_path, contexts["gptrans_t"], "gptrans-v1", expected_override=expected,
                                  target_tensor=target.double() if lossy else target, **output)
    result = inspect_output(root, context=contexts["gptrans_t"], expected=expected,
                            target_identity=binding if bind else None)
    assert contexts["gptrans_t"].spec_identity == spec.identity
    return result, entry, plan_path


def test_prelaunch_pinned_float32_target_accepts_its_original_dtype(tmp_path, repo, launch_contexts):
    result, entry, plan_path = _inspect_float32(tmp_path, repo, launch_contexts)
    assert result["status"] == "MECHANICALLY_VERIFIED", result
    assert result["observed"]["target_identity"] == {
        "encoding": FLOAT32,
        "manifest": entry["reference_artifacts"]["target_manifest"],
        "acceptance_plan_sha256": file_digest(plan_path),
    }


@pytest.mark.parametrize("case,blocker", [
    (dict(bind=False), "Development target identity mismatch"),
    (dict(lossy=True), "original float32 tensors"),
    (dict(change="manifest"), "Target identity manifest hash mismatch"),
    (dict(encoding="float16-packed"), "Unsupported pinned target encoding"),
    (dict(change="plan_expectations"), "Target identity plan/frozen expectations mismatch"),
    (dict(resume_missing=["ema"]), "Incomplete checkpoint/resume state"),
])
def test_float32_target_identity_fails_closed(tmp_path, repo, launch_contexts, case, blocker):
    result, _, _ = _inspect_float32(tmp_path, repo, launch_contexts, **case)
    assert result["status"] == "BLOCKED"
    assert any(blocker in text for text in result["blockers"])


def test_target_binding_is_preserved_by_descriptor_build_and_close_reinspection(
    tmp_path, repo, launch_contexts, monkeypatch,
):
    target = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    spec, expected, contexts, _, binding = _target_identity_case(
        repo, launch_contexts, target,
        encoding="little-endian-float32-contiguous-raw-bytes",
    )
    outputs = {
        arm_id: {
            "context": context,
            "expected": expected,
            "output_dir": tmp_path / ("output-" + arm_id),
            "target_identity": binding,
        }
        for arm_id, context in contexts.items()
    }
    locations = {
        arm_id: {
            "trajectory_id": "trajectory-" + arm_id,
            "run_id": "run-" + arm_id,
            "trajectory": f"experiments/{arm_id}/trajectory.json",
            "terminal": f"experiments/{arm_id}/terminal.json",
            "trace": f"experiments/{arm_id}/trace.json",
        }
        for arm_id in outputs
    }
    calls = []

    def blocked_inspection(output_dir, **kwargs):
        calls.append((output_dir, kwargs))
        return {"status": "BLOCKED", "blockers": ["sentinel"]}

    monkeypatch.setattr(
        "molgap.experiment_family_workflow.inspect_output", blocked_inspection
    )
    item = outputs["gptrans_t"]
    inspect_terminal_output(item)
    assert calls[-1][1]["target_identity"] is binding

    with pytest.raises(ValueError, match="Output inspection blocked: sentinel"):
        build_verified_terminal_descriptor(repo, spec, outputs=outputs,
                                           locations=locations)
    assert calls[-1][1]["target_identity"] is binding

    import molgap.experiment_terminal as terminal
    monkeypatch.setattr(terminal, "translate_terminal_descriptor", lambda *_args: None)

    class Descriptor:
        def to_dict(self):
            return {"arms": [{"arm_id": "gptrans_t"}]}

    result = close_verified_outputs(repo, spec, Descriptor(), outputs=outputs)

    assert result["status"] == "BLOCKED"
    assert calls[-1][1]["target_identity"] is binding


@pytest.mark.parametrize(
    "variant,match",
    [
        ("wrong_rows", "Development row identity mismatch"),
        ("wrong_targets", "Development target identity mismatch"),
        ("nan_target", "target must be finite"),
        ("nan_prediction", "Nonfinite or nonfloating predictions"),
        ("wrong_shape", "shape mismatch"),
        ("duplicate_rows", "duplicate source rows"),
        ("protected_role", "Protected role consumption"),
        ("partial_trace", "Trace missing observed exposure"),
    ],
)
def test_invalid_prediction_and_trace_evidence_blocks(
    tmp_path, launch_contexts, variant, match
):
    context = launch_contexts[4]["gptrans_t"]
    root, expected, _, _ = _write_output(
        tmp_path, context, "gptrans-v1", variant=variant
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any(match in blocker for blocker in result["blockers"])


@pytest.mark.parametrize(
    "runtime_overrides,match",
    [
        ({"source_commit": "f" * 40}, "Runtime identity mismatch: source_commit"),
        ({"source_archive_sha256": "f" * 64}, "Runtime identity mismatch: source_archive_sha256"),
        ({"account": "legacy-account"}, "Runtime identity mismatch: account"),
        ({"platform": "ims"}, "Runtime identity mismatch: platform"),
        ({"precision": "bf16"}, "Runtime precision mismatch"),
    ],
)
def test_old_platform_account_precision_or_source_labels_are_not_normalized(
    tmp_path, launch_contexts, runtime_overrides, match
):
    context = launch_contexts[4]["neural_atom_k1"]
    root, expected, _, _ = _write_output(
        tmp_path,
        context,
        "k1-v1",
        runtime_overrides=runtime_overrides,
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any(match in blocker for blocker in result["blockers"])


@pytest.mark.parametrize("arm_id,adapter,missing", [
    ("neural_atom_k1", "k1-v1", ["scheduler"]),
    ("gptrans_t", "gptrans-v1", ["ema"]),
    ("gptrans_t", "gptrans-v1", ["rng_state"]),
    ("gptrans_t", "gptrans-v1", ["cursor"]),
])
def test_incomplete_resume_state_is_blocked(
    tmp_path, launch_contexts, arm_id, adapter, missing
):
    context = launch_contexts[4][arm_id]
    root, expected, _, _ = _write_output(
        tmp_path, context, adapter, resume_missing=missing
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any(
        "Incomplete checkpoint/resume state" in blocker or "sampler cursor" in blocker
        for blocker in result["blockers"]
    )


def test_output_from_another_arm_cannot_be_inspected_as_this_arm(tmp_path, launch_contexts):
    contexts = launch_contexts[4]
    root, expected, _, _ = _write_output(
        tmp_path, contexts["gptrans_t"], "gptrans-v1"
    )

    result = inspect_output(root, context=contexts["neural_atom_k1"], expected=expected)

    assert result["status"] == "BLOCKED"
    assert any("Output context/source/arm mismatch" in blocker for blocker in result["blockers"])


def test_artifact_hash_tampering_is_detected(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    root, expected, _, _ = _write_output(tmp_path, context, "gptrans-v1")
    with (root / "predictions.pt").open("ab") as stream:
        stream.write(b"tamper")

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any("Artifact hash mismatch: predictions" in blocker for blocker in result["blockers"])


@pytest.mark.parametrize(
    "arm_id,adapter,invalid_weights",
    [
        ("neural_atom_k1", "k1-v1", "ema"),
        ("gptrans_t", "gptrans-v1", "shadow"),
    ],
)
def test_selected_endpoint_must_bind_declared_weights_and_retained_trace(
    tmp_path, launch_contexts, arm_id, adapter, invalid_weights
):
    context = launch_contexts[4][arm_id]
    root, expected, _, _ = _write_output(
        tmp_path,
        context,
        adapter,
        selected_overrides={"weights": invalid_weights},
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert result["blockers"]


@pytest.mark.parametrize(
    "selected_overrides",
    [
        {"development_mae_eV": 1.5},
        {"epoch": 1, "optimizer_step": 2},
    ],
)
def test_selected_metric_must_match_predictions_at_selected_trace_row(
    tmp_path, launch_contexts, selected_overrides
):
    context = launch_contexts[4]["gptrans_t"]
    root, expected, _, _ = _write_output(
        tmp_path,
        context,
        "gptrans-v1",
        selected_overrides=selected_overrides,
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any("Selected trace/checkpoint/prediction metric mismatch" in blocker
               for blocker in result["blockers"])


@pytest.mark.parametrize("arm_id,adapter,selected_weights,field,replacement", [
    *((*FAMILY_CASES[0], field, value) for field, value in [
        ("metric", "RMSE"), ("target", "HOMO"), ("role_identity", "train"),
        ("role_identity", "another-development-split"), ("direction", "maximize"),
        ("unit", "Hartree"), ("weights", None)]),
    (*FAMILY_CASES[1], "weights", None),
])
def test_selected_development_metric_semantics_must_match_frozen_gap_mae(
    tmp_path, launch_contexts, arm_id, adapter, selected_weights, field, replacement
):
    context = launch_contexts[4][arm_id]
    selected_metric = "ema_dev_metric" if selected_weights == "ema" else "live_dev_metric"
    semantics = _metric_semantics()
    semantics[selected_metric][field] = (
        ("live" if selected_weights == "ema" else "ema")
        if replacement is None else replacement
    )
    if field == "weights":
        root, expected, artifacts, progress = _write_output(
            tmp_path, context, adapter, publish=False
        )
        trace_path = root / artifacts["trace"]
        trace = json.loads(trace_path.read_bytes())
        trace["metric_semantics"][selected_metric][field] = semantics[selected_metric][field]
        trace_path.write_bytes(json_bytes(trace))
        write_output_manifest(
            root,
            context,
            adapter=adapter,
            artifacts=artifacts,
            progress=progress,
            runtime=_runtime(context),
            costs=_costs(),
        )
    else:
        root, expected, _, _ = _write_output(
            tmp_path,
            context,
            adapter,
            metric_semantics=semantics,
        )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"


@pytest.mark.parametrize("arm_id,adapter,selected_weights", FAMILY_CASES[:1])
def test_unselected_development_metric_semantics_are_also_frozen(
    tmp_path, launch_contexts, arm_id, adapter, selected_weights
):
    context = launch_contexts[4][arm_id]
    selected_metric = "ema_dev_metric" if selected_weights == "ema" else "live_dev_metric"
    unselected_metric = "live_dev_metric" if selected_metric == "ema_dev_metric" else "ema_dev_metric"
    semantics = _metric_semantics()
    semantics[unselected_metric]["metric"] = "RMSE"
    root, expected, _, _ = _write_output(
        tmp_path,
        context,
        adapter,
        metric_semantics=semantics,
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"


@pytest.mark.parametrize("arm_id,adapter,_weights", FAMILY_CASES[:1])
def test_development_role_identity_is_required_and_may_be_opaque(
    tmp_path, launch_contexts, arm_id, adapter, _weights
):
    context = launch_contexts[4][arm_id]
    missing_context = _context_for_recipe(context, development_role_identity=None)
    missing_tmp = tmp_path / "missing-role"
    missing_tmp.mkdir()
    missing_root, expected, _, _ = _write_output(
        missing_tmp,
        missing_context,
        adapter,
        development_role_identity=None,
    )

    missing = inspect_output(missing_root, context=missing_context, expected=expected)

    assert missing["status"] == "BLOCKED"
    assert any("development_role_identity" in blocker for blocker in missing["blockers"])

    opaque_role = "screen-cohort-2026Q3-dev"
    opaque_context = _context_for_recipe(context, development_role_identity=opaque_role)
    opaque_tmp = tmp_path / "opaque-role"
    opaque_tmp.mkdir()
    opaque_root, opaque_expected, _, _ = _write_output(
        opaque_tmp,
        opaque_context,
        adapter,
        development_role_identity=opaque_role,
        metric_semantics=_metric_semantics(opaque_role),
    )

    accepted = inspect_output(opaque_root, context=opaque_context, expected=opaque_expected)

    assert accepted["status"] == "MECHANICALLY_VERIFIED", accepted


def test_stage_recorder_requires_real_increasing_counts(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    path = tmp_path / "stage-trace.json"
    recorder = StageRecorder(path, context, "downstream", METRIC_SEMANTICS)
    recorder.observe(
        optimizer_step=2,
        sample_presentations=4,
        epoch_or_pass=1,
        ema_dev_metric=1.0,
    )

    with pytest.raises(ValueError, match="duplicate x-axis observation|non-monotonic"):
        recorder.observe(
            optimizer_step=2,
            sample_presentations=6,
            epoch_or_pass=2,
            ema_dev_metric=1.0,
        )
    with pytest.raises(ValueError, match="duplicate x-axis observation|non-monotonic"):
        recorder.observe(
            optimizer_step=1,
            sample_presentations=3,
            epoch_or_pass=2,
            ema_dev_metric=1.0,
        )

    trace = load_canonical_trace(path)
    assert len(trace["observations"]) == 1
    assert trace["observations"][0]["optimizer_step"] == 2
    assert trace["observations"][0]["sample_presentations"] == 4


def test_missing_step_cannot_be_silently_fabricated(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    path = tmp_path / "stage-trace.json"
    recorder = StageRecorder(path, context, "downstream", METRIC_SEMANTICS)

    with pytest.raises(TypeError, match="optimizer_step"):
        recorder.observe(
            sample_presentations=4,
            epoch_or_pass=1,
            ema_dev_metric=1.0,
        )

    trace = load_canonical_trace(path)
    assert trace["observations"] == []


def test_unknown_adapter_and_family_mismatch_fail_closed(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    root, _, artifacts, progress = _write_output(
        tmp_path, context, "gptrans-v1", publish=False
    )
    with pytest.raises(ValueError, match="Unsupported artifact adapter"):
        write_output_manifest(
            root,
            context,
            adapter="arbitrary-v1",
            artifacts=artifacts,
            progress=progress,
            runtime=_runtime(context),
            costs=_costs(),
        )
    with pytest.raises(ValueError, match="adapter/family mismatch"):
        write_output_manifest(
            root,
            context,
            adapter="k1-v1",
            artifacts=artifacts,
            progress=progress,
            runtime=_runtime(context),
            costs=_costs(),
        )
    assert not (root / "output_manifest.json").exists()


def test_unknown_output_format_does_not_fall_back_to_legacy_availability(
    tmp_path, launch_contexts
):
    context = launch_contexts[4]["gptrans_t"]
    root, expected, _, _ = _write_output(tmp_path, context, "gptrans-v1")
    manifest_path = root / "output_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["format"] = "molgap-family-output-v999"
    manifest_path.write_bytes(json_bytes(manifest))

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any("Unsupported output manifest" in blocker for blocker in result["blockers"])


def test_manifest_publication_is_lf_stable_and_conflicts_are_rejected(
    tmp_path, launch_contexts
):
    context = launch_contexts[4]["neural_atom_k1"]
    root, _, artifacts, progress = _write_output(
        tmp_path, context, "k1-v1", publish=False
    )

    path = write_output_manifest(
        root,
        context,
        adapter="k1-v1",
        artifacts=artifacts,
        progress=progress,
        runtime=_runtime(context),
        costs=_costs(),
    )
    first_bytes = path.read_bytes()
    first_mtime = path.stat().st_mtime_ns
    assert b"\r" not in first_bytes
    assert first_bytes.endswith(b"\n")

    assert write_output_manifest(
        root,
        context,
        adapter="k1-v1",
        artifacts=artifacts,
        progress=progress,
        runtime=_runtime(context),
        costs=_costs(),
    ) == path
    assert path.read_bytes() == first_bytes
    assert path.stat().st_mtime_ns == first_mtime

    changed_costs = _costs()
    changed_costs[0]["value"] = 13.0
    with pytest.raises(ValueError, match="conflict|immutable|different"):
        write_output_manifest(
            root,
            context,
            adapter="k1-v1",
            artifacts=artifacts,
            progress=progress,
            runtime=_runtime(context),
            costs=changed_costs,
        )
    assert path.read_bytes() == first_bytes


def test_progress_must_match_expected_rows_and_exposure(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    root, expected, _, _ = _write_output(
        tmp_path,
        context,
        "gptrans-v1",
        progress_overrides={"optimizer_steps": 5},
    )

    result = inspect_output(root, context=context, expected=expected)

    assert result["status"] == "BLOCKED"
    assert any("Progress mismatch: optimizer_steps" in blocker for blocker in result["blockers"])


def test_expectations_must_match_hash_pinned_recipe_contract(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    root, expected, _, _ = _write_output(tmp_path, context, "gptrans-v1")
    changed = copy.deepcopy(expected)
    changed["epochs"] = 1

    result = inspect_output(root, context=context, expected=changed)

    assert result["status"] == "BLOCKED"
    assert any("frozen recipe contract" in blocker for blocker in result["blockers"])


def test_acceptance_plan_blocks_missing_strict_reference_inputs(
    tmp_path, repo, launch_contexts
):
    spec = launch_contexts[0]

    missing = {"path": "experiments/missing/reference.json", "sha256": "a" * 64}
    expected = _expected_requirements()
    adapters = {"gptrans_t": "gptrans-v1", "neural_atom_k1": "k1-v1"}
    arms = [
        {
            "arm_id": arm["arm_id"],
            "adapter": adapters[arm["arm_id"]],
            "expected": copy.deepcopy(expected),
            "contract": dict(missing),
            "comparison_prelaunch": dict(missing),
            "reference_bundle": dict(missing),
            "reference_artifacts": {
                key: dict(missing)
                for key in REQUIRED_REFERENCE_ARTIFACTS | {"predictions"}
            },
        }
        for arm in spec.to_dict()["arms"]
    ]
    plan = {
        "format": "molgap-family-acceptance-plan-v1",
        "spec_identity": spec.identity,
        "arms": arms,
    }

    result = check_acceptance_plan(spec, repo, plan)

    assert result["status"] == "BLOCKED"
    assert result["trainer_execution"] == "NOT_VERIFIED"
    assert all(arm["status"] == "BLOCKED" for arm in result["arms"])
    assert all(arm["blockers"] for arm in result["arms"])


def test_acceptance_plan_accepts_complete_synthetic_strict_reference_inputs(
    repo, launch_contexts
):
    spec = launch_contexts[0]
    expected = _expected_requirements()
    recipes = {arm["arm_id"]: f"recipes/{arm['family']['name']}.json" for arm in spec.to_dict()["arms"]}
    plan_path = _target_identity_plan(repo, spec, expected, recipes, encoding="little-endian-float32-contiguous-raw-bytes")
    plan = json.loads(plan_path.read_bytes())

    result = check_acceptance_plan(spec, repo, plan)

    assert result["status"] == "ACCEPTANCE_INPUTS_AVAILABLE", result
    assert result["trainer_execution"] == "NOT_VERIFIED"
    assert all(arm["status"] == "AVAILABLE" and arm["blockers"] == []
               for arm in result["arms"])


def _closure_descriptor(tmp_path, repo, launch_contexts, *, alternate_trace_for=None):
    setup_mock_repo(repo)
    spec = launch_contexts[0]
    contexts = launch_contexts[4]
    output_parent = repo / "family-output"
    output_parent.mkdir()
    outputs = {}
    locations = {}
    for arm in spec.to_dict()["arms"]:
        arm_id = arm["arm_id"]
        context = contexts[arm_id]
        adapter = "gptrans-v1" if arm_id == "gptrans_t" else "k1-v1"
        output_dir, expected, _, _ = _write_output(output_parent, context, adapter)
        trajectory_id = f"{context.experiment_id}-{arm_id}"
        run_id = f"{context.logical_run_id}:{arm_id}:downstream"
        folder = f"candidate-{arm_id}"
        candidate = create_candidate_arm(
            repo,
            folder,
            trajectory_id,
            run_id,
            f"ev-family-{arm_id}",
        )
        trajectory = json.loads(candidate["traj_path"].read_bytes())
        trajectory["state_at_start"]["source_commit"] = context.source_commit
        trajectory["actions"][0]["source_commit"] = context.source_commit
        trajectory["actions"][0]["attempt_ids"] = [
            f"{arm_id}-v{context.platform_version}"
        ]
        candidate["traj_path"].write_text(
            json.dumps(trajectory, indent=2) + "\n", encoding="utf-8"
        )
        relative = lambda path: path.resolve().relative_to(repo.resolve()).as_posix()
        terminal = json.loads(candidate["terminal_path"].read_bytes())
        trace_pointer = relative(output_dir / "trace.json")
        trace_sha256 = file_digest(output_dir / "trace.json")
        trace_artifact = next(
            artifact for artifact in terminal["evidence"]["artifacts"]
            if artifact["name"] == "training_trace"
        )
        old_trace_pointer = trace_artifact["locator"]
        trace_artifact["locator"] = trace_pointer
        trace_artifact["sha256"] = trace_sha256
        terminal["artifact_hashes"].pop(old_trace_pointer)
        terminal["artifact_hashes"][trace_pointer] = trace_sha256
        candidate["terminal_path"].write_bytes(json_bytes(terminal))
        outputs[arm_id] = {
            "context": context,
            "output_dir": output_dir,
            "expected": expected,
        }
        locations[arm_id] = {
            "trajectory_id": trajectory_id,
            "run_id": run_id,
            "trajectory": relative(candidate["traj_path"]),
            "terminal": relative(candidate["terminal_path"]),
            "trace": relative(output_dir / "trace.json"),
        }
    if alternate_trace_for is not None:
        alternate_root = outputs[alternate_trace_for]["output_dir"]
        alternate = load_canonical_trace(alternate_root / "trace.json")
        alternate["observations"][-1]["live_train_metric"] = 9.0
        alternate_path = repo / "alternate-same-identity-trace.json"
        alternate_path.write_bytes(json_bytes(alternate))
        locations[alternate_trace_for]["trace"] = relative(alternate_path)
    descriptor = build_verified_terminal_descriptor(
        repo,
        spec,
        outputs=outputs,
        locations=locations,
    )
    return spec, descriptor, outputs


def test_descriptor_rejects_a_different_trace_with_the_same_ids(
    tmp_path, repo, launch_contexts
):
    with pytest.raises(ValueError, match="Descriptor closure trace differs"):
        _closure_descriptor(
            tmp_path,
            repo,
            launch_contexts,
            alternate_trace_for="gptrans_t",
        )


def test_one_blocked_arm_prevents_any_terminal_closure(
    tmp_path, repo, launch_contexts, monkeypatch
):
    spec, descriptor, outputs = _closure_descriptor(tmp_path, repo, launch_contexts)
    outputs["gptrans_t"]["expected"] = copy.deepcopy(outputs["gptrans_t"]["expected"])
    outputs["gptrans_t"]["expected"]["source_idx_sha256"] = "0" * 64
    import molgap.experiment_terminal as terminal

    close = Mock(
        side_effect=AssertionError("terminal closure must not start")
    )
    monkeypatch.setattr(terminal, "execute_terminal_descriptor", close)

    result = close_verified_outputs(repo, spec, descriptor, outputs=outputs, execute=True)

    assert result["status"] == "BLOCKED"
    assert result["executed"] is False
    assert result["arms"]["gptrans_t"]["status"] == "BLOCKED"
    assert result["arms"]["neural_atom_k1"]["status"] == "MECHANICALLY_VERIFIED"
    close.assert_not_called()


def test_verified_outputs_close_two_independent_rml_trajectories(
    tmp_path, repo, launch_contexts
):
    spec, descriptor, outputs = _closure_descriptor(tmp_path, repo, launch_contexts)
    descriptor_arms = {row["arm_id"]: row for row in descriptor.to_dict()["arms"]}
    original_snapshots = {
        arm_id: (repo / descriptor_arms[arm_id]["trajectory"]).read_bytes()
        for arm_id in outputs
    }

    dry_run = close_verified_outputs(repo, spec, descriptor, outputs=outputs)

    assert dry_run["status"] == "MECHANICALLY_VERIFIED", dry_run
    assert dry_run["executed"] is False
    assert all(report["status"] == "MECHANICALLY_VERIFIED"
               for report in dry_run["arms"].values())
    assert all(
        not ((repo / descriptor_arms[arm_id]["trajectory"]).parent / "rml_finalized").exists()
        for arm_id in outputs
    )

    result = close_verified_outputs(repo, spec, descriptor, outputs=outputs, execute=True)

    assert result["status"] == "COMPLETE", result
    assert result["executed"] is True
    expected_trajectory_ids = {
        arm["trajectory_id"] for arm in descriptor.to_dict()["arms"]
    }
    assert {arm["trajectory_id"] for arm in result["results"]} == expected_trajectory_ids
    assert len(expected_trajectory_ids) == 2
    results_by_trajectory = {arm["trajectory_id"]: arm for arm in result["results"]}
    for arm_id, item in outputs.items():
        descriptor_arm = descriptor_arms[arm_id]
        arm_result = results_by_trajectory[descriptor_arm["trajectory_id"]]
        assert arm_result["pipeline_status"] == "COMPLETE", arm_result
        assert arm_result["validation_status"] == "VALID", arm_result
        trajectory_path = repo / descriptor_arm["trajectory"]
        finalized = trajectory_path.parent / "rml_finalized"
        receipt = verified_receipt(finalized)
        assert receipt["trace_status"] == "available"
        from molgap.research_memory.finalize import prospective_bytes
        assert prospective_bytes(finalized) == original_snapshots[arm_id]
        assert json.loads((finalized / "trajectory.json").read_bytes())["decision"]["final"] is True
        trace_manifest = json.loads((finalized / "trace_manifest.json").read_bytes())
        assert trace_manifest["backtest_eligibility"]["eligible"] is False
        assert (repo / "research_memory/derived").is_dir()
    assert frozen_differences(repo) == []


def test_cli_inspect_output_emits_one_blocked_json_object_and_exit_one(tmp_path, launch_contexts, capsys):
    from molgap import experiment_cli
    spec, package_dir, package_identity, receipt_path, contexts = launch_contexts
    root, expected, _, _ = _write_output(tmp_path, contexts["gptrans_t"], "gptrans-v1")
    (tmp_path / "expectations.json").write_bytes(json_bytes({**expected, "epochs": 3}))
    (tmp_path / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    code = experiment_cli.main([
        "inspect-output", "--spec", str(tmp_path / "spec.json"), "--package", str(package_dir),
        "--expected-package-identity", package_identity, "--receipt", str(receipt_path),
        "--arm", "gptrans_t", "--artifact-root", str(root),
        "--expectations", str(tmp_path / "expectations.json"),
    ])
    assert code == 1
    response = json.loads(capsys.readouterr().out)
    assert response["status"] == "BLOCKED"
    assert any("frozen recipe contract" in blocker for blocker in response["blockers"])


@pytest.mark.parametrize("arm_id,adapter,weights", FAMILY_CASES)
def test_output_session_round_trips_tensor_events_and_native_unknown_cost(
    tmp_path, launch_contexts, arm_id, adapter, weights
):
    context = launch_contexts[4][arm_id]
    root = tmp_path / f"session-{arm_id}"
    contract = tmp_path / f"contract-{arm_id}.json"
    contract.write_bytes(json_bytes(_recipe(context.family_name)).replace(b"\n", b"\r\n"))
    session = FamilyOutputSession(
        root,
        context,
        adapter=adapter,
        contract=contract,
        trajectory_id=f"{context.experiment_id}-{arm_id}",
        metric_semantics=METRIC_SEMANTICS,
    )
    assert b"\r" not in (root / "training_contract.json").read_bytes()
    assert file_digest(root / "training_contract.json") == context.training_recipe_sha256
    session.epoch_finished(
        epoch=1,
        optimizer_step=2,
        sample_presentations=4,
        live_train_metric=2.0,
        live_dev_metric=2.0,
        ema_dev_metric=2.0,
    )
    session.epoch_finished(
        epoch=2,
        optimizer_step=4,
        sample_presentations=8,
        live_train_metric=1.1,
        live_dev_metric=1.0,
        ema_dev_metric=1.0,
    )
    session.selected(
        model_state={"weight": torch.tensor([0.5])},
        epoch=2,
        optimizer_step=4,
        weights=weights,
        prediction_eV=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64),
        target_eV=TARGET,
        source_idx=SOURCE_IDX,
    )
    session.checkpoint(
        model_state={"weight": torch.tensor([0.5])},
        optimizer_state={"state": {}, "param_groups": [{"params": [0], "lr": 0.001}]},
        cursor={"epoch": 2, "next_batch": 0, "sampler_order_sha256": "a" * 64},
        optimizer_step=4,
        sample_presentations=8,
        rng_state={
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": [],
        },
        scheduler_state={"last_epoch": 2} if adapter == "k1-v1" else None,
        ema_state={"weight": torch.tensor([0.5])} if adapter == "gptrans-v1" else None,
    )
    recorder = session.stage.recorder
    recorder.checkpoint_event(
        "checkpoint-before-resume",
        optimizer_step=None,
        sample_presentations=None,
    )
    recorder.resume_event(
        "different-resumed-checkpoint",
        optimizer_step=None,
        sample_presentations=None,
    )
    recorder.checkpoint_event(
        "checkpoint-at-terminal",
        optimizer_step=None,
        sample_presentations=None,
    )
    recorder.terminal_event()

    result = session.complete(runtime=_runtime(context), hardware="synthetic-cpu")

    assert result["status"] == "MECHANICALLY_VERIFIED", result
    trace = load_canonical_trace(root / "canonical_trace.json")
    assert "target_identity" not in result["observed"]
    assert [row["event"] for row in trace["observations"]] == [
        "observation", "observation", "checkpoint", "resume", "checkpoint", "terminal"
    ]
    assert trace["observations"][-2]["optimizer_step"] is None
    assert trace["observations"][-2]["sample_presentations"] is None
    assert result["observed"]["progress"] == {
        "epochs": 2,
        "optimizer_steps": 4,
        "sample_presentations": 8,
    }
    manifest = json.loads((root / "output_manifest.json").read_bytes())
    wall, device = manifest["costs"]
    assert (wall["metric"], wall["status"], wall["semantics"]) == (
        "wall_seconds", "measured", "process_wall"
    )
    assert wall["value"] >= 0
    assert (device["metric"], device["status"], device["value"]) == (
        "device_seconds", "missing", None
    )


@pytest.mark.parametrize("binding_mode", ["pinned", "omitted", "changed_plan", "invalid_binding"])
def test_k1_session_completion_uses_frozen_float32_target_binding(
    tmp_path, repo, launch_contexts, binding_mode
):
    # The retained K1 contract hashes original f32 bytes, not f64 conversions.
    target = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    _, expected, contexts, plan_path, binding = _target_identity_case(
        repo, launch_contexts, target,
        encoding="little-endian-float32-contiguous-raw-bytes",
    )
    context = contexts["neural_atom_k1"]
    root = tmp_path / "k1-f32-session"
    contract = repo / "recipes/neural_atom_k1-target-identity.json"
    frozen_contract_bytes = contract.read_bytes()
    session = FamilyOutputSession(
        root, context, adapter="k1-v1", contract=contract,
        trajectory_id=f"{context.experiment_id}-{context.arm_id}",
        metric_semantics=METRIC_SEMANTICS,
    )
    output_target = target
    prediction = output_target.double() + 1.0
    mae = (prediction - output_target.double()).abs().mean().item()
    for epoch in (1, 2):
        session.epoch_finished(
            epoch=epoch, optimizer_step=epoch * 2,
            sample_presentations=epoch * 4,
            live_train_metric=mae, live_dev_metric=mae,
        )
    session.selected(
        model_state={"weight": torch.tensor([0.5])}, epoch=2,
        optimizer_step=4, weights="live", prediction_eV=prediction,
        target_eV=output_target, source_idx=SOURCE_IDX,
    )
    session.checkpoint(
        model_state={"weight": torch.tensor([0.5])},
        optimizer_state={"state": {}, "param_groups": [{"params": [0], "lr": 0.001}]},
        cursor={"epoch": 2, "next_batch": 0, "sampler_order_sha256": "a" * 64},
        optimizer_step=4, sample_presentations=8,
        rng_state={"python": random.getstate(), "numpy": np.random.get_state(),
                   "torch": torch.get_rng_state(), "cuda": []},
        scheduler_state={"last_epoch": 2},
    )
    if binding_mode == "changed_plan":
        plan_path.write_bytes(plan_path.read_bytes() + b"\n")
    kwargs = {} if binding_mode == "omitted" else {"target_identity": binding}
    if binding_mode == "invalid_binding":
        kwargs["target_identity"] = {"encoding": "little-endian-float32-contiguous-raw-bytes"}

    result = session.complete(runtime=_runtime(context), hardware="synthetic-cpu", **kwargs)

    assert contract.read_bytes() == frozen_contract_bytes
    assert (root / "training_contract.json").read_bytes() == frozen_contract_bytes
    assert file_digest(contract) == context.training_recipe_sha256
    assert session.expected == expected
    if binding_mode == "pinned":
        assert result["status"] == "MECHANICALLY_VERIFIED", result
        assert result["blockers"] == []
        assert result["observed"]["target_identity"]["encoding"] == (
            "little-endian-float32-contiguous-raw-bytes"
        )
        assert result["observed"]["target_identity"]["acceptance_plan_sha256"] == binding.plan_sha256
    else:
        assert result["status"] == "BLOCKED", result
        reason = {
            "omitted": "Development target identity mismatch",
            "changed_plan": "Target identity acceptance plan hash mismatch",
            "invalid_binding": "explicit pinned target identity binding",
        }[binding_mode]
        assert any(reason in blocker for blocker in result["blockers"])


@pytest.mark.parametrize("module,phase,status,allowed", [
    (None, "train", "BLOCKED", False),
    ("molgap.pcqm_k1_scale_runner", "train", "PAUSED", False),
    ("molgap.family_training_runner", "preflight", "PAUSED", False),
    ("molgap.family_training_runner", "train", "PAUSED", True),
])
def test_training_worker_retains_completion_blockers(
    tmp_path, launch_contexts, monkeypatch, module, phase, status, allowed,
):
    import molgap.experiment_execution as execution
    from molgap.experiment_training_worker import main

    spec = launch_contexts[0]
    package = tmp_path / "worker-package"
    package.mkdir()
    (package / "experiment_spec.json").write_text(spec.to_json(), encoding="utf-8")
    launch_path = tmp_path / "worker-launch.json"
    job = {"arm_id": "neural_atom_k1"}
    if module is not None:
        job["module"] = module
    launch_path.write_bytes(json_bytes({
        "jobs": [job],
        "expected_package_identity": "a" * 64,
        "account": "synthetic-account", "run_reference": "synthetic-account/workload-1",
        "prospective_sha256": {"neural_atom_k1": "b" * 64},
    }))
    monkeypatch.setattr(execution, "validate_execution_plan", lambda _spec, jobs: jobs)
    monkeypatch.setattr(execution, "execute_training_phase", lambda **kwargs: {
        "status": status,
        "blockers": [] if allowed else ["Development target identity mismatch", "second blocker"],
    })
    argv = ["--source-root", str(tmp_path), "--package-dir", str(package),
            "--input-root", str(tmp_path), "--output", str(tmp_path / "worker-output"),
            "--launch", str(launch_path), "--arm", "neural_atom_k1", "--phase", phase]
    if allowed:
        main(argv)
        return
    with pytest.raises(RuntimeError) as error:
        main(argv)

    message = str(error.value)
    assert f"arm=neural_atom_k1, phase={phase}, status={status}" in message
    assert "Development target identity mismatch; second blocker" in message


def test_checkpoint_without_completed_observation_cannot_complete(tmp_path, launch_contexts):
    context = launch_contexts[4]["gptrans_t"]
    root = tmp_path / "checkpoint-only-session"
    contract = tmp_path / "checkpoint-only-contract.json"
    contract.write_bytes(json_bytes(_recipe(context.family_name)))
    session = FamilyOutputSession(
        root,
        context,
        adapter="gptrans-v1",
        contract=contract,
        trajectory_id=f"{context.experiment_id}-{context.arm_id}",
        metric_semantics=METRIC_SEMANTICS,
    )
    session.stage.recorder.checkpoint_event(
        "checkpoint-only",
        optimizer_step=None,
        sample_presentations=None,
    )

    with pytest.raises(ValueError, match="without observed training work"):
        session.complete(runtime=_runtime(context), hardware="synthetic-cpu")

    assert not (root / "output_manifest.json").exists()
