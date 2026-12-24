"""JSON transport regression checks; no accelerators or scientific inputs."""
import json
import os
from collections import UserDict
from pathlib import Path

import pytest

from molgap import training_reproducibility as owner
from molgap import experiment_preflight as preflight
import torch
from molgap.experiment_family_workflow import _finite_tree
from molgap.training_reproducibility import _batch_finite_tensor_failures, assert_finite_state_dict, finite_validation_scope
from copy import deepcopy
from molgap.training_reproducibility import nonfinite_tensor_keys
import sys
import subprocess
from types import SimpleNamespace
from molgap import training_reproducibility as runtime


@pytest.mark.parametrize("value", [{"rows": []}, UserDict({"epoch": 1}), [],
                                 [{"epoch": 1, "train_seconds": 2.5}]])
def test_atomic_json_roundtrip(tmp_path, value):
    path = tmp_path / "nested" / "execution_times.json"
    owner.atomic_json(path, value)
    expected = dict(value) if isinstance(value, UserDict) else value
    assert json.loads(path.read_text()) == expected
    assert path.read_text() == json.dumps(expected, indent=2) + "\n"
    assert not path.with_name("." + path.name + ".tmp").exists()


@pytest.mark.parametrize("value", ["text", None, 1, (("epoch", 1),),
                                 [{"unserializable": object()}]])
def test_bad_json_preserves_previous_file(tmp_path, value):
    path = tmp_path / "timings.json"
    owner.atomic_json(path, {"previous": True})
    before = path.read_bytes()
    with pytest.raises(TypeError):
        owner.atomic_json(path, value)
    assert path.read_bytes() == before
    assert not path.with_name("." + path.name + ".tmp").exists()


@pytest.mark.parametrize("writer", [owner.atomic_json, preflight._atomic], ids=["training", "preflight"])
def test_replace_failure_preserves_previous_file_and_cleans_temp(tmp_path, monkeypatch, writer):
    path = tmp_path / "timings.json"
    writer(path, {"previous": True})
    before = path.read_bytes()
    primary = OSError("synthetic replace failure")

    def failed_replace(*args):
        raise primary

    with monkeypatch.context() as failed:
        failed.setattr(owner.os, "replace", failed_replace)
        with pytest.raises(OSError, match="synthetic replace failure"):
            writer(path, [{"epoch": 1}])
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]

    if writer is preflight._atomic:
        cleanup = PermissionError("synthetic cleanup denied")

        def failed_unlink(*args, **kwargs):
            raise cleanup

        with monkeypatch.context() as failed:
            failed.setattr(owner.os, "replace", failed_replace)
            failed.setattr(Path, "unlink", failed_unlink)
            with pytest.raises(OSError, match="synthetic replace failure") as caught:
                writer(path, [{"epoch": 1}])
        assert caught.value is primary
        assert caught.value.cleanup_error is cleanup
        assert path.read_bytes() == before
        for temporary in tmp_path.glob(".preflight-*"):
            temporary.unlink()

    if os.name == "nt":
        # An ordinary live reader reproduces Windows' actual rename denial.
        # No retry may turn an unsuccessful publication into a reported success.
        with path.open("rb"):
            with pytest.raises(PermissionError) as denied:
                writer(path, [{"epoch": 1}])
        assert denied.value.winerror == 5
        assert path.read_bytes() == before
        assert list(tmp_path.iterdir()) == [path]


# Checkpoint finite checks: fail closed, reuse only unchanged successful tensors.


def test_finite_tree_accepts_mixed_supported_tensor_kinds_and_aliases() -> None:
    base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    shared = base[:, ::2]
    state = {
        "model": {"weights": shared, "alias": shared},
        "optimizer": {
            "step": torch.tensor(2, dtype=torch.int64),
            "flag": torch.tensor(True, dtype=torch.bool),
            "empty": torch.empty(0, dtype=torch.float64),
            "complex": torch.tensor([1 + 2j], dtype=torch.complex64),
        },
        "cursor": [1.0, (2.0,)],
    }

    _finite_tree(state, "checkpoint")
    assert_finite_state_dict(state["model"], label="model")


def test_finite_validation_scope_reuses_only_unchanged_successful_tensors(monkeypatch) -> None:
    first = torch.ones(2)
    second = torch.zeros(2)
    original_isfinite = torch.isfinite
    calls = 0

    def counted_isfinite(value):
        nonlocal calls
        calls += 1
        return original_isfinite(value)

    monkeypatch.setattr(torch, "isfinite", counted_isfinite)
    with finite_validation_scope():
        _finite_tree({"first": first, "second": second}, "checkpoint")
        assert_finite_state_dict({"first": first, "second": second}, label="model")
        assert calls == 2
        first.add_(1.0)
        _finite_tree({"first": first}, "checkpoint")
        assert calls == 3
    _finite_tree({"first": first}, "checkpoint")
    assert calls == 4


def test_finite_validation_scope_does_not_cache_inference_tensors(monkeypatch) -> None:
    with torch.inference_mode():
        value = torch.ones(2)
    original_isfinite = torch.isfinite
    calls = 0

    def counted_isfinite(tensor):
        nonlocal calls
        calls += 1
        return original_isfinite(tensor)

    monkeypatch.setattr(torch, "isfinite", counted_isfinite)
    with finite_validation_scope():
        _finite_tree({"value": value}, "checkpoint")
        _finite_tree({"value": value}, "checkpoint")
    assert calls == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for device-batched validation")
def test_accelerated_validation_batches_host_observation_and_handles_mixed_inputs(monkeypatch) -> None:
    base = torch.arange(24, device="cuda", dtype=torch.float32).reshape(4, 6)
    shared_view = base[:, ::2]
    entries = [
        (0, "cpu", torch.ones(2)),
        (1, "gpu-noncontiguous", shared_view),
        (2, "gpu-empty", torch.empty(0, device="cuda", dtype=torch.complex64)),
        (3, "gpu-integer", torch.ones(2, device="cuda", dtype=torch.int64)),
        (4, "gpu-alias", shared_view),
    ]
    original_isfinite = torch.isfinite
    calls = 0

    def counted_isfinite(value):
        nonlocal calls
        calls += 1
        return original_isfinite(value)

    monkeypatch.setattr(torch, "isfinite", counted_isfinite)
    assert _batch_finite_tensor_failures(entries) == []
    # The repeated alias is checked once; no failure means no diagnostic pass.
    assert calls == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for device-batched validation")
def test_accelerated_validation_reports_first_failure_path() -> None:
    state = {
        "model": {"finite": torch.ones(2, device="cuda")},
        "optimizer": {
            "first_bad": torch.tensor([1.0, float("nan")], device="cuda"),
            "later_bad": torch.tensor([float("inf")], device="cuda"),
        },
    }

    with pytest.raises(ValueError, match=r"Nonfinite checkpoint state: checkpoint\.optimizer\.first_bad"):
        _finite_tree(state, "checkpoint")


# Checkpoint finite checks: every branch and failure order stay the same.


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["model", "optimizer", "ema", "cursor"])
def test_all_checkpoint_tensor_branches_still_reject_nonfinite(field, bad):
    state = {"model": {"weight": torch.ones(3)}, "optimizer": {"state": {
        0: {"step": torch.tensor(1.), "exp_avg": torch.ones(3)}}},
        "ema": {"weight": torch.ones(3)}, "cursor": {"pending_absolute": [torch.tensor(1.)]}}
    state[field] = {"bad": [torch.tensor(bad)]}
    with pytest.raises(ValueError, match="Nonfinite checkpoint state: checkpoint." + field + ".bad"):
        _finite_tree(state, "checkpoint")


@pytest.mark.parametrize("host_first", [False, True])
def test_first_failure_keeps_tree_order_across_host_and_tensor(host_first):
    items = [("tensor", torch.tensor(float("inf"))), ("host", float("nan"))]
    if host_first:
        items.reverse()
    with pytest.raises(ValueError, match="checkpoint." + items[0][0] + "$"):
        _finite_tree(dict(items), "checkpoint")


def test_colliding_display_paths_and_list_labels_do_not_hide_failed_tensors():
    with pytest.raises(ValueError, match=r"checkpoint.a.b$"):
        _finite_tree({"a.b": torch.ones(1), "a": {"b": torch.tensor(float("nan"))}}, "checkpoint")
    with pytest.raises(ValueError, match=r"checkpoint.list$"):
        _finite_tree({"list": (torch.ones(1), [torch.tensor(float("inf"))])}, "checkpoint")


def test_no_success_cache_can_hide_mutated_optimizer_or_metrics():
    state = {"optimizer": {"exp_avg": torch.ones(3)}, "cursor": [torch.tensor(1.)]}
    _finite_tree(state, "checkpoint")
    state["optimizer"]["exp_avg"][1] = float("nan")
    with pytest.raises(ValueError, match=r"checkpoint.optimizer.exp_avg$"):
        _finite_tree(state, "checkpoint")
    state["optimizer"]["exp_avg"].fill_(0)
    state["cursor"][0].fill_(float("inf"))
    with pytest.raises(ValueError, match=r"checkpoint.cursor$"):
        _finite_tree(state, "checkpoint")


def test_cpu_scalar_checks_are_batched_by_dtype_without_precision_conversion(monkeypatch):
    state = {"large64": torch.tensor(1e100, dtype=torch.float64),
        "bad32": torch.tensor(float("nan")), "good32": torch.tensor(1., requires_grad=True),
        "integer": torch.tensor(3), "boolean": torch.tensor(True),
        "complex": torch.tensor(complex(1, float("inf"))), "empty": torch.empty(0)}
    before, calls = deepcopy(state), []
    original = torch.isfinite
    def check(value):
        calls.append((value.dtype, tuple(value.shape)))
        return original(value)
    monkeypatch.setattr(torch, "isfinite", check)
    assert nonfinite_tensor_keys(state) == ["bad32", "complex"]
    assert calls.count((torch.float32, (2,))) == 1
    assert (torch.float32, ()) not in calls
    assert torch.equal(state["large64"], before["large64"])
    assert state["good32"].grad is None


def test_alias_keys_and_metadata_keep_the_mapping_api_order():
    bad = torch.tensor(float("nan"))
    assert nonfinite_tensor_keys({"metadata": "fixture", "first": bad,
                                  "good": torch.tensor(1.), "alias": bad}) == ["first", "alias"]


def test_heterogeneous_finite_state_and_bytes_remain_unchanged(tmp_path):
    state = {"model": {"w": torch.randn(3, requires_grad=True)}, "optimizer": {"step": torch.tensor(4.)},
        "cursor": {"metrics": [torch.tensor(0., dtype=torch.float64), torch.tensor(2.)]},
        "rng": torch.tensor([1, 2], dtype=torch.uint8), "flags": torch.tensor([False, True]),
        "empty": torch.empty(0), "metadata": (None, 1, "finite", .25)}
    before = tmp_path / "before.pt"
    after = tmp_path / "after.pt"
    # A shared file name keeps Torch's archive prefix identical for byte comparison.
    target = tmp_path / "state.pt"
    torch.save(state, target)
    before.write_bytes(target.read_bytes())
    _finite_tree(state, "checkpoint")
    torch.save(state, target)
    after.write_bytes(target.read_bytes())
    assert before.read_bytes() == after.read_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native accelerator validation is separate")
@pytest.mark.parametrize("branch", ["model", "optimizer", "ema", "cursor"])
def test_native_gpu_nonfinite_still_reports_first_path(branch):
    state = {branch: {"good": torch.ones(3, device="cuda"),
        "bad": torch.tensor(float("nan"), device="cuda")}, "later_host": float("inf")}
    with pytest.raises(ValueError, match="checkpoint." + branch + ".bad$"):
        _finite_tree(state, "checkpoint")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native accelerator validation is separate")
def test_native_host_failure_before_gpu_failure_keeps_original_priority():
    with pytest.raises(ValueError, match=r"checkpoint.host$"):
        _finite_tree({"host": float("nan"), "gpu": torch.tensor(float("inf"), device="cuda")}, "checkpoint")


# Host-neutral compatibility of the shared runtime.


def test_runtime_manifest_retains_vendored_ogb_observation(monkeypatch):
    monkeypatch.setitem(sys.modules, "ogb", SimpleNamespace(__version__="fixture"))
    monkeypatch.setenv("MOLGAP_OGB_SOURCE_SHA256", "a" * 64)
    monkeypatch.setattr(runtime, "_installed_distributions", lambda: ["fixture==1"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    record = runtime.build_runtime_manifest({"seed": 42})
    assert record["external_runtime_artifacts"]["ogb"] == {
        "version": "fixture", "source_archive_sha256": "a" * 64}
    identity = record.pop("runtime_fingerprint")
    assert runtime.canonical_fingerprint(record) == identity


def test_safe_checkpoint_api_restores_native_numpy_rng_without_unsafe_fallback(tmp_path):
    state = runtime.capture_rng_state()
    path = tmp_path / "state.pt"
    torch.save({"rng_state": state, "model": {"weight": torch.ones(2)}}, path)
    restored = runtime.safe_cpu_torch_load(path)
    assert torch.equal(restored["model"]["weight"], torch.ones(2))
    assert restored["rng_state"]["numpy"][1].tolist() == state["numpy"][1].tolist()


def test_ema_import_order_and_legacy_default_are_independent_of_trainers(tmp_path):
    import ast
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "src/molgap/foreach_ema.py").read_text())
    assert not any(isinstance(node, ast.ImportFrom) and node.module == "pcqm_gptrans_v4"
                   for node in ast.walk(tree))
    for first in ("gptrans_execution_hotpath", "pcqm_gptrans_v4"):
        subprocess.run([sys.executable, "-I", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from importlib import import_module; import_module('molgap.' + sys.argv[2]); "
            "import torch; from molgap.gptrans_execution_hotpath import BoundForeachEMA; "
            "from molgap.pcqm_gptrans_v4 import ExponentialMovingAverage; "
            "assert BoundForeachEMA is ExponentialMovingAverage; "
            "assert ExponentialMovingAverage(torch.nn.Linear(1, 1)).decay == .9999",
            str(root / "src"), first], cwd=tmp_path, check=True, capture_output=True, text=True)
