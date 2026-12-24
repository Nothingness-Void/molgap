"""Synthetic CPU regressions for shared-family telemetry and worker relays."""

import numpy as np
import pytest
import torch

from molgap.training_logging import TrainingLogPolicy


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert isinstance(right, type(left)) and len(left) == len(right)
        for before, after in zip(left, right):
            assert_tree_equal(before, after)
    else:
        assert left == right


@pytest.mark.parametrize("policy", [
    TrainingLogPolicy(),
    TrainingLogPolicy("batches", 3),
    TrainingLogPolicy("seconds", 2.5),
])
def test_logging_policy_accepts_only_exact_supported_shapes(policy):
    assert TrainingLogPolicy.from_dict(policy.to_dict()) == policy


@pytest.mark.parametrize("value", [
    {"mode": "batches", "interval": True},
    {"mode": "seconds", "interval": float("nan")},
    {"mode": "unknown", "interval": 1},
    {"mode": "epoch"},
])
def test_explicit_logging_policy_rejects_malformed_values(value):
    with pytest.raises((TypeError, ValueError)):
        TrainingLogPolicy.from_dict(value)
