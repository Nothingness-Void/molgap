"""Exact, bounded CPU regressions for operation removal, not speed claims."""
from copy import deepcopy
import os

import pytest
import torch

from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_execution_backend import prepared_shortest_path
from molgap.training_reproducibility import sum_scalar_metrics
from test_family_training_session import events, make_session


@pytest.mark.parametrize("cap", [1, 2, 20])
@pytest.mark.parametrize("maximum", [1, 7, 18])
def test_shortest_path_keeps_exact_codes_and_skips_impossible_expansions(monkeypatch, cap, maximum):
    generator = torch.Generator().manual_seed(42)
    adjacency = torch.rand(3, maximum, maximum, generator=generator) > .8
    mask = torch.ones_like(adjacency)
    if maximum > 1:
        mask[-1, -1, :] = False
        mask[-1, :, -1] = False
        adjacency[-1, -1, :] = False
        adjacency[-1, :, -1] = False
    model = type("DistanceOwner", (), {"shortest_path_cap": cap})()
    calls = []
    native = torch.bmm
    def bmm(left, right):
        calls.append(True)
        return native(left, right)
    monkeypatch.setattr(torch, "bmm", bmm)
    expected = OGBGPTransTiny._shortest_path(model, adjacency, mask)
    assert len(calls) == cap
    calls.clear()
    rng = torch.get_rng_state().clone()
    actual = prepared_shortest_path(model, adjacency, mask)
    assert len(calls) == max(0, min(cap, maximum - 1) - 1)
    assert torch.equal(expected, actual) and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_metric_prefix_only_transfers_new_scalars_and_keeps_reporting_order(monkeypatch, dtype):
    session = make_session("neural_atom_k1", development=False, schedule_kind="cosine_step", events=events())
    values = [torch.tensor(value, dtype=dtype) for value in (1e12, .125, 3.25, 1e-6, .5)]
    calls = []
    native = torch.Tensor.cpu
    def transfer(value, *args, **kwargs):
        calls.append(value.numel())
        return native(value, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "cpu", transfer)
    try:
        session.pending_absolute = values[:2]
        first = session._cursor(session.kernel.optimizer.state_dict())
        assert calls == [2]
        first["pending_absolute"][0].zero_()
        session.pending_absolute.extend(values[2:])
        second = session._cursor(session.kernel.optimizer.state_dict())
        assert calls == [2, 3]
        assert torch.equal(torch.stack(second["pending_absolute"]), torch.stack(values))
        assert sum_scalar_metrics(session._metric_host) == sum_scalar_metrics(values)
        assert len(session._metric_host) == 5 and session.pending_absolute == []
    finally:
        session.close()


