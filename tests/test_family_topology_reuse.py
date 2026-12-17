"""Exact CPU topology reuse; synthetic inputs only, no native speed claim."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from molgap import gptrans_bond_local as local
from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_execution_backend import (
    bind_model_layout, prepare_layout, prepared_forward, prepared_shortest_path,
)


@pytest.fixture(autouse=True)
def restore_cpu_runtime():
    rng, threads = torch.get_rng_state(), torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)


def synthetic_batch(empty=False):
    graphs = []
    for nodes in (1, 2, 4):
        edge = torch.stack((torch.arange(nodes - 1), torch.arange(1, nodes)))
        edge = torch.cat((edge, edge.flip(0)), 1)
        if empty:
            edge = torch.empty(2, 0, dtype=torch.long)
        graphs.append(Data(x=torch.zeros(nodes, 9, dtype=torch.long), edge_index=edge,
                           edge_attr=torch.zeros(edge.shape[1], 3, dtype=torch.long)))
    return Batch.from_data_list(graphs)


class RebuiltMaskLayout:
    """Test-only oracle for the previous per-mixer mask expression."""
    def __init__(self, layout):
        self.layout = layout

    def __getattr__(self, name):
        return getattr(self.layout, name)

    @property
    def key_padding_mask(self):
        return ~self.layout.valid.unsqueeze(1)


def assert_tree_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree_equal(a, b)
    else:
        assert left == right


class RepeatedTargetsGPTrans(local.BondLocalGPTrans):
    """Test-only oracle retaining the prior per-layer integer expression."""
    def forward(self, x, edge_index, edge_attr, batch, random_walk_pe=None):
        node, pair, padding = self._dense_inputs(x, edge_index, edge_attr, batch)
        graph, source, target = self._local_edges(edge_index, batch, len(x))
        edges = (graph, source + 1, target + 1)
        for block in self.blocks:
            node, pair = block(node, pair, padding, edges)
        return self.readout(torch.cat((node[:, 0], pair[:, :, 0, 0]), -1))


def small_local_model(cls):
    model = OGBGPTransTiny(node_channels=16, pair_channels=4, num_layers=3,
        num_heads=2, shortest_path_cap=6, dropout=.2, drop_path=.1)
    model.__class__ = cls
    model.blocks = torch.nn.ModuleList(local.BondLocalBlock(block, channels=16,
        pair_channels=4) for block in model.blocks)
    for block in model.blocks:
        torch.nn.init.normal_(block.output.weight, std=.1)
    return bind_model_layout(model)


@pytest.mark.parametrize("empty", [False, True])
def test_local_targets_once_keeps_two_updates_and_rng(empty, monkeypatch):
    torch.manual_seed(123)
    oracle = small_local_model(RepeatedTargetsGPTrans)
    candidate = small_local_model(local.BondLocalGPTrans)
    candidate.load_state_dict(oracle.state_dict())
    batch = prepare_layout(synthetic_batch(empty))
    rng = torch.get_rng_state().clone()
    original = local._flat_bond_targets
    counts = []
    def counted(*args):
        counts.append(None)
        return original(*args)
    monkeypatch.setattr(local, "_flat_bond_targets", counted)
    results, builds = [], []
    for model in (oracle, candidate):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=True)
        torch.set_rng_state(rng)
        counts.clear()
        steps = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            output = prepared_forward(model, batch)
            output.square().mean().backward()
            gradients = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            steps.append(deepcopy((output.detach(), gradients, model.state_dict(), optimizer.state_dict(),
                                  torch.get_rng_state())))
        builds.append(len(counts))
        results.append(steps)
    assert builds == [6, 2]
    assert_tree_equal(*results)
    assert not hasattr(candidate, "_execution_layout")


@pytest.mark.parametrize("nodes", [1, 2, 4, 9])
@pytest.mark.parametrize("cap", [1, 3, 20])
def test_simple_path_bound_matches_original_capped_reachability(nodes, cap):
    torch.manual_seed(123)
    adjacency = torch.rand(5, nodes, nodes) < .3
    # Include directed cycles, self-loops, edgeless graphs and disconnected padding.
    adjacency[0].zero_()
    valid = torch.arange(nodes)[None, :] < torch.arange(1, 6).clamp_max(nodes)[:, None]
    pair_mask = valid[:, :, None] & valid[:, None, :]
    adjacency &= pair_mask
    model = SimpleNamespace(shortest_path_cap=cap)
    expected = OGBGPTransTiny._shortest_path(model, adjacency, pair_mask)
    calls = []
    original = torch.bmm
    from unittest.mock import patch
    def counted(*args):
        calls.append(None)
        return original(*args)
    with patch.object(torch, "bmm", counted):
        actual = prepared_shortest_path(model, adjacency, pair_mask)
    assert torch.equal(actual, expected)
    assert len(calls) == max(0, min(cap, nodes - 1) - 1)


def test_retained_local_model_parameter_identity_is_unchanged(monkeypatch):
    from molgap.v4_runtime import state_dict_sha256
    cuda_seeds = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", cuda_seeds.append)
    rng = torch.get_rng_state().clone()
    model = local.make_bond_local_model()
    assert not cuda_seeds
    assert torch.equal(rng, torch.get_rng_state())
    assert sum(parameter.numel() for parameter in model.parameters()) == 5_871_201
    assert state_dict_sha256(model.state_dict()) == (
        "a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b")


def test_bond_local_backbone_init_follows_the_experiment_seed():
    """U6: seed 42 is bit-identical to the old fixed backbone; any other seed now changes the init."""
    from types import SimpleNamespace
    from molgap.gptrans_bond_local import construct_family_model
    from molgap.gptrans_bond_pair_norm import construct_family_model as pair_norm
    from molgap.v4_runtime import state_dict_sha256
    digest = lambda build, seed: state_dict_sha256(build(SimpleNamespace(seed=seed), None).state_dict())  # noqa: E731
    old_seed42 = "a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b"  # the pinned hash of the old fixed backbone
    assert digest(construct_family_model, 42) == old_seed42
    assert digest(construct_family_model, 43) != old_seed42
    assert digest(construct_family_model, 43) == digest(construct_family_model, 43)
    assert digest(pair_norm, 43) != digest(pair_norm, 42)
