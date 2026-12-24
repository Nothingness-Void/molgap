"""Small synthetic input/backend checks; no retained models or datasets."""
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from molgap.gptrans_execution_backend import prepare_layout, assert_static_dataset, prepared_shortest_path
from molgap.gptrans import OGBGPTransTiny


def batch():
    return Batch.from_data_list([
        Data(x=torch.tensor([[1], [2]]), edge_index=torch.tensor([[0, 1], [1, 0]]),
             edge_attr=torch.tensor([[1], [1]]), y=torch.tensor([.2]), source_idx=torch.tensor([100000])),
        Data(x=torch.tensor([[3], [4], [5]]), edge_index=torch.tensor([[0, 1], [1, 0]]),
             edge_attr=torch.tensor([[2], [2]]), y=torch.tensor([.3]), source_idx=torch.tensor([100001]))])


def test_layout_matches_pyg_and_edges():
    b = prepare_layout(batch())
    layout = b.execution_layout
    dense, mask = to_dense_batch(b.x, b.batch)
    result = b.x.new_zeros((layout['batch_size'] * layout['max_nodes'], 1))
    result[layout['flat_index']] = b.x
    assert torch.equal(result.view_as(dense), dense)
    assert torch.equal(layout['mask'], mask)
    assert tuple(x.tolist() for x in layout['edges']) == ([0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0])


def test_layout_rejects_intergraph_bond():
    b = batch(); b.edge_index[1, 0] = 2
    with pytest.raises(ValueError, match='crosses'):
        prepare_layout(b)


def test_layout_rejects_unordered_membership():
    b = batch(); b.batch[0] = 1
    with pytest.raises(ValueError, match='membership'):
        prepare_layout(b)


def test_static_dataset_rejects_transform():
    with pytest.raises(ValueError, match='transforms'):
        assert_static_dataset(SimpleNamespace(transform=lambda x: x))


def test_execution_ema_import_does_not_require_k1_profile():
    import subprocess
    import sys

    # A fresh interpreter prevents an earlier test import masking the missing mount.
    code = (
        "import sys; "
        "sys.modules['molgap.pcqm_k1_pair_token_batch_profile'] = None; "
        "sys.modules['molgap.pcqm_gptrans_step_profile'] = None; "
        "from molgap.gptrans_execution_hotpath import BoundForeachEMA; "
        "from molgap.gptrans_execution_backend import backend; "
        "assert callable(BoundForeachEMA.update)"
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# Operation removal keeps exact results (not a speed claim).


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
