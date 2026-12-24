import torch

from molgap.family_model_ops import make_gptrans_backbone
from molgap.gptrans import OGBGPTransTiny
from unittest.mock import Mock
import pytest
from molgap import gptrans_variants
from molgap.gptrans_variants import RelationFlowAttention
from molgap.gptrans import GPTransBlock
from molgap.gptrans_variants import MODES, PairStateNormalizationBlock, normalize_pair


def test_local_edge_offsets_match_bincount_reference():
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    edge_index = torch.tensor(
        [[0, 1, 3, 4, 5, 8], [1, 2, 4, 3, 8, 5]], dtype=torch.long
    )
    edge_batch, edge_src, edge_dst = OGBGPTransTiny._local_edges(
        edge_index, batch, int(batch.numel())
    )
    counts = torch.bincount(batch, minlength=3)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)[:-1]))
    local = torch.arange(batch.numel()) - offsets[batch]
    assert torch.equal(edge_batch, batch[edge_index[0]])
    assert torch.equal(edge_src, local[edge_index[0]])
    assert torch.equal(edge_dst, local[edge_index[1]])


# GPTrans adapter contracts (synthetic; no datasets or training).




@pytest.fixture
def synthetic_inputs():
    # Unequal graph sizes exercise attention padding as well as connected edges.
    edge_index = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]], dtype=torch.long)
    return {
        "x": torch.zeros((5, 9), dtype=torch.long),
        "edge_index": edge_index,
        "edge_attr": torch.zeros((edge_index.shape[1], 3), dtype=torch.long),
        "batch": torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
    }


@pytest.mark.parametrize("variant,helper", [
    ("pair_prenorm", "normalize_pair"), ("centered_logits", "center_valid_logits"),
])
def test_real_addon_executes_in_every_block_and_receives_gradients(
    synthetic_inputs, monkeypatch, variant, helper,
):
    operation = Mock(wraps=getattr(gptrans_variants, helper))
    monkeypatch.setattr(gptrans_variants, helper, operation)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = make_gptrans_backbone(variant)
    assert len(model.blocks) == 12
    for block in model.blocks:
        assert type(block.attention) is RelationFlowAttention
        assert block.attention.variant == variant

    # Eval disables stochastic depth/dropout; autograd remains active for every block.
    model.eval()
    prediction = model(**synthetic_inputs)
    assert prediction.shape == (2, 1)
    assert torch.isfinite(prediction).all()
    assert operation.call_count == len(model.blocks)
    prediction.sum().backward()
    for index, block in enumerate(model.blocks):
        for name, parameter in block.attention.named_parameters():
            assert parameter.grad is not None, (index, name)
            assert torch.isfinite(parameter.grad).all(), (index, name)
        assert torch.count_nonzero(block.attention.qkv.weight.grad) > 0, index
        assert torch.count_nonzero(block.attention.pair_to_node.weight.grad) > 0, index
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


# GPTrans pair-state normalization.


def test_pair_normalization_modes_are_registered() -> None:
    assert {"pair_update_norm", "pair_post_norm"}.issubset(MODES)


def test_parameter_free_block_preserves_parameter_identity() -> None:
    reference = GPTransBlock(32, 8, 4, 0.0, 0.0, 1.0)
    candidate = PairStateNormalizationBlock(
        32, 8, 4, 0.0, 0.0, 1.0, variant="pair_update_norm"
    )
    candidate.load_state_dict(reference.state_dict(), strict=True)
    assert list(reference.state_dict()) == list(candidate.state_dict())
    assert sum(p.numel() for p in reference.parameters()) == sum(
        p.numel() for p in candidate.parameters()
    )


def test_pair_normalization_is_per_pair_across_channels() -> None:
    pair = torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3)
    normalized = normalize_pair(pair)
    channel_mean = normalized.permute(0, 2, 3, 1).mean(dim=-1)
    assert torch.allclose(channel_mean, torch.zeros_like(channel_mean), atol=1e-6)
