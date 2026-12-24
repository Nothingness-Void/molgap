import hashlib
import json
import tarfile
from pathlib import Path

import torch

from molgap.pcqm_gptrans_v4 import (
    BATCHES_PER_EPOCH,
    EXPECTED_ARCHITECTURE_SHA256,
    EXPECTED_INITIAL_MODEL_SHA256,
    EXPECTED_PARAMETERS,
    PHYSICAL_BATCH,
    SAMPLE_PRESENTATIONS,
    DeterministicEpochBatchSampler,
    FrozenEpochScheduler,
    _forward,
    _make_model,
    _scientific_fields,
    _source_sha256,
    _state_sha256,
    validate_source_archive,
)
from molgap.gptrans import OGBGPTransTiny
from molgap.screen_policy import REFERENCE_MATCH_FIELDS, validate_screen_arm
from molgap.training_reproducibility import configure_fp32_determinism, sha256_file
from types import ModuleType
from unittest.mock import Mock
import pytest
from molgap import gptrans_variants, pcqm_gptrans_v4
from molgap.experiment_spec import ExperimentSpec
from test_experiment_spec import screen_payload
from molgap.gptrans_variants import RelationFlowAttention
from molgap.gptrans import GPTransBlock
from molgap.gptrans_variants import MODES, PairStateNormalizationBlock, normalize_pair


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_model_identity_and_backward():
    configure_fp32_determinism(42)
    model = _make_model()
    assert sum(parameter.numel() for parameter in model.parameters()) == EXPECTED_PARAMETERS
    assert _state_sha256(model) == EXPECTED_INITIAL_MODEL_SHA256
    assert _source_sha256(ROOT / "src/molgap/gptrans.py") == EXPECTED_ARCHITECTURE_SHA256

    x = torch.zeros((6, 9), dtype=torch.long)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 3, 4, 4, 5], [1, 0, 2, 1, 4, 3, 5, 4]], dtype=torch.long
    )
    edge_attr = torch.zeros((edge_index.shape[1], 3), dtype=torch.long)
    batch = type("Batch", (), {})()
    batch.x = x
    batch.edge_index = edge_index
    batch.edge_attr = edge_attr
    batch.batch = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    batch.ptr = torch.tensor([0, 3, 6], dtype=torch.long)
    batch.num_graphs = 2
    from molgap.gptrans_execution_backend import prepare_layout
    prepare_layout(batch)
    prediction = _forward(model, batch)
    assert prediction.shape == (2,)
    assert torch.isfinite(prediction).all()
    prediction.abs().mean().backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_global_sampler_has_only_full_unique_batches():
    first = DeterministicEpochBatchSampler(100_000, 0)
    second = DeterministicEpochBatchSampler(100_000, 0)
    batches = list(first)
    assert batches == list(second)
    assert len(batches) == BATCHES_PER_EPOCH == 781
    assert all(len(batch) == PHYSICAL_BATCH for batch in batches)
    flattened = [index for batch in batches for index in batch]
    assert len(flattened) == len(set(flattened)) == 99_968
    assert SAMPLE_PRESENTATIONS == 5_998_080
    next_epoch = list(DeterministicEpochBatchSampler(100_000, 1))
    assert len(next_epoch) == 781
    assert next_epoch[0] != batches[0]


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


def test_schedule_and_contract_are_frozen():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3, foreach=False)
    scheduler = FrozenEpochScheduler(optimizer)
    assert scheduler.step(0) == 0.00025
    assert scheduler.step(3) == 0.001
    assert scheduler.step(59) == 0.000001
    assert scheduler.state_dict() == {"epoch": 59}

    fields = _scientific_fields()
    assert all(field in fields for field in REFERENCE_MATCH_FIELDS)
    assert fields["tail_batch_policy"] == "drop_last"
    assert fields["sample_exposure"] == SAMPLE_PRESENTATIONS
    assert validate_screen_arm(physical_batch_per_device=128)["effective_batch_per_optimizer_step"] == 128

    contract = json.loads(
        (ROOT / "experiments/pcqm_gptrans_t_100k_v4/training_contract.json").read_text()
    )
    # Historical contracts are immutable, not live-default training recipes.
    for key, value in fields.items():
        if key not in ("execution_policy", "optimizer_fingerprint"):
            assert contract[key] == value
    assert "execution_policy" not in contract
    assert fields["execution_policy"]["adamw_foreach"] is True
    assert fields["optimizer_fingerprint"] != contract["optimizer_fingerprint"]


def test_v4_runner_requires_guards():
    runner = (ROOT / "src/molgap/pcqm_gptrans_v4.py").read_text()
    assert "configure_fp32_determinism" in runner
    assert "validate_runtime_certificate" in runner
    assert "LoopPlan(TRAIN_ROWS, PHYSICAL_BATCH" in runner
    # family_training_core.py is a compatibility alias; the guard lives in its owner.
    core = (ROOT / "src/molgap/training/core.py").read_text()
    assert "Training batch differs from the frozen physical batch" in core


def test_source_archive_is_bound_to_commit_and_inventory(tmp_path):
    payload = tmp_path / "payload.txt"
    payload.write_text("fixed source\n", encoding="utf-8")
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(payload, arcname="payload.txt")
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    payload_sha = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "SOURCE_COMMIT.txt").write_text("abc123\n", encoding="utf-8")
    (tmp_path / "SOURCE_ARCHIVE_SHA256.txt").write_text(
        archive_sha + "\n", encoding="utf-8"
    )
    (tmp_path / "SOURCE_FILES.json").write_text(
        json.dumps({"files": [{"path": "payload.txt", "sha256": payload_sha}]}),
        encoding="utf-8",
    )
    assert validate_source_archive(archive, archive_sha, "abc123") == archive_sha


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
        model = pcqm_gptrans_v4._make_model(variant=variant)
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


@pytest.mark.parametrize("kind", ["callable", "module"])
def test_author_objects_in_declarations_rejected(screen_payload, kind):
    supplied = Mock() if kind == "callable" else ModuleType("author_module")
    screen_payload["arms"][0]["family"]["name"] = supplied
    with pytest.raises(ValueError, match="family.name: expected nonempty trimmed string"):
        ExperimentSpec(screen_payload)
    if kind == "callable":
        supplied.assert_not_called()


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
