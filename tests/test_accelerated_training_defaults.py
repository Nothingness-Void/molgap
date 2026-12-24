"""Default-entry wiring and synthetic arithmetic; no real roles or accelerator."""

import pytest
import torch
from torch_geometric.data import Batch, Data

from molgap.gptrans_execution_backend import bind_model_layout, prepare_layout, prepared_forward


def synthetic_batch():
    return prepare_layout(Batch.from_data_list([
        Data(x=torch.zeros(n, 9, dtype=torch.long),
             edge_index=torch.tensor([[0, 1], [1, 0]]) if n > 1 else torch.empty(2, 0, dtype=torch.long),
             edge_attr=torch.zeros(2 if n > 1 else 0, 3, dtype=torch.long))
        for n in (1, 2, 4)]))


def test_fast_input_assembly_preserves_outputs_gradients_and_rng(monkeypatch):
    from molgap import gptrans
    from molgap.gptrans import OGBGPTransTiny
    from torch_geometric import utils
    from molgap.training_reproducibility import configure_fp32_determinism
    configure_fp32_determinism(42)
    model = OGBGPTransTiny(node_channels=16, pair_channels=8, num_layers=2,
                          num_heads=4, dropout=.1)
    batch = synthetic_batch()
    initial_rng = torch.get_rng_state().clone()
    outputs = []
    for accelerated in (False, True):
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(initial_rng)
        if accelerated:
            bind_model_layout(model)
            assembly = model._dense_inputs
            assembly_calls = []

            def forbidden(*args, **kwargs):
                pytest.fail("Prepared input assembly synchronized or rebuilt categorical dense inputs")

            def observed_assembly(*args, **kwargs):
                assembly_calls.append(True)
                # Keep the observation inside input assembly; later model blocks
                # and the parity assertions retain their ordinary tensor APIs.
                with monkeypatch.context() as scoped:
                    scoped.setattr(torch.Tensor, "item", forbidden)
                    scoped.setattr(torch, "equal", forbidden)
                    scoped.setattr(utils, "to_dense_batch", forbidden)
                    scoped.setattr(gptrans, "to_dense_batch", forbidden)
                    return assembly(*args, **kwargs)

            model._dense_inputs = observed_assembly
            prediction = prepared_forward(model, batch)
            assert assembly_calls == [True]
        else:
            prediction = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch).view(-1)
        prediction.sum().backward()
        outputs.append((prediction.detach().clone(),
            {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None},
            torch.get_rng_state().clone()))
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert outputs[0][1].keys() == outputs[1][1].keys()
    assert all(torch.equal(outputs[0][1][k], v) for k, v in outputs[1][1].items())
    assert torch.equal(outputs[0][2], outputs[1][2])
    assert not hasattr(model, "_execution_layout")


def test_unprepared_batch_fails_before_model_execution():
    with pytest.raises(ValueError, match="CPU-prepared"):
        prepared_forward(None, object())
