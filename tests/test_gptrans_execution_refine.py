"""Synthetic CPU equivalence and fail-closed producer checks, not native evidence."""
from copy import deepcopy
import os

import pytest
import torch

from molgap.family_training_kernel import FamilyKernel
from molgap.family_training_recipe import FamilyRecipe, ScheduleSpec
from molgap.family_training_data import DatasetSelection
from molgap.gptrans_bond_local import BondLocalBlock
from test_family_training_kernel import initial_states, synthetic_batch
from test_family_training_session import make_session, events, assert_equal


_DEVICES = ("cpu", "cuda") if os.environ.get("MOLGAP_EXECUTION_TEST_DEVICE") == "cuda" else ("cpu",)


@pytest.fixture
def _strict_algorithms(monkeypatch):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


class _EchoBlock(torch.nn.Module):
    def forward(self, node, pair, padding):
        return node, pair


def test_gptrans_fill_scope_restores_policy_on_transfer_failure(initial_states, monkeypatch):
    path, digest = initial_states["gptrans_t"]
    recipe = FamilyRecipe("gptrans_t", "reference", 42, digest,
        DatasetSelection("synthetic.json", "2" * 64, False), 128, 0, 1,
        .001, .01, ScheduleSpec("cosine_epoch", 1), "final-live", "torch-pass-randperm", 1,
        target_mean_eV=0., target_std_eV=1., torch_version=str(torch.__version__).split("+", 1)[0])
    enabled = torch.are_deterministic_algorithms_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        kernel = FamilyKernel(recipe, path, device="cpu")
        def fail(*args, **kwargs):
            assert torch.utils.deterministic.fill_uninitialized_memory is False
            raise RuntimeError("synthetic transfer failure")
        monkeypatch.setattr(kernel, "_gptrans_batch", fail)
        with pytest.raises(RuntimeError, match="synthetic transfer"):
            kernel.step(synthetic_batch(), check_finite=True)
        assert torch.utils.deterministic.fill_uninitialized_memory is True
        assert torch.are_deterministic_algorithms_enabled()
        kernel.close()
    finally:
        torch.use_deterministic_algorithms(enabled)
        torch.utils.deterministic.fill_uninitialized_memory = fill


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("empty", [True, False])
def test_local_in_place_sum_matches_functional_values_and_all_gradients(empty, device, _strict_algorithms):
    with torch.random.fork_rng(devices=[0] if device == "cuda" else []):
        torch.manual_seed(12)
        actual = BondLocalBlock(_EchoBlock(), channels=8, pair_channels=3).to(device)
        torch.nn.init.normal_(actual.output.weight, std=.1)
        torch.nn.init.normal_(actual.output.bias, std=.1)
        expected = deepcopy(actual)
        node = torch.randn(2, 6, 8, requires_grad=True, device=device)
        pair = torch.randn(2, 3, 6, 6, requires_grad=True, device=device)
        reference_node, reference_pair = node.detach().clone().requires_grad_(), pair.detach().clone().requires_grad_()
        graph = torch.tensor([] if empty else [0, 0, 0, 1, 1], dtype=torch.long, device=device)
        source = torch.tensor([] if empty else [1, 2, 3, 1, 2], dtype=torch.long, device=device)
        target = torch.tensor([] if empty else [2, 2, 2, 2, 3], dtype=torch.long, device=device)
        padding = torch.zeros(2, 1, 1, 6, dtype=torch.bool, device=device)
        output, output_pair = actual(node, pair, padding, (graph, source, target))
        clean = expected.norm(reference_node)
        messages = expected.output(expected.message(torch.cat((clean[graph, source],
            clean[graph, target], reference_pair[graph, :, source, target]), -1)))
        update = torch.index_add(reference_node.new_zeros(12, 8), 0, graph * 6 + target, messages)
        reference_output = reference_node + update.view_as(reference_node)
        (output.square().sum() + output_pair.square().sum()).backward()
        (reference_output.square().sum() + reference_pair.square().sum()).backward()
        assert_equal(output, reference_output)
        assert_equal(node.grad, reference_node.grad)
        assert_equal(pair.grad, reference_pair.grad)
        assert_equal({name: value.grad for name, value in actual.named_parameters()},
                     {name: value.grad for name, value in expected.named_parameters()})


def test_selection_borrows_one_ema_view_without_changing_state_or_metrics():
    results, counts = [], []
    for reuse in (False, True):
        log = events()
        session = make_session("gptrans_t", development=True, schedule_kind="cosine_step", events=log)
        original_evaluate, original_use = session.kernel.evaluate, session.kernel.weight_view.use
        swaps = []
        def use(*args, **kwargs):
            swaps.append(1)
            return original_use(*args, **kwargs)
        session.kernel.weight_view.use = use
        if not reuse:
            def previous_selection_view(loaders, *, on_evaluation=None):
                result = original_evaluate(loaders)
                with session.kernel.weight_view.use(session.kernel.model, session.kernel.ema, "ema"):
                    on_evaluation(result)
                return result
            session.kernel.evaluate = previous_selection_view
        session.run()
        results.append((deepcopy(session.state_dict()), log))
        counts.append(len(swaps))
    assert_equal(*results)
    assert counts == [4, 2]


def test_evaluation_observer_failure_restores_live_weights_and_view():
    session = make_session("gptrans_t", development=True, schedule_kind="cosine_step", events=events())
    before = deepcopy(session.kernel.model.state_dict())
    for value in session.kernel.ema.state.values():
        if value.is_floating_point():
            value.add_(1.)
    def failed(result):
        assert session.kernel.weight_view.busy
        raise OSError("synthetic publication failure")
    try:
        with pytest.raises(OSError, match="synthetic publication"):
            session.kernel.evaluate(session.loaders, on_evaluation=failed)
        assert not session.kernel.weight_view.busy
        assert_equal(before, session.kernel.model.state_dict())
    finally:
        session.close()


def test_legacy_evaluation_adapter_fails_before_any_optimizer_update():
    session = make_session("gptrans_t", development=True, schedule_kind="cosine_step", events=events())
    session.kernel.evaluate = lambda loaders: None
    before = deepcopy(session.kernel.model.state_dict())
    with pytest.raises(TypeError, match="on_evaluation"):
        session.run()
    assert session.progress.optimizer_step == 0 and session.closed
    assert not session.kernel.optimizer.state
    assert_equal(before, session.kernel.model.state_dict())


def test_evaluation_adapter_cannot_silently_discard_the_selection_observer():
    session = make_session("gptrans_t", development=True, schedule_kind="cosine_step", events=events())
    original = session.kernel.evaluate
    session.kernel.evaluate = lambda loaders, **kwargs: original(loaders)
    with pytest.raises(RuntimeError, match="observed result"):
        session.run()
    assert session.best is None and session.selected_step is None
