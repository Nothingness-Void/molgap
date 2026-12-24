"""Synthetic fault injection: no molecular assets, GPU or scientific execution."""
from copy import deepcopy

import pytest
import torch

from molgap.family_training_session import validate_session_resume
from molgap.family_training_session import FamilyTrainingSession
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_kernel import make_family_optimizer
from molgap.gptrans_execution_hotpath import BoundForeachEMA
from molgap.gptrans_execution_tuning import ExecutionTuning
from test_family_training_session import SyntheticKernel, assert_equal, events, make_session


@pytest.mark.parametrize("family", ("gptrans_t",))
def test_deleted_known_touched_moment_is_rejected_before_any_restore(family):
    log = events()
    first = make_session(family, development=False, schedule_kind="cosine_step", events=log)
    first.run(should_pause=lambda: True)
    state = deepcopy(log["checkpoint"][-1])
    assert 0 in state["optimizer"]["state"]
    del state["optimizer"]["state"][0]
    fresh = make_session(family, development=False, schedule_kind="cosine_step", events=events())
    before = deepcopy(fresh.state_dict())
    try:
        with pytest.raises(ValueError, match="moments"):
            validate_session_resume(fresh.recipe, state)
        with pytest.raises(ValueError, match="moments"):
            fresh.load_state_dict(state)
        # Even a rewritten participation list cannot delete required base moments.
        state["cursor"]["optimizer_state_ids"].remove(0)
        with pytest.raises(ValueError, match="moments"):
            fresh.load_state_dict(state)
        assert_equal(before, fresh.state_dict())
    finally:
        fresh.close()


def conditional_session(log, *, touched=False):
    template = make_session("gptrans_t", development=False, schedule_kind="cosine_step", events=events())
    recipe = template.recipe
    data = template.loaders.data
    template.close()
    kernel = SyntheticKernel(recipe)
    base = kernel.model[:3]
    kernel.model.add_module("conditional", torch.nn.Linear(1, 1))
    kernel.optimizer = make_family_optimizer(recipe, kernel.model.parameters())
    kernel.ema = BoundForeachEMA(kernel.model, recipe.ema_decay)
    def forward(batch):
        value = base(batch.source_idx.float().reshape(-1, 1) / 257.)
        if touched:
            value = value + kernel.model.conditional(value) * 0.
        return value.reshape(-1)
    kernel.forward = forward
    return FamilyTrainingSession(kernel, FamilyLoaders(recipe, data, ExecutionTuning(training_workers=0)),
        checkpoint=lambda progress, state: log.append(deepcopy(state)),
        selected=lambda *args: None, pass_finished=lambda *args: None)


def test_gptrans_requires_moments_even_for_conditional_parameters():
    log = []
    first = conditional_session(log)
    first.run(should_pause=lambda: True)
    state = log[-1]
    assert len(state["optimizer"]["state"]) == 4
    assert len(state["optimizer"]["param_groups"][0]["params"]) == 6
    fresh = conditional_session([])
    try:
        with pytest.raises(ValueError, match="missing required optimizer moments"):
            fresh.load_state_dict(state)
    finally:
        fresh.close()
    log = []
    touched = conditional_session(log, touched=True)
    touched.run(should_pause=lambda: True)
    state = log[-1]
    assert len(state["optimizer"]["state"]) == 6
    fresh = conditional_session([], touched=True)
    try:
        moment = state["optimizer"]["state"].pop(4)
        with pytest.raises(ValueError, match="lost acknowledged optimizer moments"):
            fresh.load_state_dict(state)
        state["optimizer"]["state"][4] = moment
        fresh.load_state_dict(state)
    finally:
        fresh.close()
