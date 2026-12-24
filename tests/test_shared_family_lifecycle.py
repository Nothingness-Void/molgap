"""Synthetic same-runtime state/BN/EMA resume and portable output acceptance."""
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from molgap.family_training_core import optimizer_update
from molgap.family_training_kernel import FamilyKernel, make_family_optimizer
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_session import FamilyTrainingSession
from molgap.family_training_state import CalibrationPolicy, source_order_sha256
from molgap.gptrans_execution_hotpath import BoundForeachEMA, ReusedWeightView
from molgap.gptrans_execution_tuning import ExecutionTuning
from test_family_training_session import assert_equal, events, make_session


class StateKernel(FamilyKernel):
    def __init__(self, recipe):
        self.recipe, self.device = recipe, torch.device("cpu")
        self.model = self.make_clean_model()
        self.optimizer = make_family_optimizer(recipe, self.model.parameters())
        self.ema = BoundForeachEMA(self.model, recipe.ema_decay)
        self.auxiliary_emas = {}
        self.weight_view = ReusedWeightView()

    def make_clean_model(self):
        return torch.nn.Sequential(torch.nn.Linear(1, 3), torch.nn.BatchNorm1d(3),
                                   torch.nn.Dropout(.2), torch.nn.Linear(3, 1))

    def forward(self, batch, *, model=None):
        return (self.model if model is None else model)(batch.source_idx.float().reshape(-1, 1) / 257.).reshape(-1)

    def step(self, batch, *, check_finite):
        def objective():
            absolute = (self.forward(batch) - (batch.y.reshape(-1) - self.recipe.target_mean_eV) /
                        self.recipe.target_std_eV).abs()
            return absolute.mean(), (absolute.detach().sum(), int(batch.num_graphs))
        loss, (absolute, rows) = optimizer_update(self.model, self.optimizer, objective,
            clip_norm=self.recipe.gradient_clip, check_finite=check_finite)
        self.training_state.update_raw_ema()
        return loss, absolute, rows


def clean_session(family, development, log):
    template = make_session(family, development=development, schedule_kind="cosine_step", events=events())
    data = template.loaders.data
    policy = CalibrationPolicy(template.recipe.dataset.manifest_sha256, "3" * 64,
        source_order_sha256(torch.arange(128)), 1)
    recipe = replace(template.recipe, clean_bn=policy,
        selection="best-development-clean-ema" if development else "final-clean-ema")
    template.close()
    return FamilyTrainingSession(StateKernel(recipe), FamilyLoaders(recipe, data, ExecutionTuning(training_workers=0)),
        checkpoint=lambda progress, state: log["checkpoint"].append(deepcopy(state)),
        selected=lambda *args: log["selected"].append(deepcopy(args)),
        pass_finished=lambda *args: log["passes"].append(deepcopy(args)))


@pytest.mark.parametrize("family", ("gptrans_t",))
@pytest.mark.parametrize("development", [False, True])
@pytest.mark.parametrize("pause_step", [1, 3])
def test_clean_state_midpass_resume_matches_all_state_and_metrics(family, development, pause_step):
    direct_log, split_log = events(), events()
    direct = clean_session(family, development, direct_log)
    direct.run()
    first = clean_session(family, development, split_log)
    first.run(should_pause=lambda: first.kernel.training_state.raw_revision >= pause_step)
    retained = split_log["checkpoint"][-1]
    if development and pause_step == 3:
        assert retained["cursor"]["weight_state"]["clean"]["stale"]
    restored = clean_session(family, development, split_log)
    restored.load_state_dict(retained)
    restored.run()
    assert_equal(direct.state_dict(), restored.state_dict())
    assert_equal(direct_log["passes"], split_log["passes"])
    assert_equal(direct_log["selected"], split_log["selected"])
    component = restored.state_dict()["cursor"]["weight_state"]
    assert component["raw_revision"] == restored.recipe.optimizer_steps
    assert component["clean"] is not None and not component["clean"]["stale"]
    assert all(selected[1] == "clean-ema" for selected in split_log["selected"])


@pytest.mark.parametrize("defect", ["revision", "identity", "buffer"])
def test_corrupt_clean_resume_rejects_without_partial_mutation(defect):
    log = events()
    first = clean_session("gptrans_t", True, log)
    first.run(should_pause=lambda: first.kernel.training_state.raw_revision >= 3)
    state = deepcopy(log["checkpoint"][-1])
    component = state["cursor"]["weight_state"]
    if defect == "revision":
        component["raw_revision"] += 1
    elif defect == "identity":
        component["clean"]["calibration"]["policy_identity"] = "0" * 64
    else:
        component["clean"]["model"]["1.running_mean"].add_(1)
    fresh = clean_session("gptrans_t", True, events())
    before = deepcopy(fresh.state_dict())
    try:
        with pytest.raises(ValueError):
            fresh.load_state_dict(state)
        assert_equal(before, fresh.state_dict())
    finally:
        fresh.close()
