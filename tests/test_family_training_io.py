"""Synthetic CPU checks for observed curves, checkpoint IO and capture teardown."""

import pytest

from test_family_training_session import events, make_session


@pytest.mark.parametrize("schedule", ["cosine_step", "cosine_epoch", "warmup_cosine_epoch"])
def test_pass_metrics_separate_used_lr_from_scheduler_next(schedule):
    log = events()
    session = make_session("gptrans_t", development=True, schedule_kind=schedule, events=log)
    step, used = session.kernel.step, []
    def record(*args, **kwargs):
        used.append(session.kernel.optimizer.param_groups[0]["lr"])
        return step(*args, **kwargs)
    session.kernel.step = record
    session.run()
    for index, (_, metrics) in enumerate(log["passes"]):
        assert metrics["learning_rates_used"] == [used[index * 2 + 1]]
    assert log["passes"][-1][1]["scheduler_next_learning_rates"] == [session.kernel.optimizer.param_groups[0]["lr"]]
