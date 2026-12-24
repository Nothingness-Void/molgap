"""molgap.front_back on CPU and made-up molecules: a same-seed run repeats, and pause + resume changes nothing."""
import numpy as np
import torch

from molgap.front_back import run
from molgap.front_back.data import Batches, Cohort, add_polar_h
from molgap.front_back.engine import Engine
from molgap.front_back.model import TGTNet


def cohort(molecules=8):
    """Chains of 3-5 carbons with random coordinates, shaped like the loaded fixed shards."""
    rng = np.random.default_rng(0)
    sizes = rng.integers(3, 6, molecules)
    result = object.__new__(Cohort)
    result.xptr = np.r_[0, sizes.cumsum()]
    result.eptr = np.r_[0, (2 * (sizes - 1)).cumsum()]
    result.x = np.tile(np.array([5, 0, 4, 5, 2, 0, 2, 0, 0], np.int32), (int(sizes.sum()), 1))
    result.edge = np.concatenate([np.array([[i, i + 1], [i + 1, i]], np.int32).T.reshape(2, -1)
                                  for n in sizes for i in range(n - 1)], axis=1)
    result.bond = np.zeros((result.edge.shape[1], 3), np.int32)
    result.pos = rng.random((int(sizes.sum()), 3)).astype(np.float32) * 3
    result.labels = rng.random(molecules).astype(np.float32) * 5
    result.valid = np.ones(molecules, bool)
    result.num_rows, result.role, result.start = molecules, "train", 0
    return result


def train(stage, out, pause=False, **models):
    cfg = run.config(stage, dict(passes=2, batch_size=4, **({"half": True} if stage == "front" else {})))
    data = cohort()
    torch.manual_seed(cfg["seed"])
    batches = Batches(data, cfg["batch_size"], keep=True)
    extra = dict(truth=data.labels, data={}) if stage == "back" else {}
    job = run.TASKS[stage](cfg, batches, (2.5, 1.0), "cpu", **extra, **models)
    calls = []
    engine = Engine(job, cfg, out, "cpu")
    engine.run(batches, stop=lambda: pause and bool(calls.append(1)) or len(calls) > 1)
    return engine, job


def equal(a, b):
    return all(torch.equal(value, b[key]) for key, value in a.items())


def test_pause_and_resume_equals_an_uninterrupted_run(tmp_path):
    whole, _ = train("front", tmp_path / "whole")
    paused, _ = train("front", tmp_path / "parts", pause=True)
    assert paused.completed == 1
    resumed, _ = train("front", tmp_path / "parts")
    assert resumed.completed == 2 and equal(whole.model.state_dict(), resumed.model.state_dict())
    assert equal(whole.ema.state_dict(), resumed.ema.state_dict())
    assert all(key.startswith("core.") for key in whole.model.state_dict())  # the stored half fronts' names


def test_back_repeats_and_writes_predictions(tmp_path):
    def once(name):
        torch.manual_seed(1)
        engine, job = train("back", tmp_path / name, front=TGTNet("m1"), pretrained=TGTNet("m2"))
        job.finalize(engine)
        return engine

    first, second = once("a"), once("b")
    assert equal(first.model.state_dict(), second.model.state_dict())
    with np.load(tmp_path / "a" / "dev_predictions.npz") as saved:
        assert saved["k1_single"].shape == (8,) and saved["k8_m1_dropout_draws_eV"].shape == (8, 8)


def test_polar_h_adds_one_node_per_hydrogen():
    data = cohort(2)
    atoms, edges = int(data.xptr[-1]), int(data.eptr[-1])
    add_polar_h(data, dict(polar_parent=torch.tensor([0]), polar_pos=torch.zeros(1, 3),
                           polar_ptr=torch.tensor([0, 1, 1])))
    assert (int(data.xptr[-1]), int(data.eptr[-1])) == (atoms + 1, edges + 2)
    assert data.x[0, 4] == 1 and data.make_batch(np.array([0, 1])).x.shape[0] == atoms + 1
