"""CPU check: step-0 equality, gradients on every added weight, the real ExpectedTask path, batch redraw."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
argparse.ArgumentParser(description=__doc__).parse_args()
sys.path.insert(0, str(HERE))
import addons_chain as chain_module  # noqa: E402

chain_module.owner(chain_module.POLAR, "polar_chain").patch(None)
import torch  # noqa: E402
import models  # noqa: E402
import sidecar  # noqa: E402


def batch_of(sizes):
    x, edges, ptr = [], [], [0]
    rng = np.random.default_rng(0)
    for n in sizes:
        x.append(np.stack([rng.integers(0, 2, 9) for _ in range(n)]))
        for a in range(n - 1):
            edges += [(ptr[-1] + a, ptr[-1] + a + 1), (ptr[-1] + a + 1, ptr[-1] + a)]
        ptr.append(ptr[-1] + n)
    edge_index = torch.tensor(np.array(edges).T)
    total = ptr[-1]
    batch = sidecar.Batch(x=torch.tensor(np.concatenate(x)), edge_index=edge_index,
                          edge_attr=torch.zeros((edge_index.shape[1], 3), dtype=torch.long),
                          y=torch.tensor([5.0, 6.0, 4.0][:len(sizes)]), ptr=torch.tensor(ptr),
                          batch=torch.tensor(np.repeat(np.arange(len(sizes)), sizes)),
                          pos=torch.tensor(rng.normal(size=(total, 3)), dtype=torch.float32),
                          valid_mol=torch.ones(len(sizes), dtype=torch.bool))
    return sidecar.prepare_layout(batch)


batch = batch_of([7, 4, 9])
ex = chain_module.patch("structure")
torch.manual_seed(0)
m1, m3 = models.TGTNet("m1").eval(), models.TGTNet("m2").eval()
torch.nn.init.normal_(m3.dist_in.mlp[2].weight, std=0.05)  # pretrained M2 is non-zero here; a fresh one is zero
reference = models.TGTNet("m2").eval()
reference.load_state_dict(m3.state_dict())
converted = ex.ExpectedRBFDistanceInput.from_pretrained(reference.dist_in)
reference.dist_in = converted
cfg = ex.train_config()
task = ex.ExpectedTask(cfg, (5.0, 1.0), [], m1, m3, ex.ARMS[0], {}, None)
indices = ex.pair_index(batch, only_valid=False)
with torch.no_grad():
    probs = ex.pair_log_probs(m1, batch, indices).exp()
    want = reference(batch, delta=reference.dist_in(probs, batch.execution_layout["mask"], indices))
    got = task.model.eval()(batch, delta=task.model.dist_in(probs, batch.execution_layout["mask"], indices))
assert torch.equal(want[0], got[0]) and torch.equal(want[1], got[1]), float((want[0] - got[0]).abs().max())
print("step0 identical")
task.model.train()
loss, _ = task.loss(batch, None, 0)
loss.backward()
missing = [n for n, p in task.model.named_parameters()
           if any(k in n for k in ("edge_gate", "degree_scale", "centrality", "walk_encoder"))
           and (p.grad is None or float(p.grad.abs().sum()) == 0)]
assert not missing, missing
print("all added weights have gradients; identity", task.identity()["addons"])
assert not any("edge_gate" in n for n, _ in task.m1.named_parameters())
walk = chain_module.owner(HERE / "addons.py", "a").return_probabilities(
    (torch.tensor([0, 0]), torch.tensor([1, 2]), torch.tensor([2, 1])), 1, 2, torch.float32)
assert torch.equal(walk[0, 0], torch.tensor([0.0, 1.0] * 8)), walk

import runtime as rt  # noqa: E402

sizes = np.array([3, 5, 3, 5, 3, 5, 3, 5])
cohort = SimpleNamespace(num_rows=8, sizes=lambda: sizes, make_batch=lambda rows: rows)
train = rt.Batches(cohort, 2)
seen = []
engine = SimpleNamespace(seed_pass=lambda epoch: None)


def fake_run(engine, batches, *a, **k):
    for epoch in range(3):
        engine.seed_pass(epoch)
        seen.append([tuple(r) for r in batches.rows])
        assert sorted(np.concatenate(batches.rows).tolist()) == list(range(8))
        assert [int(sizes[r].max()) for r in batches.rows] == sorted(int(sizes[r].max()) for r in batches.rows)


ex.ExpectedEngine.run = fake_run  # the lane wraps whatever run is there
chain_module.patch("recipe")
ex.ExpectedEngine.run(engine, train)
assert len({str(x) for x in seen}) > 1
print("redraw ok")
