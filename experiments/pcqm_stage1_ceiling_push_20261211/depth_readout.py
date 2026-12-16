"""Two-depth readout screen: cache C1 graph states at several blocks on dev, 2-fold fit the readout head, compare last-block-only vs mean of two depths (shared head).
Dev-only inference screen: any positive result still needs a retrain of C1 before it counts."""
import json
import sys

import numpy as np
import torch
from torch import nn

from score import HERE, LOCAL, ROOT, dev_cohort
sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))
from exrbf_train import ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import pair_index, to_device_pure2d  # noqa: E402
import arms  # noqa: E402
from c1_eval import C1  # noqa: E402
from teacher_fit import M1  # noqa: E402

DEPTHS = (9, 11)  # 0-based block indices; 11 = last


@torch.no_grad()
def cache():
    front = arms.load_predictor("base", M1)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    blocks = c1.backbone.blocks
    print("blocks", len(blocks), flush=True)
    store = {}
    hooks = [blocks[d].register_forward_hook(
        lambda m, a, out, d=d: store.__setitem__(d, torch.cat((out[0][:, 0], out[1][:, :, 0, 0]), -1).float())) for d in DEPTHS]
    dev = dev_cohort()
    z = {d: np.zeros((dev.num_rows, 0)) for d in DEPTHS}
    zs = {d: [None] * dev.num_rows for d in DEPTHS}
    target = np.zeros(dev.num_rows)
    gap0 = np.zeros(dev.num_rows)
    for cpu, rows in dev.batches(256):
        batch = to_device_pure2d(cpu)
        indices = pair_index(batch, only_valid=False)
        probs = front(batch, *indices)["probs"]
        g, _ = c1(batch, delta=c1.dist_in(probs, batch.execution_layout["mask"], indices))
        gap0[rows] = g.float().cpu().numpy()
        target[rows] = (dev.labels[rows] - mean) / std
        for d in DEPTHS:
            for r, v in zip(rows, store[d].cpu().numpy()):
                zs[d][r] = v
    for h in hooks:
        h.remove()
    Z = {d: torch.tensor(np.stack(zs[d])) for d in DEPTHS}
    return c1, Z, torch.tensor(target, dtype=torch.float32), gap0, mean, std


def fit(c1, Z, y, train, test, depths, epochs=60, lr=3e-4):
    head = nn.Sequential(*[type(m)(*([m.in_features, m.out_features] if isinstance(m, nn.Linear) else [])) if isinstance(m, nn.Linear) else m
                           for m in c1.backbone.readout]) if False else __import__("copy").deepcopy(c1.backbone.readout)
    head = head.cuda().train()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(0)
    X = {d: Z[d].cuda() for d in depths}
    yy = y.cuda()
    for _ in range(epochs):
        perm = train[torch.randperm(len(train), generator=g)]
        for k in range(0, len(perm), 512):
            b = perm[k:k + 512].cuda()
            pred = sum(head(X[d][b]).squeeze(-1) for d in depths) / len(depths)
            loss = (pred - yy[b]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    head.eval()
    with torch.no_grad():
        t = test.cuda()
        pred = sum(head(X[d][t]).squeeze(-1) for d in depths) / len(depths)
        return (pred - yy[t]).abs().cpu().numpy()


def main():
    c1, Z, y, gap0, mean, std = cache()
    n = len(y)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    folds = (perm[: n // 2], perm[n // 2:])
    res = {"frozen_mae_meV": float(np.abs(gap0 - y.numpy()).mean() * std * 1000)}
    for name, depths in (("last", (11,)), ("two_depth", (9, 11))):
        errs = np.zeros(n)
        for a, b in ((0, 1), (1, 0)):
            errs[folds[b].numpy()] = fit(c1, Z, y, folds[a], folds[b], depths)
        res[name + "_mae_meV"] = float(errs.mean() * std * 1000)
        res["_e_" + name] = errs
        print(name, res[name + "_mae_meV"], flush=True)
    d = (res.pop("_e_two_depth") - res.pop("_e_last")) * std * 1000
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, n, n)].mean() for _ in range(1000)]
    res["two_minus_last_meV"] = dict(delta=float(d.mean()), ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))])
    (HERE / "results" / "depth_readout.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
