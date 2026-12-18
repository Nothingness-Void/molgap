"""Frozen C1 with the pair encoder averaged over distance bins (E[GELU(a_k + shift)]) instead of GELU(E[a]); inference-only screen on dev."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from score import HERE, ROOT, bootstrap, dev_cohort, OUT
sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))
from exrbf_train import ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import pair_index, to_device_pure2d  # noqa: E402
import arms  # noqa: E402
from c1_eval import C1  # noqa: E402
from teacher_fit import M1  # noqa: E402


@torch.no_grad()
def main():
    front = arms.load_predictor("base", M1)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    enc = c1.dist_in
    first, act, last = enc.mlp[0], enc.mlp[1], enc.mlp[2]
    a = F.linear(enc.rbf_table, first.weight[:, :64], first.bias)  # (64 bins, C)
    dev = dev_cohort()
    err = {"mean_first": np.zeros(dev.num_rows), "bin_avg": np.zeros(dev.num_rows)}
    for cpu, rows in dev.batches(256):
        batch = to_device_pure2d(cpu)
        indices = pair_index(batch, only_valid=False)
        p = front(batch, *indices)["probs"].float()
        mask = batch.execution_layout["mask"]
        graph, i, j = indices
        u = enc.features(p)[:, -2:]
        shift = F.linear(u, first.weight[:, 64:])
        hid = torch.zeros(len(p), a.shape[1], device=p.device)
        for k in range(0, len(p), 20000):
            s = slice(k, k + 20000)
            hid[s] = (p[s, :, None] * act(a[None] + shift[s, None, :])).sum(1)
        encoded_bin = last(hid)
        for name, encoded in (("mean_first", enc.mlp(enc.features(p))), ("bin_avg", encoded_bin)):
            delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
            delta[graph, i, j] = delta[graph, j, i] = encoded
            gap, _ = c1(batch, delta=delta.permute(0, 3, 1, 2))
            err[name][rows] = np.abs(gap.float().cpu().numpy() * std + mean - dev.labels[rows])
    out = {k: float(v.mean() * 1000) for k, v in err.items()}
    out["bin_avg_minus_mean_first"] = bootstrap(err["mean_first"] * 1000, err["bin_avg"] * 1000, np.ones(dev.num_rows))
    (HERE / "results" / "binavg.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
