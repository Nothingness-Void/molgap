"""Frozen C1 fed by a fine (253-class) front: merged 64-bin input vs native 253-bin Expected-RBF projection, same probabilities.

  c1_native.py --name half_fine --arch half_fine --ckpt <final_ema.pt> [--rows N]
"""
import argparse
import json
import sys

import numpy as np
import torch

from score import HERE, OUT, ROOT, bootstrap, dev_cohort

sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))

from exrbf_train import RBF_CENTERS, RBF_MAX, ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import BIN_CENTERS, DELTA, pair_index, to_device_pure2d  # noqa: E402

import arms  # noqa: E402
from c1_eval import C1  # noqa: E402


def native_forward(enc, phi, p253, mask, indices):
    graph, i, j = indices
    with torch.autocast(p253.device.type, enabled=False):
        base = enc.features(arms.coarse(p253))
        feats = torch.cat((p253 @ phi, base[:, -2:]), dim=-1)
    encoded = enc.mlp(feats)
    delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
    delta[graph, i, j] = delta[graph, j, i] = encoded
    return delta.permute(0, 3, 1, 2)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--ckpt", required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    front = arms.load_predictor(args.arch, args.ckpt)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    enc = c1.dist_in
    centers = torch.cat(((torch.arange(252) + 0.5) * (DELTA / arms.FINE), BIN_CENTERS[-1:])).float().cuda()
    phi = torch.exp(-0.5 * ((centers.clamp(0, RBF_MAX)[:, None] - enc.centers) / (RBF_MAX / (RBF_CENTERS - 1))).square())
    dev = dev_cohort()
    err = {k: np.zeros(dev.num_rows) for k in ("merged", "native")}
    for cpu, rows in dev.batches(256):
        batch = to_device_pure2d(cpu)
        indices = pair_index(batch, only_valid=False)
        p253 = front(batch, *indices)["fine"]
        mask = batch.execution_layout["mask"]
        for k, delta in (("merged", enc(arms.coarse(p253), mask, indices)), ("native", native_forward(enc, phi, p253, mask, indices))):
            gap, _ = c1(batch, delta=delta)
            err[k][rows] = np.abs(gap.float().cpu().numpy() * std + mean - dev.labels[rows])
    out = {k: float(v.mean() * 1000) for k, v in err.items()}
    out["native_minus_merged"] = bootstrap(err["merged"] * 1000, err["native"] * 1000, np.ones(dev.num_rows))
    (HERE / "results" / f"c1native_{args.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
