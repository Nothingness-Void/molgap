"""End to end: dev gap MAE of the frozen C1 (accepted Expected-RBF back half) fed by a given front half, K=1.

  c1_eval.py --name m1_500k --arch base --ckpt <final_ema.pt> [--base m1_500k]
"""
import argparse
import json
import sys

import numpy as np
import torch

from score import HERE, OUT, ROOT, bootstrap, dev_cohort

sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))

from exrbf_train import ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import pair_index, replicate, to_device_pure2d  # noqa: E402,F401

import arms  # noqa: E402

C1 = ("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/"
      "C1_exrbf_frozen/final_ema.pt")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arch", default="base")
    parser.add_argument("--ckpt", required=True, nargs="+", help="several checkpoints: average their distributions")
    parser.add_argument("--base", default=None)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    fronts = [arms.load_predictor(a, c) for a, c in zip(args.arch.split(","), args.ckpt)]
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    dev = dev_cohort()
    error = np.zeros(dev.num_rows)
    for cpu, rows in dev.batches(256):
        batch = to_device_pure2d(cpu)
        indices = pair_index(batch, only_valid=False)
        probs = sum(front(batch, *indices)["probs"] for front in fronts) / len(fronts)
        gap, _ = c1(batch, delta=c1.dist_in(probs, batch.execution_layout["mask"], indices))
        error[rows] = np.abs(gap.float().cpu().numpy() * std + mean - dev.labels[rows])
    np.save(OUT / f"c1_{args.name}.npy", error)
    out = dict(name=args.name, dev_gap_mae_meV=float(error.mean() * 1000), fronts=len(fronts))
    if args.base:
        reference = np.load(OUT / f"c1_{args.base}.npy")
        out["vs_" + args.base] = bootstrap(reference * 1000, error * 1000, np.ones(dev.num_rows))
    (HERE / "results" / f"c1_{args.name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
