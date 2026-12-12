"""Frozen C1 (accepted Expected-RBF back half) + accepted M1 front half: signed dev gap predictions, K=1.

Read-only use of the accepted checkpoints and the main-checkout code. Writes dev predictions and labels (eV).
Dev rows [500000, 550000) only; no tail, official valid or test.
"""
import sys
from pathlib import Path

import numpy as np

S3 = Path("D:/文档/molgap/experiments/pcqm_tgt_stage3_exrbf_500k_20261206")
sys.path.insert(0, str(S3))
import runtime as rt  # noqa: E402
import torch  # noqa: E402
import exrbf_train as ex  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort  # noqa: E402

C1 = ("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/"
      "C1_exrbf_frozen/final_ema.pt")
OUT = "D:/molgap-artifacts/electronic-aux-20261212/c1_dev.npz"


def main():
    torch.cuda.set_per_process_memory_fraction(0.3)
    import argparse
    parser = argparse.ArgumentParser()
    rt.add_inputs(parser, "m1")
    args = parser.parse_args([])
    shards = rt.load_shards(args)
    dev = Cohort(args.fixed, shards, "development")
    m1 = rt.accepted_model("m1", args.m1)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    norm = tuple(saved["identity"]["task"]["norm"])
    batches = list(rt.Batches(dev, 256))
    pred = ex.predictions(m1, c1, batches, norm, 1)[0]
    label = dev.labels.astype(np.float64)
    print("dev gap MAE meV", float(np.abs(pred - label).mean() * 1000), "rows", len(pred))
    np.savez(OUT, pred=pred, label=label)


if __name__ == "__main__":
    main()
