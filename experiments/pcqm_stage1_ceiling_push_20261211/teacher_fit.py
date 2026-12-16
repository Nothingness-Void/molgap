"""Teacher fit check: frozen C1 (M1 front) gap MAE on training rows vs dev rows (first N each). Gap between them = how much a distilled student would just copy the labels."""
import json
import sys

import numpy as np
import torch

from score import HERE, LOCAL, ROOT
sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))
from exrbf_train import ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort, pair_index, sidecar_shards, to_device_pure2d  # noqa: E402
import arms  # noqa: E402
from c1_eval import C1  # noqa: E402

M1 = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt"
N = 20000


@torch.no_grad()
def run(cohort, front, c1, mean, std):
    err = np.zeros(cohort.num_rows)
    for cpu, rows in cohort.batches(256):
        batch = to_device_pure2d(cpu)
        indices = pair_index(batch, only_valid=False)
        probs = front(batch, *indices)["probs"]
        gap, _ = c1(batch, delta=c1.dist_in(probs, batch.execution_layout["mask"], indices))
        err[rows] = np.abs(gap.float().cpu().numpy() * std + mean - cohort.labels[rows])
    return float(err.mean() * 1000)


def main():
    torch.cuda.set_per_process_memory_fraction(0.25)
    front = arms.load_predictor("base", M1)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    shards = sidecar_shards(LOCAL["sidecar"], LOCAL["sidecar"] + "/manifest.json",
                            LOCAL["dev_dir"] + "/manifest.json", LOCAL["dev_dir"])
    out = {}
    for role in ("train", "development"):
        out[role + "_gap_mae_meV"] = run(Cohort(LOCAL["fixed"], shards, role, rows=N), front, c1, mean, std)
        print(out, flush=True)
    (HERE / "results" / "teacher_fit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
