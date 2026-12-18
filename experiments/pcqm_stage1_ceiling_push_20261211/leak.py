"""Front-leakage check: frozen C1 gap MAE on train rows, with M1 front (in-sample everywhere) vs n250k front (in-sample <250K, unseen >=250K)."""
import json, sys
import numpy as np
import torch
from score import HERE, LOCAL, ROOT
sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))
from exrbf_train import ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import Cohort, pair_index, sidecar_shards, to_device_pure2d  # noqa: E402
import arms  # noqa: E402
from c1_eval import C1  # noqa: E402
from teacher_fit import M1  # noqa: E402

N250 = "D:/molgap-artifacts/stage1-ceiling-push-20261211/local/n250k/base/final_ema.pt"


@torch.no_grad()
def mae(cohort, rows_all, front, c1, mean, std):
    err = []
    for k in range(0, len(rows_all), 128):
        rows = rows_all[k:k + 128]
        batch = to_device_pure2d(cohort.make_batch(rows))
        indices = pair_index(batch, only_valid=False)
        probs = front(batch, *indices)["probs"]
        gap, _ = c1(batch, delta=c1.dist_in(probs, batch.execution_layout["mask"], indices))
        err.append(np.abs(gap.float().cpu().numpy() * std + mean - cohort.labels[rows]))
    return float(np.concatenate(err).mean() * 1000)


def main():
    torch.cuda.set_per_process_memory_fraction(0.25)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True); c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    shards = sidecar_shards(LOCAL["sidecar"], LOCAL["sidecar"] + "/manifest.json", LOCAL["dev_dir"] + "/manifest.json", LOCAL["dev_dir"])
    cohort = Cohort(LOCAL["fixed"], shards, "train", rows=270000)
    out = {}
    for fname, front in (("m1", arms.load_predictor("base", M1)), ("n250k", arms.load_predictor("base", N250))):
        for tag, lo in (("rows_0_20k", 0), ("rows_250k_270k", 250000)):
            out[f"{fname}_{tag}"] = mae(cohort, np.arange(lo, lo + 20000), front, c1, mean, std)
            print(out, flush=True)
    (HERE / "results" / "leak.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
