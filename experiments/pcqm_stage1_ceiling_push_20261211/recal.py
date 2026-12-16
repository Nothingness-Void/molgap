"""Affine recalibration screen (diagnostic only, dev labels used): label ~ a*pred + b, 2-fold random vs contiguous folds."""
import json
import numpy as np
import torch
from score import HERE, dev_cohort
from teacher_fit import M1, run  # noqa: F401
import sys
from score import ROOT
sys.path.insert(0, str(ROOT / "experiments" / "pcqm_tgt_stage3_exrbf_500k_20261206"))
from exrbf_train import ExpectedRBFDistanceInput  # noqa: E402
from models import TGTNet  # noqa: E402
from sidecar import pair_index, to_device_pure2d  # noqa: E402
import arms  # noqa: E402
from c1_eval import C1  # noqa: E402


@torch.no_grad()
def predict(front, c1, cohort, mean, std):
    pred = np.zeros(cohort.num_rows)
    for cpu, rows in cohort.batches(256):
        batch = to_device_pure2d(cpu)
        indices = pair_index(batch, only_valid=False)
        probs = front(batch, *indices)["probs"]
        gap, _ = c1(batch, delta=c1.dist_in(probs, batch.execution_layout["mask"], indices))
        pred[rows] = gap.float().cpu().numpy() * std + mean
    return pred


def affine(pred, y, tr, te):
    A = np.stack([pred[tr], np.ones(len(tr))], 1)
    # L1 fit via IRLS
    w = np.ones(len(tr))
    for _ in range(30):
        coef = np.linalg.lstsq(A * w[:, None], y[tr] * w, rcond=None)[0]
        r = np.abs(A @ coef - y[tr]); w = 1 / np.sqrt(np.maximum(r, 1e-3))
    return coef, np.abs(coef[0] * pred[te] + coef[1] - y[te])


def main():
    torch.cuda.set_per_process_memory_fraction(0.25)
    front = arms.load_predictor("base", M1)
    saved = torch.load(C1, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True); c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    dev = dev_cohort()
    pred = predict(front, c1, dev, mean, std); y = dev.labels[:dev.num_rows].astype(float)
    n = len(y); base = np.abs(pred - y).mean() * 1000
    res = {"frozen": float(base), "bias_mean_eV": float((pred - y).mean())}
    rng = np.random.default_rng(0); perm = rng.permutation(n)
    for name, folds in (("random", (perm[: n // 2], perm[n // 2:])), ("contiguous", (np.arange(n // 2), np.arange(n // 2, n)))):
        err = np.zeros(n); coefs = []
        for a, b in ((0, 1), (1, 0)):
            coef, e = affine(pred, y, folds[a], folds[b]); err[folds[b]] = e; coefs.append([float(c) for c in coef])
        res[name] = dict(mae_meV=float(err.mean() * 1000), coefs=coefs)
    (HERE / "results" / "recal.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
