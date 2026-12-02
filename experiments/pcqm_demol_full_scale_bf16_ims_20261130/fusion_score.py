"""Pre-registered fusion scorer: equal-weight candidate+GPT-T s42 vs GPT-T s42+s43 on tail_holdout_v1.

Reads saved per-row predictions only (no model, no labels beyond the files' own truth_ev).
Usage: python fusion_score.py CANDIDATE_PRED.pt   (dry run: any saved tail prediction file)
"""
import hashlib, json, sys
import numpy as np
import torch

P = "D:/molgap-artifacts/tail_eval_full_minus_tail_20261115/preds/gptrans_minus_tail_{}_tail_holdout_v1.pt"
SHA = {"s42": "fb172dbdaa7cc62ceca8c7d0dd73ad15431a7b2ae6d67850050f4c986c5391b5",
       "s43": "38add7b00b8e806834b516edb81427c1f321aa748459ab49478a0b38a0d96671"}
REF_MEV, N_BOOT, SEED, KEEP_DELTA = 85.34934371709824, 2000, 42, -1.0


def load(path, sha=None):
    raw = open(path, "rb").read()
    if sha and hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"sha mismatch {path}")
    d = torch.load(path, map_location="cpu", weights_only=True)
    return d["pred_ev"].double().numpy(), d["truth_ev"].double().numpy()


def main(cand_path):
    s42, y = load(P.format("s42"), SHA["s42"])
    s43, y43 = load(P.format("s43"), SHA["s43"])
    cand, yc = load(cand_path)
    assert len(y) == 128606 and np.array_equal(y, y43) and np.array_equal(y, yc), "row/label identity mismatch"
    ref_err = np.abs((s42 + s43) / 2 - y)
    cand_err = np.abs((cand + s42) / 2 - y)
    assert abs(ref_err.mean() * 1000 - REF_MEV) < 1e-4, ref_err.mean() * 1000
    rng = np.random.default_rng(SEED)
    delta = np.empty(N_BOOT)
    n = len(y)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        delta[i] = (cand_err[idx].mean() - ref_err[idx].mean()) * 1000
    d = (cand_err.mean() - ref_err.mean()) * 1000
    lo, hi = np.percentile(delta, [2.5, 97.5])
    out = {"ref_mev": ref_err.mean() * 1000, "ensemble_mev": cand_err.mean() * 1000, "delta_mev": d,
           "ci95_two_sided": [lo, hi], "verdict": "KEEP" if d <= KEEP_DELTA and hi < 0 else "NULL",
           "single_mev": np.abs(cand - y).mean() * 1000,
           "err_corr_with_s42": float(np.corrcoef(cand - y, s42 - y)[0, 1])}
    print(json.dumps(out, indent=1))


main(sys.argv[1])
