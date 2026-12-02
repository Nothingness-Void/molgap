"""Apply the protocol's readout to retrieved outputs. Development rows 500,000-549,999 only; fixed endpoints only
(pass 2P/3 and pass P of the EMA), never a best-pass pick. Usage: analyze.py ROOT [ROOT ...] (each holds <arm>/ dirs)."""
import json
import sys
from pathlib import Path

import numpy as np

REF_100K = {"ppgn": dict(effect=-15.599, late=7.844, mae=182.598, gptt=156.090),
            "sswl": dict(effect=-5.809, late=3.322, mae=189.673, gptt=156.090)}  # meV, accepted 100K screens
GPTT_500K = {"fast_500k_s42": 101.97, "totalbudget_b_16x256": 100.01, "totalbudget_a_12x384": 100.72}  # 60-pass dev MAE, meV
PAIRS = {"ppgn": ("ppgn_matmul", "ppgn_separable"), "sswl": ("sswl_dual", "sswl_single")}


def load(roots):
    arms = {}
    for root in map(Path, roots):
        y = np.load(root / "dev_targets.npy").astype(np.float64)
        for d in root.iterdir():
            if (d / "train_log.jsonl").is_file():
                arms[d.name] = (d, y)
    return arms


def pred(arm, n, arms):
    path = arms[arm][0] / f"dev_preds_pass{n:02d}.npy"
    if not path.exists():  # a hold arm shares passes 1..2P/3 with its base arm
        path = arms[arm.removesuffix("_hold")][0] / path.name
    return np.load(path).astype(np.float64)


def ci(error_a, error_b):
    """Paired row bootstrap (2000, seed 42) of mean(error_a) - mean(error_b), meV."""
    rng, diff = np.random.default_rng(42), error_a - error_b
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return [round(1000 * v, 3) for v in (diff.mean(), *np.percentile(boots, [2.5, 97.5]))]


def main(roots):
    arms, out = load(roots), {}
    err = lambda arm, n: np.abs(pred(arm, n, arms) - arms[arm][1])
    for arm in arms:
        n = len(arms[arm][0].joinpath("train_log.jsonl").read_text().splitlines())
        b = n * 2 // 3
        out[arm] = dict(passes=n, mae_2P3=round(1000 * err(arm, b).mean(), 3), mae_P=round(1000 * err(arm, n).mean(), 3),
                        late_drop_2P3_to_P_meV_with_ci=ci(err(arm, b), err(arm, n)))
    for fam, (cand, ctrl) in PAIRS.items():
        if cand in arms and ctrl in arms:
            n = out[cand]["passes"]
            out[f"{fam}_effect_P_meV_with_ci"] = ci(err(cand, n), err(ctrl, n))
            out[f"{fam}_reference_100K"] = REF_100K[fam]
            out[f"{fam}_ratio_to_gptt_500K"] = {k: round(out[cand]["mae_P"] / v, 3) for k, v in GPTT_500K.items()}
        if f"{cand}_hold" in arms:
            hold = f"{cand}_hold"
            n = out[hold]["passes"]
            out[f"{fam}_hold_vs_anneal_P_meV_with_ci"] = ci(err(hold, n), err(cand, n))
            out[f"{fam}_hold_late_drop_meV_with_ci"] = out[hold]["late_drop_2P3_to_P_meV_with_ci"]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
