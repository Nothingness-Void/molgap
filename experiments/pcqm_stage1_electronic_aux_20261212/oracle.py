"""Stage B oracle: do true xtb labels of the DFT conformer explain the frozen-C1 dev residual?

Run after align.py has produced aligned_05*.npz for dev rows. 2-fold cross-fit by molecule, GBM, paired bootstrap.
"""
import glob
import json
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ART = "D:/molgap-artifacts/electronic-aux-20261212"
base = np.load(f"{ART}/c1_dev.npz")
yhat, y = base["pred"], base["label"]
files = sorted(glob.glob(f"{ART}/xtb/aligned_05*.npz"))
parts = [dict(np.load(f)) for f in files]
usable = np.concatenate([p["usable"] for p in parts])
assert len(usable) == len(y) == 50000, len(usable)


from feat import FEATURES, GROUPS, per_mol  # noqa: E402

X = per_mol(parts)
rng = np.random.default_rng(0)
fold = rng.integers(0, 2, len(y))
keep = usable


def crossfit(cols):
    pred = np.full(len(y), np.nan)
    feats = np.column_stack([yhat] + ([X[:, list(cols)]] if cols else []))
    for f in (0, 1):
        tr, te = keep & (fold != f), keep & (fold == f)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, loss="absolute_error",
                                          random_state=0)
        m.fit(feats[tr], y[tr])
        pred[te] = m.predict(feats[te])
    return np.abs(pred - y)


control = crossfit([])
out = {"rows_used": int(keep.sum()), "c1_mae_meV_on_used": float(np.abs(yhat - y)[keep].mean() * 1000),
       "control_mae_meV": float(control[keep].mean() * 1000)}


def boot(a, b, n=2000):
    d = (b - a)[keep] * 1000
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


allcols = [c for g in GROUPS.values() for c in g]
for name, cols in {**GROUPS, "all": allcols}.items():
    err = crossfit(cols)
    out[name] = dict(mae_meV=float(err[keep].mean() * 1000), delta_vs_control_meV_ci=boot(control, err))
print(json.dumps(out, indent=1))
json.dump(out, open(f"{ART}/../../molgap-worktrees/electronic-aux-20261212/experiments/pcqm_stage1_electronic_aux_20261212/oracle_result.json", "w"), indent=1)
