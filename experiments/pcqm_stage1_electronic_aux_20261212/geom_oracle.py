"""Addendum 7 stage G1: do true geometric conjugation features of the DFT conformer explain the frozen-C1 dev residual? 2-fold GBM cross-fit."""
import glob, json, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import GROUPS, per_mol  # noqa: E402

ART = "D:/molgap-artifacts/electronic-aux-20261212"
b = np.load(f"{ART}/c1_dev.npz"); yhat, y = b["pred"], b["label"]
G = np.load(f"{ART}/geom_dev.npz")["X"]
parts = [dict(np.load(f)) for f in sorted(glob.glob(f"{ART}/xtb/aligned_05*.npz"))]
keep = np.concatenate([p["usable"] for p in parts]); XT = per_mol(parts)
rng = np.random.default_rng(0); fold = rng.integers(0, 2, len(y))


def cf(cols):
    X = np.column_stack([yhat] + cols); pred = np.full(len(y), np.nan)
    for f in (0, 1):
        tr, te = keep & (fold != f), keep & (fold == f)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, loss="absolute_error", random_state=0)
        pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return np.abs(pred - y)


def boot(a, c, n=2000):
    d = (c - a)[keep] * 1000; m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


control = cf([]); out = dict(rows=int(keep.sum()), control=float(control[keep].mean() * 1000))
for name, cols in {"geometry": [G], "geometry_no_n": [G[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]],
                   "shape_only": [G[:, [10, 11, 12, 13, 14]]], "xtb_scalar": [XT[:, GROUPS["scalar"]]],
                   "geometry+xtb_scalar": [G, XT[:, GROUPS["scalar"]]]}.items():
    e = cf(cols); out[name] = dict(mae=float(e[keep].mean() * 1000), vs_control=boot(control, e))
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geom_oracle_result.json"), "w"), indent=1)
