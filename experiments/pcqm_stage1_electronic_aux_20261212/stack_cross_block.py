import json, os, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
z = np.load("D:/molgap-artifacts/electronic-aux-20261212/oos_11_14_front.npz"); y, yh = z["y"], z["yhat"]
blk = np.arange(len(y)) // 50000
X = np.column_stack([yh, z["emb"], z["summ"]]); X0 = yh[:, None]
def fit_eval(X, tr, te):
    m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, loss="absolute_error", early_stopping=False, random_state=0)
    return np.abs(m.fit(X[tr], y[tr]).predict(X[te]) - y[te])
def boot(a, c, n=1000):
    d = (c - a) * 1000; m = d[np.random.default_rng(2).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
out = {}
for name, tr_b, te_b in [("fit11-12_score13-14", (0, 1), (2, 3)), ("fit13-14_score11-12", (2, 3), (0, 1))]:
    tr, te = np.isin(blk, tr_b), np.isin(blk, te_b)
    raw = np.abs(yh - y)[te]; c0 = fit_eval(X0, tr, te); c1 = fit_eval(X, tr, te)
    out[name] = dict(raw=float(raw.mean() * 1000), control=float(c0.mean() * 1000), stack=float(c1.mean() * 1000),
                     vs_control=boot(c0, c1), vs_raw=boot(raw, c1))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_cross_block_result.json"), "w"), indent=1)
