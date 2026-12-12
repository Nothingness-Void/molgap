"""POST-HOC (after the D1 gate failed on dev because of block shift): 2-fold cross-fit inside the 200K OOS rows."""
import json, os, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
z = np.load("D:/molgap-artifacts/electronic-aux-20261212/oos_11_14_front.npz")
y, yhat = z["y"], z["yhat"]
fold = np.random.default_rng(0).integers(0, 2, len(y))
def run(kind):
    X = np.column_stack([yhat[:, None]] + ([z["emb"]] if kind >= 1 else []) + ([z["summ"]] if kind >= 2 else []))
    err = np.zeros(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, loss="absolute_error", early_stopping=False, random_state=0)
        err[te] = np.abs(m.fit(X[tr], y[tr]).predict(X[te]) - y[te])
    return err
def boot(a, c, n=1000):
    d = (c - a) * 1000; m = d[np.random.default_rng(2).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
raw = np.abs(yhat - y); c0, c1, c2 = run(0), run(1), run(2)
out = dict(raw_c1=float(raw.mean() * 1000), control=float(c0.mean() * 1000), emb=float(c1.mean() * 1000), emb_summ=float(c2.mean() * 1000),
           emb_vs_control=boot(c0, c1), emb_summ_vs_control=boot(c0, c2), emb_summ_vs_raw=boot(raw, c2))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_oos_within_result.json"), "w"), indent=1)
