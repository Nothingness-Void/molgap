import json, os, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ART = "D:/molgap-artifacts/electronic-aux-20261212"
dev, oos = np.load(f"{ART}/dev_front.npz"), np.load(f"{ART}/oos_11_14_front.npz")
def feats(z, kind):
    cols = [z["yhat"][:, None]]
    if kind >= 1: cols.append(z["emb"])
    if kind >= 2: cols.append(z["summ"])
    return np.column_stack(cols)
def fit(kind):
    m = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=63, loss="absolute_error",
                                      early_stopping=False, random_state=0)
    return np.abs(m.fit(feats(oos, kind), oos["y"]).predict(feats(dev, kind)) - dev["y"])
def boot(a, c, n=2000):
    d = (c - a) * 1000; m = d[np.random.default_rng(2).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
raw = np.abs(dev["yhat"] - dev["y"]); control = fit(0); emb = fit(1); full = fit(2)
out = dict(oos_rows=int(len(oos["y"])), raw_c1=float(raw.mean() * 1000), control=float(control.mean() * 1000),
           emb=float(emb.mean() * 1000), emb_summ=float(full.mean() * 1000),
           emb_vs_control=boot(control, emb), emb_summ_vs_control=boot(control, full), emb_summ_vs_raw=boot(raw, full))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_oos_result.json"), "w"), indent=1)
