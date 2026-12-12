import json, os, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ART = "D:/molgap-artifacts/electronic-aux-20261212"
b = np.load(f"{ART}/c1_dev.npz"); yhat, y = b["pred"], b["label"]; emb = np.load(f"{ART}/dev_embed.npy")
fold = np.random.default_rng(0).integers(0, 2, len(y))
def run(feats):
    err = np.zeros(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, loss="absolute_error", random_state=0)
        err[te] = np.abs(m.fit(feats[tr], y[tr]).predict(feats[te]) - y[te])
    return err
def boot(a, c, n=2000):
    d = (c - a) * 1000; m = d[np.random.default_rng(2).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
control = run(yhat[:, None]); raw = np.abs(yhat - y)
withemb = run(np.column_stack([yhat, emb]))
out = dict(control=float(control.mean() * 1000), with_embedding=float(withemb.mean() * 1000),
           delta_vs_control=boot(control, withemb), delta_vs_raw_c1=boot(raw, withemb))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_embed_result.json"), "w"), indent=1)
