import json, os, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ART = "D:/molgap-artifacts/electronic-aux-20261212"
b = np.load(f"{ART}/c1_dev.npz"); yhat, y = b["pred"], b["label"]; emb = np.load(f"{ART}/dev_embed.npy")
rows = np.arange(len(y))
def run(feats, fold):
    err = np.zeros(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, loss="absolute_error", random_state=0)
        err[te] = np.abs(m.fit(feats[tr], y[tr]).predict(feats[te]) - y[te])
    return err
def boot(a, c, fold, n=2000):
    d = (c - a) * 1000; rng = np.random.default_rng(2)
    nb = len(d) // 1000; db = d[: nb * 1000].reshape(nb, 1000).mean(1)       # block-level resample (blocks of 1000 rows)
    m = db[rng.integers(0, nb, (n, nb))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
out = {}
for B in (1000, 5000):
    fold = (rows // B) % 2
    control = run(yhat[:, None], fold); withemb = run(np.column_stack([yhat, emb]), fold)
    out[f"B{B}"] = dict(control=float(control.mean() * 1000), with_embedding=float(withemb.mean() * 1000), delta=boot(control, withemb, fold),
                        raw_c1=float(np.abs(yhat - y).mean() * 1000))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stack_blocks_result.json"), "w"), indent=1)
