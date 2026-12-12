"""Stage B2: realizable oracle. Probe xtb summaries from frozen-M1 embeddings, stack on top of frozen-C1 prediction."""
import glob, json, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import FEATURES, GROUPS, per_mol  # noqa: E402

ART = "D:/molgap-artifacts/electronic-aux-20261212"
base = np.load(f"{ART}/c1_dev.npz"); yhat, y = base["pred"], base["label"]
emb = np.load(f"{ART}/dev_embed.npy")
parts = [dict(np.load(f)) for f in sorted(glob.glob(f"{ART}/xtb/aligned_05*.npz"))]
usable = np.concatenate([p["usable"] for p in parts]); X = per_mol(parts)
assert usable.all()
rng = np.random.default_rng(1)
probe_fold = rng.integers(0, 2, len(y))
stack_fold = np.random.default_rng(0).integers(0, 2, len(y))   # same split as stage B


def gbm(loss="squared_error"):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, loss=loss, random_state=0)


def probe(inputs):
    pred = np.zeros_like(X)
    for f in (0, 1):
        tr, te = probe_fold != f, probe_fold == f
        for c in range(FEATURES):
            pred[te, c] = gbm().fit(inputs[tr], X[tr, c]).predict(inputs[te])
    return pred


def r2(p):
    return 1 - ((X - p) ** 2).sum(0) / ((X - X.mean(0)) ** 2).sum(0)


pred_emb = probe(np.column_stack([emb]))
pred_base = probe(np.column_stack([yhat, emb[:, -1]]))
r2_emb, r2_base = r2(pred_emb), r2(pred_base)


def stack(cols_pred):
    err = np.zeros(len(y)); feats = np.column_stack([yhat] + ([cols_pred] if cols_pred is not None else []))
    for f in (0, 1):
        tr, te = stack_fold != f, stack_fold == f
        err[te] = np.abs(gbm("absolute_error").fit(feats[tr], y[tr]).predict(feats[te]) - y[te])
    return err


def boot(a, b, n=2000):
    d = (b - a) * 1000; r = np.random.default_rng(2)
    m = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


control = stack(None)
raw = np.abs(yhat - y)
out = dict(control_mae_meV=float(control.mean() * 1000), raw_c1_mae_meV=float(raw.mean() * 1000),
           r2_probe_from_embedding=r2_emb.round(3).tolist(), r2_from_yhat_natoms=r2_base.round(3).tolist())
for name, cols in {**GROUPS, "all": [c for g in GROUPS.values() for c in g]}.items():
    err = stack(pred_emb[:, list(cols)])
    out[name] = dict(mae_meV=float(err.mean() * 1000), delta_vs_control=boot(control, err), delta_vs_raw_c1=boot(raw, err))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_oracle_result.json"), "w"), indent=1)
