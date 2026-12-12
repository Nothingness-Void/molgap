"""Addendum 6 readout: conformer-ensemble xtb gap features vs frozen-C1 residual (dev rows 500000..), 5-fold linear cross-fit."""
import json, os
import numpy as np
from sklearn.linear_model import HuberRegressor
ART = "D:/molgap-artifacts/electronic-aux-20261212"
z = np.load(f"{ART}/ensemble_dev.npz"); rows, gaps = z["rows"] - 500000, z["gaps"]
b = np.load(f"{ART}/c1_dev.npz"); yhat, y = b["pred"][rows], b["label"][rows]
dft = np.concatenate([np.load(f"{ART}/xtb/aligned_05{s}0000.npz")["scal"][:, 4] for s in range(5)])[rows]
ok = (~np.isnan(gaps)).sum(1) >= 5
g = np.where(np.isnan(gaps), np.nanmean(gaps, 1, keepdims=True), gaps)
F = {"ens_mean": g.mean(1), "ens_median": np.median(g, 1), "ens_min": g.min(1), "ens_max": g.max(1), "ens_std": g.std(1)}
fold = rows % 5
def cf(cols):
    X = np.column_stack([yhat] + cols); err = np.zeros(len(y))
    for f in range(5):
        tr, te = ok & (fold != f), ok & (fold == f)
        m = HuberRegressor(epsilon=1.1, max_iter=500).fit(X[tr], y[tr]); err[te] = np.abs(m.predict(X[te]) - y[te])
    return err
def boot(a, c, n=2000):
    d = (c - a)[ok] * 1000; m = d[np.random.default_rng(3).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
control = cf([])
res = dict(molecules=int(ok.sum()), dropped=int((~ok).sum()), raw_c1=float(np.abs(yhat - y)[ok].mean() * 1000), control=float(control[ok].mean() * 1000))
for name, cols in {"ens_mean_only": [F["ens_mean"]], "ens_all": list(F.values()), "dft_conformer_gap": [dft],
                   "ens_all+dft": list(F.values()) + [dft]}.items():
    e = cf([c[:, None] if c.ndim == 1 else c for c in [np.asarray(x) for x in cols]]) if False else cf(cols)
    res[name] = dict(mae=float(e[ok].mean() * 1000), vs_control=boot(control, e))
r = y - yhat
res["partial_corr_with_residual"] = {k: float(np.corrcoef(v[ok] - np.polyval(np.polyfit(yhat[ok], v[ok], 1), yhat[ok]), r[ok])[0, 1]) for k, v in {**F, "dft": dft}.items()}
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ensemble_result.json"), "w"), indent=1)
