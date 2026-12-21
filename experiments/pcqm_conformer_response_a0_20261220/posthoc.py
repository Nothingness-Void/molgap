"""Post-hoc probe (NOT part of the frozen verdict): can a small tree model find a response the linear family missed?
Same groups, same outer folds, same weights; fixed settings (no tuning); antisymmetric by augmentation (x,y) and (-x,-y)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import re, json, time
src = open(pathlib.Path(__file__).resolve().parent / "fit.py").read()
head = src.split("READ = [")[0]            # everything up to the model loops: columns, permutations, tables, folds, fit helpers
exec(compile(head, "fit_head", "exec"))
from sklearn.ensemble import HistGradientBoostingRegressor
ofold = make_folds(np.arange(NG), NFOLD); allg = np.arange(NG)
def gbm(X, tr, cols):
    A = np.vstack([X[tr][:, cols], -X[tr][:, cols]]); b = np.r_[yp[tr], -yp[tr]]; w = np.r_[wp[tr], wp[tr]]
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=1.0, random_state=0).fit(A, b, sample_weight=w)
def run(X, cols):
    out = np.full(NG, np.nan)
    for f in range(NFOLD):
        te_g = allg[ofold == f]; tr = np.where(np.isin(pg, allg[ofold != f]))[0]; te = np.where(np.isin(pg, te_g))[0]
        m = gbm(X, tr, cols); pred = 0.5 * (m.predict(X[te][:, cols]) - m.predict(-X[te][:, cols])); out[te_g] = gerr(pred, te)[te_g]
    return out
zero = np.full(NG, np.nan)
for f in range(NFOLD):
    te = np.where(np.isin(pg, allg[ofold == f]))[0]; zero[allg[ofold == f]] = gerr(np.zeros(len(te)), te)[allg[ofold == f]]
ALL = np.ones(NG, bool)
def boot(diff):
    keys, inv = np.unique(scaf, return_inverse=True); S = np.bincount(inv, diff); n = np.bincount(inv).astype(float)
    idx = np.random.default_rng(20261220).integers(0, len(keys), (BOOT, len(keys))); st = S[idx].sum(1) / n[idx].sum(1)
    return dict(mean=float(diff.mean() * 1000), lo=float(np.quantile(st, 0.025) * 1000), hi=float(np.quantile(st, 0.975) * 1000))
COLS["E46"] = COLS["C7"] + [col[c] + k for c in e46 for k in (0, 1)]
t0 = time.time(); res = {"note": "post-hoc, fixed settings, not part of the frozen verdict", "zero_mae": float(zero.mean() * 1000)}
r = {}
for name, key in (("C7", "C7"), ("C7+E3", "E3"), ("C7+E46", "E46"), ("C7+E3+E46", "E3E46")):
    r[name] = run(X_true, COLS[key]); res["GBM_" + name] = dict(mae=float(r[name].mean() * 1000), vs_zero=boot(r[name] - zero), vs_GBM_C7=boot(r[name] - r["C7"])); print(name, res["GBM_" + name], round(time.time() - t0), flush=True)
    if key == "C7": continue
    sh = [run(X_shuf[d], COLS[key]) for d in range(NDRAW)]; r[name + "|shuf"] = np.mean(sh, 0)
    res["GBM_" + name + "_shuffled_mean_of_5"] = dict(mae=float(r[name + "|shuf"].mean() * 1000), vs_zero=boot(r[name + "|shuf"] - zero), true_minus_shuffled=boot(r[name] - r[name + "|shuf"]))
    print(name, "shuffled", res["GBM_" + name + "_shuffled_mean_of_5"], round(time.time() - t0), flush=True)
json.dump(res, open(HERE / "posthoc_result.json", "w"), indent=1)
