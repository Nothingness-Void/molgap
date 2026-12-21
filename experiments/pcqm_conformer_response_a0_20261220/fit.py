"""Stage 3: six frozen readouts, scaffold folds, shuffle control, bootstrap, verdict (protocol.md) -> result.json"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json, pickle, time
from collections import defaultdict
import numpy as np
from common import EVID, HERE, ram_guard
t0 = time.time()
G_ALL = pickle.load(open(EVID / "groups.pkl", "rb")); NG = len(G_ALL)
counts = json.load(open(EVID / "groups_counts.json"))
LAMS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]; NDRAW = 5; BOOT = 5000; EPS = 0.002; ITERS = 8; NFOLD = 5; NINNER = 4

# ---------- columns
e3 = sorted({c for g in G_ALL for c in g["pos_cell"] if c[0] == "E3"}); e46 = sorted({c for g in G_ALL for c in g["pos_cell"] if c[0] == "E46"})
col = {}; ncol = 14
for c in e3 + e46: col[c] = ncol; ncol += 2
COLS = {"C7": list(range(14)), "HOP": list(range(4, 12))}
COLS["E3"] = COLS["C7"] + [col[c] + k for c in e3 for k in (0, 1)]
COLS["E3E46"] = COLS["E3"] + [col[c] + k for c in e46 for k in (0, 1)]
print("cells E3", len(e3), "E46", len(e46), "columns", ncol, flush=True)

# ---------- permutations (one common permutation per group and hop count)
def permutable(g):
    return any(len({g["pos_cell"][p] for p in np.where(g["pos_hop"] == h)[0]}) >= 2 for h in (3, 4, 5, 6))
def perm_for(g, draw):
    P = len(g["pos_hop"]); perm = np.arange(P); rng = np.random.default_rng([draw, g["gid"]])
    for h in (3, 4, 5, 6):
        idx = np.where(g["pos_hop"] == h)[0]
        if len(idx) < 2 or len({g["pos_cell"][p] for p in idx}) < 2: continue
        for _ in range(20):
            sh = rng.permutation(idx)
            if any(g["pos_cell"][sh[t]] != g["pos_cell"][idx[t]] for t in range(len(idx))): perm[idx] = sh; break
    return perm
def member_vecs(g, perm=None):
    nm = len(g["rows"]); V = np.zeros((nm, ncol)); V[:, :14] = g["catsum"].reshape(nm, 14)
    mult = g["pos_mult"]
    for p, cell in enumerate(g["pos_cell"]):
        s = p if perm is None else perm[p]
        V[:, col[cell]:col[cell] + 2] += g["pos_sum"][:, s, :] / mult[s] * mult[p]
    return V

# ---------- pair tables
def pair_table(draw=None):
    X, gidx = [], []
    for gi, g in enumerate(G_ALL):
        V = member_vecs(g, None if draw is None else perm_for(g, draw)); nm = len(g["rows"])
        for a in range(nm):
            for b in range(a + 1, nm): X.append(V[b] - V[a]); gidx.append(gi)
    return np.array(X), np.array(gidx)
X_true, pg = pair_table()
yp = np.array([g["y"][b] - g["y"][a] for g in G_ALL for a in range(len(g["rows"])) for b in range(a + 1, len(g["rows"]))])
npair = np.bincount(pg, minlength=NG); wp = 1.0 / npair[pg]
perm_flag = np.array([permutable(g) for g in G_ALL])
X_shuf = [pair_table(d)[0] for d in range(NDRAW)]
print("pairs", len(yp), "permutable groups", int(perm_flag.sum()), round(time.time() - t0), "s", flush=True)
# cycle/antisymmetry check on shuffled draw 0: rows of a>=3-member group add up
for gi in [i for i, g in enumerate(G_ALL) if len(g["rows"]) >= 3][:50]:
    g = G_ALL[gi]; V = member_vecs(g, perm_for(g, 0)); assert np.allclose((V[2] - V[0]), (V[1] - V[0]) + (V[2] - V[1]))
changed = np.array([np.abs(X_shuf[0][pg == gi] - X_true[pg == gi]).max() > 1e-9 for gi in range(NG)])
print("groups whose shuffled features differ from true (draw 0):", int(changed.sum()), flush=True)

scaf = np.array([g["scaffold"] for g in G_ALL])
def make_folds(idx, k):
    cl = defaultdict(list)
    for i in idx: cl[scaf[i]].append(i)
    load = np.zeros(k); fold = {}
    for key, mem in sorted(cl.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(load)); load[f] += len(mem)
        for i in mem: fold[i] = f
    return np.array([fold[i] for i in idx])

# ---------- model
def fit(X, y, w, lam):
    sw = w.sum(); s = np.sqrt((w[:, None] * X * X).sum(0) / sw); s[s < 1e-12] = 1.0; Xs = X / s
    A = Xs.T @ (w[:, None] * Xs) + lam * np.eye(X.shape[1]); beta = np.linalg.solve(A, Xs.T @ (w * y))
    for _ in range(ITERS):
        u = w / (2 * np.maximum(np.abs(y - Xs @ beta), EPS))
        beta = np.linalg.solve(Xs.T @ (u[:, None] * Xs) + lam * np.eye(X.shape[1]), Xs.T @ (u * y))
    return beta / s
def gerr(pred, rows):  # per-group mean abs error, groups = unique pg[rows]
    e = np.abs(yp[rows] - pred) * wp[rows]
    return np.bincount(pg[rows], e, NG)
def inner_cv(X, tr_groups, cols):
    """returns (best lam, best inner MAE meV, lam->mae)"""
    fold = make_folds(tr_groups, NINNER); gf = dict(zip(tr_groups, fold)); pf = np.array([gf.get(g, -1) for g in pg]); res = {l: [] for l in LAMS}
    for f in range(NINNER):
        te = np.where(pf == f)[0]; tr = np.where((pf >= 0) & (pf != f))[0]
        for l in LAMS:
            b = fit(X[tr][:, cols], yp[tr], wp[tr], l); res[l].append(gerr(X[te][:, cols] @ b, te)[np.unique(pg[te])])
    m = {l: float(np.concatenate(v).mean() * 1000) for l, v in res.items()}
    l = min(m, key=m.get); return l, m[l], m

READ = ["ZERO", "C7", "HOP", "E3", "E3E46"]
oof = {r: np.full(NG, np.nan) for r in READ}; oof_sh = np.full((NDRAW, NG), np.nan)
fold_info = []; allg = np.arange(NG); ofold = make_folds(allg, NFOLD); fold_of_group = ofold
for f in range(NFOLD):
    tr_g = allg[ofold != f]; te_g = allg[ofold == f]
    tr = np.where(np.isin(pg, tr_g))[0]; te = np.where(np.isin(pg, te_g))[0]
    info = dict(fold=f, train_groups=len(tr_g), test_groups=len(te_g), inner={}, lam={})
    oof["ZERO"][te_g] = gerr(np.zeros(len(te)), te)[te_g]
    info["inner"]["ZERO"] = float(gerr(np.zeros(len(tr)), tr)[tr_g].mean() * 1000)
    for r in READ[1:]:
        lam, im, _ = inner_cv(X_true, tr_g, COLS[r]); info["inner"][r] = im; info["lam"][r] = lam
        b = fit(X_true[tr][:, COLS[r]], yp[tr], wp[tr], lam); oof[r][te_g] = gerr(X_true[te][:, COLS[r]] @ b, te)[te_g]
    info["lam"]["SHUF"] = []; info["inner"]["SHUF"] = []
    for d in range(NDRAW):
        Xd = X_shuf[d]; lam, im, _ = inner_cv(Xd, tr_g, COLS["E3E46"]); info["lam"]["SHUF"].append(lam); info["inner"]["SHUF"].append(im)
        b = fit(Xd[tr][:, COLS["E3E46"]], yp[tr], wp[tr], lam); oof_sh[d][te_g] = gerr(Xd[te][:, COLS["E3E46"]] @ b, te)[te_g]
    base = min(("ZERO", "C7", "HOP", "E3"), key=lambda r: info["inner"][r]); info["baseline"] = base
    fold_info.append(info); print("fold", f, base, {k: (round(v, 2) if not isinstance(v, list) else None) for k, v in info["inner"].items()}, info["lam"], round(time.time() - t0), "s", flush=True)
    ram_guard("fit")
oof["BASE"] = np.array([oof[fold_info[fold_of_group[g]]["baseline"]][g] for g in range(NG)])
oof["SHUF"] = oof_sh.mean(0)

# ---------- bootstrap (scaffold clusters)
rng = np.random.default_rng(20261220)
def boot(diff, sel):
    d = diff[sel]; sc = scaf[sel]; keys, inv = np.unique(sc, return_inverse=True); S = np.bincount(inv, d); n = np.bincount(inv).astype(float)
    idx = np.random.default_rng(20261220).integers(0, len(keys), (BOOT, len(keys))); st = S[idx].sum(1) / n[idx].sum(1)
    return dict(mean=float(d.mean() * 1000), lo=float(np.quantile(st, 0.025) * 1000), hi=float(np.quantile(st, 0.975) * 1000), groups=int(sel.sum()), scaffolds=int(len(keys)))
ALL = np.ones(NG, bool); PERM = perm_flag
res = dict(counts=counts, columns=ncol, cells=dict(E3=len(e3), E46=len(e46)), permutable_groups=int(PERM.sum()), permutable_scaffolds=int(len(np.unique(scaf[PERM]))),
           shuffle_changes_features_groups=int(changed.sum()), folds=fold_info, readout_mae={}, paired={}, notes=[])
for r in READ + ["BASE", "SHUF"]: res["readout_mae"][r] = boot(oof[r], ALL); res["readout_mae"][r + "|permutable"] = boot(oof[r], PERM)
def paired(a, b, sel, name): res["paired"][name] = boot(oof[a] - oof[b], sel)
for b in ("ZERO", "C7", "HOP", "E3", "BASE"): paired("E3E46", b, ALL, f"E3E46-{b}")
paired("E3E46", "SHUF", ALL, "E3E46-SHUF|all"); paired("E3E46", "SHUF", PERM, "E3E46-SHUF|permutable")
paired("SHUF", "BASE", ALL, "SHUF-BASE|all"); paired("E3E46", "BASE", PERM, "E3E46-BASE|permutable")
res["baseline_per_fold"] = [i["baseline"] for i in fold_info]
base_mae = res["readout_mae"]["BASE"]["mean"]; rel = (base_mae - res["readout_mae"]["E3E46"]["mean"]) / base_mae
res["relative_reduction_vs_baseline"] = float(rel)
# terciles by hop-3 change size (reporting only)
chg3 = np.array([np.mean([v[0] for v in g["chg"].values()]) for g in G_ALL]); q = np.quantile(chg3, [1 / 3, 2 / 3]); tb = np.digitize(chg3, q)
res["by_hop3_change_tercile"] = {str(t): dict(groups=int((tb == t).sum()), hop3_change_A=float(chg3[tb == t].mean()), **{r: float(oof[r][tb == t].mean() * 1000) for r in ("ZERO", "BASE", "E3E46", "SHUF")}) for t in range(3)}
res["lambda_at_max_share"] = {r: float(np.mean([i["lam"][r] == LAMS[-1] for i in fold_info])) for r in READ[1:]}
# ---------- verdict
n_eff, n_sc = counts["effective_groups"], counts["independent_scaffolds"]; P = res["paired"]
if n_eff < 200 or n_sc < 50: v = "INSUFFICIENT_N"
elif res["permutable_groups"] < 200 or res["permutable_scaffolds"] < 50: v = "INSUFFICIENT_N_PERMUTABLE"
elif P["E3E46-ZERO"]["hi"] >= 0 or P["E3E46-HOP"]["hi"] >= 0: v = "STOP_NOT_ABOVE_ZERO"
elif P["E3E46-SHUF|permutable"]["hi"] >= 0: v = "STOP_NO_POSITION_EFFECT"
elif rel < 0.10 or P["E3E46-BASE"]["hi"] >= 0: v = "STOP_BELOW_MARGIN"
else: v = "PASS_A0"
res["verdict"] = v; res["seconds"] = round(time.time() - t0)
json.dump(res, open(HERE / "result.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("verdict", "relative_reduction_vs_baseline", "permutable_groups", "baseline_per_fold")}, indent=1))
for r, x in res["readout_mae"].items(): print(r, {k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()})
for r, x in res["paired"].items(): print(r, {k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()})
