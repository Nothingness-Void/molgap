"""Stage 2: duplicate groups, label-dispersion floor, C1 comparison, selection bias, verdict (protocol.md). Writes result.json."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
C1_NPZ = "D:/molgap-worktrees/oracle-bands-20261219/experiments/pcqm_distance_oracle_bands_500k_20261219/evidence/oracle_bands_preds.npz"
Z = np.load(HERE / "evidence" / "canon.npz")
raw, y, heavy, rot = Z["raw"], Z["y"], Z["heavy"], Z["rot"].astype(int)
N = len(y)
keys = {"A_stripped": Z["ka"], "B_kept": Z["kb"]}
EDGES = (("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5-7", 5, 7), (">=8", 8, 99))
BN = [e[0] for e in EDGES]
def band_of(r): return np.select([(r >= lo) & (r <= hi) for _, lo, hi in EDGES], range(5), -1)
band = band_of(rot)
DEV0 = 501_000
P = np.load(C1_NPZ)
src = P["source_idx"]; truth = P["truth_eV"].astype(np.float64)
assert src[0] == 500_000 and np.abs(truth - y[src]).max() < 1e-3, "C1 truth does not match csv labels"
c1err = np.full(N, np.nan); c1err[src] = np.abs(P["pred_C1_P"].astype(np.float64) - truth) * 1000.0
dev = np.zeros(N, bool); dev[DEV0:] = True

def groups_of(key):
    d = defaultdict(list)
    for i, k in enumerate(key):
        if k: d[k].append(i)
    return [np.array(v) for v in d.values() if len(v) > 1]

def boot(gsum, gcnt, draws=2000, seed=0):
    """gsum/gcnt: (G,) or (G,B). Ratio-of-sums mean per band resampling groups."""
    rng = np.random.default_rng(seed)
    G = len(gsum); idx = rng.integers(0, G, (draws, G))
    s = gsum[idx].sum(1); c = gcnt[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c

def ci(a): return [float(np.nanquantile(a, 0.025)), float(np.nanquantile(a, 0.975))]

out = {}
for name, key in keys.items():
    gs = groups_of(key)
    disp = np.full(N, np.nan); gid = np.full(N, -1)
    differing = 0; same_raw = 0
    sizes = defaultdict(int)
    for g, m in enumerate(gs):
        med = np.median(y[m]); disp[m] = np.abs(y[m] - med) * 1000.0; gid[m] = g
        sizes[len(m)] += 1
        differing += int(np.ptp(y[m]) > 1e-6)
        same_raw += int(len(set(raw[m])) == 1)
    inn = gid >= 0
    res = dict(groups=len(gs), molecules=int(inn.sum()), groups_with_differing_labels=differing,
               groups_identical_raw_smiles=same_raw, groups_different_raw_smiles=len(gs) - same_raw,
               size_distribution={str(k): v for k, v in sorted(sizes.items())},
               share_of_rows=float(inn.mean()), mean_abs_label_range_meV_differing=float(np.mean([np.ptp(y[m]) * 1000 for m in gs if np.ptp(y[m]) > 1e-6])))
    # floor over all duplicated molecules in [0,550000), by band, bootstrap over groups
    G = len(gs)
    gS = np.zeros((G, 6)); gC = np.zeros((G, 6))
    for g, m in enumerate(gs):
        for b in list(band[m]) + [5]:
            pass
        for i in m:
            for b in (band[i], 5):
                if b >= 0: gS[g, b] += disp[i]; gC[g, b] += 1
    allm = boot(gS, gC)
    res["floor_all_rows_meV"] = {}
    for b, nm in enumerate(BN + ["all"]):
        s, c = gS[:, b].sum(), gC[:, b].sum()
        res["floor_all_rows_meV"][nm] = dict(molecules=int(c), floor=float(s / c) if c else None, ci95=ci(allm[:, b]) if c else None)
    # dev block: floor vs C1 on the same molecules
    dS = np.zeros((G, 6)); dC = np.zeros((G, 6)); dE = np.zeros((G, 6))
    for g, m in enumerate(gs):
        for i in m:
            if i >= DEV0:
                for b in (band[i], 5):
                    if b >= 0: dS[g, b] += disp[i]; dE[g, b] += c1err[i]; dC[g, b] += 1
    fb, eb = boot(dS, dC), boot(dE, dC); ratio = fb / eb
    res["dev_block"] = {}
    for b, nm in enumerate(BN + ["all"]):
        n = int(dC[:, b].sum())
        if n == 0: res["dev_block"][nm] = dict(molecules=0); continue
        f, e = dS[:, b].sum() / n, dE[:, b].sum() / n
        res["dev_block"][nm] = dict(molecules=n, floor_meV=float(f), floor_ci95=ci(fb[:, b]), c1_mae_meV=float(e), c1_ci95=ci(eb[:, b]),
                                    ratio=float(f / e), ratio_ci95=ci(ratio[:, b]))
    R = [res["dev_block"][b].get("ratio") for b in ("3-4", "5-7", ">=8")]
    n3 = [res["dev_block"][b].get("molecules", 0) for b in ("3-4", "5-7", ">=8")]
    if min(n3) < 30: v = "INSUFFICIENT_N"
    elif all(r >= 0.5 for r in R): v = "AMBIGUITY_DOMINATED"
    elif all(r < 0.25 for r in R): v = "MODEL_ERROR_DOMINATED"
    else: v = "MIXED"
    res["verdict"] = dict(value=v, ratios_3_4_5_7_ge8=R, dev_molecules_3_4_5_7_ge8=n3)
    # selection bias
    inn_all = gid >= 0
    inn_dev = inn_all & dev
    def prof(mask): return dict(n=int(mask.sum()), heavy_mean=float(heavy[mask].mean()), rot_mean=float(rot[mask].mean()),
                                 rot_band_share=[float((band[mask] == b).mean()) for b in range(5)], label_mean_eV=float(y[mask].mean()))
    base_dev = np.zeros(N, bool); base_dev[DEV0:] = True
    res["selection_bias"] = dict(duplicated_all=prof(inn_all), non_duplicated_all=prof(~inn_all & (rot >= 0)),
                                 duplicated_dev=prof(inn_dev), all_dev=prof(base_dev & (rot >= 0)),
                                 c1_mae_duplicated_dev_meV=float(np.nanmean(c1err[inn_dev])), c1_mae_all_dev_meV=float(np.nanmean(c1err[DEV0:])),
                                 c1_mae_nonduplicated_dev_meV=float(np.nanmean(c1err[DEV0:][~inn_all[DEV0:]])))
    # C1 error of duplicated dev molecules by band vs all dev by band
    res["selection_bias"]["c1_mae_by_band_duplicated_dev"] = {nm: (float(np.nanmean(c1err[inn_dev & (band == b)])) if (inn_dev & (band == b)).any() else None) for b, nm in enumerate(BN)}
    res["selection_bias"]["c1_mae_by_band_all_dev"] = {nm: float(np.nanmean(c1err[DEV0:][band[DEV0:] == b])) for b, nm in enumerate(BN)}
    # dev duplicated molecules: how many have the sibling in train / dev
    np.save(HERE / "evidence" / f"gid_{name}.npy", gid)
    out[name] = res
out["meta"] = dict(rows=N, dev_block=[DEV0, N], unparsable=int((rot < 0).sum()), c1_source=C1_NPZ)
(HERE / "result.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

# ---- post-hoc (not in the frozen verdict): did C1 memorise a train-side sibling? and dev-only groups
post = {}
for name in ("A_stripped", "B_kept"):
    gid = np.load(HERE / "evidence" / f"gid_{name}.npy")
    key = keys[name]
    members = defaultdict(list)
    for i in np.where(gid >= 0)[0]: members[gid[i]].append(i)
    rows = []
    for g, m in members.items():
        for i in m:
            if i >= DEV0:
                sib = [j for j in m if j != i]
                tr = [j for j in sib if j < 500_000]
                rows.append((i, band[i], len(tr) > 0, len(tr) == len(sib),
                             np.mean([abs(y[i] - y[j]) for j in tr]) * 1000 if tr else np.nan,
                             np.mean([abs(P["pred_C1_P"][i - 500_000] - y[j]) for j in tr]) * 1000 if tr else np.nan,
                             c1err[i], np.abs(y[i] - np.median(y[m])) * 1000))
    r = np.array(rows, float)
    has_tr = r[:, 2] > 0; only_tr = r[:, 3] > 0
    def stat(mask, label):
        if mask.sum() == 0: return {label: dict(n=0)}
        return {label: dict(n=int(mask.sum()), c1_err_vs_own_label=float(r[mask, 6].mean()), floor=float(r[mask, 7].mean()),
                            ratio=float(r[mask, 7].mean() / r[mask, 6].mean()))}
    d = {}
    d.update(stat(has_tr, "dev_with_sibling_in_train"))
    d.update(stat(~has_tr, "dev_no_sibling_in_train(dev_siblings_only)"))
    d["memorisation_check_sibling_in_train"] = dict(
        n=int(has_tr.sum()), label_gap_to_train_sibling_meV=float(np.nanmean(r[has_tr, 4])),
        c1_pred_vs_train_sibling_label_meV=float(np.nanmean(r[has_tr, 5])), c1_err_vs_own_label_meV=float(r[has_tr, 6].mean()),
        note="if C1 memorised the train sibling, pred-vs-sibling would be far below own-label error")
    d["ratio_by_band_with_train_sibling"] = {nm: dict(n=int((has_tr & (r[:, 1] == b)).sum()),
        floor=float(r[has_tr & (r[:, 1] == b), 7].mean()) if (has_tr & (r[:, 1] == b)).any() else None,
        c1=float(r[has_tr & (r[:, 1] == b), 6].mean()) if (has_tr & (r[:, 1] == b)).any() else None) for b, nm in enumerate(BN)}
    # reference: non-duplicated dev C1 error in the same band
    nd = ~(gid >= 0); nd[:DEV0] = False
    d["c1_mae_nonduplicated_dev_by_band"] = {nm: float(np.nanmean(c1err[nd & (band == b)])) for b, nm in enumerate(BN)}
    post[name] = d
out["post_hoc_memorisation"] = post
(HERE / "result.json").write_text(json.dumps(out, indent=1))
print(json.dumps(post, indent=1))
