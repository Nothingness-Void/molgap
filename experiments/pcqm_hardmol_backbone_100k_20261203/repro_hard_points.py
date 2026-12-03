"""Read-only re-derivation of the hard-molecule points on NON-PROTECTED rows only (500,000-569,999).
Input: table_70k.csv from D:/molgap-artifacts/hard_molecule_causal_20261203 (row, RDKit features, gap_eV label,
e2d = P1 pure-2D absolute error in meV). Independent of that folder's s2/s3 scripts: own strata, own estimator.
Descriptive and post hoc: nothing here selects a model. Usage: repro_hard_points.py TABLE.csv OUT.json"""
import json
import sys

import numpy as np
import pandas as pd

table = pd.read_csv(sys.argv[1])
assert table["row"].between(500_000, 569_999).all() and len(table) == 70_000, "protected or unexpected rows"
table = table[table.sanitize_ok == 1].copy()
err = table["e2d"].to_numpy()
g = table["gap_eV"]
table["gap_bin"] = pd.qcut(g, 6, labels=False)
table["h_bin"] = pd.cut(table.n_heavy, [0, 12, 16, 20, 24, 99], labels=False)
table["rot_bin"] = pd.cut(table.n_rotb, [-1, 1, 3, 6, 99], labels=False)
table["ring_c"] = table.n_rings.clip(upper=4)
table["arom_c"] = table.n_arom_rings.clip(upper=3)
FEATURES = ["no_arom_ring", "acyclic", "ring_ge7", "stereo_double_bond", "g_carboxylic_acid", "g_amine_tert",
            "g_imine_azo", "g_amine_sec", "bridgehead", "g_carbonyl", "g_amide", "radical", "zwitterion", "g_nitro"]
# controls: size, ring count, aromatic ring count, rotatable bonds, label gap bin. A feature that defines a control
# (ring and aromatic features) is not matched on that control.
DROP = {"no_arom_ring": ["arom_c"], "acyclic": ["ring_c", "arom_c"]}
rng = np.random.default_rng(20261203)


def att(df, feat, controls, boot=300):
    keys = [c for c in controls]
    d = df.assign(_e=df["e2d"], _t=df[feat].astype(int))
    grp = d.groupby(keys + ["_t"])["_e"].agg(["sum", "count"]).unstack("_t", fill_value=0)
    ok = (grp[("count", 0)] > 0) & (grp[("count", 1)] > 0)
    grp = grp[ok]
    n1 = grp[("count", 1)].to_numpy()
    est = float((n1 * (grp[("sum", 1)] / grp[("count", 1)] - grp[("sum", 0)] / grp[("count", 0)]).to_numpy()).sum() / n1.sum())
    # molecule bootstrap, same strata
    cells = d[keys].astype(int).astype(str).agg("|".join, axis=1).to_numpy()
    vals = []
    idx = np.arange(len(d))
    e, t = d["_e"].to_numpy(), d["_t"].to_numpy()
    for _ in range(boot):
        s = rng.integers(0, len(d), len(d))
        sub = pd.DataFrame({"c": cells[s], "e": e[s], "t": t[s]})
        a = sub.groupby(["c", "t"])["e"].agg(["sum", "count"]).unstack("t", fill_value=0)
        m = (a[("count", 0)] > 0) & (a[("count", 1)] > 0)
        a = a[m]
        w = a[("count", 1)].to_numpy()
        vals.append(float((w * (a[("sum", 1)] / a[("count", 1)] - a[("sum", 0)] / a[("count", 0)]).to_numpy()).sum() / w.sum()))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi), int(n1.sum()), int(d[feat].sum())


base = ["h_bin", "ring_c", "arom_c", "rot_bin", "gap_bin"]
out = {"rows": int(len(table)), "mae_meV": float(err.mean()), "cohorts": {}}
q4 = (table.radical == 0) & (table.zwitterion == 0) & (table.charged == 0) & g.between(*np.percentile(g, [5, 95]))
cohorts = {"all": table.index == table.index, "regular_proxy": q4,
           "regular_proxy_arom2": q4 & (table.n_arom_rings >= 2)}
for name, mask in cohorts.items():
    sub = table[mask]
    res = {"n": int(len(sub)), "mae_meV": float(sub.e2d.mean()), "features": {}}
    for f in FEATURES:
        if sub[f].sum() < 150 or (1 - sub[f]).sum() < 150:
            continue
        ctr = [c for c in base if c not in DROP.get(f, [])]
        raw = float(sub.loc[sub[f] == 1, "e2d"].mean() - sub.loc[sub[f] == 0, "e2d"].mean())
        est, lo, hi, matched, n = att(sub, f, ctr)
        share = float(sub.loc[sub[f] == 1, "e2d"].sum() / sub.e2d.sum())
        res["features"][f] = dict(n=n, matched_treated=matched, raw_diff=raw, matched_diff=est, ci=[lo, hi], error_share=share)
    out["cohorts"][name] = res
top = table.assign(hard=(table.no_arom_ring | table.acyclic | table.ring_ge7 | table.stereo_double_bond).astype(int))
out["hard_union"] = dict(n=int(top.hard.sum()), error_share=float(top.loc[top.hard == 1, "e2d"].sum() / top.e2d.sum()),
                         mae_hard=float(top.loc[top.hard == 1, "e2d"].mean()), mae_rest=float(top.loc[top.hard == 0, "e2d"].mean()))
out["hard_union_in_regular_proxy"] = dict(n=int(top[q4].hard.sum()), frac=float(top[q4].hard.mean()))
out["arom2_fraction_all"] = float((table.n_arom_rings >= 2).mean())
json.dump(out, open(sys.argv[2], "w"), indent=1)
for name, res in out["cohorts"].items():
    print(name, res["n"], round(res["mae_meV"], 1))
    for f, r in res["features"].items():
        print(f"  {f:20s} n={r['n']:6d} raw={r['raw_diff']:+6.1f} matched={r['matched_diff']:+6.1f} [{r['ci'][0]:+.1f},{r['ci'][1]:+.1f}] share={r['error_share']:.3f}")
print(out["hard_union"], out["hard_union_in_regular_proxy"], out["arom2_fraction_all"])
