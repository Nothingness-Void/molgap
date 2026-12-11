"""D0' zero-training decomposition on the 50K dev rows [500000, 550000). Estimator: d0_prime_estimator.json (pre-registered).

CPU only. Reads dev predictions and dev SMILES (nrows=550000); never a protected role.
Run: platforms/local/run.py --profile D:/molgap-machine-profile.json --script <this file> -- --out <report.json>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ESTIMATOR = HERE / "d0_prime_estimator.json"
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
FIXED = "D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed"
DEV = np.arange(500_000, 550_000)


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            d.update(b)
    return d.hexdigest()


def load_pt(path):
    s = torch.load(path, map_location="cpu", weights_only=False)
    return np.asarray(s["source_idx"]), np.asarray(s["target_eV"], dtype=np.float64), np.asarray(s["prediction_eV"], dtype=np.float64)


def load_all(est):
    f, out, truth = est["files"], {}, []
    z = np.load(f["primary_tgt"]["path"], allow_pickle=True)
    assert np.array_equal(z["source_idx"], DEV)
    truth.append(("primary_tgt", z["truth_eV"].astype(np.float64)))
    for k, col in f["primary_tgt"]["columns"].items():
        out["tgt_" + k] = z[col.split()[0]].astype(np.float64)
    z2 = np.load(f["secondary_tgt"]["path"], allow_pickle=True)
    assert np.array_equal(z2["source_idx"], DEV)
    truth.append(("secondary_tgt", z2["truth_eV"].astype(np.float64)))
    for k, col in f["secondary_tgt"]["columns"].items():
        out["sec_" + k] = z2[col.split()[0]].astype(np.float64)
    demol = []
    for p in f["demol"]["candidates"]:
        si, t, pr = load_pt(p)
        assert np.array_equal(si, DEV)
        demol.append((p, t, pr, float(np.abs(pr - t).mean() * 1000)))
    chosen = next((c for c in demol if abs(c[3] - 98.032) <= 0.01), demol[0])
    truth.append(("demol", chosen[1]))
    out["demol"] = chosen[2]
    si, t, pr = load_pt(f["gptt"]["path"])
    assert np.array_equal(si, DEV)
    truth.append(("gptt", t))
    out["gptt"] = pr
    ref = truth[0][1]
    for name, t in truth:
        assert np.allclose(t, ref, atol=1e-6), f"truth differs: {name}"
    return out, ref, dict(demol_candidates=[dict(path=c[0], mae_meV=c[3]) for c in demol], demol_chosen=chosen[0])


def covariates():
    import pandas as pd
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    smiles = pd.read_csv(RAW_CSV, nrows=550_000, usecols=["smiles"])["smiles"].tolist()[500_000:]
    n, rot, spd3, ringfrac = [], [], [], []
    failed = [0]
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:  # strict valence failure: keep topology, skip sanitization
            failed[0] += 1
            m = Chem.MolFromSmiles(s, sanitize=False)
            m.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(m)
        k = m.GetNumAtoms()
        dm = Chem.GetDistanceMatrix(m)
        n.append(k)
        rot.append(rdMolDescriptors.CalcNumRotatableBonds(m))
        spd3.append(int((np.triu(dm, 1) >= 3).sum()))
        ri = m.GetRingInfo()
        ringfrac.append(sum(ri.NumAtomRings(a) > 0 for a in range(k)) / k)
    n, rot, spd3, ringfrac = map(np.asarray, (n, rot, spd3, ringfrac))
    print(f"RDKit sanitize failures (topology-only fallback): {failed[0]}", flush=True)
    return dict(atom_count=n.astype(float), rotatable_bonds=rot.astype(float), spd_ge3_pairs=spd3.astype(float),
                ring_fraction=ringfrac, acyclic_flag=(ringfrac == 0).astype(float))


def graph_atom_counts():
    from molgap.packed_graph_dataset import PackedGraphDataset
    item = [i for i in json.loads((Path(FIXED) / "manifest.json").read_bytes())["geometry_shards"] if i["role"] == "development"][0]
    packed = PackedGraphDataset(Path(FIXED) / item["file"], mmap=True).topology_only()
    return np.diff(packed.slices["x"].numpy())


def design(cov):
    cols = [np.log(cov["atom_count"]), cov["rotatable_bonds"], np.log1p(cov["spd_ge3_pairs"]), cov["ring_fraction"], cov["acyclic_flag"]]
    x = np.column_stack(cols)
    return (x - x.mean(0)) / x.std(0)


def vif(x):
    out = []
    for j in range(x.shape[1]):
        others = np.delete(x, j, axis=1)
        a = np.column_stack([np.ones(len(x)), others])
        beta, *_ = np.linalg.lstsq(a, x[:, j], rcond=None)
        r2 = 1 - ((x[:, j] - a @ beta) ** 2).sum() / ((x[:, j] - x[:, j].mean()) ** 2).sum()
        out.append(float(1 / max(1 - r2, 1e-12)))
    return out


def ols(x, y, keep=None):
    a = np.column_stack([np.ones(len(x)), x if keep is None else x[:, keep]])
    beta, *_ = np.linalg.lstsq(a, y, rcond=None)
    r2 = 1 - ((y - a @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return beta, float(r2)


def bucket_defs(cov, est):
    b = est["estimators"]["buckets"]
    out = {}
    n, r, rf, ac = cov["atom_count"], cov["rotatable_bonds"], cov["ring_fraction"], cov["acyclic_flag"]
    out["atom_count"] = {f"{lo}-{hi}": (n >= lo) & (n <= hi) for lo, hi in b["atom_count"]}
    out["rotatable_bonds"] = {f"{lo}-{hi}": (r >= lo) & (r <= hi) for lo, hi in b["rotatable_bonds"]}
    out["acyclic"] = {"cyclic": ac == 0, "acyclic": ac == 1}
    out["ring_fraction"] = {"0": rf == 0, "(0,0.5]": (rf > 0) & (rf <= 0.5), "(0.5,0.75]": (rf > 0.5) & (rf <= 0.75), "(0.75,1]": rf > 0.75}
    q = np.quantile(cov["spd_ge3_pairs"], [0.25, 0.5, 0.75])
    s = cov["spd_ge3_pairs"]
    out["spd_ge3_pairs_quartile"] = {f"Q1(<= {q[0]:.0f})": s <= q[0], f"Q2(<= {q[1]:.0f})": (s > q[0]) & (s <= q[1]),
                                    f"Q3(<= {q[2]:.0f})": (s > q[1]) & (s <= q[2]), "Q4": s > q[2]}
    return out


def bucket_stats(delta, masks):
    total = delta.mean()
    return {name: {"share_of_molecules": float(m.mean()), "mean_delta_meV": float(delta[m].mean()),
                   "share_of_total_mean_delta": float(m.mean() * delta[m].mean() / total) if total != 0 else None, "n": int(m.sum())}
            for name, m in masks.items() if m.any()}


def analyse(delta, x, cov, masks, est, rng):
    keep_sets = {"all5": None, "drop_spd_ge3_pairs": [0, 1, 3, 4], "drop_atom_count": [1, 2, 3, 4]}
    names = ["log_atom_count", "rotatable_bonds", "log1p_spd_ge3_pairs", "ring_fraction", "acyclic_flag"]
    res = dict(overall_mean_delta_meV=float(delta.mean()), ols={}, buckets={})
    for key, keep in keep_sets.items():
        beta, r2 = ols(x, delta, keep)
        used = names if keep is None else [names[i] for i in keep]
        res["ols"][key] = dict(r2=r2, intercept=float(beta[0]), coef_per_sd=dict(zip(used, map(float, beta[1:]))))
    for grp, ms in masks.items():
        res["buckets"][grp] = bucket_stats(delta, ms)
    draws = est["estimators"]["bootstrap"]["draws"]
    n = len(delta)
    boot_mean = np.empty(draws)
    boot_ols = {k: [] for k in keep_sets}
    boot_bucket = {g: {b: [] for b in ms} for g, ms in masks.items()}
    for d in range(draws):
        idx = rng.integers(0, n, n)
        dd = delta[idx]
        boot_mean[d] = dd.mean()
        for key, keep in keep_sets.items():
            boot_ols[key].append(ols(x[idx], dd, keep)[0][1:])
        for g, ms in masks.items():
            for b, m in ms.items():
                mm = m[idx]
                boot_bucket[g][b].append(dd[mm].mean() if mm.any() else np.nan)
    ci = lambda a: [float(v) for v in np.nanpercentile(a, [2.5, 97.5])]  # noqa: E731
    res["overall_mean_delta_ci95_meV"] = ci(boot_mean)
    for key, keep in keep_sets.items():
        used = names if keep is None else [names[i] for i in keep]
        arr = np.asarray(boot_ols[key])
        for j, nme in enumerate(used):
            lo, hi = ci(arr[:, j])
            res["ols"][key]["coef_per_sd"][nme] = dict(value=res["ols"][key]["coef_per_sd"][nme], ci95=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0))
    for g, ms in masks.items():
        for b in ms:
            if b in res["buckets"][g]:
                lo, hi = ci(boot_bucket[g][b])
                res["buckets"][g][b].update(ci95_meV=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    est = json.loads(ESTIMATOR.read_text(encoding="utf-8"))
    est_sha = sha(ESTIMATOR)
    preds, truth, info = load_all(est)
    mae = {k: float(np.abs(v - truth).mean() * 1000) for k, v in preds.items()}
    exp = est["identity_checks"]["expected_mae_meV_for_sanity_only"]
    tol = est["identity_checks"]["tolerance_meV"]
    identity = {name: dict(observed=mae[col], expected=exp[name], ok=bool(abs(mae[col] - exp[name]) <= tol))
                for name, col in (("gptt", "gptt"), ("demol_pass60", "demol"), ("tgt_k1", "tgt_k1"), ("tgt_k8_full", "tgt_k8_full"))}
    cov = covariates()
    graph_n = graph_atom_counts()
    align = dict(rdkit_atoms_equal_graph_atoms=bool(np.array_equal(graph_n.astype(int), cov["atom_count"].astype(int))), n=int(len(graph_n)))
    x = design(cov)
    names = ["log_atom_count", "rotatable_bonds", "log1p_spd_ge3_pairs", "ring_fraction", "acyclic_flag"]
    masks = bucket_defs(cov, est)
    err = {k: np.abs(v - truth) * 1000 for k, v in preds.items()}
    rng = np.random.default_rng(est["estimators"]["bootstrap"]["seed"])
    contrasts = {}
    pairs = {"C_k8_minus_k1": ("tgt_k8_full", "tgt_k1"), "C_k8_dropout_part": ("tgt_k8_argmax_dropout", "tgt_k1"),
             "C_k8_sampling_part": ("tgt_k8_full", "tgt_k8_argmax_dropout"), "C_k8_sample_m1_dropout_only": ("tgt_k8_sample_m1_dropout", "tgt_k1"),
             "C_k1_minus_demol": ("tgt_k1", "demol"), "C_k1_minus_gptt": ("tgt_k1", "gptt"),
             "C_secondary_k8_minus_k1": ("sec_k8_full", "sec_k1"), "C_secondary_k1_minus_demol": ("sec_k1", "demol"),
             "C_secondary_k1_minus_gptt": ("sec_k1", "gptt")}
    for name, (a, b) in pairs.items():
        contrasts[name] = dict(a=a, b=b, **analyse(err[a] - err[b], x, cov, masks, est, rng))
    report = dict(
        format="molgap-d0prime-report-v1", estimator_sha256=est_sha, estimator_path=str(ESTIMATOR.name),
        rows=dict(first=int(DEV[0]), last=int(DEV[-1]), n=len(DEV)), prediction_files=info, identity_check=identity,
        mae_meV=mae, row_alignment=align,
        covariate_summary={k: dict(mean=float(v.mean()), sd=float(v.std()), min=float(v.min()), max=float(v.max())) for k, v in cov.items()},
        vif=dict(zip(names, vif(x))), contrasts=contrasts)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(dict(identity=identity, mae=mae, align=align, vif=report["vif"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
