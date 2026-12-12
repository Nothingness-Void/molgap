"""Leakage audit: (1) exact duplicate molecules between dev [500000,550000) and train [0,500000); (2) structural similarity vs row distance
(is row order locally clustered? this decides whether random folds leak)."""
import gzip, json, os
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")
rows = []
with gzip.open("D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz", "rt") as f:
    next(f)
    for i, l in enumerate(f):
        if i >= 550000: break
        rows.append(l.split(",")[1])
can = []
for s in rows:
    m = Chem.MolFromSmiles(s); can.append(Chem.MolToSmiles(m, isomericSmiles=False) if m else s)
train, dev = set(can[:500000]), can[500000:550000]
dup = sum(c in train for c in dev)
print("dev molecules whose flat (no-stereo) canonical SMILES also appears in train 0..500K:", dup, "of", len(dev))
tr_exact = set(rows[:500000]); print("dev exact SMILES string duplicates in train:", sum(s in tr_exact for s in rows[500000:]))
rng = np.random.default_rng(0)
def fp(s):
    m = Chem.MolFromSmiles(s)
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else DataStructs.ExplicitBitVect(2048)
q = rng.choice(np.arange(500000, 550000), 1500, replace=False)
pool_train = [fp(rows[i]) for i in rng.choice(250000, 20000, replace=False)]
dev_fp = {i: fp(rows[i]) for i in range(500000, 550000)}
res = {k: [] for k in ("adjacent_pm500", "dev_far_random", "train_0_250K_random")}
for i in q:
    f = dev_fp[i]
    adj = [dev_fp[j] for j in range(max(500000, i - 500), min(550000, i + 501)) if j != i]
    far_idx = [j for j in rng.choice(np.arange(500000, 550000), 1200) if abs(j - i) > 5000][:1000]
    res["adjacent_pm500"].append(max(DataStructs.BulkTanimotoSimilarity(f, adj)))
    res["dev_far_random"].append(max(DataStructs.BulkTanimotoSimilarity(f, [dev_fp[j] for j in far_idx])))
    res["train_0_250K_random"].append(max(DataStructs.BulkTanimotoSimilarity(f, pool_train)))
out = {k: dict(mean=float(np.mean(v)), median=float(np.median(v)), frac_ge_0_8=float(np.mean(np.array(v) >= 0.8))) for k, v in res.items()}
out["dup_flat_smiles"] = dup
b = np.load("D:/molgap-artifacts/electronic-aux-20261212/c1_dev.npz"); err = np.abs(b["pred"] - b["label"]) * 1000
isdup = np.array([c in train for c in dev]); out["c1_mae_dup_rows"] = float(err[isdup].mean()); out["c1_mae_nondup_rows"] = float(err[~isdup].mean())
exact = np.array([s in tr_exact for s in rows[500000:]]); out["c1_mae_exact_dup_rows"] = float(err[exact].mean()); out["n_exact_dup"] = int(exact.sum())
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "leak_audit_result.json"), "w"), indent=1)
