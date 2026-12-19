"""Stage 3: do group members have different DFT pair distances? (3-hop and 4-6-hop) -> evidence/swap.json, merged into result.json"""
import json, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
Z = np.load(HERE / "evidence" / "canon.npz"); raw, rot = Z["raw"], Z["rot"].astype(int)
EDGES = (("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5-7", 5, 7), (">=8", 8, 99)); BN = [e[0] for e in EDGES]
def band_of(r): return next((k for k, (_, lo, hi) in enumerate(EDGES) if lo <= r <= hi), -1)
DIRS = [("D:/molgap-artifacts/dft_sidecar_500k_v3_20261121", range(10)), ("D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123", [10])]
shards = {}
for d, ks in DIRS:
    for k in ks:
        s = torch.load(f"{d}/shard_{k:04d}.pt", map_location="cpu", weights_only=True, mmap=True)
        shards[k] = (s["pos"].numpy(), s["atom_offsets"].numpy(), s["valid"].numpy())
def pos_of(i):
    k, r = divmod(i, 50_000); p, o, v = shards[k]
    return (p[o[r]:o[r + 1]], bool(v[r]))
HOPS = {"3": lambda h: h == 3, "4-6": lambda h: (h >= 4) & (h <= 6), "1-2": lambda h: (h >= 1) & (h <= 2), "7+": lambda h: h >= 7}
def compare(i, j):
    """per hop class: (identity mean|d diff|, best-of-automorphisms mean|d diff|, frac >0.5A for best). None if invalid."""
    pi, vi = pos_of(i); pj, vj = pos_of(j)
    if not (vi and vj) or not (np.isfinite(pi).all() and np.isfinite(pj).all()): return None
    mi, mj = Chem.MolFromSmiles(raw[i]), Chem.MolFromSmiles(raw[j])
    if mi is None or mj is None or mi.GetNumAtoms() != len(pi) or mj.GetNumAtoms() != len(pj): return None
    hop = Chem.GetDistanceMatrix(mi); iu = np.triu_indices(len(pi), 1); h = hop[iu]
    Di = np.linalg.norm(pi[:, None] - pi[None], axis=-1)[iu]
    mats = mi.GetSubstructMatches(mj, uniquify=False, maxMatches=64, useChirality=False)
    if not mats: return None
    sel = (h >= 3) & (h <= 6)
    best, bestv = None, 1e9
    ident = None
    for m in mats:
        m = np.array(m)  # atom k of mj sits at atom m[k] of mi ; reorder pj into mi order
        q = np.empty_like(pj); q[m] = pj
        Dj = np.linalg.norm(q[:, None] - q[None], axis=-1)[iu]
        v = np.abs(Di - Dj)[sel].mean() if sel.any() else 0.0
        if v < bestv: best, bestv = np.abs(Di - Dj), v
        if raw[i] == raw[j] and (m == np.arange(len(m))).all(): ident = np.abs(Di - Dj)
    if raw[i] == raw[j] and ident is None:  # identity is not an isomorphism?? (cannot happen) -> compute directly
        Dj = np.linalg.norm(pj[:, None] - pj[None], axis=-1)[iu]; ident = np.abs(Di - Dj)
    out = {}
    for n, f in HOPS.items():
        s = f(h)
        if s.any(): out[n] = (float(ident[s].mean()) if ident is not None else None, float(best[s].mean()), float((best[s] > 0.5).mean()))
    return out
res = {}
for name in ("B_kept", "A_stripped"):
    gid = np.load(HERE / "evidence" / f"gid_{name}.npy"); members = defaultdict(list)
    for i in np.where(gid >= 0)[0]: members[gid[i]].append(int(i))
    acc = {b: {n: [] for n in HOPS} for b in BN + ["all"]}; accid = {b: {n: [] for n in HOPS} for b in BN + ["all"]}; frac = {b: {n: [] for n in HOPS} for b in BN + ["all"]}
    npairs = defaultdict(int); skipped = 0; t0 = time.time()
    for g, m in members.items():
        i, j = m[0], m[1]  # one representative pair per group (first two members) to keep groups equally weighted
        c = compare(i, j)
        if c is None: skipped += 1; continue
        b = BN[band_of(rot[i])] if band_of(rot[i]) >= 0 else None
        for tag in ([b] if b else []) + ["all"]:
            npairs[tag] += 1
            for n, (idn, bst, fr) in c.items():
                acc[tag][n].append(bst); frac[tag][n].append(fr)
                if idn is not None: accid[tag][n].append(idn)
    res[name] = dict(skipped=skipped, groups_compared=dict(npairs), seconds=time.time() - t0, by_band={
        b: {n: dict(groups=len(acc[b][n]), mean_abs_diff_best_automorphism_A=(float(np.mean(acc[b][n])) if acc[b][n] else None),
                    mean_abs_diff_identity_order_A=(float(np.mean(accid[b][n])) if accid[b][n] else None),
                    frac_pairs_diff_gt_0p5A=(float(np.mean(frac[b][n])) if frac[b][n] else None)) for n in HOPS} for b in BN + ["all"]})
    print(name, json.dumps(res[name], indent=1), flush=True)
(HERE / "evidence" / "swap.json").write_text(json.dumps(res, indent=1))
r = json.loads((HERE / "result.json").read_text()); r["geometry_swap_check"] = res; (HERE / "result.json").write_text(json.dumps(r, indent=1))
