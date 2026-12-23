"""Stage 2: same-graph groups in rows [0,500000), geometry tables per group -> evidence/groups.pkl, evidence/groups_counts.json"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import json, pickle, time, hashlib
from collections import defaultdict
import numpy as np, torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from common import EVID, SIDECAR, N_ROWS, SHARD_ROWS, ram_guard
RDLogger.DisableLog("rdApp.*")
t0 = time.time()
Z = np.load(EVID / "canon.npz"); raw, kb, y = Z["raw"], Z["kb"], Z["y"]
assert len(raw) == N_ROWS
ROT = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")

# ---- counts under the several definitions
counts = {}
def grp(keys):
    d = defaultdict(list)
    for i, k in enumerate(keys):
        if k: d[k].append(i)
    return {k: v for k, v in d.items() if len(v) > 1}
differs = lambda m: float(np.ptp(y[m])) > 1e-6
g_raw = grp(raw); g_kb = grp(kb)
counts["raw_string_groups_ge2"] = len(g_raw)
counts["raw_string_groups_differing_labels"] = sum(differs(m) for m in g_raw.values())
counts["kb_groups_ge2"] = len(g_kb); counts["kb_members_in_groups"] = int(sum(len(m) for m in g_kb.values()))
counts["kb_groups_differing_labels"] = sum(differs(m) for m in g_kb.values())

# ---- sidecar (shards 0000-0009 = rows [0,500000)); digest check against the manifest
man = json.load(open(f"{SIDECAR}/manifest.json"))
assert man["status"] == "complete" and man["rows"]["source_idx_stop"] == N_ROWS
shards = []
for k, rec in enumerate(man["shards"]):
    p = f"{SIDECAR}/{rec['file']}"
    assert rec["source_idx_start"] == k * SHARD_ROWS and hashlib.sha256(open(p, "rb").read()).hexdigest() == rec["sha256"], p
    s = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
    assert s["format"] == "molgap-pcqm-dft-geometry-shard-v1" and int(s["source_idx"][0]) == k * SHARD_ROWS
    shards.append((s["pos"].numpy(), s["atom_offsets"].numpy(), s["valid"].numpy()))
assert len(shards) == 10
def geom(i):
    k, r = divmod(i, SHARD_ROWS); p, o, v = shards[k]
    return p[o[r]:o[r + 1]], bool(v[r])

CLS = ("C_ar", "C_sp2", "C_sp3", "N_ar", "N", "O", "S", "X")
def atom_class(a):
    z, ar = a.GetAtomicNum(), a.GetIsAromatic()
    if z == 6: return 0 if ar else (1 if a.GetHybridization() == Chem.HybridizationType.SP2 else 2)
    if z == 7: return 3 if ar else 4
    return {8: 5, 16: 6}.get(z, 7)

stat = defaultdict(int); out = []
for gi, (key, members) in enumerate(g_kb.items()):
    by_raw = defaultdict(list)
    for i in members: by_raw[raw[i]].append(i)
    best = max(by_raw.values(), key=lambda v: (len(v), -v[0]))
    stat["members_dropped_other_raw"] += len(members) - len(best)
    if len(best) < 2: stat["groups_lost_other_raw"] += 1; continue
    stat["groups_identical_raw_ge2"] += 1
    mol = Chem.MolFromSmiles(raw[best[0]]); n = mol.GetNumAtoms()
    ok = []
    for i in best:
        pos, valid = geom(i)
        if not valid or len(pos) != n or not np.isfinite(pos).all(): stat["members_dropped_invalid_geometry"] += 1; continue
        ok.append((i, pos))
    if len(ok) < 2: stat["groups_lost_invalid_geometry"] += 1; continue
    rows = [i for i, _ in ok]
    if not differs(rows): stat["groups_lost_equal_labels"] += 1; continue
    hop = Chem.GetDistanceMatrix(mol); ia, ib = np.triu_indices(n, 1); h = np.minimum(hop[ia, ib], 99).astype(int)
    if not (h == 1).any(): stat["groups_lost_no_bond"] += 1; continue
    P = np.stack([p for _, p in ok]); D = np.linalg.norm(P[:, ia] - P[:, ib], axis=-1)  # (nm, npair)
    bond_med = np.median(D[:, h == 1], axis=1)
    keep = (bond_med > 1.1) & (bond_med < 1.7)
    if not keep.all():
        stat["members_dropped_misaligned"] += int((~keep).sum())
        rows = [r for r, k_ in zip(rows, keep) if k_]; D = D[keep]
        if len(rows) < 2 or not differs(rows): stat["groups_lost_misaligned"] += 1; continue
    nm = len(rows)
    cat = np.minimum(h, 7) - 1
    catsum = np.stack([np.stack([np.bincount(cat, D[m], 7), np.bincount(cat, D[m] ** 2, 7)], -1) for m in range(nm)])  # (nm,7,2)
    cls = [atom_class(a) for a in mol.GetAtoms()]
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    rot = {frozenset(m) for m in mol.GetSubstructMatches(ROT)}
    pos_index, pos_hop, pos_cell, pos_mult, pair_pos = {}, [], [], [], np.full(len(h), -1)
    for q in np.where((h >= 3) & (h <= 6))[0]:
        a, b = int(ia[q]), int(ib[q]); path = Chem.GetShortestPath(mol, a, b)
        bonds = [frozenset((path[t], path[t + 1])) for t in range(len(path) - 1)]
        lo, hi = sorted((cls[a], cls[b]))
        cell = ("E3", lo, hi, int(bonds[1] in rot)) if h[q] == 3 else ("E46", lo, hi, min(sum(bd in rot for bd in bonds), 2))
        pk = (int(h[q]), *sorted((ranks[a], ranks[b])), cell)
        if pk not in pos_index:
            pos_index[pk] = len(pos_hop); pos_hop.append(int(h[q])); pos_cell.append(cell); pos_mult.append(0)
        pair_pos[q] = pos_index[pk]; pos_mult[pos_index[pk]] += 1
    sel = pair_pos >= 0; npos = len(pos_hop)
    pos_sum = np.stack([np.stack([np.bincount(pair_pos[sel], D[m, sel], npos), np.bincount(pair_pos[sel], D[m, sel] ** 2, npos)], -1) for m in range(nm)])
    # per member pair: mean |change| over hop-3 and hop 4-6 pairs (for reporting only)
    chg = {}
    for a_ in range(nm):
        for b_ in range(a_ + 1, nm):
            dd = np.abs(D[b_] - D[a_]); chg[(a_, b_)] = (float(dd[h == 3].mean()) if (h == 3).any() else 0.0, float(dd[(h >= 4) & (h <= 6)].mean()) if ((h >= 4) & (h <= 6)).any() else 0.0)
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if not sc: sc = "ACYC|" + Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(Chem.Mol(mol)))
    out.append(dict(gid=len(out), key=key, rows=rows, y=y[rows].copy(), scaffold=sc, catsum=catsum, pos_hop=np.array(pos_hop), pos_cell=pos_cell,
                    pos_mult=np.array(pos_mult), pos_sum=pos_sum, chg=chg, natoms=n))
    if gi % 2000 == 0: print(gi, round(time.time() - t0), "free GB", round(ram_guard("groups"), 1), flush=True)

counts.update(dict(stat))
counts["effective_groups"] = len(out); counts["effective_members"] = int(sum(len(g["rows"]) for g in out))
counts["effective_pairs"] = int(sum(len(g["rows"]) * (len(g["rows"]) - 1) // 2 for g in out))
counts["independent_scaffolds"] = len({g["scaffold"] for g in out})
counts["acyclic_groups"] = sum(g["scaffold"].startswith("ACYC|") for g in out)
counts["group_size_distribution"] = {str(k): v for k, v in sorted(defaultdict(int, {k_: sum(len(g["rows"]) == k_ for g in out) for k_ in {len(g["rows"]) for g in out}}).items())}
counts["max_row_index_used"] = int(max(max(g["rows"]) for g in out)); counts["seconds"] = round(time.time() - t0)
assert counts["max_row_index_used"] < N_ROWS
pickle.dump(out, open(EVID / "groups.pkl", "wb")); json.dump(counts, open(EVID / "groups_counts.json", "w"), indent=1)
print(json.dumps(counts, indent=1))
