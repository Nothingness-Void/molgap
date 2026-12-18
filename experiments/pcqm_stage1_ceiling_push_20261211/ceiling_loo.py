"""Gap floor without shape assumptions: replicate classes (duplicate / enantiomer / isotope) with n >= 3 members.
Leave-one-out median of the other members predicts each member's gap; error(n) extrapolated in 1/(n-1)."""
import json
from collections import defaultdict

import numpy as np
import torch
from rdkit import Chem

import ceiling as C

store = torch.load(C.STORE, mmap=True, map_location="cpu", weights_only=False)
y = store["all_y"].numpy().astype(np.float64)
cache = json.loads((C.CACHE / "groups.json").read_text())
smiles = {int(k): v for k, v in cache["smiles"].items()}


def class_key(smi):
    mol = Chem.MolFromSmiles(smi)
    for atom in mol.GetAtoms():
        atom.SetIsotope(0)
    a = Chem.MolToSmiles(mol)
    for atom in mol.GetAtoms():
        atom.InvertChirality()
    return min(a, Chem.MolToSmiles(mol))


classes = defaultdict(list)
for gi, group in enumerate(cache["groups"]):
    for row in group[:40]:
        classes[(gi, class_key(smiles[row]))].append(row)
sizes = defaultdict(list)
for rows in classes.values():
    if len(rows) >= 2:
        sizes[min(len(rows), 8)].append(rows)
out = {"classes_by_size": {str(k): len(v) for k, v in sorted(sizes.items())}}
for n, groups in sorted(sizes.items()):
    if n < 3:
        continue
    loo, pair, count = 0.0, 0.0, 0
    for rows in groups:
        v = y[rows]
        for k in range(len(rows)):
            others = np.delete(v, k)
            loo += abs(v[k] - np.median(others))
            pair += np.abs(v[k] - others).mean()
            count += 1
    out[f"n{n}"] = dict(members=count, loo_median_error_meV=loo / count * 1000, mean_pair_diff_meV=pair / count * 1000,
                        ratio=loo / pair)
# extrapolate to infinite replicates: error(n) = R * (1 + c / (n - 1))
ns = [n for n in sizes if n >= 3]
if len(ns) >= 3:
    x = np.array([1 / (n - 1) for n in ns])
    e = np.array([out[f"n{n}"]["loo_median_error_meV"] for n in ns])
    slope, intercept = np.polyfit(x, e, 1)
    out["gap_floor_extrapolated_meV"] = float(intercept)
(C.HERE / "results" / "ceiling_loo.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
