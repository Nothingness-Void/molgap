"""Does the DFT conformer depend on atom numbering that a permutation-invariant 2D model cannot see?

Train rows [0, 50000). Quads: bond a-b, two other neighbours i, i' of a that are graph-equivalent or not, one
neighbour j of b. Is the i with the lower InChI canonical number (or lower PCQM atom index) the farther one from j?
50% = numbering carries nothing. All inputs are 2D; DFT coordinates are only the thing being explained.
"""
import json

import numpy as np
from rdkit import Chem, RDLogger

from obabel_repro import HERE, boot, smiles_table
from score import LOCAL
from sidecar import Cohort, sidecar_shards

RDLogger.DisableLog("rdApp.*")


def inchi_numbers(mol):
    """RDKit atom index -> InChI canonical number (None when InChI fails)."""
    out = Chem.MolToInchiAndAuxInfo(mol)
    if not out or not out[1]:
        return None
    field = [f for f in out[1].split("/") if f.startswith("N:")]
    if not field:
        return None
    order = [int(v) for part in field[0][2:].split(";") for v in part.split(",")]
    if sorted(order) != list(range(1, mol.GetNumAtoms() + 1)):
        return None
    number = np.empty(mol.GetNumAtoms(), int)
    number[np.array(order) - 1] = np.arange(len(order))
    return number


def main(rows=50_000):
    shards = sidecar_shards(LOCAL["sidecar"], LOCAL["sidecar"] + "/manifest.json",
                            LOCAL["dev_dir"] + "/manifest.json", LOCAL["dev_dir"])
    train = Cohort(LOCAL["fixed"], shards, "train", rows=rows)
    smiles = smiles_table(rows)
    stats, identity, total = {}, 0, 0
    for r in range(rows):
        if not train.valid[r]:
            continue
        mol = Chem.MolFromSmiles(smiles[r])
        pos = train.pos[train.xptr[r]:train.xptr[r + 1]].astype(np.float64)
        if mol is None or mol.GetNumAtoms() != len(pos):
            continue
        number = inchi_numbers(mol)
        if number is None:
            continue
        total += 1
        identity += bool((number == np.arange(len(number))).all())
        sym = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        for bond in mol.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            for a, b in ((bond.GetBeginAtom(), bond.GetEndAtom()), (bond.GetEndAtom(), bond.GetBeginAtom())):
                subs = [n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() != b.GetIdx()]
                far = [n.GetIdx() for n in b.GetNeighbors() if n.GetIdx() != a.GetIdx()]
                for x in range(len(subs)):
                    for y in range(x + 1, len(subs)):
                        i, k = subs[x], subs[y]
                        same_sym = sym[i] == sym[k]
                        same_el = mol.GetAtomWithIdx(i).GetAtomicNum() == mol.GetAtomWithIdx(k).GetAtomicNum()
                        ring = a.IsInRing()
                        for j in far:
                            diff = np.linalg.norm(pos[i] - pos[j]) - np.linalg.norm(pos[k] - pos[j])
                            if abs(diff) < 0.3:
                                continue
                            keys = ["equivalent" if same_sym else "inequivalent_same_element" if same_el else "other"]
                            if keys[0] != "other":
                                keys.append(keys[0] + ("_ring_centre" if ring else "_chain_centre"))
                            for name, low_first in (("inchi", number[i] < number[k]), ("pcqm_index", i < k)):
                                hit = float((diff > 0) == low_first)
                                for key in keys:
                                    store = stats.setdefault((name, key), {})
                                    got = store.setdefault(r, [0.0, 0])
                                    got[0] += hit
                                    got[1] += 1
    out = dict(molecules=total, inchi_order_equals_pcqm_order=identity / total)
    for (name, key), store in sorted(stats.items()):
        v = np.array(list(store.values()))
        point, interval = boot(v[:, 0], v[:, 1], draws=2000)
        out[f"{name}:{key}"] = dict(share_lower_number_is_farther=point, ci95=interval, cases=int(v[:, 1].sum()),
                                    molecules=len(v))
    (HERE / "results" / "order_leak.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for key, value in out.items():
        print(key, value)


if __name__ == "__main__":
    main()
