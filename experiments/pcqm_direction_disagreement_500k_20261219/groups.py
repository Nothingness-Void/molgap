"""CPU only: canonical heavy-atom graph key and scaffold group for PCQM rows [0, 500000) (raw SMILES from the official csv).

graph key  = non-isomeric canonical SMILES (duplicate-graph test); group = Bemis-Murcko scaffold SMILES, or for acyclic molecules the
generic skeleton (every atom -> *, every bond single) as the fixed acyclic topology group. Writes evidence/mol_groups.npz.
"""
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
HERE = Path(__file__).resolve().parent
ROWS = 500_000


def h64(text):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little") >> 1  # fits int64


def keys(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", "", False
    graph = Chem.MolToSmiles(mol, isomericSmiles=False)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold.GetNumAtoms() == 0:
        generic = Chem.MolFromSmiles(graph)
        rw = Chem.RWMol(generic)
        for atom in rw.GetAtoms():
            atom.SetAtomicNum(0)
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            atom.SetIsAromatic(False)
        for bond in rw.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
        return graph, "ACYCLIC:" + Chem.MolToSmiles(rw, canonical=True), False
    return graph, "RING:" + Chem.MolToSmiles(scaffold), True


def main():
    RDLogger.DisableLog("rdApp.*")
    graph_h, group_h, has_ring, bad = np.zeros(ROWS, np.int64), np.zeros(ROWS, np.int64), np.zeros(ROWS, bool), 0
    with gzip.open(RAW_CSV, "rt") as stream:
        for k, row in enumerate(csv.DictReader(stream)):
            if k >= ROWS:
                break
            graph, group, ring = keys(row["smiles"])
            if not graph:
                bad += 1
            graph_h[k], group_h[k], has_ring[k] = h64(graph), h64(group), ring
            if k % 50_000 == 0:
                print(k, flush=True)
    np.savez_compressed(HERE / "evidence" / "mol_groups.npz", graph=graph_h, group=group_h, ring=has_ring, unparsable=bad)
    print(f"done unparsable={bad} unique graphs={len(np.unique(graph_h))} groups={len(np.unique(group_h))} acyclic={int((~has_ring).sum())}")


if __name__ == "__main__":
    main()
