"""Replicate-molecule bound on the front-half ceiling (protocol_addendum_4). Stages: keys, measure."""
import csv
import gzip
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from hashlib import blake2b
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
PRIMARY = Path("D:/文档/molgap")
ZIP = PRIMARY / "data" / "raw" / "pcqm4m-v2.zip"
STORE = "D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207/pcqm_325m_minustail_store.pt"
CACHE = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/ceiling")
STOP = 3_250_000
sys.dont_write_bytecode = True
RDLogger.DisableLog("rdApp.*")


def smiles_rows():
    with zipfile.ZipFile(ZIP) as archive, archive.open("pcqm4m-v2/raw/data.csv.gz") as raw:
        reader = csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="utf-8"))
        assert next(reader)[:2] == ["idx", "smiles"]
        for row, line in zip(range(STOP), reader):
            assert int(line[0]) == row
            yield row, line[1]


def keys():
    """Group rows by stereo- and isotope-free canonical SMILES; keep groups of two or more."""
    CACHE.mkdir(parents=True, exist_ok=True)
    first, groups, smiles_of, failed, t0 = {}, defaultdict(list), {}, 0, time.time()
    for row, smiles in smiles_rows():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed += 1
            continue
        key = blake2b(Chem.MolToSmiles(mol, isomericSmiles=False).encode(), digest_size=10).digest()
        if key in first:
            groups[key].append(row)
        else:
            first[key] = row
        if row % 250_000 == 0:
            print(f"row {row} groups {len(groups)} {time.time() - t0:.0f}s", flush=True)
    members = [[first[k]] + v for k, v in groups.items()]
    wanted = {r for g in members for r in g}
    for row, smiles in smiles_rows():
        if row in wanted:
            smiles_of[row] = smiles
    (CACHE / "groups.json").write_text(json.dumps(dict(groups=members, smiles=smiles_of, failed=failed)))
    print(f"groups {len(members)} rows {len(wanted)} failed {failed}")


def relation(a, b):
    """Kind of the pair of RDKit molecules that share a stereo-free skeleton."""
    iso_a, iso_b = Chem.MolToSmiles(a), Chem.MolToSmiles(b)
    if iso_a == iso_b:
        return "duplicate"
    mirror = Chem.Mol(a)
    for atom in mirror.GetAtoms():
        atom.InvertChirality()
    if Chem.MolToSmiles(mirror) == iso_b:
        return "enantiomer"
    plain = []
    for mol in (a, b):
        copy = Chem.Mol(mol)
        for atom in copy.GetAtoms():
            atom.SetIsotope(0)
        plain.append(Chem.MolToSmiles(copy))
    if plain[0] == plain[1]:
        return "isotope"
    return "other_stereo"


if __name__ == "__main__":
    keys()
