"""Stage 1: canonical keys, heavy atoms, rotatable counts for rows [0,550000). Writes evidence/canon.npz."""
import csv, gzip, time
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
ROT = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
N = 550_000
raw, ka, kb, y = [], [], [], np.zeros(N)
heavy = np.zeros(N, np.int16); rot = np.full(N, -1, np.int16)
t0 = time.time()
with gzip.open(RAW_CSV, "rt") as f:
    for k, row in enumerate(csv.DictReader(f)):
        if k >= N: break
        s = row["smiles"]; raw.append(s); y[k] = float(row["homolumogap"])
        m = Chem.MolFromSmiles(s)
        if m is None:
            ka.append(""); kb.append(""); continue
        ka.append(Chem.MolToSmiles(m, isomericSmiles=False)); kb.append(Chem.MolToSmiles(m))
        heavy[k] = m.GetNumHeavyAtoms(); rot[k] = len(m.GetSubstructMatches(ROT))
        if k % 100000 == 0: print(k, time.time() - t0, flush=True)
assert len(raw) == N
np.savez_compressed("evidence/canon.npz", raw=np.array(raw), ka=np.array(ka), kb=np.array(kb), y=y, heavy=heavy, rot=rot)
print("done", time.time() - t0, "unparsable", int((rot < 0).sum()))
