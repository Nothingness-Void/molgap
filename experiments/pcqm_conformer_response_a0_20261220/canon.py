"""Stage 1: canonical stereo-kept keys, raw SMILES, Gap labels for rows [0,500000) only -> evidence/canon.npz"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import csv, gzip, time, itertools
import numpy as np
from rdkit import Chem, RDLogger
from common import RAW_CSV, N_ROWS, EVID, ram_guard
RDLogger.DisableLog("rdApp.*")
t0 = time.time()
raw, kb, y = [], [], np.zeros(N_ROWS)
with gzip.open(RAW_CSV, "rt") as f:
    for k, row in enumerate(itertools.islice(csv.DictReader(f), N_ROWS)):
        s = row["smiles"]; raw.append(s); y[k] = float(row["homolumogap"])
        m = Chem.MolFromSmiles(s)
        kb.append("" if m is None else Chem.MolToSmiles(m))
        if k % 100000 == 0:
            print(k, round(time.time() - t0), "free GB", round(ram_guard("canon"), 1), flush=True)
assert len(raw) == N_ROWS
np.savez_compressed(EVID / "canon.npz", raw=np.array(raw), kb=np.array(kb), y=y)
print("done", round(time.time() - t0), "unparsable", sum(1 for k in kb if not k))
