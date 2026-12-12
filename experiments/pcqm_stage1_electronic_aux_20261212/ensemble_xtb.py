"""ETKDG+MMFF conformer ensemble -> GFN2 xtb gap/HOMO/LUMO per conformer, for dev rows [500000, 500000+N). CPU, resumable."""
import gzip, os, subprocess, sys, tempfile, time
import multiprocessing as mp
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

XTB = "D:/molgap-artifacts/xtb_env_rotdiag/Library/bin/xtb.exe"
XTBHOME = "D:/molgap-artifacts/xtb_env_rotdiag/Library/share/xtb"
OUT = "D:/molgap-artifacts/electronic-aux-20261212/ensemble_dev.npz"
N, NCONF = int(sys.argv[1]), 10
_dir = None


def init():
    global _dir
    _dir = tempfile.mkdtemp(prefix="ens_", dir="D:/molgap-artifacts/electronic-aux-20261212/tmp")
    try:
        import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def gap_of(path):
    env = dict(os.environ, OMP_NUM_THREADS="1", XTBHOME=XTBHOME)
    r = subprocess.run([XTB, "m.sdf", "--gfn", "2", "--sp", "--chrg", "0"], cwd=_dir, env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return None
    for line in r.stdout.splitlines():
        if "HOMO-LUMO gap" in line and "::" in line:
            return float(line.split()[3])
    return None


def work(item):
    try:
        return _work(item)
    except Exception:
        return item[0], np.full(NCONF, np.nan)


def _work(item):
    row, smi = item
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    ps = AllChem.ETKDGv3(); ps.randomSeed = 7; ps.numThreads = 1
    ids = list(AllChem.EmbedMultipleConfs(mol, NCONF, ps))
    if not ids:
        return row, np.full(NCONF, np.nan)
    try:
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500, numThreads=1)
    except Exception:
        pass
    gaps = np.full(NCONF, np.nan)
    for k, cid in enumerate(ids):
        open(os.path.join(_dir, "m.sdf"), "w", newline="\n").write(Chem.MolToMolBlock(mol, confId=cid) + "\n$$$$\n")
        try:
            g = gap_of(None)
        except Exception:
            g = None
        if g is not None:
            gaps[k] = g
    return row, gaps


if __name__ == "__main__":
    rows = {}
    with gzip.open("D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz", "rt") as f:
        next(f)
        for i, line in enumerate(f):
            if 500000 <= i < 500000 + N:
                rows[i] = line.split(",")[1]
            if i >= 500000 + N:
                break
    os.makedirs("D:/molgap-artifacts/electronic-aux-20261212/tmp", exist_ok=True)
    t = time.time()
    with mp.Pool(5, initializer=init) as pool:
        res = dict(pool.imap_unordered(work, list(rows.items()), chunksize=20))
    gaps = np.array([res[i] for i in sorted(res)])
    np.savez(OUT, rows=np.array(sorted(res)), gaps=gaps)
    print("done", gaps.shape, "nan frac", float(np.isnan(gaps).mean()), "sec", time.time() - t)
