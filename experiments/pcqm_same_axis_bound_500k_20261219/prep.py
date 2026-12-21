"""CPU pass: topology + SMILES -> rotatable bonds and eligible pair candidates per set. Writes D:/molgap-artifacts/same-axis-bound-20261219/prep_<SET>.pkl."""
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sab_common import CACHE, SETS, molecule_table, shard_of, topology_cohort

if __name__ == "__main__":
    names = sys.argv[1:] or list(SETS)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in names:
        lo, hi = SETS[name]
        t0 = time.time()
        table = molecule_table(topology_cohort(shard_of(lo, hi)), lo, hi)
        with open(CACHE / f"prep_{name}.pkl", "wb") as f:
            pickle.dump(dict(lo=lo, hi=hi, table=table), f)
        ok = sum(e["ok"] for e in table)
        cov = sum(len(e["cands"]) > 0 for e in table)
        print(f"{name} rows {hi - lo} rdkit_ok {ok} with_candidate_pairs {cov} {time.time() - t0:.0f}s", flush=True)
