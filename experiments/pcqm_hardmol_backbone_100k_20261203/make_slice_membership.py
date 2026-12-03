"""Rebuild slice_membership.json from table_70k.csv (hard_molecule_causal_20261203). Reads only `row`, `sanitize_ok`,
`n_arom_rings` and the RDKit flag columns, never gap_eV or e2d. Usage: make_slice_membership.py TABLE.csv OUT.json [--check]
(--check compares the rebuilt bytes with OUT.json instead of writing it; exit 1 if different)."""
import json
import sys
from pathlib import Path

import pandas as pd

FLAGS = ["no_arom_ring", "acyclic", "ring_ge7", "stereo_double_bond", "g_imine_azo", "g_amine_sec", "g_carboxylic_acid",
         "g_amine_tert", "radical"]
table = pd.read_csv(sys.argv[1], usecols=["row", "sanitize_ok", "n_arom_rings", *FLAGS])
table = table[table.row.between(500_000, 549_999)]
assert table.row.tolist() == list(range(500_000, 550_000)), "unexpected development cohort"
rows = lambda mask: [int(r) for r in table.row[mask]]
hard = (table[["no_arom_ring", "acyclic", "ring_ge7", "stereo_double_bond"]] == 1).any(axis=1)
slices = {"hard_union": rows(hard), **{f: rows(table[f] == 1) for f in FLAGS[:8]}, "arom2": rows(table.n_arom_rings >= 2),
          "radical": rows(table.radical == 1)}
out = {"rows": "500000-549999 (50000)", "source": "table_70k.csv RDKit structural flags; no gap label",
       "slices": slices, "sanitize_failed_rows": rows(table.sanitize_ok == 0)}
output = Path(sys.argv[2])
payload = json.dumps(out, separators=(",", ":")).encode("utf-8")
if "--check" in sys.argv:
    same = output.read_bytes() == payload
    print("identical" if same else "DIFFERENT")
    sys.exit(0 if same else 1)
output.write_bytes(payload)
