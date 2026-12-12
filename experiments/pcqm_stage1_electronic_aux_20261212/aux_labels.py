"""Concatenate aligned xtb label shards for rows [0, n) into flat arrays with per-molecule offsets (graph order)."""
import sys
import numpy as np
ART = "D:/molgap-artifacts/electronic-aux-20261212/xtb"
n = int(sys.argv[1])
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
parts = [dict(np.load(f"{ART}/aligned_{s:07d}.npz")) for s in range(start, start + n, 10000)]
assert all(p["usable"].all() for p in parts) or print("unusable rows:", sum(int((~p["usable"]).sum()) for p in parts))
cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
out = dict(usable=cat("usable"), n_heavy=cat("n_heavy"), n_bond=cat("n_bond"), scal=cat("scal"),
           q_group=cat("q_group"), q_atom=cat("q_atom"), homo_w=cat("homo_w"), lumo_w=cat("lumo_w"), bond=cat("bond"))
np.savez(f"D:/molgap-artifacts/electronic-aux-20261212/aux_labels_{n}.npz" if start == 0 else f"D:/molgap-artifacts/electronic-aux-20261212/aux_labels_dev.npz", **out)
print({k: v.shape for k, v in out.items()})
