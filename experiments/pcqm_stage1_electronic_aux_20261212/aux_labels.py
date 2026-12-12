"""Concatenate aligned xtb label shards into flat arrays with per-molecule offsets that follow the graph's atom counts.

  aux_labels.py N [START]   rows [START, START+N); START=0 -> aux_labels_N.npz, else aux_labels_dev.npz
Rows xtb or alignment could not label keep their graph atom count with zero labels and usable=False (masked in the loss).
"""
import sys

import numpy as np
import torch

ART = "D:/molgap-artifacts/electronic-aux-20261212"
SIDE = "D:/molgap-artifacts/dft_sidecar_500k_v3_20261121/shard_{:04d}.pt"
DEVSIDE = "D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123/shard_0010.pt"
n = int(sys.argv[1])
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
parts = []
for s in range(start, start + n, 10000):
    p = dict(np.load(f"{ART}/xtb/aligned_{s:07d}.npz"))
    k = s // 50000
    side = torch.load(DEVSIDE if s >= 500000 else SIDE.format(k), map_location="cpu", weights_only=True, mmap=True)
    first = s - (500000 if s >= 500000 else k * 50000)
    gc = np.diff(side["atom_offsets"].numpy()[first:first + 10001]).astype(np.int32)
    ho, bo = np.r_[0, p["n_heavy"].cumsum()], np.r_[0, p["n_bond"].cumsum()]
    bad = np.where(~p["usable"])[0]
    if len(bad):                                               # rebuild without the bad rows' segments, then pad zeros
        atom_keys = ("q_group", "q_atom", "homo_w", "lumo_w", "xyz")
        pieces = {k: [] for k in atom_keys + ("bond",)}
        last = 0
        for row in list(bad) + [len(gc)]:
            for k in atom_keys:
                pieces[k].append(p[k][ho[last]:ho[row]])
            pieces["bond"].append(p["bond"][bo[last]:bo[row]])
            if row < len(gc):
                for k in atom_keys:
                    pieces[k].append(np.zeros((gc[row],) + p[k].shape[1:], np.float32))
            last = row + 1
        for k, v in pieces.items():
            p[k] = np.concatenate(v)
        p["n_heavy"] = p["n_heavy"].copy(); p["n_bond"] = p["n_bond"].copy()
        p["n_heavy"][bad], p["n_bond"][bad] = gc[bad], 0
    assert np.array_equal(p["n_heavy"], gc), "label atom counts differ from the graph"
    assert len(p["q_group"]) == int(gc.sum())
    parts.append(p)
print("unusable rows (zero labels, masked in the loss):", sum(int((~p["usable"]).sum()) for p in parts))
cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
out = dict(usable=cat("usable"), n_heavy=cat("n_heavy"), n_bond=cat("n_bond"), scal=cat("scal"),
           q_group=cat("q_group"), q_atom=cat("q_atom"), homo_w=cat("homo_w"), lumo_w=cat("lumo_w"), bond=cat("bond"))
np.savez(f"{ART}/aux_labels_{n}.npz" if start == 0 else f"{ART}/aux_labels_dev.npz", **out)
print({k: v.shape for k, v in out.items()})
