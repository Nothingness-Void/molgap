"""Map xtb labels from SDF heavy-atom order onto the graph order used by the models.

The DFT sidecar stores the same heavy-atom coordinates in graph order. We match coordinates (tolerance 2e-3 A,
one-to-one) and permute every per-atom array; bond endpoints are renamed. Rows that fail any check, or that the
sidecar marks invalid, get usable=False.

  align.py --xtb xtb_0000000.npz --sidecar .../shard_0000.pt --sidecar-first-row 0 --out aligned_0000000.npz
"""
import argparse

import numpy as np
import torch


def align(xtb, sidecar_path, sidecar_first_row, first_row):
    side = torch.load(sidecar_path, map_location="cpu", weights_only=True, mmap=True)
    off, pos, valid = side["atom_offsets"].numpy(), side["pos"].numpy(), side["valid"].numpy()
    n = len(xtb["ok"])
    nh, nb = xtb["n_heavy"], xtb["n_bond"]
    ho, bo = np.r_[0, nh.cumsum()], np.r_[0, nb.cumsum()]
    out = {k: np.zeros_like(xtb[k]) for k in ("q_group", "q_atom", "homo_w", "lumo_w", "xyz", "bond")}
    usable = np.zeros(n, bool)
    for k in range(n):
        if not xtb["ok"][k]:
            continue
        g = first_row + k - sidecar_first_row
        if not valid[g] or off[g + 1] - off[g] != nh[k]:
            continue
        ref, xyz = pos[off[g]:off[g + 1]], xtb["xyz"][ho[k]:ho[k + 1]]
        dist = np.linalg.norm(ref[:, None] - xyz[None], axis=-1)
        perm = dist.argmin(1)  # graph atom -> SDF atom
        if dist.min(1).max() > 2e-3 or len(set(perm.tolist())) != nh[k]:
            continue
        inv = np.empty_like(perm)
        inv[perm] = np.arange(nh[k])
        a, b = ho[k], ho[k + 1]
        for key in ("q_group", "q_atom", "homo_w", "lumo_w"):
            out[key][a:b] = xtb[key][a:b][perm]
        out["xyz"][a:b] = ref
        bond = xtb["bond"][bo[k]:bo[k + 1]].copy()
        bond[:, 0], bond[:, 1] = inv[bond[:, 0].astype(int)], inv[bond[:, 1].astype(int)]
        out["bond"][bo[k]:bo[k + 1]] = bond
        usable[k] = True
    return dict(xtb, **out, usable=usable)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xtb", required=True)
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--sidecar-first-row", type=int, required=True)
    parser.add_argument("--first-row", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    data = align(dict(np.load(args.xtb)), args.sidecar, args.sidecar_first_row, args.first_row)
    np.savez(args.out, **data)
    print(dict(rows=len(data["ok"]), ok=int(data["ok"].sum()), usable=int(data["usable"].sum())))


if __name__ == "__main__":
    main()
