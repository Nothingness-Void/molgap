"""Fixed-shape DeMol-CIN batches for CUDA-graph execution: pad every entity level to a cap.

Pad entities form ONE extra graph (index ``bsz``) and connect only to each other, so the real graphs' sums, means and counts
are unchanged. Safe construction (the line-graph term other = u[src] + v[src] - c must stay inside the pad graph):
all pad bonds are self-loops on the first pad atom p, every pad line-graph edge is (first pad bond, first pad bond, centre p),
ring pairs link p / the first pad bond to the first pad ring. Features are zero (valid embedding rows, ring_size 0).
A cap is exclusive: a level needs at least one pad row, so a real count must stay below its cap.
"""
from __future__ import annotations

from copy import copy

import torch

LEVELS = ("node", "bond", "lg", "ring", "ra", "rb")


def real_counts(batch) -> dict[str, int]:
    return {"node": int(batch.x.shape[0]), "bond": int(batch.bond_attr.shape[0]), "lg": int(batch.lg_center_atom.numel()),
            "ring": int(batch.ring_size.shape[0]), "ra": int(batch.ring_to_atom.shape[1]), "rb": int(batch.ring_to_bond.shape[1])}


def fits(batch, caps: dict[str, int]) -> bool:
    return all(real_counts(batch)[level] < caps[level] for level in LEVELS)


def pad_batch(batch, caps: dict[str, int]):
    """Shallow copy of a prepared batch padded to ``caps``; num_graphs becomes bsz + 1 (the last graph is padding)."""
    n = real_counts(batch)
    if not all(n[level] < caps[level] for level in LEVELS):
        raise ValueError("Batch exceeds the padding caps; run it eagerly")
    bsz, dev = int(batch.num_graphs), batch.x.device
    pad = {level: caps[level] - n[level] for level in LEVELS}
    p, pb, pr = n["node"], n["bond"], n["ring"]  # first pad atom / bond / ring index

    def fill(rows: int, value: int, like: torch.Tensor) -> torch.Tensor:
        return torch.full((rows,), value, dtype=like.dtype, device=dev)

    out = copy(batch)
    out.x = torch.cat((batch.x, batch.x.new_zeros((pad["node"], batch.x.shape[1]))))
    out.atom_spse = torch.cat((batch.atom_spse, batch.atom_spse.new_zeros((pad["node"], batch.atom_spse.shape[1]))))
    out.batch = torch.cat((batch.batch, fill(pad["node"], bsz, batch.batch)))
    out.bond_attr = torch.cat((batch.bond_attr, batch.bond_attr.new_zeros((pad["bond"], batch.bond_attr.shape[1]))))
    out.bond_spse = torch.cat((batch.bond_spse, batch.bond_spse.new_zeros((pad["bond"], batch.bond_spse.shape[1]))))
    out.bond_to_atom = torch.cat((batch.bond_to_atom, torch.full((2, pad["bond"]), p, dtype=batch.bond_to_atom.dtype, device=dev)), 1)
    out.bond_batch = torch.cat((batch.bond_batch, fill(pad["bond"], bsz, batch.bond_batch)))
    out.lg_edge_index = torch.cat((batch.lg_edge_index, torch.full((2, pad["lg"]), pb, dtype=batch.lg_edge_index.dtype, device=dev)), 1)
    out.lg_center_atom = torch.cat((batch.lg_center_atom, fill(pad["lg"], p, batch.lg_center_atom)))
    out.ring_size = torch.cat((batch.ring_size, batch.ring_size.new_zeros(pad["ring"])))
    out.ring_batch = torch.cat((batch.ring_batch, fill(pad["ring"], bsz, batch.ring_batch)))
    out.ring_to_atom = torch.cat((batch.ring_to_atom, torch.stack((fill(pad["ra"], p, batch.ring_to_atom), fill(pad["ra"], pr, batch.ring_to_atom)))), 1)
    out.ring_to_bond = torch.cat((batch.ring_to_bond, torch.stack((fill(pad["rb"], pb, batch.ring_to_bond), fill(pad["rb"], pr, batch.ring_to_bond)))), 1)
    out.y = torch.cat((batch.y.reshape(-1), batch.y.new_zeros(1)))
    out._num_graphs = bsz + 1
    return out
