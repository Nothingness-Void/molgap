"""Compact, mmap-backed cellular tensors and synchronization-free CUDA collation."""

import json
from pathlib import Path

import torch
from torch_geometric.data import Batch

from molgap.demol_cin import BatchContext
from molgap.training_reproducibility import sha256_file
from packed_store import ROWS, stream_tensor

FORMAT = "molgap-pcqm-325m-minustail-cells-v1"
SPSE_SCALE = 1024
SHARD_ROWS = 50_000
SHARDS = ROWS // SHARD_ROWS
GROUPS = {
    "atom": {"atom_spse": 6},
    "bond": {"bond_attr": 3, "bond_spse": 6, "bond_to_atom": 2},
    "line": {"lg_edge_index": 2, "lg_center_atom": 0},
    "ring": {"ring_size": 0},
    "incidence": {"ring_to_atom": 2, "ring_to_bond": 2},
}
INDEX_BASES = {
    "bond_to_atom": ("atom", "atom"),
    "lg_edge_index": ("bond", "bond"),
    "lg_center_atom": ("atom",),
    "ring_to_atom": ("atom", "ring"),
    "ring_to_bond": ("bond", "ring"),
}


def compact_spse(value):
    # SPSE stores log1p(walk counts). Fixed-point keeps two bytes per value
    # while bounding the absolute error independently of the magnitude.
    scaled = (value * SPSE_SCALE).round()
    if scaled.numel() and (scaled.min() < 0 or scaled.max() > 32767):
        raise ValueError("SPSE exceeds the signed 16-bit fixed-point range")
    compact = scaled.short()
    decoded = compact.float() / SPSE_SCALE
    error = float((decoded - value).abs().max()) if value.numel() else 0.0
    half_error = float((value.half().float() - value).abs().max()) if value.numel() else 0.0
    return compact, error, half_error


class Packed325MCells:
    def __init__(self, path, manifest, topology, *, rehearsal=False):
        self.manifest = info = json.loads(Path(manifest).read_bytes())
        self.sha256 = info["cells_sha256"]
        rows = info["rows"]
        if (info["format"] != FORMAT or info["source_idx_start"] != 0
                or info["source_idx_stop"] != rows or info["tail_holdout_excluded"] is not True
                or info["store_pt_sha256"] != topology.store_sha256
                or info["atom_order_sha256"] != info["packed_atom_order_sha256"]
                or not 1 <= topology.num_graphs <= rows <= ROWS
                or (not rehearsal and rows != ROWS)
                or info["spse_scale"] != SPSE_SCALE or info["spse_max_abs_error"] > 5e-4):
            raise ValueError("Cell manifest does not match the authorized packed training prefix")
        if sha256_file(path) != self.sha256:
            raise ValueError("Packed cell SHA-256 mismatch")
        packed = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if packed["format"] != FORMAT or packed["rows"] != rows or packed["spse_scale"] != SPSE_SCALE:
            raise ValueError("Packed cell payload does not match its manifest")
        self.cpu = {"atom": topology.node_ptr_cpu}
        self.gpu = {"atom": topology.node_ptr_gpu}
        self.values = {}
        self.device = topology.device
        for group, fields in GROUPS.items():
            if group != "atom":
                ptr = packed["offsets"][group]
                if (ptr.shape != (rows + 1,) or ptr.dtype != torch.int32 or ptr[0] != 0
                        or ptr[-1] != info["counts"][group]):
                    raise ValueError(f"Invalid {group} pointers")
                self.cpu[group] = partial = ptr[:topology.num_graphs + 1].clone()
                if (partial.diff() < 0).any():
                    raise ValueError(f"Unsorted {group} pointers")
                self.gpu[group] = partial.to(self.device)
            for name, width in fields.items():
                value = packed["values"][name]
                if value.dtype != torch.int16 or value.shape != (info["counts"][group], *((width,) if width else ())):
                    raise ValueError(f"Invalid compact cell field {name}")
                stop = int(self.cpu[group][-1])
                if stop > len(value):
                    raise ValueError(f"{group} offsets exceed {name}")
                self.values[name] = stream_tensor(value[:stop], self.device)
        self.device_bytes = sum(t.nbytes for t in self.values.values()) + sum(
            self.gpu[group].nbytes for group in GROUPS if group != "atom")

    def attach(self, topology, rows, ids, arange):
        batch = Batch()
        for name, value in vars(topology).items():
            batch[name] = value
        batch._num_graphs = len(rows)
        atom_counts = self.cpu["atom"][rows + 1] - self.cpu["atom"][rows]
        graph_ids = arange[:len(rows)]
        atom_local = topology.execution_layout["flat_index"] % topology.execution_layout["max_nodes"]
        starts = {"atom": topology.ptr[:-1]}
        batch.atom_spse = self.values["atom_spse"][
            self.gpu["atom"][ids][batch.batch] + atom_local].float() / SPSE_SCALE
        for group in ("bond", "line", "ring", "incidence"):
            ptr_cpu, ptr_gpu = self.cpu[group], self.gpu[group]
            total = int((ptr_cpu[rows + 1] - ptr_cpu[rows]).sum(dtype=torch.int64))
            origin = ptr_gpu[ids].long()
            counts = ptr_gpu[ids + 1].long() - origin
            starts[group] = counts.cumsum(0) - counts
            graph = torch.repeat_interleave(graph_ids, counts, output_size=total)
            indices = torch.arange(total, device=self.device) + (origin - starts[group])[graph]
            if group in ("bond", "ring"):
                batch[group + "_batch"] = graph
            for name in GROUPS[group]:
                data = self.values[name][indices]
                if name.endswith("_spse"):
                    data = data.float() / SPSE_SCALE
                else:
                    data = data.long()
                if name in INDEX_BASES:
                    bases = INDEX_BASES[name]
                    if len(bases) == 1:
                        data = data + starts[bases[0]][graph]
                    else:
                        data = data.T + torch.stack([starts[base][graph] for base in bases])
                batch[name] = data
        batch.cell_ctx = BatchContext(batch, batch.num_graphs, batch.atom_spse)
        batch.pairs, batch.pair_counts = dense_pairs(atom_counts, topology.ptr, arange, self.device)
        return batch


def dense_pairs(atom_counts, ptr, arange, device):
    """All real i<j pairs in row-major order, including rows without geometry."""
    total = int((atom_counts * (atom_counts - 1) // 2).sum())
    nodes = ptr.diff()
    counts = nodes * (nodes - 1) // 2
    graph = torch.repeat_interleave(arange[:len(atom_counts)], counts, output_size=total)
    # Reverse the triangular enumeration to invert its prefix sums.
    reverse = counts.cumsum(0)[graph] - 1 - torch.arange(total, device=device)
    diagonal = ((torch.sqrt(8.0 * reverse.double() + 1) - 1) * 0.5).long()
    i = nodes[graph] - 2 - diagonal
    j = nodes[graph] - 1 - reverse + diagonal * (diagonal + 1) // 2
    return (graph, i, j), counts


class TrainingStore:
    def __init__(self, topology, cells):
        self.topology, self.cells = topology, cells
        self.device = topology.device
        self.num_graphs = topology.num_graphs
        self.node_ptr_cpu = topology.node_ptr_cpu

    def build_batch(self, rows, ids, arange):
        topology = self.topology.build_batch(rows, ids, arange)
        return self.cells.attach(topology, rows, ids, arange)
