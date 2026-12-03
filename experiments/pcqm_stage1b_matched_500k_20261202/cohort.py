"""Verify fixed train/dev shards and assemble CPU-resident pure-2D batches."""

import hashlib

import numpy as np
import torch
from torch_geometric.data import Batch

from molgap.gptrans_execution_backend import prepare_layout
from molgap.packed_graph_dataset import PackedGraphDataset

from contract import BATCH, DEV_STOP, ROWS, SEED, SHARD_ROWS, fixed_files, sha


def packed_indices(ptr, rows):
    starts = ptr[rows]
    counts = ptr[rows + 1] - starts
    packed = np.r_[0, counts.cumsum()]
    local = np.arange(packed[-1]) - np.repeat(packed[:-1], counts)
    return np.repeat(starts, counts) + local, packed, local


def join_ptr(pointers):
    return np.r_[0, np.concatenate([np.diff(ptr) for ptr in pointers]).cumsum()]


class Cohort:
    def __init__(self, root, role, expected_topology=None):
        start, stop = (0, ROWS) if role == "train" else (ROWS, DEV_STOP)
        nodes, edges, bonds, node_spans, edge_spans, labels = [], [], [], [], [], []
        topology = []
        items = [item for item in fixed_files(root) if item["role"] == role]
        for first, item in zip(range(start, stop, SHARD_ROWS), items, strict=True):
            path = root / item["file"]
            if sha(path) != item["sha256"]:
                raise ValueError(f"Fixed shard digest differs: {path}")
            packed = PackedGraphDataset(path, mmap=True).topology_only()
            data, spans = packed._data, packed.slices
            source = data.source_idx.numpy()
            if not np.array_equal(source, np.arange(first, first + SHARD_ROWS)):
                raise ValueError(f"Fixed source order differs: {path}")
            x, edge, bond = (data[field].numpy().astype(np.int32) for field in ("x", "edge_index", "edge_attr"))
            xp, ep = (spans[field].numpy() for field in ("x", "edge_index"))
            y = data.y.reshape(-1).float().numpy()
            if role == "train":
                digest = hashlib.sha256()
                for j in range(SHARD_ROWS):
                    digest.update(x[xp[j]:xp[j + 1]].tobytes())
                    digest.update(edge[:, ep[j]:ep[j + 1]].tobytes())
                    digest.update(bond[ep[j]:ep[j + 1]].tobytes())
                    digest.update(y[j:j + 1].tobytes())
                topology.append(digest.hexdigest())
            nodes.append(x)
            edges.append(edge)
            bonds.append(bond)
            node_spans.append(xp)
            edge_spans.append(ep)
            labels.append(y.copy())
        if role == "train" and topology != expected_topology:
            raise ValueError("Frozen teacher and fixed student topology or labels differ")
        self.x, self.edge, self.bond = np.concatenate(nodes), np.concatenate(edges, axis=1), np.concatenate(bonds)
        self.xptr, self.eptr = join_ptr(node_spans), join_ptr(edge_spans)
        self.labels = np.concatenate(labels)

    def batches(self):
        sizes = np.diff(self.xptr)
        order = np.random.default_rng(SEED).permutation(len(sizes))
        order = order[np.argsort(sizes[order], kind="stable")]
        batches = []
        for offset in range(0, len(order), BATCH):
            rows = order[offset:offset + BATCH]
            xindex, ptr, _ = packed_indices(self.xptr, rows)
            eindex, eptr, _ = packed_indices(self.eptr, rows)
            edges = self.edge[:, eindex] + np.repeat(ptr[:-1], np.diff(eptr))
            batch = Batch(x=torch.from_numpy(self.x[xindex]), edge_index=torch.from_numpy(edges),
                          edge_attr=torch.from_numpy(self.bond[eindex]), y=torch.from_numpy(self.labels[rows]),
                          ptr=torch.from_numpy(ptr), batch=torch.from_numpy(np.repeat(np.arange(len(rows)), np.diff(ptr))))
            batches.append((prepare_layout(batch), rows, sizes[rows]))
        return batches
