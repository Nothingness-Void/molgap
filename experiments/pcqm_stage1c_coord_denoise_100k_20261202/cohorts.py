"""Fixed train/dev cohort bindings and a train-only coordinate payload."""
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.training_reproducibility import sha256_file

TRAIN = (
    ("train/train_shard_0000.pt", "8cc4c6373c22c8f72ac302f514bb657c5b40a9a1c620c6228b760380ebec705e"),
    ("train/train_shard_0001.pt", "c8cb535c1da6e0f3f851aee530c7903ba6dae9e0856b0bcb695564103b8bd8bd"),
)
DEV = (("train/train_shard_0010.pt", "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"),)
TRAIN_ROWS = 100_000
DEV_START, DEV_STOP = 500_000, 550_000
FORMAT = "molgap-stage1c-dft-coords-v1"
DFT_ARCHIVE_SHA = "8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c"
OWNER = "kaseichou"
FIXED = {
    OWNER + "/pcqm4mv2-ogb-fixed-100k-v1": 11980462,
    OWNER + "/pcqm4mv2-ogb-fixed-500k-scnet-v1": 11980476,
}
COORDINATES = OWNER + "/molgap-stage1c-dft-coords-100k-20261202"
COORD_FILES = ("coord_manifest.json", "coords.npz")


def fixed_shard(root, record):
    rel, expected = record
    path = root / rel
    if sha256_file(path) != expected:
        raise ValueError(f"Fixed shard SHA256 mismatch: {path}")
    return PackedGraphDataset(path).topology_only()


def load_graphs(root, files, start, stop):
    graphs = []
    for record in files:
        for graph in fixed_shard(root, record):
            graphs.append(Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                               y=graph.y.reshape(-1).float(), source_idx=graph.source_idx.reshape(-1)))
    if not np.array_equal([int(g.source_idx) for g in graphs], np.arange(start, stop)):
        raise ValueError(f"Fixed graph rows must equal [{start}, {stop})")
    return graphs


def load_coordinates(root: Path, graphs, expected_sha=None):
    manifest = json.loads((root / COORD_FILES[0]).read_bytes())
    path = root / COORD_FILES[1]
    digest = sha256_file(path)
    if (manifest["format"] != FORMAT or manifest["rows"] != [0, TRAIN_ROWS]
            or manifest["source"]["archive_sha256"] != DFT_ARCHIVE_SHA
            or manifest["fixed_train"] != [list(record) for record in TRAIN]
            or manifest["sha256"] != digest or (expected_sha is not None and digest != expected_sha)):
        raise ValueError("Coordinate manifest or payload identity differs")
    with np.load(path, allow_pickle=False) as payload:
        rows, ptr, elements, pos = (payload[name] for name in ("source_idx", "ptr", "elements", "pos"))
    if (not np.array_equal(rows, np.arange(TRAIN_ROWS)) or ptr.shape != (TRAIN_ROWS + 1,)
            or ptr[0] != 0 or pos.shape != (ptr[-1], 3) or pos.dtype != np.float32
            or not np.isfinite(pos).all() or np.any(np.diff(ptr) <= 0)):
        raise ValueError("Invalid coordinate rows, offsets or positions")
    counts = np.array([g.num_nodes for g in graphs])
    expected_elements = torch.cat([g.x[:, 0] for g in graphs]).numpy() + 1
    if not np.array_equal(np.diff(ptr), counts) or not np.array_equal(elements, expected_elements):
        raise ValueError("Coordinate count or element order differs from the fixed training graphs")
    return ptr, torch.from_numpy(pos), digest
