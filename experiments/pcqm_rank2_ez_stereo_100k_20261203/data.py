"""Read pinned fixed shards and batch cached FP32 GPTrans topology and E/Z COO."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from molgap.training_reproducibility import atomic_torch_save, sha256_file


OWNER = "nothingnessvoid"
DATASETS = ("pcqm4mv2-ogb-fixed-100k-v1", "pcqm4mv2-ogb-fixed-500k-scnet-v1")
EZ_ASSETS = "molgap-r2-ezstereo-100k-assets-v1"
MANIFESTS = (
    "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d",
    "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751",
)
DEV_START, SHARD_ROWS = 500_000, 50_000


def control_counts(role, reference, placebo, flipped_d):
    roots = len(reference)
    counts = {}
    for arm, changed in (("B_root_placebo", reference != placebo), ("D_sign_shuffle_ez", flipped_d)):
        flipped = int(np.count_nonzero(changed))
        if not roots or not 0.45 <= flipped / roots <= 0.55:
            raise ValueError(f"{role} {arm} must flip 45–55% of roots: {flipped}/{roots}")
        counts[arm] = dict(roots=roots, flipped_root_signs=flipped, flip_rate=flipped / roots)
    return counts


def dev_distinction(ligand, families):
    changed = set(ligand[(ligand[:, 0] >= DEV_START) & (ligand[:, 4] != ligand[:, 5]), 0])
    distinct = {f["family"] for f in families
                if any(row in changed for variant in f["members"] for row, _ in variant)}
    if len(distinct) < 20:
        raise ValueError(f"C and D differ on only {len(distinct)} dev families (minimum 20)")
    return dict(C_D_distinct_dev_rows=len(changed), C_D_distinct_families=len(distinct))


class PackedState:
    """State-only reader for the pinned legacy PyG representation."""


PACKED_GLOBALS = [(PackedState, name) for name in (
    "molgap.pcqm_wedge.WedgeData", "torch_geometric.data.data.Data", "torch_geometric.data.storage.GlobalStorage",
    "torch_geometric.data.data.DataEdgeAttr", "torch_geometric.data.data.DataTensorAttr",
)]


def build_bucket(atom, bond, valid, y, rows):
    distance = np.where(bond != 0, 1, 100).astype(np.uint8)
    diagonal = np.arange(atom.shape[1])
    distance[:, diagonal, diagonal] = 0
    for k in diagonal:
        np.minimum(distance, distance[:, :, k, None] + distance[:, None, k, :], out=distance)
    distance = np.where((distance == 100) | ~(valid[:, :, None] & valid[:, None, :]),
                        21, np.minimum(distance, 20)).astype(np.uint8)
    return dict(atom=atom, bond=bond, valid=valid, degree=(bond != 0).sum(-1).astype(np.uint8),
                distance=distance, y=y, rows=rows)


def pack_shard(path, start):
    with torch.serialization.safe_globals(PACKED_GLOBALS):
        graph, slices = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    raw = graph._store._mapping
    rows = raw["source_idx"].numpy().reshape(-1)
    if not np.array_equal(rows, np.arange(start, start + SHARD_ROWS)):
        raise ValueError(f"Unexpected source rows in {path}")
    x, edges, edge_attr = (raw[name].numpy() for name in ("x", "edge_index", "edge_attr"))
    y = raw["y"].numpy().reshape(-1)
    if not np.isfinite(y).all():
        raise ValueError(f"Non-finite Gap in {path}")
    node_ptr, edge_ptr = (slices[name].numpy() for name in ("x", "edge_index"))
    sizes = np.diff(node_ptr)
    if (sizes < 1).any():
        raise ValueError(f"Empty graph in {path}")
    widths = (sizes + 1) // 2 * 2
    for width in np.unique(widths):
        selected = np.flatnonzero(widths == width)
        for ids in np.array_split(selected, (len(selected) + 4095) // 4096):
            valid = np.arange(width)[None, :] < sizes[ids, None]
            graph, node = np.nonzero(valid)
            atom = np.zeros((len(ids), width, 9), dtype=np.uint8)
            atom[graph, node] = x[node_ptr[ids[graph]] + node]
            counts = edge_ptr[ids + 1] - edge_ptr[ids]
            graph = np.repeat(np.arange(len(ids)), counts)
            index = edge_ptr[ids[graph]] + np.arange(len(graph)) - np.repeat(counts.cumsum() - counts, counts)
            u, v = edges[:, index]
            bond = np.zeros((len(ids), width, width), dtype=np.uint8)
            bond[graph, u, v] = 1 + edge_attr[index] @ np.array([12, 2, 1])
            if not np.array_equal(bond, bond.transpose(0, 2, 1)) or (u == v).any():
                raise ValueError(f"Unexpected directed bond encoding in {path}")
            yield int(width), build_bucket(atom, bond, valid, y[ids], rows[ids])


def resolve_mount(slug, marker):
    root = Path("/kaggle/input")
    owner_roots = (root / "datasets" / OWNER / slug, root / OWNER / slug)
    owner_mounts = [p for p in owner_roots if (p / marker).is_file()]
    candidates = owner_mounts or ([root / slug] if (root / slug / marker).is_file() else [])
    if len(candidates) != 1:
        raise ValueError(f"Expected one mount for {OWNER}/{slug}: {candidates}")
    return candidates[0]


def local_shards(data_root, dev_shard):
    return (data_root / "pcqm_fixed_100k_v1", data_root / "pcqm_fixed_500k_v1"), dev_shard


def shard_paths(roots, dev_shard):
    manifests = []
    for root, expected in zip(roots, MANIFESTS):
        path = root / "manifest.json"
        if sha256_file(path) != expected:
            raise ValueError(f"Unexpected manifest hash at {path}")
        manifests.append({r["source_idx_min"]: r for r in json.loads(
            path.read_text(encoding="utf-8"))["geometry_shards"]})
    for index, start, role in ((0, 0, "train"), (0, 50_000, "train"),
                                (1, DEV_START, "development")):
        rec = manifests[index][start]
        if (rec["role"], rec["rows"], rec["source_idx_max"]) != (role, SHARD_ROWS, start + SHARD_ROWS - 1):
            raise ValueError("Requested shard does not match its manifest role and range")
        path = dev_shard if index == 1 and dev_shard is not None else roots[index] / rec["file"]
        if sha256_file(path) != rec["sha256"]:
            raise ValueError(f"Shard hash mismatch at {path}")
        print(f"Verified {role} [{start}, {start + SHARD_ROWS}) SHA-256 {rec['sha256']}", flush=True)
        yield start, role, path


def row_slots(rows, values):
    keys = values[:, 0]
    starts = np.searchsorted(keys, rows)
    counts = np.searchsorted(keys, rows, side="right") - starts
    row = np.repeat(np.arange(len(rows)), counts)
    slot = np.arange(len(row)) - np.repeat(counts.cumsum() - counts, counts)
    result = np.zeros((len(rows), int(counts.max()), values.shape[1] - 1), dtype=np.int16)
    result[row, slot] = values[np.repeat(starts, counts) + slot, 1:]
    return result


def prepare(cache, stereo_path, roots, dev_shard=None):
    began = time.perf_counter()
    shards = {"train": {}, "development": {}}
    for start, role, path in shard_paths(roots, dev_shard):
        for width, arrays in pack_shard(path, start):
            shards[role].setdefault(width, []).append(arrays)

    dataset = {}
    with np.load(stereo_path) as stereo:
        root, ligand = stereo["root"], stereo["ligand"]
        for role, buckets in shards.items():
            dataset[role] = []
            for pieces in buckets.values():
                bucket = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
                bucket["root"] = row_slots(bucket["rows"], root)
                bucket["ligand"] = row_slots(bucket["rows"], ligand)
                dataset[role].append({key: torch.from_numpy(value) for key, value in bucket.items()})
    atomic_torch_save(cache, dataset)
    elapsed = time.perf_counter() - began
    print(f"CPU topology/E/Z cache: {elapsed:.2f} s, {cache.stat().st_size / 1e6:.1f} MB", flush=True)
    return elapsed


def tensors(path):
    store = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {role: [{k: v.numpy() for k, v in b.items()} for b in buckets]
            for role, buckets in store.items()}


def batch_of(bucket, ids, device, arm):
    bond = bucket["bond"][ids]
    graph, u, v = np.nonzero(bond)
    code = bond[graph, u, v] - 1
    edges = np.stack((graph, u, v, code // 12, code // 2 % 6, code % 2))

    def upload(value):
        return torch.from_numpy(value).to(device=device)

    stereo = None
    if arm != "A_backbone_zero":
        sites = bucket["root" if arm == "B_root_placebo" else "ligand"][ids]
        sign_index = 4 if arm == "D_sign_shuffle_ez" else 3
        row, slot = np.nonzero(sites[:, :, sign_index])
        a, b, kind, sign = sites[row, slot][:, [0, 1, 2, sign_index]].T
        width = bond.shape[1]
        cells = (row * width + a) * width + b
        stereo = upload(np.stack((cells, kind, sign))).unbind(0)

    packed = upload(edges)
    layout = tuple(upload(bucket[key][ids]) for key in ("valid", "degree", "distance"))
    return SimpleNamespace(atom=upload(bucket["atom"][ids]), edges=tuple(packed[:3]),
                           edge_attr=packed[3:].T, layout=(*layout, stereo),
                           y=upload(bucket["y"][ids]), rows=bucket["rows"][ids])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--stereo", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dev-shard", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.cache, args.stereo, *local_shards(args.data_root, args.dev_shard))
