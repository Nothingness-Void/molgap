"""CPU-only preparation of the pinned 2D graph views and immutable path cache."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from molgap.training_reproducibility import atomic_torch_save, sha256_file


OWNER = "nvoid912"
DATASETS = ("pcqm4mv2-ogb-fixed-100k-v1", "pcqm4mv2-ogb-fixed-500k-scnet-v1")
PATH_ASSETS = "molgap-r1-valpath-100k-assets-v1"
MANIFESTS = (
    "1b0e8fd579ab1cb86c02e833e7ad284b4af7582b059f912a77853fdccf3ede6d",
    "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751",
)
DEV_START, SHARD_ROWS = 500_000, 50_000


class PackedState:
    """State-only reader for the pinned legacy PyG representation."""


PACKED_GLOBALS = [(PackedState, name) for name in (
    "molgap.pcqm_wedge.WedgeData", "torch_geometric.data.data.Data", "torch_geometric.data.storage.GlobalStorage",
    "torch_geometric.data.data.DataEdgeAttr", "torch_geometric.data.data.DataTensorAttr",
)]


def path_rows(atom, bond):
    """Return one orientation of each undirected simple one-, two- or three-bond path."""
    adjacent = bond != 0
    graph, u, v = np.nonzero(adjacent)
    row, w = np.nonzero(adjacent[graph, v])
    keep = u[row] != w
    g2, u2, v2, w2 = graph[row[keep]], u[row[keep]], v[row[keep]], w[keep]
    row, z = np.nonzero(adjacent[g2, w2])
    keep = (u2[row] < z) & (v2[row] != z)
    r3, z3 = row[keep], z[keep]
    keep1, keep2 = u < v, u2 < w2

    def typed(g, nodes):
        first, second, penultimate, last = nodes[0], nodes[1], nodes[-2], nodes[-1]
        # Bond codes 1..60 are the OGB bond type, stereo and conjugation.
        def context(a, b):
            bond_type = (bond[g, a, b] - 1) // 12
            bits = (1 << bond_type.astype(np.uint16)) & 15
            x = atom[g, b]
            # OGB: SP=0, SP2=1; atomic number and formal charge are zero-based.
            hetero = np.isin(x[:, 0], [6, 7, 8, 14, 15, 16, 33, 34, 52])
            return (bits | ((x[:, 6] == 0).astype(np.uint16) << 4)
                    | ((x[:, 6] == 1).astype(np.uint16) << 5)
                    | ((hetero & (x[:, 3] <= 5)).astype(np.uint16) << 6)
                    | (x[:, 8].astype(np.uint16) << 7)
                    | (x[:, 7].astype(np.uint16) << 8))

        left, right = context(first, second), context(last, penultimate)
        if len(nodes) == 4:
            central = (bond[g, second, penultimate] - 1) // 12
            central = ((1 << central.astype(np.uint16)) & 15) << 9
            left, right = left | central, right | central
        return np.column_stack((first, last, left, right, np.full(len(g), len(nodes) - 1)))

    groups = (
        (graph[keep1], (u[keep1], v[keep1])),
        (g2[keep2], (u2[keep2], v2[keep2], w2[keep2])),
        (g2[r3], (u2[r3], v2[r3], w2[r3], z3)),
    )
    owners = np.concatenate([g for g, _ in groups])
    values = np.concatenate([typed(g, nodes) for g, nodes in groups])
    order = np.argsort(owners, kind="stable")
    counts = np.bincount(owners, minlength=len(atom))
    slots = np.arange(len(owners)) - np.repeat(counts.cumsum() - counts, counts)
    result = np.zeros((len(atom), counts.max(), 5), dtype=np.int16)
    result[owners[order], slots] = values[order]
    return result


def build_bucket(atom, bond, valid, y, rows, *, compute_paths=True):
    saturated = ((bond == 0) | (bond <= 12)).all(axis=(1, 2))
    cyclic = (atom[:, :, 8].astype(bool) & valid).any(axis=1)
    aromatic = (atom[:, :, 7].astype(bool) & valid).any(axis=1)
    cells = np.where(aromatic, -1, saturated.astype(np.int8) * 2 + cyclic)
    distance = np.where(bond != 0, 1, 100).astype(np.uint8)
    diagonal = np.arange(atom.shape[1])
    distance[:, diagonal, diagonal] = 0
    for k in diagonal:
        np.minimum(distance, distance[:, :, k, None] + distance[:, None, k, :], out=distance)
    distance = np.where((distance == 100) | ~(valid[:, :, None] & valid[:, None, :]),
                        21, np.minimum(distance, 20)).astype(np.uint8)
    bucket = dict(atom=atom, bond=bond, valid=valid, degree=(bond != 0).sum(-1).astype(np.uint8),
                  distance=distance, y=y, rows=rows, cells=cells.astype(np.int8))
    if compute_paths:
        bucket["paths"] = path_rows(atom, bond)
    return bucket


def pack_shard(path, start, limit, *, compute_paths=True):
    with torch.serialization.safe_globals(PACKED_GLOBALS):
        graph, slices = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    raw = graph._store._mapping
    rows = raw["source_idx"].numpy().reshape(-1)
    if not np.array_equal(rows, np.arange(start, start + SHARD_ROWS)):
        raise ValueError(f"Unexpected source rows in {path}")
    x, edges, edge_attr = (raw[name].numpy() for name in ("x", "edge_index", "edge_attr"))
    y = raw["y"].numpy().reshape(-1)
    if not np.isfinite(y[:limit]).all():
        raise ValueError(f"Non-finite Gap in {path}")
    node_ptr, edge_ptr = (slices[name].numpy() for name in ("x", "edge_index"))
    sizes = np.diff(node_ptr)[:limit]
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
            yield int(width), build_bucket(atom, bond, valid, y[ids], rows[ids],
                                           compute_paths=compute_paths)


def resolve_mount(slug, marker):
    root = Path("/kaggle/input")
    owner_roots = (root / "datasets" / OWNER / slug, root / OWNER / slug)
    owner_mounts = [p for p in owner_roots if (p / marker).is_file()]
    candidates = owner_mounts or ([root / slug] if (root / slug / marker).is_file() else [])
    if len(candidates) != 1:
        raise ValueError(f"Expected one mount for {OWNER}/{slug}: {candidates}")
    return candidates[0]


def prepare(cache, local_root, precomputed=None):
    started = time.perf_counter()
    roots = ([local_root / "pcqm_fixed_100k_v1", local_root / "pcqm_fixed_500k_v1"]
             if local_root else [resolve_mount(slug, "manifest.json") for slug in DATASETS])
    manifests = []
    for i, root in enumerate(roots):
        path = root / "manifest.json"
        if sha256_file(path) != MANIFESTS[i]:
            raise ValueError(f"Unexpected manifest hash at {path}")
        manifests.append({r["source_idx_min"]: r for r in json.loads(
            path.read_text(encoding="utf-8"))["geometry_shards"]})
        print(f"Verified mount {OWNER}/{DATASETS[i]} manifest={MANIFESTS[i]} path={root}", flush=True)
    train, dev = {}, {}
    for index, start, role, target in ((0, 0, "train", train), (0, 50_000, "train", train),
                                       (1, DEV_START, "development", dev)):
        rec = manifests[index][start]
        if (rec["role"], rec["rows"], rec["source_idx_max"]) != (role, SHARD_ROWS, start + SHARD_ROWS - 1):
            raise ValueError("Requested shard does not match its manifest role and range")
        path, digest = roots[index] / rec["file"], rec["sha256"]
        if local_root and index == 1 and not path.is_file():
            # The desktop retains the topology-only view of these same official-train rows.
            path = local_root / "pcqm_full_train_v1/store/topology/train/train_shard_0010.pt"
            digest = "3879dc27106034c27c893bac7d182d54fbbe93906efb83108e9dac541e0894ae"
        if sha256_file(path) != digest:
            raise ValueError(f"Shard hash mismatch at {path}")
        for width, arrays in pack_shard(path, start, SHARD_ROWS, compute_paths=precomputed is None):
            target.setdefault(width, []).append(arrays)
        print(f"Prepared {role} [{start}, {start + SHARD_ROWS}) SHA-256 {digest}", flush=True)

    def concatenate(buckets, role):
        result = []
        for width, pieces in sorted(buckets.items()):
            bucket = {key: np.concatenate([p[key] for p in pieces])
                      for key in pieces[0] if key != "paths"}
            if precomputed is None:
                path_width = max(p["paths"].shape[1] for p in pieces)
                bucket["paths"] = np.concatenate([np.pad(p["paths"],
                    ((0, 0), (0, path_width - p["paths"].shape[1]), (0, 0))) for p in pieces])
            else:
                key = f"{role}_{width}"
                if not np.array_equal(bucket["rows"], precomputed[key + "_rows"]):
                    raise ValueError(f"Path cache source rows differ for {key}")
                bucket["paths"] = precomputed[key + "_paths"]
            result.append({key: torch.from_numpy(value) for key, value in bucket.items()})
        return result

    dataset = dict(train=concatenate(train, "train"), development=concatenate(dev, "development"))
    atomic_torch_save(cache, dataset)
    elapsed = time.perf_counter() - started
    print(f"CPU topology/path cache: {elapsed:.2f} s, {cache.stat().st_size / 1e6:.1f} MB", flush=True)
    return elapsed


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.cache, args.data_root)
