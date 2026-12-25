"""Fixed 500K topology + DFT sidecar, optional polar-H nodes, pair targets and the DFT coordinate noise.

Only the 11 fixed shards (rows [0, 550000)) and the matching 11 sidecar shards can be opened. The ETKDG/MMFF
coordinates inside the fixed shards are dropped by topology_only() and never reach a model.
"""
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from molgap.gptrans_execution_backend import prepare_layout
from molgap.gptrans_execution_hotpath import MODEL_FIELDS
from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.training_reproducibility import sha256_file

FIXED_SHA = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
SHARD_FORMAT = "molgap-pcqm-dft-geometry-shard-v1"
SDF_SHA = "8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c"
TRAIN_ROWS, DEV_START, DEV_STOP, SHARD_ROWS = 500_000, 500_000, 550_000, 50_000
NBINS, DELTA = 64, 8.0 / 63
# 63 uniform bin centers plus the overflow bin (index 63, d >= 8 A).
BIN_CENTERS = torch.cat([(torch.arange(63) + 0.5) * DELTA, torch.tensor([8.2])]).float()
LOCAL = dict(
    fixed="D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed",
    sidecar_dir="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121",
    train_manifest="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121/manifest.json",
    dev_dir="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123",
    dev_manifest="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123/manifest.json")
H_FEATURES = (0, 0, 1, 5, 0, 0, 5, 0, 0)  # OGB atom features of a bonded hydrogen
H_BOND = (0, 0, 0)


def sidecar_shards(paths):
    """[(path, record)] for shard_0000..shard_0010 after manifest checks. `paths` has the keys of LOCAL."""
    shards = []
    for directory, manifest_path, start, stop in (
            (paths["sidecar_dir"], paths["train_manifest"], 0, TRAIN_ROWS),
            (paths["dev_dir"] or paths["sidecar_dir"], paths["dev_manifest"], DEV_START, DEV_STOP)):
        manifest = json.loads(Path(manifest_path).read_bytes())
        if manifest["status"] != "complete" or manifest["source"]["archive_sha256"] != SDF_SHA or \
                manifest["rows"] != {"source_idx_start": start, "source_idx_stop": stop, "rows": stop - start}:
            raise ValueError(f"Sidecar manifest does not cover [{start}, {stop}) of the official SDF: {manifest_path}")
        shards += [(Path(directory) / record["file"], record) for record in manifest["shards"]]
    expected = [(f"shard_{k:04d}.pt", k * SHARD_ROWS, (k + 1) * SHARD_ROWS) for k in range(11)]
    if [(p.name, r["source_idx_start"], r["source_idx_stop"]) for p, r in shards] != expected:
        raise ValueError("Sidecar shard coverage differs from shard_0000..shard_0010")
    return shards


def packed_indices(ptr, rows):
    starts = ptr[rows]
    counts = ptr[rows + 1] - starts
    packed = np.r_[0, counts.cumsum()]
    local = np.arange(packed[-1]) - np.repeat(packed[:-1], counts)
    return np.repeat(starts, counts) + local, packed


class Cohort:
    """One role ("train" or "development"): topology, labels, DFT positions, per-molecule valid flag.

    rows keeps the first `rows` molecules for batching (labels stay complete, so normalization does not move).
    """

    def __init__(self, paths, shards, role, rows=None):
        fixed_root = Path(paths["fixed"])
        manifest_path = fixed_root / "manifest.json"
        if sha256_file(manifest_path) != FIXED_SHA:
            raise ValueError("Fixed 500K manifest differs")
        items = [i for i in json.loads(manifest_path.read_bytes())["geometry_shards"] if i["role"] == role]
        first_shard = 0 if role == "train" else 10
        nodes, edges, bonds, nspans, espans, labels, pos, valid = [], [], [], [], [], [], [], []
        for k, item in enumerate(items, first_shard):
            start = k * SHARD_ROWS
            path = fixed_root / item["file"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError(f"Fixed shard digest differs: {path}")
            packed = PackedGraphDataset(path, mmap=True).topology_only()
            data, spans = packed._data, packed.slices
            source = np.arange(start, start + SHARD_ROWS)
            if not np.array_equal(data.source_idx.numpy(), source):
                raise ValueError(f"Fixed source order differs: {path}")
            xp, ep = spans["x"].numpy(), spans["edge_index"].numpy()
            sidecar_path, record = shards[k]
            if sha256_file(sidecar_path) != record["sha256"]:
                raise ValueError(f"DFT shard digest mismatch: {sidecar_path}")
            side = torch.load(sidecar_path, map_location="cpu", weights_only=True, mmap=True)
            offsets = side["atom_offsets"].numpy()
            if (side["format"] != SHARD_FORMAT or side["pos"].shape != (int(xp[-1]), 3)
                    or side["valid"].shape != (SHARD_ROWS,) or offsets[0] != 0
                    or not np.array_equal(np.diff(offsets), np.diff(xp))
                    or not np.array_equal(side["source_idx"].view(-1).numpy(), source)):
                raise ValueError(f"DFT shard is not aligned with the fixed shard: {sidecar_path}")
            shard_pos, shard_valid = side["pos"].numpy(), side["valid"].numpy()
            bad_atom = ~np.isfinite(shard_pos).all(axis=1)
            bad_mol = np.add.reduceat(bad_atom.astype(np.int64), xp[:-1]) > 0
            if (bad_mol & shard_valid).any():
                raise ValueError(f"Non-finite coordinates on valid rows: {sidecar_path}")
            pos.append(np.where(bad_atom[:, None], 0.0, shard_pos).astype(np.float32))
            valid.append(shard_valid & ~bad_mol)
            nodes.append(data.x.numpy().astype(np.int32))
            edges.append(data.edge_index.numpy().astype(np.int32))
            bonds.append(data.edge_attr.numpy().astype(np.int32))
            nspans.append(xp)
            espans.append(ep)
            labels.append(data.y.reshape(-1).float().numpy().copy())
        join = lambda spans: np.r_[0, np.concatenate([np.diff(s) for s in spans]).cumsum()]  # noqa: E731
        self.x, self.edge, self.bond = np.concatenate(nodes), np.concatenate(edges, axis=1), np.concatenate(bonds)
        self.xptr, self.eptr = join(nspans), join(espans)
        self.labels, self.pos, self.valid = np.concatenate(labels), np.concatenate(pos), np.concatenate(valid)
        self.role, self.start = role, first_shard * SHARD_ROWS
        self.num_rows = len(self.labels) if rows is None else rows

    def sizes(self):
        return np.diff(self.xptr)[: self.num_rows]

    def make_batch(self, rows):
        xi, ptr = packed_indices(self.xptr, rows)
        ei, eptr = packed_indices(self.eptr, rows)
        edges = self.edge[:, ei] + np.repeat(ptr[:-1], np.diff(eptr))
        t = torch.from_numpy
        return prepare_layout(Batch(
            x=t(self.x[xi]), edge_index=t(edges), edge_attr=t(self.bond[ei]), y=t(self.labels[rows]),
            ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr))),
            pos=t(self.pos[xi]), valid_mol=t(self.valid[rows])))


def load_polar_h(path):
    """The molgap-polar-h-overlay-v1 file over rows [0, 550000) and its hash (part of the run identity)."""
    overlay = torch.load(path, map_location="cpu", weights_only=False)
    if overlay["format"] != "molgap-polar-h-overlay-v1" or overlay["rows"] != DEV_STOP:
        raise ValueError(f"Unexpected polar-H overlay: {path}")
    return overlay, sha256_file(path)


def add_polar_h(cohort, overlay):
    """Append one node per polar H after the heavy atoms of its molecule; fix the parent's degree and H count."""
    parent, position, pointer = (overlay[k].numpy() for k in ("polar_parent", "polar_pos", "polar_ptr"))
    molecules, offset = len(cohort.labels), cohort.start
    counts = np.diff(pointer[offset:offset + molecules + 1]).astype(np.int64)
    x, edge, bond, pos, xptr, eptr = cohort.x, cohort.edge, cohort.bond, cohort.pos, cohort.xptr, cohort.eptr
    h_cum = np.r_[0, counts.cumsum()]
    total_h = int(h_cum[-1])
    new_xptr, new_eptr = xptr + h_cum, eptr + 2 * h_cum
    atoms, edges = int(new_xptr[-1]), int(new_eptr[-1])
    if total_h == 0:
        print(f"POLAR_H {cohort.role}: rows {offset}+{molecules}, atoms {int(xptr[-1])} -> {atoms}", flush=True)
        return
    new_x = np.empty((atoms, x.shape[1]), dtype=x.dtype)
    new_pos = np.empty((atoms, 3), dtype=pos.dtype)
    new_edge = np.empty((2, edges), dtype=edge.dtype)
    new_bond = np.empty((edges, bond.shape[1]), dtype=bond.dtype)
    sizes, e_sizes = np.diff(xptr).astype(np.int64), np.diff(eptr).astype(np.int64)
    heavy_dst = np.arange(int(xptr[-1]), dtype=np.int64) + np.repeat(h_cum[:-1], sizes)
    new_x[heavy_dst], new_pos[heavy_dst] = x, pos
    e_dst = np.arange(int(eptr[-1]), dtype=np.int64) + 2 * np.repeat(h_cum[:-1], e_sizes)
    new_edge[:, e_dst], new_bond[e_dst] = edge, bond
    p0, p1 = int(pointer[offset]), int(pointer[offset + molecules])
    p_slice = parent[p0:p1].astype(np.int64)
    h_mol = np.repeat(np.arange(molecules, dtype=np.int64), counts)
    h_k = np.arange(total_h, dtype=np.int64) - h_cum[h_mol]
    h_local = sizes[h_mol] + h_k
    h_dst = new_xptr[h_mol] + h_local
    new_x[h_dst], new_pos[h_dst] = H_FEATURES, position[p0:p1]
    deg_add = np.bincount(new_xptr[h_mol] + p_slice, minlength=atoms)
    p_mask = deg_add > 0
    new_x[p_mask, 2] = np.minimum(11, new_x[p_mask, 2].astype(np.int64) + deg_add[p_mask]).astype(x.dtype)
    new_x[p_mask, 4] = np.maximum(0, new_x[p_mask, 4].astype(np.int64) - deg_add[p_mask]).astype(x.dtype)
    he_base = new_eptr[h_mol] + e_sizes[h_mol] + 2 * h_k
    new_edge[0, he_base], new_edge[1, he_base] = p_slice, h_local
    new_edge[0, he_base + 1], new_edge[1, he_base + 1] = h_local, p_slice
    new_bond[he_base], new_bond[he_base + 1] = H_BOND, H_BOND
    cohort.x, cohort.pos, cohort.edge, cohort.bond = new_x, new_pos, new_edge, new_bond
    cohort.xptr, cohort.eptr = new_xptr, new_eptr
    print(f"POLAR_H {cohort.role}: rows {offset}+{molecules}, atoms {int(xptr[-1])} -> {atoms}", flush=True)


class Batches:
    """Size-sorted fixed batches in the seed's order; the engine shuffles the batch order per pass.

    keep=True builds every batch once (front and pretrain); False builds on demand (back). prepare is applied to
    each built batch.
    """

    def __init__(self, cohort, batch_size, seed=42, keep=False, prepare=None):
        order = np.random.default_rng(seed).permutation(cohort.num_rows)
        order = order[np.argsort(cohort.sizes()[order], kind="stable")]
        self.cohort, self.prepare = cohort, prepare
        self.rows = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
        self.kept = [self._build(rows) for rows in self.rows] if keep else None

    def _build(self, rows):
        batch = self.cohort.make_batch(rows)
        if self.prepare:
            self.prepare(batch, rows)
        return batch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rows = self.rows[index]
        return (self.kept[index] if self.kept else self._build(rows)), rows


def to_device(batch, device="cuda"):
    return copy(batch).to(device, *MODEL_FIELDS, "y", "pos", "valid_mol", non_blocking=True)


def dense_positions(batch):
    layout = batch.execution_layout
    size, widest = layout["mask"].shape
    dense = batch.pos.new_zeros((size * widest, 3))
    dense[layout["flat_index"]] = batch.pos
    return dense.view(size, widest, 3)


def pair_index(batch, *, only_valid=True):
    """(graph, i, j) of all real node pairs i < j, by default skipping molecules without DFT coordinates."""
    mask = batch.execution_layout["mask"]
    keep = mask[:, :, None] & mask[:, None, :]
    keep = keep & torch.triu(torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device), 1)
    if only_valid:
        keep = keep & batch.valid_mol[:, None, None]
    return keep.nonzero(as_tuple=True)


def true_bins(batch, graph, i, j):
    """DFT distance and its bin (0..62 uniform on [0, 8) A, 63 beyond) for each pair."""
    dense = dense_positions(batch)
    distance = (dense[graph, i] - dense[graph, j]).norm(dim=-1)
    return distance, (distance / DELTA).floor().long().clamp_(0, NBINS - 1)


def noisy_distances(dense, mask, sigma, generator, *, nu=1.0, normalize=True):
    """TGT Eq. 7 locally smoothed noise: r'_i = r_i + sum_j w_ij u_j, w_ij = exp(-|r_i - r_j| / nu)."""
    weight = torch.exp(-torch.cdist(dense, dense) / nu) * mask[:, None, :]
    unit = torch.randn(dense.shape, device=dense.device, generator=generator) * sigma * mask[..., None]
    shift = weight @ unit
    if normalize:
        shift = shift / weight.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-6)
    shifted = dense + shift * mask[..., None]
    return torch.cdist(shifted, shifted)
