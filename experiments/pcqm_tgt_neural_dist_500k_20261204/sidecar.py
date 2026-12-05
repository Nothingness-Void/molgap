"""Fixed 500K topology + DFT sidecar loading, strict alignment, 64-bin distance targets, SPD lookup baseline.

Only the 11 fixed shards (rows [0, 550000)) and the matching 11 sidecar shards are opened.
The ETKDG/MMFF coordinates inside the fixed shards are dropped by `topology_only()` and never reach a model.
"""
import hashlib
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from molgap.gptrans_execution_backend import prepare_layout
from molgap.gptrans_execution_hotpath import MODEL_FIELDS
from molgap.packed_graph_dataset import PackedGraphDataset

FIXED_SHA = "630d30046d6cdc1f91fb169cd1eb4720bd5b352dc1ebeb641a11ead1ebae9751"
SHARD_FORMAT = "molgap-pcqm-dft-geometry-shard-v1"
SDF_SHA = "8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c"
TRAIN_ROWS, DEV_START, DEV_STOP, SHARD_ROWS = 500_000, 500_000, 550_000, 50_000
NBINS, DELTA, OVERFLOW_CENTER = 64, 8.0 / 63, 8.2
# 63 uniform bin centers plus the overflow bin (index 63, d >= 8 A).
BIN_CENTERS = torch.cat([(torch.arange(63) + 0.5) * DELTA, torch.tensor([OVERFLOW_CENTER])]).float()
MAX_SPD = 40  # lookup table size; SPD is computed uncut and clamped only in the table index


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def distance_bins(distance):
    """0..62 uniform on [0, 8) A, 63 for d >= 8 A."""
    return (distance / DELTA).floor().long().clamp_(0, NBINS - 1)


def centers_to_distance(bins):
    return BIN_CENTERS.to(bins.device)[bins]


def sidecar_shards(sidecar_dir, train_manifest, dev_manifest, dev_dir=None):
    """Return [(path, record)] for shard_0000..shard_0010 after manifest-level checks."""
    shards = []
    for directory, manifest_path, start, stop in (
            (Path(sidecar_dir), train_manifest, 0, TRAIN_ROWS),
            (Path(dev_dir or sidecar_dir), dev_manifest, DEV_START, DEV_STOP)):
        manifest = read_json(manifest_path)
        if manifest["status"] != "complete" or manifest["source"]["archive_sha256"] != SDF_SHA or \
                manifest["rows"] != {"source_idx_start": start, "source_idx_stop": stop, "rows": stop - start}:
            raise ValueError(f"Sidecar manifest does not cover [{start}, {stop}) of the official SDF: {manifest_path}")
        shards += [(directory / record["file"], record) for record in manifest["shards"]]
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
    """One role (train or development): topology, labels, DFT positions, per-molecule valid flag."""

    def __init__(self, fixed_root, shards, role, rows=None, report=None):
        fixed_root = Path(fixed_root)
        manifest_path = fixed_root / "manifest.json"
        if sha256_file(manifest_path) != FIXED_SHA:
            raise ValueError("Fixed 500K manifest differs")
        items = [i for i in read_json(manifest_path)["geometry_shards"] if i["role"] == role]
        first_shard = 0 if role == "train" else 10
        nodes, edges, bonds, nspans, espans, labels = [], [], [], [], [], []
        pos, valid = [], []
        stats = dict(shards=0, rows=0, atoms=0, source_idx_mismatch=0, atom_offset_mismatch=0,
                     nan_on_valid=0, invalid_rows=0, sha_mismatch=0)
        for k, item in enumerate(items, first_shard):
            start = k * SHARD_ROWS
            path = fixed_root / item["file"]
            if sha256_file(path) != item["sha256"]:
                raise ValueError(f"Fixed shard digest differs: {path}")
            packed = PackedGraphDataset(path, mmap=True).topology_only()
            data, spans = packed._data, packed.slices
            if not np.array_equal(data.source_idx.numpy(), np.arange(start, start + SHARD_ROWS)):
                raise ValueError(f"Fixed source order differs: {path}")
            xp, ep = spans["x"].numpy(), spans["edge_index"].numpy()
            sidecar_path, record = shards[k]
            if sha256_file(sidecar_path) != record["sha256"]:
                stats["sha_mismatch"] += 1
                raise ValueError(f"DFT shard digest mismatch: {sidecar_path}")
            side = torch.load(sidecar_path, map_location="cpu", weights_only=True, mmap=True)
            if side["format"] != SHARD_FORMAT:
                raise ValueError(f"DFT shard format differs: {sidecar_path}")
            stats["source_idx_mismatch"] += int((side["source_idx"].view(-1).numpy()
                                                 != np.arange(start, start + SHARD_ROWS)).sum())
            offsets = side["atom_offsets"].numpy()
            stats["atom_offset_mismatch"] += int((np.diff(offsets) != np.diff(xp)).sum()) + int(offsets[0] != 0)
            if side["pos"].shape != (int(xp[-1]), 3) or side["valid"].shape != (SHARD_ROWS,):
                raise ValueError(f"DFT shard shape differs: {sidecar_path}")
            shard_pos, shard_valid = side["pos"].numpy(), side["valid"].numpy()
            bad_atom = ~np.isfinite(shard_pos).all(axis=1)
            bad_mol = np.add.reduceat(bad_atom.astype(np.int64), xp[:-1]) > 0
            stats["nan_on_valid"] += int((bad_mol & shard_valid).sum())
            stats["invalid_rows"] += int((~shard_valid).sum())
            stats["shards"] += 1
            stats["rows"] += SHARD_ROWS
            stats["atoms"] += int(xp[-1])
            pos.append(np.where(bad_atom[:, None], 0.0, shard_pos).astype(np.float32))
            valid.append(shard_valid & ~bad_mol)
            nodes.append(data.x.numpy().astype(np.int32))
            edges.append(data.edge_index.numpy().astype(np.int32))
            bonds.append(data.edge_attr.numpy().astype(np.int32))
            nspans.append(xp)
            espans.append(ep)
            labels.append(data.y.reshape(-1).float().numpy().copy())
        if stats["source_idx_mismatch"] or stats["atom_offset_mismatch"] or stats["nan_on_valid"]:
            raise ValueError(f"Sidecar alignment audit failed: {stats}")
        join = lambda spans: np.r_[0, np.concatenate([np.diff(s) for s in spans]).cumsum()]  # noqa: E731
        self.x, self.edge, self.bond = np.concatenate(nodes), np.concatenate(edges, axis=1), np.concatenate(bonds)
        self.xptr, self.eptr = join(nspans), join(espans)
        self.labels, self.pos, self.valid = np.concatenate(labels), np.concatenate(pos), np.concatenate(valid)
        self.role, self.start = role, first_shard * SHARD_ROWS
        self.num_rows = len(self.labels)
        self.alignment = stats
        if rows is not None:  # smoke slice: first `rows` molecules
            self.num_rows = rows
        if report is not None:
            report.update(stats)

    def sizes(self):
        return np.diff(self.xptr)[: self.num_rows]

    def make_batch(self, rows):
        xi, ptr = packed_indices(self.xptr, rows)
        ei, eptr = packed_indices(self.eptr, rows)
        edges = self.edge[:, ei] + np.repeat(ptr[:-1], np.diff(eptr))
        t = torch.from_numpy
        batch = Batch(x=t(self.x[xi]), edge_index=t(edges), edge_attr=t(self.bond[ei]), y=t(self.labels[rows]),
                      ptr=t(ptr), batch=t(np.repeat(np.arange(len(rows)), np.diff(ptr))),
                      pos=t(self.pos[xi]), valid_mol=t(self.valid[rows]))
        return prepare_layout(batch)

    def batches(self, batch_size, seed=42):
        """Size-sorted fixed batches (GPTrans-T 500K engine); the order of batches is shuffled per pass."""
        sizes = self.sizes()
        order = np.random.default_rng(seed).permutation(self.num_rows)
        order = order[np.argsort(sizes[order], kind="stable")]
        return [(self.make_batch(order[o:o + batch_size]), order[o:o + batch_size])
                for o in range(0, len(order), batch_size)]


def to_device(batch, device="cuda"):
    return copy(batch).to(device, *MODEL_FIELDS, "y", "pos", "valid_mol", non_blocking=True)


def dense_positions(batch):
    layout = batch.execution_layout
    size, widest = layout["mask"].shape
    dense = batch.pos.new_zeros((size * widest, 3))
    dense[layout["flat_index"]] = batch.pos
    return dense.view(size, widest, 3)


def pair_index(batch, *, only_valid=True):
    """(graph, i, j) of all real heavy-atom pairs i < j, skipping molecules without DFT coordinates."""
    mask = batch.execution_layout["mask"]
    keep = mask[:, :, None] & mask[:, None, :]
    keep = keep & torch.triu(torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device), 1)
    if only_valid:
        keep = keep & batch.valid_mol[:, None, None]
    return keep.nonzero(as_tuple=True)


def true_bins(batch, graph, i, j, dense=None):
    dense = dense_positions(batch) if dense is None else dense
    distance = (dense[graph, i] - dense[graph, j]).norm(dim=-1)
    return distance, distance_bins(distance)


@torch.no_grad()
def shortest_paths(batch):
    """Uncut shortest-path lengths (B, L, L); unreachable = large sentinel."""
    layout = batch.execution_layout
    size, widest = layout["mask"].shape
    graph, src, dst = layout["edges"]
    adjacency = torch.zeros((size, widest, widest), device=graph.device)
    adjacency[graph, src, dst] = 1.0
    distance = torch.full((size, widest, widest), 10 ** 6, dtype=torch.long, device=graph.device)
    distance.diagonal(dim1=1, dim2=2).zero_()
    frontier = adjacency > 0
    for step in range(1, widest):
        distance = torch.where(frontier & (distance == 10 ** 6), torch.full_like(distance, step), distance)
        frontier = torch.bmm(frontier.float(), adjacency) > 0
        if step % 8 == 0 and not bool(frontier.any()):
            break
    return distance


class TopologyLookup:
    """Per-SPD train-fit baseline: median distance (for MAE) and smoothed bin histogram (for CE)."""

    def __init__(self):
        self.counts = torch.zeros(MAX_SPD + 1, NBINS, dtype=torch.float64)

    @torch.no_grad()
    def accumulate(self, batch, bins, spd):
        flat = spd.clamp(max=MAX_SPD) * NBINS + bins
        self.counts += torch.bincount(flat, minlength=(MAX_SPD + 1) * NBINS).view(MAX_SPD + 1, NBINS).double().cpu()

    def finalize(self):
        smooth = self.counts + 0.5
        self.log_prob = (smooth / smooth.sum(1, keepdim=True)).log()
        cdf = self.counts.cumsum(1) / self.counts.sum(1, keepdim=True).clamp_min(1)
        median_bin = (cdf < 0.5).sum(1).clamp(max=NBINS - 1)
        self.median_distance = BIN_CENTERS[median_bin].double()
        return self

    def predict_distance(self, spd):
        return self.median_distance.to(spd.device)[spd.clamp(max=MAX_SPD)].float()

    def cross_entropy(self, spd, bins):
        return -self.log_prob.to(spd.device)[spd.clamp(max=MAX_SPD), bins].float()

    def state(self):
        return dict(counts=self.counts)


def replicate(batch, draws):
    """CPU batch repeated `draws` times (independent graphs) so K stochastic samples run in one forward.

    Drops every 3D field: pure-2D inference never sees DFT coordinates.
    """
    n, size = len(batch.x), batch.num_graphs
    copies = range(draws)
    out = Batch(x=batch.x.repeat(draws, 1), edge_attr=batch.edge_attr.repeat(draws, 1),
                edge_index=torch.cat([batch.edge_index + k * n for k in copies], 1), y=batch.y.repeat(draws),
                ptr=torch.cat([batch.ptr[:-1] + k * n for k in copies] + [batch.ptr[-1:] * draws]),
                batch=torch.cat([batch.batch + k * size for k in copies]))
    return prepare_layout(out)


def to_device_pure2d(batch, device="cuda"):
    return copy(batch).to(device, *MODEL_FIELDS, non_blocking=True)
