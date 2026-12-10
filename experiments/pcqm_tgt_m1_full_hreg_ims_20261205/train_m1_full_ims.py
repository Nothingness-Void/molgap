"""Train the full-scale pure-2D Stage 1 M1 with optional hydrogen supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# The frozen TGT model resolves its sibling via the top-level sidecar name.
sys.path.insert(0, str(ROOT / "experiments/pcqm_tgt_neural_dist_500k_20261204"))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pcqm_gptrans_p1_full_20261201 import run as p1
from experiments.pcqm_gptrans_p1_full_20261201.run import DFTStore, configure_a100_fast_mode
from experiments.pcqm_tgt_neural_dist_500k_20261204 import models
from experiments.pcqm_tgt_neural_dist_500k_20261204.models import FrozenSampler, TGTNet, molecule_mean_ce
import sidecar
from molgap.gptrans_execution_hotpath import BoundForeachEMA
from molgap.training_reproducibility import atomic_json, atomic_torch_save, sha256_file

from experiments.pcqm_tgt_m1_full_hreg_ims_20261205.build_h_sidecar_full import (
    COORD_TOLERANCE_A, FORMAT, MAX_ROWS, SDF_SHA, SHARD_ROWS, memory_sample, output_writer, read_json,
)

CONFIG = Path(__file__).with_name("train_config.json")
SANITY_SEED = 20261205
ARTIFACTS = ("final_ema.pt", "selected_model.pt", "final_ema_with_h.pt", "run_provenance.json",
             "in_sample_train_sanity_only.json")


class M1Store(DFTStore):
    def __init__(self, data, heavy, device, count):
        if not 1 <= count <= MAX_ROWS // SHARD_ROWS:
            raise ValueError("M1 requires a bounded prefix of the train topology")
        topology = data / "ogb-train-full/manifest.json"
        for record in p1.topology_records(topology, count):
            path = topology.parent / record["file"]
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"Topology shard digest differs: {path}")
        super().__init__(data, heavy, device, count)

    def training_batch(self, rows, device_rows, arange, *, include_spd=True):
        batch, pos, valid = super().training_batch(rows, device_rows, arange)
        out = SimpleNamespace(x=batch.x, edge_index=batch.edge_index, edge_attr=batch.edge_attr,
                              batch=batch.batch, y=batch.y, num_graphs=batch.num_graphs,
                              random_walk_pe=batch.random_walk_pe, execution_layout=batch.execution_layout,
                              pos=pos, valid_mol=valid)
        if include_spd:
            out.execution_layout["spd"] = sidecar.shortest_paths(out)
        return out


class FullHStore:
    def __init__(self, directory, store):
        path = directory / "h_manifest.json"
        manifest = read_json(path)
        rows, atoms = store.num_graphs, store.num_nodes
        records = manifest["shards"]
        if (manifest["format"] != FORMAT or manifest["status"] != "complete"
                or manifest["rows"] != rows or manifest["source_idx_start"] != 0
                or manifest["source_idx_stop"] != rows or not 0 < rows <= MAX_ROWS
                or len(records) * SHARD_ROWS != rows or manifest["archive_sha256"] != SDF_SHA
                or (rows == MAX_ROWS and manifest["archive_sha256_verified"] is not True)
                or manifest["heavy_sidecar_manifest_sha256"] != store.identity["sidecar_sha256"]
                or manifest["topology_manifest_sha256"] != store.identity["topology_sha256"]
                or not 0 <= manifest["max_heavy_coord_discrepancy_A"] <= COORD_TOLERANCE_A):
            raise ValueError("H manifest does not bind the loaded train topology and heavy sidecar")
        self.sha = sha256_file(path)
        self.heavy = store.node_ptr_cpu.numpy()
        total_h = manifest["hydrogen_count"]
        if not 0 <= total_h <= atoms * 8:
            raise ValueError("Invalid hydrogen count in H manifest")
        self.h = np.zeros(rows + 1, dtype=np.int64)
        self.valid = np.empty(rows, dtype=bool)
        self.pos = np.empty((total_h, 3), dtype=np.float16)
        self.parent = np.empty(total_h, dtype=np.int16)
        self.polar = np.empty(total_h, dtype=bool)
        self.pyr = np.empty(atoms, dtype=np.float16)
        self.pyr_valid = np.empty(atoms, dtype=bool)
        heavy_valid = store.valid.cpu().numpy()
        base = 0
        for k, record in enumerate(records):
            start, stop = k * SHARD_ROWS, (k + 1) * SHARD_ROWS
            file = directory / f"h_shard_{k:04d}.pt"
            if ((record["file"], record["source_idx_start"], record["source_idx_stop"], record["rows"])
                    != (file.name, start, stop, SHARD_ROWS) or sha256_file(file) != record["sha256"]):
                raise ValueError(f"H shard digest or row range differs: {file}")
            shard = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
            idx, heavy, h = (shard[key].numpy() for key in ("source_idx", "heavy_offsets", "h_offsets"))
            first, last = self.heavy[start], self.heavy[stop]
            valid = shard["valid"].numpy()
            pos, parent, polar, pyr, pyr_valid = (shard[key].numpy() for key in
                                                  ("h_pos", "h_parent", "h_polar", "pyr_dist", "pyr_valid"))
            n = record["hydrogen_count"]
            if (shard["format"] != FORMAT or idx.dtype != np.int64
                    or not np.array_equal(idx, np.arange(start, stop))
                    or heavy.dtype != np.int64 or not np.array_equal(heavy + first, self.heavy[start:stop + 1])
                    or h.dtype != np.int64 or h.shape != (SHARD_ROWS + 1,) or h[0] != 0 or h[-1] != n
                    or np.any(np.diff(h) < 0) or base + n > total_h
                    or valid.shape != (SHARD_ROWS,) or valid.dtype != np.bool_
                    or pos.shape != (n, 3) or pos.dtype != np.float16
                    or parent.shape != (n,) or parent.dtype != np.int16
                    or polar.shape != parent.shape or polar.dtype != np.bool_
                    or pyr.shape != (last - first,) or pyr.dtype != np.float16
                    or pyr_valid.shape != pyr.shape or pyr_valid.dtype != np.bool_):
                raise ValueError(f"H offsets, source IDs or tensor layout differ: {file}")
            hv = heavy_valid[start:stop]
            sizes, counts = np.diff(heavy), np.diff(h)
            if (np.any(valid & ~hv) or int((hv & ~valid).sum()) * 1000 > SHARD_ROWS
                    or valid.sum() != record["valid_rows"] or hv.sum() != record["heavy_valid_rows"]
                    or np.any(counts[~valid]) or np.any(parent < 0)
                    or np.any(parent >= np.repeat(sizes, counts))
                    or not np.isfinite(pos).all() or not np.isfinite(pyr).all()):
                raise ValueError(f"H shard validity, coordinates or parent indices differ: {file}")
            self.h[start + 1:stop + 1] = h[1:] + base
            self.valid[start:stop] = valid
            self.pos[base:base + n], self.parent[base:base + n], self.polar[base:base + n] = pos, parent, polar
            self.pyr[first:last], self.pyr_valid[first:last] = pyr, pyr_valid
            base += n
        if base != total_h or self.valid.sum() != manifest["valid_rows"]:
            raise ValueError("H manifest totals disagree with the shards")

    @torch.no_grad()
    def targets(self, batch, rows, dense, far):
        """Pack H once per batch and reduce both H axes into their heavy-parent groups."""
        device = batch.x.device
        size, width = dense.shape[:2]
        packed, offsets = sidecar.packed_indices(self.h, rows)
        counts = np.diff(offsets)
        h_width = max(1, int(counts.max()))
        flat = torch.from_numpy(np.repeat(np.arange(size) * h_width - offsets[:-1], counts)
                                + np.arange(len(packed))).to(device)
        h_valid = torch.zeros(size * h_width, device=device, dtype=torch.bool)
        h_valid[flat] = torch.from_numpy(np.repeat(self.valid[rows], counts)).to(device)
        h_valid = h_valid.view(size, h_width)
        xyz = dense.new_zeros((size * h_width, 3))
        xyz[flat] = torch.from_numpy(self.pos[packed]).to(device, dtype=dense.dtype)
        xyz = xyz.view(size, h_width, 3).masked_fill(~h_valid[:, :, None], 0)
        parent = torch.zeros(size * h_width, device=device, dtype=torch.long)
        parent[flat] = torch.from_numpy(self.parent[packed]).to(device, dtype=torch.long)
        parent = parent.view(size, h_width).masked_fill(~h_valid, 0)
        polar = torch.zeros_like(h_valid).view(-1)
        polar[flat] = torch.from_numpy(self.polar[packed]).to(device)
        polar = polar.view_as(h_valid) & h_valid
        h_dist = torch.cdist(xyz, dense, compute_mode="donot_use_mm_for_euclid_dist")
        grouped = dense.new_full((size, width, width), torch.inf)
        idx = parent[:, :, None].expand_as(h_dist)
        dh = grouped.clone().scatter_reduce_(1, idx, h_dist.masked_fill(~h_valid[:, :, None], torch.inf), "amin")
        dp = grouped.clone().scatter_reduce_(1, idx, h_dist.masked_fill(~polar[:, :, None], torch.inf), "amin")

        # Bound the only H x H temporary independently of the widest molecule in the batch.
        dhh = grouped
        for first in range(0, size, 256):
            sl = slice(first, first + 256)
            hh = torch.cdist(xyz[sl], xyz[sl], compute_mode="donot_use_mm_for_euclid_dist")
            both = h_valid[sl, :, None] & h_valid[sl, None, :]
            by_target = dense.new_full((len(hh), h_width, width), torch.inf)
            by_target.scatter_reduce_(2, parent[sl, None, :].expand_as(hh), hh.masked_fill_(~both, torch.inf), "amin")
            dhh[sl].scatter_reduce_(1, idx[sl], by_target, "amin")

        layout = batch.execution_layout
        real = layout["mask"] & batch.valid_mol[:, None]
        off = ~torch.eye(width, device=device, dtype=torch.bool)
        pair = real[:, :, None] & real[:, None, :] & off
        element = atomic_numbers(batch)
        acceptor = (element == 7) | (element == 8) | (element == 16)
        t1 = (pair & dh.isfinite()).nonzero(as_tuple=True)
        t2 = (pair & off.triu(1) & dhh.isfinite()).nonzero(as_tuple=True)
        t3 = (pair & acceptor.view(size, 1, width) & far & dp.isfinite()).nonzero(as_tuple=True)
        heavy, ptr = sidecar.packed_indices(self.heavy, rows)
        keep = self.pyr_valid[heavy] & np.repeat(self.valid[rows], np.diff(ptr))
        g = batch.batch[torch.from_numpy(keep).to(device)]
        local = torch.from_numpy((np.arange(len(heavy)) - np.repeat(ptr[:-1], np.diff(ptr)))[keep]).to(device)
        pyr = torch.from_numpy(self.pyr[heavy[keep]]).to(device, dtype=dense.dtype)
        return ((t1, dh[t1]), (t2, dhh[t2]), (t3, (dp[t3] < 2.5).float()), ((g, local, local), pyr))


def spd_ge4(batch):
    # With self-loops, nonzero entries of A^3 detect any path of at most three bonds.
    mask = batch.execution_layout["mask"]
    g, i, j = batch.execution_layout["edges"]
    adjacency = torch.diag_embed(mask.float())
    adjacency[g, i, j] = 1
    return ((adjacency @ adjacency) @ adjacency) == 0


def molmean(values, graph, size):
    count = values.new_zeros(size).index_add_(0, graph, torch.ones_like(values))
    total = values.new_zeros(size).index_add_(0, graph, values)
    return (total / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def aux_bins(distance):
    return (distance / (8.0 / 31)).floor().long().clamp_(0, 31)


def atomic_numbers(batch):
    mask = batch.execution_layout["mask"]
    element = batch.x.new_zeros(mask.numel(), dtype=torch.long)
    element[batch.execution_layout["flat_index"]] = batch.x[:, 0].long() + 1
    return element.view_as(mask)


class M1WithH(TGTNet):
    def __init__(self):
        super().__init__("m1")
        self.h_heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(32), nn.Linear(32, width))
                                     for width in (32, 32, 1, 1))

    def objective(self, batch, rows, hydrogen, h_weight):
        _, pair = self(batch)
        graph, i, j = sidecar.pair_index(batch)
        dense = sidecar.dense_positions(batch)
        _, bins = sidecar.true_bins(batch, graph, i, j, dense)
        ce, _ = molecule_mean_ce(self.logits(pair, graph, i, j), bins, graph, batch.num_graphs)
        if not h_weight:
            return ce, ce.detach()
        terms = []
        table = pair.permute(0, 2, 3, 1)
        targets = hydrogen.targets(batch, rows, dense, spd_ge4(batch))
        for k, (head, ((g, i, j), target)) in enumerate(zip(self.h_heads, targets, strict=True)):
            feature = table[g, i + 1, j + 1]
            if k == 1:
                feature = 0.5 * (feature + table[g, j + 1, i + 1])
            pred = head(feature)
            if k < 2:
                error = F.cross_entropy(pred, aux_bins(target), reduction="none")
            elif k == 2:
                error = F.binary_cross_entropy_with_logits(pred.squeeze(-1), target,
                                                           pos_weight=pred.new_tensor(10.0), reduction="none")
            else:
                error = (pred.squeeze(-1) - target).abs()
            terms.append(molmean(error, g, batch.num_graphs))
        t1, t2, t3, t4 = terms
        return ce + h_weight * (0.3 * t1 + 0.3 * t2 + 0.1 * t3 + 0.1 * t4), ce.detach()


class MemoryGuard:
    def __init__(self, device, max_vram_gb, max_rss_gb):
        self.device = device
        self.vram_limit = max_vram_gb * 1e9
        self.rss_limit = max_rss_gb * 1e9
        self.rss_peak = 0

    def __call__(self):
        self.rss_peak = max(self.rss_peak, memory_sample()[1])
        reserved = torch.cuda.max_memory_reserved(self.device)
        if reserved > self.vram_limit or self.rss_peak > self.rss_limit:
            raise MemoryError(f"M1 memory guard: peak reserved VRAM {reserved / 1e9:.3f} GB, "
                              f"peak host RSS {self.rss_peak / 1e9:.3f} GB "
                              f"(limits {self.vram_limit / 1e9:g}, {self.rss_limit / 1e9:g} GB)")
        return dict(peak_vram_reserved_bytes=reserved, peak_host_rss_bytes=self.rss_peak,
                    vram_allocated_bytes=torch.cuda.memory_allocated(self.device))


def configure(seed, tf32):
    configure_a100_fast_mode(seed)
    if not tf32:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def optimizer_step(model, optimizer, ema, batch, rows, hydrogen, cfg, guard, *, pass_step):
    optimizer.zero_grad(set_to_none=True)
    loss, heavy_ce = model.objective(batch, rows, hydrogen, cfg["h_weight"])
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(tuple(model.parameters()), cfg["clip"], foreach=True)
    if not torch.isfinite(torch.stack((loss.detach(), norm))).all().item():
        raise FloatingPointError(f"Non-finite loss or gradient at pass/step {pass_step}")
    guard()
    optimizer.step()
    ema.update(model)
    guard()
    return torch.stack((loss.detach(), heavy_ce, norm.detach()))


def lr_at(cfg, epoch):
    warmup = cfg["warmup_passes"]
    if epoch < warmup:
        return cfg["lr"] * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, cfg["passes"] - warmup - 1)
    return cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * progress))


def rng_digests(cpu, cuda):
    return {key: hashlib.sha256(value.numpy().tobytes()).hexdigest()
            for key, value in (("cpu", cpu), ("cuda", cuda))}


def make_batch(store, rows, arange):
    ids = torch.from_numpy(rows)
    return store.training_batch(ids, ids.to(store.device), arange[:len(rows)], include_spd=False)


@torch.no_grad()
def sanity(model, store, batch_size, stop, guard):
    rows = np.random.default_rng(SANITY_SEED).choice(store.num_graphs, 50_000, replace=False)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    rows = rows[np.argsort(sizes[rows], kind="stable")]
    arange = torch.arange(batch_size, device=store.device)
    sums = torch.zeros(6, device=store.device, dtype=torch.float64)
    with torch.random.fork_rng(devices=[store.device]):
        torch.manual_seed(SANITY_SEED)
        sampler = FrozenSampler(model)
        for first in range(0, len(rows), batch_size):
            if stop():
                return None
            batch = make_batch(store, rows[first:first + batch_size], arange)
            model.eval()
            _, pair = model(batch)
            g, i, j = sidecar.pair_index(batch)
            d, bins = sidecar.true_bins(batch, g, i, j)
            far = (d < 8.0) & spd_ge4(batch)[g, i, j]
            logits = model.logits(pair, g, i, j)
            mode = sidecar.centers_to_distance(logits.argmax(-1))
            sums[0] += (mode - d).abs()[far].sum(dtype=torch.float64)
            sums[1] += far.sum()
            sums[2] += F.cross_entropy(logits, bins, reduction="sum")
            sums[3] += len(g)
            g, i, j = sidecar.pair_index(batch, only_valid=False)
            draws = torch.stack([sampler.distances(batch, stochastic=True, mode="sample")[g, i, j]
                                 for _ in range(8)])
            sums[4] += draws.std(0).sum(dtype=torch.float64)
            sums[5] += len(g)
            guard()
    error, far_n, ce, n, spread, spread_n = sums.tolist()
    metrics = dict(scope="in_sample_train_sanity_only", rows=len(rows), seed=SANITY_SEED,
                   mae_ge4=error / far_n, ce_pair=ce / n, k8_spread=spread / spread_n,
                   pairs_ge4=int(far_n), pairs=int(n), spread_pairs=int(spread_n))
    if not all(math.isfinite(metrics[k]) for k in ("mae_ge4", "ce_pair", "k8_spread")):
        raise FloatingPointError("Non-finite in-sample geometry metrics")
    return metrics


def train(store, hydrogen, cfg, output, guard, stop_requested, wall_seconds, stop_after_pass, started):
    identity = dict(store.identity, config=cfg, h_manifest_sha256=hydrogen.sha if hydrogen is not None else None,
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    device=torch.cuda.get_device_name(store.device),
                    source_sha256={Path(mod.__file__).relative_to(ROOT).as_posix(): sha256_file(Path(mod.__file__))
                                   for mod in (p1, models, sidecar)})
    identity["source_sha256"][Path(__file__).relative_to(ROOT).as_posix()] = sha256_file(Path(__file__))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "completion_manifest.json"
    if marker.is_file():
        finished = read_json(marker)
        if (finished["identity"] != identity or finished["status"] != "COMPLETE"
                or finished["completed_passes"] != cfg["passes"]
                or finished["last_checkpoint_sha256"] != sha256_file(output / "last_checkpoint.pt")
                or finished["artifacts"] != {name: sha256_file(output / name) for name in ARTIFACTS}):
            raise ValueError("Completed run identity or artifact digest changed")
        print(json.dumps({"status": "already_complete", "completed_passes": cfg["passes"]}), flush=True)
        return 0

    configure(cfg["seed"], cfg["tf32"])
    model = M1WithH().to(store.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    # The existing EMA constructor takes a reviewed baseline, with P1's per-update decay override.
    ema = BoundForeachEMA(model, 0.999)
    ema.decay = cfg["ema_decay"]
    last = output / "last_checkpoint.pt"
    completed, pass_records = 0, []
    if last.is_file():
        saved = torch.load(last, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError("Checkpoint training identity changed")
        completed, pass_records = saved["completed_passes"], saved["pass_records"]
        if not 1 <= completed <= cfg["passes"] or len(pass_records) != completed:
            raise ValueError("Invalid checkpoint pass boundary")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        torch.set_rng_state(saved["rng_cpu"])
        torch.cuda.set_rng_state(saved["rng_cuda"], store.device)
        actual_rng = rng_digests(torch.get_rng_state(), torch.cuda.get_rng_state(store.device))
        if actual_rng != rng_digests(saved["rng_cpu"], saved["rng_cuda"]):
            raise RuntimeError("Checkpoint RNG restore mismatch")
        del saved
        print(json.dumps(dict(status="resumed", completed_passes=completed, rng_sha256=actual_rng,
                              previous_pass_loss=pass_records[-1]["train_loss"])), flush=True)

    shape_order = np.random.default_rng(cfg["seed"]).permutation(store.num_graphs)
    sizes = np.diff(store.node_ptr_cpu.numpy())
    shape_order = shape_order[np.argsort(sizes[shape_order], kind="stable")]
    batch_size = cfg["batch_size"]
    steps = math.ceil(store.num_graphs / batch_size)
    arange = torch.arange(batch_size, device=store.device)

    def stop():
        return stop_requested() or bool(wall_seconds and time.perf_counter() - started >= wall_seconds)

    def pause():
        progress = dict(status="paused", completed_passes=completed, **guard())
        atomic_json(output / "pause_manifest.json", progress)
        print(json.dumps(progress), flush=True)
        return 2

    if stop_after_pass is not None and completed >= stop_after_pass:
        return pause()
    for epoch in range(completed, cfg["passes"]):
        last_wall = pass_records[-1]["pass_wall_seconds"] if pass_records else 0
        if stop() or (wall_seconds and time.perf_counter() - started + 1.05 * last_wall >= wall_seconds):
            return pause()
        pass_started = time.perf_counter()
        lr = lr_at(cfg, epoch)
        optimizer.param_groups[0]["lr"] = lr
        totals = torch.zeros(3, device=store.device, dtype=torch.float64)
        model.train()
        step_order = np.random.default_rng(cfg["seed"] + epoch).permutation(steps)
        for index, part in enumerate(step_order, 1):
            rows = shape_order[part * batch_size:(part + 1) * batch_size]
            batch = make_batch(store, rows, arange)
            metrics = optimizer_step(model, optimizer, ema, batch, rows, hydrogen, cfg, guard,
                                     pass_step=(epoch + 1, index))
            totals += metrics * len(rows)
            del batch
        completed = epoch + 1
        loss, ce, norm = (totals / store.num_graphs).tolist()
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(store.device)
        record = dict(completed_passes=completed, optimizer_steps=completed * steps, rows=store.num_graphs,
                      lr=lr, train_loss=loss, heavy_ce=ce, grad_norm=norm, rng_sha256=rng_digests(cpu_rng, cuda_rng),
                      pass_wall_seconds=time.perf_counter() - pass_started, **guard())
        pass_records.append(record)
        atomic_torch_save(last, dict(identity=identity, completed_passes=completed, model=model.state_dict(),
                                     ema=ema.state_dict(), optimizer=optimizer.state_dict(), pass_records=pass_records,
                                     rng_cpu=cpu_rng, rng_cuda=cuda_rng))
        atomic_json(output / "training_progress.json", record)
        print(json.dumps(record, allow_nan=False), flush=True)
        if stop() or completed == stop_after_pass:
            return pause()

    weights = ema.state_dict()
    stripped = {k: v for k, v in weights.items() if not k.startswith("h_heads.")}
    bare = TGTNet("m1")
    bare.load_state_dict(stripped, strict=True)
    metrics = sanity(bare.to(store.device), store, min(batch_size, 256), stop, guard)
    if metrics is None or stop():
        return pause()
    export = dict(weights="ema", passes=completed, identity=identity)
    for name in ("final_ema.pt", "selected_model.pt"):
        atomic_torch_save(output / name, {"model": stripped, **export})
    atomic_torch_save(output / "final_ema_with_h.pt", {"model": weights, **export})
    atomic_json(output / "in_sample_train_sanity_only.json", metrics)
    atomic_json(output / "run_provenance.json",
                dict(identity=identity, source_idx_start=0, source_idx_stop=store.num_graphs,
                     training_passes=pass_records, initialization="seeded_random", **guard()))
    (output / "pause_manifest.json").unlink(missing_ok=True)
    atomic_json(marker, dict(status="COMPLETE", completed_passes=completed, identity=identity,
                             artifacts={name: sha256_file(output / name) for name in ARTIFACTS},
                             last_checkpoint_sha256=sha256_file(last)))
    print(json.dumps(dict(status="complete", completed_passes=completed, **metrics), allow_nan=False), flush=True)
    return 0


def main(argv=None):
    defaults = read_json(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "sidecar", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--h-sidecar", type=Path)
    for key, value in defaults.items():
        if key == "tf32":
            parser.add_argument("--tf32", default=value, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--wall-seconds", type=float, default=55_800)
    parser.add_argument("--stop-after-pass", type=int)
    parser.add_argument("--max-vram-gb", type=float, default=35)
    parser.add_argument("--max-rss-gb", type=float, default=10)
    args = parser.parse_args(argv)
    if not SHARD_ROWS <= args.rows <= MAX_ROWS or args.rows % SHARD_ROWS:
        parser.error(f"--rows must be a positive multiple of {SHARD_ROWS} at most {MAX_ROWS}")
    if args.h_weight and args.h_sidecar is None:
        parser.error("--h-sidecar is required when --h-weight is positive")
    numbers = (args.lr, args.min_lr, args.clip, args.weight_decay, args.ema_decay, args.h_weight,
               args.wall_seconds, args.max_vram_gb, args.max_rss_gb)
    if (not all(math.isfinite(v) for v in numbers) or not 0 < args.batch_size <= args.rows
            or args.passes < 1 or args.warmup_passes < 0 or not 0 < args.min_lr <= args.lr
            or args.clip <= 0 or args.weight_decay < 0 or not 0 < args.ema_decay < 1 or args.h_weight < 0
            or args.wall_seconds < 0 or min(args.max_vram_gb, args.max_rss_gb) <= 0
            or (args.stop_after_pass is not None and not 1 <= args.stop_after_pass <= args.passes)):
        parser.error("Invalid training schedule, weight or resource limit")
    if not torch.cuda.is_available():
        raise RuntimeError("M1 training requires CUDA")
    if args.rows == MAX_ROWS and "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Full-scale M1 requires an allocated NVIDIA A100")

    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    started = time.perf_counter()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.set_num_threads(1)
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)
    guard = MemoryGuard(device, args.max_vram_gb, args.max_rss_gb)
    store = M1Store(args.data, args.sidecar, device, args.rows // SHARD_ROWS)
    print(json.dumps(dict(status="topology_loaded", device=torch.cuda.get_device_name(device), **guard())), flush=True)
    hydrogen = FullHStore(args.h_sidecar, store) if args.h_weight else None
    print(json.dumps(dict(status="inputs_loaded", rows=store.num_graphs, h_loaded=hydrogen is not None, **guard())),
          flush=True)
    with output_writer(args.output):
        return train(store, hydrogen, {key: getattr(args, key) for key in defaults}, args.output, guard,
                     lambda: stopped, args.wall_seconds, args.stop_after_pass, started)


if __name__ == "__main__":
    raise SystemExit(main())
