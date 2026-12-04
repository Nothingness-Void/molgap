"""Train the fixed SSWL-x recipe from the read-only DeMol cell cache."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import SSWL

TAIL_START = 3_250_000
PARAMETERS = 10_855_198
MODEL_FORMAT = "molgap-sswl-x-final-ema-v1"
RESERVE_S = 120


def read_tensors(path):
    with path.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
        if sys.platform == "linux":
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return state


def publish(path, payload, *, tensors=False):
    pending = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with pending.open("wb") as stream:
        if tensors:
            torch.save(payload, stream)
        else:
            stream.write((json.dumps(payload, indent=2) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
        if sys.platform == "linux":
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    os.replace(pending, path)


def rss_bytes():
    if sys.platform == "linux":
        status = Path("/proc/self/status").read_text().splitlines()
        return int(next(line for line in status if line.startswith("VmRSS:")).split()[1]) * 1024
    import psutil

    return psutil.Process().memory_info().rss


def shortest_paths(bond):
    """Match the archived packer: 0 self, 1..8 clipped hops, 9 disconnected."""
    width = bond.shape[-1]
    distance = torch.where(bond != 0, 1, 100).to(torch.uint8)
    diag = torch.arange(width, device=bond.device)
    distance[:, diag, diag] = 0
    for pivot in range(width):
        distance = torch.minimum(distance, distance[:, :, pivot, None] + distance[:, None, pivot, :])
    return torch.where(distance == 100, 9, distance.clamp(max=8)).to(torch.uint8)


class GraphStore:
    """Compact OGB features and clipped distances on device, indexed by source row."""

    def __init__(self, directory, rows, expected_digest, device):
        from molgap.demol_cin import _tensor_digest

        metadata = []
        for path in sorted(directory.glob("*.pt")):
            shard = read_tensors(path)
            source = shard["values"]["source_idx"].reshape(-1)
            first, last = int(source[0]), int(source[-1])
            if not (0 <= first <= last < TAIL_START) or not torch.equal(
                source, torch.arange(first, last + 1, dtype=source.dtype)
            ):
                raise ValueError(f"Invalid or protected source_idx in {path}")
            ptr = shard["ptrs"]
            nodes, edges = ptr["node_ptr"].diff(), ptr["edge_ptr"].diff()
            if nodes.numel() != source.numel() or edges.numel() != source.numel():
                raise ValueError(f"Graph offset count differs from source rows in {path}")
            if (nodes < 1).any() or (nodes > 20).any() or (edges < 0).any():
                raise ValueError(f"Invalid graph size in {path}")
            metadata.append((first, last, path, shard["sha256"], nodes, edges))
            del shard, source, ptr

        metadata.sort(key=lambda record: record[0])
        cursor = 0
        for first, last, *_ in metadata:
            if first != cursor:
                raise ValueError(f"Cache source coverage breaks at row {cursor}")
            cursor = last + 1
        if cursor != rows or not 512 <= rows <= TAIL_START:
            raise ValueError(f"Expected {rows} cache rows, found {cursor}")
        self.digest = hashlib.sha256(",".join(record[3] for record in metadata).encode()).hexdigest()
        if self.digest != expected_digest:
            raise ValueError(f"Unexpected cache digest {self.digest}")

        sizes = torch.cat([record[4] for record in metadata])
        edge_counts = torch.cat([record[5] for record in metadata])
        offsets = [F.pad(counts.cumsum(0), (1, 0)) for counts in (sizes, edge_counts, sizes.square())]
        self.node_ptr, self.edge_ptr, self.dist_ptr = [ptr.to(device, dtype=torch.int32) for ptr in offsets]
        self.atom = torch.empty((int(offsets[0][-1]), 9), dtype=torch.uint8, device=device)
        self.arc = torch.empty((int(offsets[1][-1]), 3), dtype=torch.uint8, device=device)
        self.distance = torch.empty(int(offsets[2][-1]), dtype=torch.uint8, device=device)
        self.y = torch.empty(rows, dtype=torch.float32, device=device)
        self.widths = ((sizes.numpy() + 3) // 4 * 4).astype(np.uint8)
        self.edge_slots = torch.arange(int(edge_counts.max()), dtype=torch.int32, device=device)
        self.node_slots = torch.arange(int(self.widths.max()), dtype=torch.int32, device=device)
        self.device = device

        for first, last, path, digest, _, _ in metadata:
            shard = read_tensors(path)
            values, ptr = shard["values"], shard["ptrs"]
            if _tensor_digest({**values, **ptr}) != digest:
                raise ValueError(f"Cache tensor digest mismatch in {path}")
            x, edge, feature = values["x"], values["edge_index"], values["edge_attr"]
            b0, b1 = int(offsets[1][first]), int(offsets[1][last + 1])
            a0, a1 = int(offsets[0][first]), int(offsets[0][last + 1])
            if x.shape != (a1 - a0, 9) or edge.shape != (b1 - b0, 2) or feature.shape != (b1 - b0, 3):
                raise ValueError(f"Missing OGB atom9 or directed bond3 features in {path}")
            code = 1 + 12 * feature[:, 0] + 2 * feature[:, 1] + feature[:, 2]
            target = values["y"].reshape(-1)
            if not torch.isfinite(target).all():
                raise ValueError(f"Nonfinite target in {path}")
            self.atom[a0:a1].copy_(x)
            self.arc[b0:b1].copy_(torch.cat((edge, code[:, None]), dim=1))
            self.y[first:last + 1].copy_(target)
            del values, ptr, x, edge, feature, code, target, shard

        for width in np.unique(self.widths):
            positions = np.flatnonzero(self.widths == width)
            for start in range(0, len(positions), 8192):
                ids = torch.as_tensor(positions[start:start + 8192], device=device)
                bond = self.bonds(ids, int(width))
                dist = shortest_paths(bond)
                index, valid = self.distance_indices(ids, int(width))
                self.distance[index[valid].long()] = dist[valid]

        self.nbytes = sum(t.numel() * t.element_size() for t in (
            self.node_ptr, self.edge_ptr, self.dist_ptr, self.atom, self.arc, self.distance,
            self.y, self.edge_slots, self.node_slots,
        ))

    def bonds(self, ids, width):
        first = self.edge_ptr[ids, None]
        index = first + self.edge_slots
        valid = index < self.edge_ptr[ids + 1, None]
        dense = torch.zeros((ids.numel(), width * width + 1), device=self.device, dtype=torch.uint8)
        if self.edge_slots.numel():
            u, v, code = self.arc[torch.where(valid, index, 0)].unbind(-1)
            location = torch.where(valid, u.to(torch.int32) * width + v, width * width)
            dense.scatter_(1, location.long(), torch.where(valid, code, 0))
        return dense[:, :-1].reshape(-1, width, width)

    def distance_indices(self, ids, width):
        counts = (self.node_ptr[ids + 1] - self.node_ptr[ids])[:, None, None]
        row, col = self.node_slots[:width, None], self.node_slots[None, :width]
        return self.dist_ptr[ids, None, None] + row * counts + col, (row < counts) & (col < counts)

    def batch(self, ids, width):
        first = self.node_ptr[ids, None]
        index = first + self.node_slots[:width]
        valid = index < self.node_ptr[ids + 1, None]
        atom = self.atom[torch.where(valid, index, 0)]
        bond = self.bonds(ids, width)
        index, pair_valid = self.distance_indices(ids, width)
        distance = self.distance[torch.where(pair_valid, index, 0)]
        return atom, bond, distance, valid, self.y[ids]

    def plan(self, batch_size, seed):
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.widths))
        rows = len(order) // batch_size * batch_size
        # Drop a uniform random suffix before grouping, and carry bucket
        # remainders into the next bucket. Each optimizer step has 512 rows.
        order = order[:rows]
        order = order[np.argsort(self.widths[order], kind="stable")].reshape(-1, batch_size)
        sizes = self.widths[order[:, -1]]
        steps = rng.permutation(len(order))
        return torch.as_tensor(order[steps], device=self.device), sizes[steps]


def learning_rate(step, steps_per_pass, cfg):
    warmup = steps_per_pass * cfg["warmup_passes"]
    base, floor = cfg["learning_rate"], cfg["minimum_lr"]
    if step < warmup:
        return base * (step + 1) / warmup
    last_step = steps_per_pass * cfg["total_passes"] - 1
    phase = (step - warmup) / max(1, last_step - warmup)
    return floor + (base - floor) * (1 + math.cos(math.pi * phase)) / 2


class Stepper:
    def __init__(self, model, store, cfg):
        self.model, self.store, self.cfg = model, store, cfg
        self.params = list(model.parameters())
        self.emas = [[p.detach().clone() for p in self.params] for _ in range(2)]
        self.optimizer = torch.optim.AdamW(
            self.params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], fused=True
        )
    def step(self, ids, width, lr):
        self.optimizer.zero_grad(set_to_none=True)
        atom, bond, distance, valid, target = self.store.batch(ids, width)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model(atom, bond, distance, valid)
        loss = F.l1_loss(pred.float(), (target - self.cfg["target_mean_eV"]) / self.cfg["target_std_eV"])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["gradient_clip"])
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        with torch.no_grad():
            for ema, key in zip(self.emas, ("ema_decay", "aux_ema_decay")):
                torch._foreach_lerp_(ema, self.params, 1 - self.cfg[key])
        return loss.detach(), norm.detach()

    def ema_dict(self, index):
        return {**{name: p.detach().cpu() for name, p in self.model.named_buffers()},
                **{name: p.cpu() for (name, _), p in zip(self.model.named_parameters(), self.emas[index])}}


def train(args):
    started = time.monotonic()
    if args.ogb_zip is not None:
        if not args.ogb_zip.is_file():
            raise FileNotFoundError(args.ogb_zip)
        sys.path.insert(0, str(args.ogb_zip))
    raw = args.config.read_bytes()
    cfg = json.loads(raw)
    cfg_sha = hashlib.sha256(raw).hexdigest()
    rows, batch = cfg["train_rows"], cfg["batch_size"]
    steps_per_pass, passes = rows // batch, cfg["total_passes"]
    if batch != 512 or (cfg["mode"], cfg["drop_path"], cfg["precision"], cfg["tf32"]) != (
        "sswl_x", 0.10, "bf16", True
    ):
        raise ValueError("Expected the SSWL-x BF16 B512 contract")
    if rows == TAIL_START and (passes, steps_per_pass * passes) != (60, 380_820):
        raise ValueError("Full-scale training must execute exactly 380,820 updates")

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    stopping = False
    signal.signal(signal.SIGTERM, stop)
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", args.cpus)))
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = cfg["tf32"]
    torch.backends.cudnn.allow_tf32 = cfg["tf32"]
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native CUDA BF16 is required")
    store = GraphStore(args.cell_cache, rows, cfg["cache_shards_sha256"], device)
    model = SSWL("dual", "x").to(device)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise RuntimeError("SSWL-x parameter count differs from the protocol")
    stepper = Stepper(model, store, cfg)

    out = args.output_root / cfg["item_id"]
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "last_checkpoint.pt"
    identity = {"config_sha256": cfg_sha, "source_commit": args.source_commit, "cache_sha256": store.digest}
    step, previous_s, pass_loss, pass_s, log = 0, 0.0, 0.0, 0.0, []
    if ckpt.exists():
        saved = read_tensors(ckpt)
        if saved["identity"] != identity:
            raise ValueError("Checkpoint source, cache or config differs from this run")
        model.load_state_dict(saved["model"], strict=True)
        stepper.optimizer.load_state_dict(saved["optimizer"])
        for key, ema in zip(("ema", "aux_ema"), stepper.emas):
            for (name, _), p in zip(model.named_parameters(), ema):
                p.copy_(saved[key][name])
        step, previous_s, pass_loss, pass_s, log = (
            saved[k] for k in ("optimizer_steps", "wall_seconds", "pass_loss", "pass_seconds", "log")
        )
        if not 0 <= step <= steps_per_pass * passes or len(log) != step // steps_per_pass:
            raise ValueError("Invalid checkpoint cursor")
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved

    reserve = min(RESERVE_S, args.wall_s / 4)
    segment_limit = min(args.wall_s, cfg["max_total_wall_s"] - previous_s)

    def elapsed():
        return time.monotonic() - started

    def summary(status):
        publish(args.output_root / "serial_summary.json", {
            "format": "molgap-ims-family-serial-summary-v1", "source_commit": args.source_commit,
            "items": {cfg["item_id"]: {
                "status": status, "completed_passes": step // steps_per_pass, "total_passes": passes,
                "optimizer_steps": step, "wall_s": previous_s + elapsed(),
                "host_rss_bytes": rss_bytes(), "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
            }},
        })

    def write_log():
        # Regenerate from the atomic checkpoint history after a crash.
        log_path = out / "train_log.jsonl"
        pending = log_path.with_suffix(".tmp")
        pending.write_text("".join(json.dumps(record) + "\n" for record in log), encoding="utf-8")
        os.replace(pending, log_path)

    def checkpoint():
        publish(ckpt, {
            "identity": identity, "optimizer_steps": step, "wall_seconds": previous_s + elapsed(),
            "pass_loss": pass_loss, "pass_seconds": pass_s, "log": log,
            "model": model.state_dict(), "optimizer": stepper.optimizer.state_dict(),
            "ema": stepper.ema_dict(0), "aux_ema": stepper.ema_dict(1),
            "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        }, tensors=True)
        write_log()

    if ckpt.exists():
        write_log()
    summary("RUNNING")
    stop_at = segment_limit - reserve
    while step < steps_per_pass * passes:
        epoch, batch_start = divmod(step, steps_per_pass)
        ids, widths = store.plan(batch, cfg["seed"] + epoch)
        loss_sum = torch.tensor(pass_loss, dtype=torch.float64, device=device)
        finite = torch.ones((), dtype=torch.bool, device=device)
        tick = time.monotonic()
        for index in range(batch_start, steps_per_pass):
            if stopping or elapsed() >= stop_at:
                break
            lr = learning_rate(step, steps_per_pass, cfg)
            loss, norm = stepper.step(ids[index], int(widths[index]), lr)
            loss_sum += loss.double()
            finite.logical_and_(loss.isfinite() & norm.isfinite())
            step += 1
            if (index + 1) % 50 == 0 and not finite.item():
                raise RuntimeError(f"Nonfinite training update before optimizer step {step}")
        if not finite.item():
            raise RuntimeError(f"Nonfinite training update before optimizer step {step}")
        pass_loss, pass_s = loss_sum.item(), pass_s + time.monotonic() - tick
        finished = step == (epoch + 1) * steps_per_pass
        if finished:
            record = {
                "epoch": epoch + 1, "step": step, "lr": lr, "pass_s": pass_s,
                "train_mae_eV": pass_loss * cfg["target_std_eV"] / steps_per_pass,
                "mol_per_s": batch * steps_per_pass / pass_s,
                "host_rss_bytes": rss_bytes(), "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            log.append(record)
            pass_loss = pass_s = 0.0
        checkpoint()
        if finished:
            print(json.dumps(record), flush=True)
        if step < steps_per_pass * passes and (stopping or elapsed() >= stop_at):
            if cfg["max_total_wall_s"] - previous_s - elapsed() <= RESERVE_S:
                summary("BUDGET_EXHAUSTED")
                return 3
            summary("PAUSED")
            return 2

    info = {
        "format": MODEL_FORMAT, "mode": cfg["mode"], "completed_passes": passes,
        "optimizer_steps": step, "train_rows": rows, "target_mean_eV": cfg["target_mean_eV"],
        "target_std_eV": cfg["target_std_eV"], **identity,
    }
    output_hashes = {}
    from molgap.v4_runtime import state_dict_sha256

    for idx, (filename, key) in enumerate((("selected_model.pt", "ema_decay"),
                                           ("selected_model_ema0.9996.pt", "aux_ema_decay"))):
        weights = stepper.ema_dict(idx)
        publish(out / filename, {**info, "model": weights, "ema_decay": cfg[key]}, tensors=True)
        output_hashes[filename] = state_dict_sha256(weights)
    publish(out / "completion_manifest.json", {
        **info, "status": "COMPLETE", "selection": "final-ema", "sample_presentations": step * batch,
        "state_dict_sha256": output_hashes,
    })
    publish(out / "run_provenance.json", {
        **info, "torch_version": str(torch.__version__), "gpu_name": torch.cuda.get_device_name(),
        "batch_size": batch, "precision": cfg["precision"], "execution": "eager", "tf32": cfg["tf32"],
        "resident_tensor_bytes": store.nbytes, "total_wall_s": previous_s + elapsed(),
        "host_memory_limit_bytes": args.memory_limit_bytes,
        "protected_roles_read": {"tail_holdout_v1": False, "official_valid": False, "test": False},
    })
    summary("COMPLETE")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cell-cache", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--memory-limit-bytes", type=int, required=True)
    parser.add_argument("--wall-s", type=float, required=True)
    parser.add_argument("--ogb-zip", type=Path)
    return train(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
