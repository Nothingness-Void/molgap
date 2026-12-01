"""High-throughput VRAM-resident BF16+TF32 full-scale DeMol-CIN trainer for IMS A100."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PAUSED_EXIT = 2  # Matches v4_submit/launcher.py's train pause status.
TAIL_START = 3_250_000


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _drop_file_cache(path: Path, *, written: bool = False) -> None:
    gc.collect()
    if hasattr(os, "posix_fadvise"):
        try:
            with path.open("r+b" if written else "rb") as handle:
                if written:
                    # DONTNEED may leave dirty pages in the cache.
                    os.fsync(handle.fileno())
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # Cache eviction is advisory.


def _atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    _drop_file_cache(path, written=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _peak_rss_bytes() -> int | None:
    try:
        import resource
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss * 1024 if sys.platform.startswith("linux") else rss
    except Exception:
        return None


def _host_rss_bytes() -> dict[str, int] | None:
    if sys.platform != "linux":
        return None
    fields = {"VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"}
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    return {
        key: int(value.split()[0]) * 1024
        for key, _, value in (line.partition(":") for line in status.splitlines())
        if key in fields
    }


class GPUCellBatch:
    __slots__ = (
        "x", "atom_spse", "bond_attr", "bond_to_atom", "bond_spse",
        "lg_edge_index", "lg_center_atom", "ring_size", "ring_to_atom", "ring_to_bond",
        "batch", "bond_batch", "ring_batch", "y", "num_graphs",
    )

    def __init__(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


class VRAMCellStore:
    GROUPS = ("node_ptr", "bond_ptr", "lg_ptr", "ring_ptr", "ra_ptr", "rb_ptr")

    def __init__(self, cache_dir: Path, expected_rows: int, device: torch.device, tensor_digest_fn) -> None:
        self.device = device
        t0 = time.perf_counter()
        raw_paths = sorted(cache_dir.glob("*.pt"))
        if not raw_paths:
            raise FileNotFoundError(f"No cell cache .pt shards found in {cache_dir}")

        meta = []
        for path in raw_paths:
            st = torch.load(path, map_location="cpu", weights_only=False)
            src = st["values"]["source_idx"].reshape(-1)
            n_g = int(st["ptrs"]["node_ptr"].numel() - 1)
            if int(src.numel()) != n_g or n_g <= 0:
                raise RuntimeError(f"Shard row mismatch in {path}")
            lo, hi = int(src.min().item()), int(src.max().item())
            if hi >= TAIL_START:
                raise RuntimeError(f"Refusing shard {path}: source_idx {hi} >= tail_holdout {TAIL_START}")
            counts = {g: int(st["ptrs"][g][-1].item()) for g in self.GROUPS}
            meta.append((lo, hi, n_g, path, str(st["sha256"]), counts))
            del src, st
            _drop_file_cache(path)

        meta.sort(key=lambda item: item[0])
        cursor_src = 0
        for lo, hi, n_g, path, _, _ in meta:
            if lo != cursor_src or hi != cursor_src + n_g - 1:
                raise RuntimeError(f"Non-contiguous source_idx in {path}: [{lo}, {hi}] expected start {cursor_src}")
            cursor_src += n_g
        if cursor_src != expected_rows:
            raise RuntimeError(f"Cell cache has {cursor_src} rows, expected {expected_rows}")

        self.num_graphs = cursor_src
        self.shards_sha256 = _sha256_bytes(",".join(m[4] for m in meta).encode("utf-8"))
        totals = {g: sum(m[5][g] for m in meta) for g in self.GROUPS}

        self.ptrs_cpu = {g: torch.zeros(self.num_graphs + 1, dtype=torch.int64) for g in self.GROUPS}
        self.x = torch.empty((totals["node_ptr"], 9), dtype=torch.uint8, device=device)
        self.atom_spse = torch.empty((totals["node_ptr"], 6), dtype=torch.float32, device=device)
        self.bond_attr = torch.empty((totals["bond_ptr"], 3), dtype=torch.uint8, device=device)
        self.bond_to_atom = torch.empty((totals["bond_ptr"], 2), dtype=torch.int16, device=device)
        self.bond_spse = torch.empty((totals["bond_ptr"], 6), dtype=torch.float32, device=device)
        self.lg_edge_index = torch.empty((totals["lg_ptr"], 2), dtype=torch.int16, device=device)
        self.lg_center_atom = torch.empty((totals["lg_ptr"],), dtype=torch.int16, device=device)
        self.ring_size = torch.empty((totals["ring_ptr"],), dtype=torch.uint8, device=device)
        self.ring_to_atom = torch.empty((totals["ra_ptr"], 2), dtype=torch.int16, device=device)
        self.ring_to_bond = torch.empty((totals["rb_ptr"], 2), dtype=torch.int16, device=device)
        self.y = torch.empty((self.num_graphs,), dtype=torch.float32, device=device)

        offs = {g: 0 for g in self.GROUPS}
        row = 0
        for _, _, ng, path, expected_sha, _ in meta:
            st = torch.load(path, map_location="cpu", weights_only=False)
            if tensor_digest_fn({**st["values"], **st["ptrs"]}) != expected_sha:
                raise RuntimeError(f"Corrupt cell cache shard: {path}")
            v = st["values"]
            for g in self.GROUPS:
                loc = st["ptrs"][g]
                self.ptrs_cpu[g][row + 1 : row + ng + 1] = loc[1:] + offs[g]
            na, nb = v["x"].shape[0], v["bond_attr"].shape[0]
            nl, nr = v["lg_edge_index"].shape[0], v["ring_size"].shape[0]
            nra, nrb = v["ring_to_atom"].shape[0], v["ring_to_bond"].shape[0]
            self.x[offs["node_ptr"] : offs["node_ptr"] + na].copy_(v["x"].to(torch.uint8), non_blocking=True)
            self.atom_spse[offs["node_ptr"] : offs["node_ptr"] + na].copy_(v["atom_spse"], non_blocking=True)
            self.bond_attr[offs["bond_ptr"] : offs["bond_ptr"] + nb].copy_(v["bond_attr"].to(torch.uint8), non_blocking=True)
            self.bond_to_atom[offs["bond_ptr"] : offs["bond_ptr"] + nb].copy_(v["bond_to_atom"], non_blocking=True)
            self.bond_spse[offs["bond_ptr"] : offs["bond_ptr"] + nb].copy_(v["bond_spse"], non_blocking=True)
            self.lg_edge_index[offs["lg_ptr"] : offs["lg_ptr"] + nl].copy_(v["lg_edge_index"], non_blocking=True)
            self.lg_center_atom[offs["lg_ptr"] : offs["lg_ptr"] + nl].copy_(v["lg_center_atom"].reshape(-1), non_blocking=True)
            self.ring_size[offs["ring_ptr"] : offs["ring_ptr"] + nr].copy_(v["ring_size"].reshape(-1), non_blocking=True)
            self.ring_to_atom[offs["ra_ptr"] : offs["ra_ptr"] + nra].copy_(v["ring_to_atom"], non_blocking=True)
            self.ring_to_bond[offs["rb_ptr"] : offs["rb_ptr"] + nrb].copy_(v["ring_to_bond"], non_blocking=True)
            self.y[row : row + ng].copy_(v["y"].reshape(-1).to(torch.float32), non_blocking=True)
            offs["node_ptr"] += na
            offs["bond_ptr"] += nb
            offs["lg_ptr"] += nl
            offs["ring_ptr"] += nr
            offs["ra_ptr"] += nra
            offs["rb_ptr"] += nrb
            row += ng
            del loc, v, st
            _drop_file_cache(path)

        self.ptrs_gpu = {g: self.ptrs_cpu[g].to(device, non_blocking=True) for g in self.GROUPS}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.load_s = time.perf_counter() - t0
        vram_gb = (torch.cuda.memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
        print(f"[VRAMCellStore] Verified & loaded {len(meta)} shards ({self.num_graphs:,} graphs, {vram_gb:.2f} GB VRAM) in {self.load_s:.2f}s", flush=True)

    def _gather(self, ptr_name: str, batch_ids_cpu: torch.Tensor, batch_ids_gpu: torch.Tensor, b_arange_gpu: torch.Tensor):
        pc = self.ptrs_cpu[ptr_name]
        total = int((pc[batch_ids_cpu + 1] - pc[batch_ids_cpu]).sum().item())
        pg = self.ptrs_gpu[ptr_name]
        start = pg.index_select(0, batch_ids_gpu)
        counts = pg.index_select(0, batch_ids_gpu + 1) - start
        B = batch_ids_gpu.numel()
        out_ptr = torch.zeros(B + 1, dtype=torch.int64, device=self.device)
        torch.cumsum(counts, dim=0, out=out_ptr[1:])
        if total == 0:
            empty = torch.empty((0,), dtype=torch.int64, device=self.device)
            return empty, empty, out_ptr[:-1]
        bvec = torch.repeat_interleave(b_arange_gpu, counts, output_size=total)
        local_pos = torch.arange(total, dtype=torch.int64, device=self.device) - out_ptr[:-1].index_select(0, bvec)
        return start.index_select(0, bvec) + local_pos, bvec, out_ptr[:-1]

    def build_batch(self, batch_ids_cpu: torch.Tensor, batch_ids_gpu: torch.Tensor, b_arange_gpu: torch.Tensor) -> GPUCellBatch:
        n_idx, n_b, n_off = self._gather("node_ptr", batch_ids_cpu, batch_ids_gpu, b_arange_gpu)
        b_idx, b_b, b_off = self._gather("bond_ptr", batch_ids_cpu, batch_ids_gpu, b_arange_gpu)
        l_idx, l_b, _ = self._gather("lg_ptr", batch_ids_cpu, batch_ids_gpu, b_arange_gpu)
        r_idx, r_b, r_off = self._gather("ring_ptr", batch_ids_cpu, batch_ids_gpu, b_arange_gpu)
        ra_idx, ra_b, _ = self._gather("ra_ptr", batch_ids_cpu, batch_ids_gpu, b_arange_gpu)
        rb_idx, rb_b, _ = self._gather("rb_ptr", batch_ids_cpu, batch_ids_gpu, b_arange_gpu)

        x = self.x.index_select(0, n_idx)
        atom_spse = self.atom_spse.index_select(0, n_idx)
        bond_attr = self.bond_attr.index_select(0, b_idx)
        bond_to_atom = self.bond_to_atom.index_select(0, b_idx).to(torch.int64).t().contiguous()
        if b_idx.numel() > 0:
            bond_to_atom = bond_to_atom + n_off.index_select(0, b_b).unsqueeze(0)
        bond_spse = self.bond_spse.index_select(0, b_idx)

        lg_edge_index = self.lg_edge_index.index_select(0, l_idx).to(torch.int64).t().contiguous()
        lg_center_atom = self.lg_center_atom.index_select(0, l_idx).to(torch.int64)
        if l_idx.numel() > 0:
            lg_edge_index = lg_edge_index + b_off.index_select(0, l_b).unsqueeze(0)
            lg_center_atom = lg_center_atom + n_off.index_select(0, l_b)

        ring_size = self.ring_size.index_select(0, r_idx)
        ring_to_atom = self.ring_to_atom.index_select(0, ra_idx).to(torch.int64).t().contiguous()
        if ra_idx.numel() > 0:
            ring_to_atom[0] += n_off.index_select(0, ra_b)
            ring_to_atom[1] += r_off.index_select(0, ra_b)
        ring_to_bond = self.ring_to_bond.index_select(0, rb_idx).to(torch.int64).t().contiguous()
        if rb_idx.numel() > 0:
            ring_to_bond[0] += b_off.index_select(0, rb_b)
            ring_to_bond[1] += r_off.index_select(0, rb_b)

        return GPUCellBatch(
            x=x, atom_spse=atom_spse, bond_attr=bond_attr, bond_to_atom=bond_to_atom,
            bond_spse=bond_spse, lg_edge_index=lg_edge_index, lg_center_atom=lg_center_atom,
            ring_size=ring_size, ring_to_atom=ring_to_atom, ring_to_bond=ring_to_bond,
            batch=n_b, bond_batch=b_b, ring_batch=r_b,
            y=self.y.index_select(0, batch_ids_gpu), num_graphs=int(batch_ids_cpu.numel()),
        )


def _lr_for_step(step_zero: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step_zero < warmup_steps:
        return base_lr * float(step_zero + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step_zero - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()  # Keep the in-place EMA from retaining an autograd chain across steps.
def _update_ema(ema_params: list[torch.Tensor], live_params: list[torch.Tensor], decay: float) -> None:
    torch._foreach_lerp_(ema_params, live_params, 1.0 - decay)


def _ema_state_dict(model: torch.nn.Module, ema_params: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    state = {}
    for (name, _), tensor in zip(model.named_parameters(), ema_params):
        state[name] = tensor.detach().cpu().to(torch.float32)
    for name, buf in model.named_buffers():
        state[name] = buf.detach().cpu()
    return state


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--cell-cache", type=Path, required=True)
    p.add_argument("--source-commit", required=True)
    p.add_argument("--cpus", type=int, required=True)
    p.add_argument("--wall-s", type=float, required=True)
    p.add_argument("--memory-limit-bytes", type=int, required=True)
    p.add_argument("--ogb-zip", type=Path, default=None)
    p.add_argument("--reserve-s", type=float, default=900.0)
    p.add_argument("--resume-from", type=Path, default=None, help="Predecessor checkpoint for a new output directory")
    p.add_argument("--resume-from-sha256", type=str, default=None, help="Expected SHA-256 of the predecessor checkpoint")
    args = p.parse_args()

    start_mono = time.monotonic()
    if args.ogb_zip is not None and args.ogb_zip.exists():
        sys.path.insert(0, str(args.ogb_zip))
    src_path = str((args.code_root / "src").resolve())
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    from molgap.demol_cin import DeMolCIN, _tensor_digest
    from molgap.v4_runtime import state_dict_sha256

    cfg_bytes = args.config.read_bytes()
    cfg_sha = _sha256_bytes(cfg_bytes)
    cfg = json.loads(cfg_bytes.decode("utf-8"))

    item_id = str(cfg["item_id"])
    item_dir = args.output_root / item_id
    item_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "serial_summary.json"
    ckpt_path = item_dir / "last_checkpoint.pt"
    log_path = item_dir / "train_log.jsonl"

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg["tf32"])
        torch.backends.cudnn.allow_tf32 = bool(cfg["tf32"])
        torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)

    train_rows = int(cfg["train_rows"])
    batch_size = int(cfg["batch_size"])
    total_passes = int(cfg["total_passes"])
    warmup_passes = int(cfg["warmup_passes"])
    base_lr = float(cfg["learning_rate"])
    min_lr = float(cfg["minimum_lr"])
    weight_decay = float(cfg["weight_decay"])
    grad_clip = float(cfg["gradient_clip"])
    drop_path = float(cfg["drop_path"])
    mean_ev = float(cfg["target_mean_eV"])
    std_ev = float(cfg["target_std_eV"])
    ema_decay = float(cfg["ema_decay"])
    aux_ema_decay = float(cfg["aux_ema_decay"])
    precision = str(cfg["precision"])
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"Unsupported precision: {precision}")
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if (precision == "bf16" and device.type == "cuda") else nullcontext

    steps_per_pass = train_rows // batch_size
    total_steps = steps_per_pass * total_passes
    warmup_steps = steps_per_pass * warmup_passes

    store = VRAMCellStore(args.cell_cache, train_rows, device, _tensor_digest)

    torch.manual_seed(seed)
    model = DeMolCIN(drop_path=drop_path).to(device)
    init_sha = state_dict_sha256(model.state_dict())
    live_params = [param for param in model.parameters() if param.requires_grad]
    ema_params = [param.detach().clone() for param in live_params]
    aux_ema_params = [param.detach().clone() for param in live_params]
    optimizer = torch.optim.AdamW(
        live_params, lr=base_lr, weight_decay=weight_decay,
        betas=(0.9, 0.999), eps=1e-8, fused=(device.type == "cuda"),
    )

    completed_passes = 0
    global_step = 0
    elapsed_offset_s = 0.0
    resume_local = ckpt_path.exists()
    resume_path = ckpt_path if resume_local else args.resume_from
    if resume_path is not None:
        with resume_path.open("rb") as checkpoint:
            if not resume_local and args.resume_from_sha256 is not None:
                digest = hashlib.sha256()
                for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                    digest.update(block)
                if digest.hexdigest() != args.resume_from_sha256:
                    raise RuntimeError(f"Checkpoint SHA-256 mismatch for {resume_path}: {digest.hexdigest()}")
                checkpoint.seek(0)
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
        _drop_file_cache(resume_path)
        if saved.get("config_sha256") != cfg_sha:
            raise RuntimeError("Checkpoint config_sha256 differs from current config")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for dst, src in zip(ema_params, saved["ema_params"]):
            dst.copy_(src.to(device))
        for dst, src in zip(aux_ema_params, saved["aux_ema_params"]):
            dst.copy_(src.to(device))
        completed_passes = int(saved["completed_passes"])
        global_step = int(saved["global_step"])
        elapsed_offset_s = float(saved.get("elapsed_s", 0.0))
        if "torch_rng" in saved:
            torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda" and "cuda_rng" in saved and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
        del saved
        print(f"[Resume] Restored pass {completed_passes}/{total_passes} (step {global_step:,})", flush=True)

    def write_summary(status: str) -> None:
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _atomic_json(summary_path, {
            "format": "molgap-ims-family-serial-summary-v1",
            "source_commit": args.source_commit,
            "wall_s": args.wall_s,
            "reserve_s": args.reserve_s,
            "updated_utc": now_utc,
            "items": {
                item_id: {
                    "status": status,
                    "completed_passes": completed_passes,
                    "total_passes": total_passes,
                    "optimizer_steps": global_step,
                    "wall_s": round(elapsed_offset_s + (time.monotonic() - start_mono), 1),
                    "peak_rss_bytes": _peak_rss_bytes(),
                    "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                }
            },
        })

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    write_summary("RUNNING")

    b_arange_gpu = torch.arange(batch_size, dtype=torch.int64, device=device)
    reserve_s = min(float(args.reserve_s), float(args.wall_s) * 0.25)
    start_pass = completed_passes

    for pass_idx in range(start_pass, total_passes):
        if pass_idx > start_pass and (time.monotonic() - start_mono) >= (args.wall_s - reserve_s):
            write_summary("PAUSED")
            print(f"[WallGuard] Pausing cleanly before pass {pass_idx + 1}/{total_passes}", flush=True)
            sys.exit(PAUSED_EXIT)

        model.train()
        pass_t0 = time.perf_counter()
        gen = torch.Generator().manual_seed(seed + pass_idx)
        order_cpu = torch.randperm(train_rows, generator=gen, dtype=torch.int64)
        order_gpu = order_cpu.to(device, non_blocking=True)

        abs_err_gpu = torch.zeros((), dtype=torch.float64, device=device)
        seen_rows = 0
        last_lr = base_lr

        for b in range(steps_per_pass):
            lr = _lr_for_step(global_step, warmup_steps, total_steps, base_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            last_lr = lr

            s = b * batch_size
            e = s + batch_size
            batch = store.build_batch(order_cpu[s:e], order_gpu[s:e], b_arange_gpu)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                pred = model(batch)
            target_norm = (batch.y - mean_ev) / std_ev
            loss = F.l1_loss(pred.float(), target_norm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live_params, grad_clip)
            optimizer.step()
            _update_ema(ema_params, live_params, ema_decay)
            _update_ema(aux_ema_params, live_params, aux_ema_decay)

            global_step += 1
            abs_err_gpu = abs_err_gpu + loss.detach().to(torch.float64) * (std_ev * batch_size)
            if global_step % 50 == 0 or b == steps_per_pass - 1:
                loss_val = float(loss.detach().item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite loss {loss_val} at pass {pass_idx + 1} step {global_step}")
            seen_rows += batch_size

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pass_dt = time.perf_counter() - pass_t0
        completed_passes = pass_idx + 1
        total_elapsed = elapsed_offset_s + (time.monotonic() - start_mono)
        train_mae = float(abs_err_gpu.item()) / float(seen_rows)
        mol_s = seen_rows / max(pass_dt, 1e-6)

        rec = {
            "epoch": completed_passes,
            "step": global_step,
            "lr": last_lr,
            "elapsed_s": round(total_elapsed, 1),
            "train_mae_eV": train_mae,
            "mol_per_s": round(mol_s, 1),
            "pass_s": round(pass_dt, 1),
            "host_rss_before_checkpoint_bytes": _host_rss_bytes(),
        }

        _atomic_torch_save(ckpt_path, {
            "config_sha256": cfg_sha,
            "completed_passes": completed_passes,
            "global_step": global_step,
            "elapsed_s": total_elapsed,
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema": _ema_state_dict(model, ema_params),
            "ema_params": [t.detach().cpu() for t in ema_params],
            "aux_ema_params": [t.detach().cpu() for t in aux_ema_params],
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        rec["host_rss_after_checkpoint_bytes"] = _host_rss_bytes()
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[Pass {completed_passes:02d}/{total_passes}] step={global_step:,} lr={last_lr:.2e} train_mae={train_mae*1000:.2f} meV ({mol_s:,.0f} mol/s, {pass_dt:.1f}s)", flush=True)
        write_summary("RUNNING")

    ema_primary_sd = _ema_state_dict(model, ema_params)
    ema_aux_sd = _ema_state_dict(model, aux_ema_params)
    _atomic_torch_save(item_dir / "selected_model.pt", {
        "model": ema_primary_sd,
        "ema_decay": ema_decay,
        "completed_passes": completed_passes,
        "optimizer_steps": global_step,
        "target_mean_eV": mean_ev,
        "target_std_eV": std_ev,
        "mode": "demol_cin_droppath",
        "drop_path": drop_path,
        "config_sha256": cfg_sha,
    })
    _atomic_torch_save(item_dir / "selected_model_ema0.9996.pt", {
        "model": ema_aux_sd,
        "ema_decay": aux_ema_decay,
        "completed_passes": completed_passes,
        "optimizer_steps": global_step,
        "target_mean_eV": mean_ev,
        "target_std_eV": std_ev,
        "mode": "demol_cin_droppath",
        "drop_path": drop_path,
        "config_sha256": cfg_sha,
    })
    total_wall = elapsed_offset_s + (time.monotonic() - start_mono)
    _atomic_json(item_dir / "completion_manifest.json", {
        "status": "COMPLETE",
        "arm": "demol_cin_droppath_bf16_b512",
        "completed_passes": completed_passes,
        "optimizer_steps": global_step,
        "sample_presentations": global_step * batch_size,
        "selection": "final-ema",
        "ema_decay": ema_decay,
        "selected_model_sha256": state_dict_sha256(ema_primary_sd),
        "aux_ema_sha256": state_dict_sha256(ema_aux_sd),
    })
    _atomic_json(item_dir / "run_provenance.json", {
        "source_commit": args.source_commit,
        "config_sha256": cfg_sha,
        "initial_model_sha256": init_sha,
        "cache_shards_sha256": store.shards_sha256,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision": precision,
        "tf32": bool(cfg["tf32"]),
        "batch_size": batch_size,
        "load_s": round(store.load_s, 2),
        "total_wall_s": round(total_wall, 1),
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
    })
    write_summary("COMPLETE")
    print(f"[COMPLETE] Finished {completed_passes} passes ({global_step:,} steps) in {total_wall/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
