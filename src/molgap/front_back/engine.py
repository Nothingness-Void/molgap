"""Training loop of all three stages: size-sorted fixed batches, AdamW, (warmup-)cosine, FP32, EMA, atomic per-pass
checkpoints with seed-per-pass resume, and a pause at a pass boundary."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from molgap.common.io import atomic_json_write, atomic_torch_save
from molgap.common.spec import ScheduleSpec
from molgap.gptrans_execution_hotpath import BoundForeachEMA, ReusedWeightView

from .data import to_device

SOURCE_FILES = ("data.py", "model.py", "fast.py", "engine.py", "tasks.py", "run.py")


def source_sha():
    """Hash of this package's files (LF bytes, so Windows and Linux agree); a checkpoint does not resume across it."""
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        digest.update((here / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def telemetry(path, device):
    """RSS, VRAM and free disk."""
    out = {}
    try:
        import psutil
        out["rss_gb"] = psutil.Process().memory_info().rss / 1e9
    except ImportError:
        out["rss_gb"] = next(int(l.split()[1]) / 1e6 for l in open("/proc/self/status") if l.startswith("VmRSS"))
    if device != "cpu":
        free, total = torch.cuda.mem_get_info()
        out.update(vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9, vram_used_gb=(total - free) / 1e9)
    out["disk_free_gb"] = shutil.disk_usage(path).free / 1e9
    return out


class Engine:
    """task has model, identity(), loss(batch, rows, step) -> (loss, metrics) and evaluate() -> dict on EMA weights.

    cfg: seed, lr, min_lr, weight_decay, ema, clip, passes and warmup (0 = cosine from pass 0).
    """

    def __init__(self, task, cfg, out, device="cuda"):
        self.task, self.cfg, self.out, self.device = task, cfg, Path(out), device
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = task.model
        self.params = tuple(p for p in self.model.parameters() if p.requires_grad)
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                           fused=device != "cpu")
        self.ema = BoundForeachEMA(self.model, cfg["ema"])
        self.view = ReusedWeightView()
        self.use_fp16 = cfg.get("precision", "fp32") == "fp16" and device != "cpu"
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024.0) if self.use_fp16 else None
        self.schedule = ScheduleSpec("warmup_cosine_epoch", cfg["passes"], cfg["min_lr"], cfg["warmup"]) \
            if cfg["warmup"] and cfg.get("lr_schedule", "cosine") == "cosine" else None
        self.identity = dict(cfg, source_sha256=source_sha(), task=task.identity())
        self.last = self.out / "last_checkpoint.pt"
        self.completed, self.logs = 0, []
        if self.last.is_file():
            self.resume()

    def resume(self):
        saved = torch.load(self.last, map_location="cpu", weights_only=False)
        if saved["identity"] != self.identity:
            raise ValueError("Checkpoint training identity changed")
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.ema.load_state_dict(saved["ema"])
        if self.scaler is not None and "scaler" in saved:
            self.scaler.load_state_dict(saved["scaler"])
        self.completed, self.logs = saved["completed"], saved["logs"]
        if saved["torch_version"] != torch.__version__.split("+")[0]:  # a remote image bump must not kill a resume
            print(f"WARNING resuming a torch {saved['torch_version']} checkpoint under {torch.__version__}", flush=True)

    def lr_at(self, epoch):
        if self.cfg.get("lr_schedule", "cosine") == "linear":
            warm, passes = self.cfg["warmup"], max(1, self.cfg["passes"])
            if warm and epoch < warm:
                return self.cfg["lr"] * (epoch + 1) / warm
            progress = (epoch - warm) / max(1, passes - warm)
            return self.cfg["min_lr"] + (self.cfg["lr"] - self.cfg["min_lr"]) * max(0.0, 1.0 - progress)
        if self.schedule is not None:
            return self.schedule.pre_update_lr(epoch, self.cfg["lr"])
        progress = epoch / max(1, self.cfg["passes"] - 1)
        return self.cfg["min_lr"] + (self.cfg["lr"] - self.cfg["min_lr"]) * 0.5 * (1 + np.cos(np.pi * progress))

    def guard(self):
        """Local watchdog: abort before the desktop freezes (limits come from the environment)."""
        limits = (("TGT_RSS_LIMIT_GB", "rss_gb"), ("TGT_VRAM_LIMIT_GB", "vram_used_gb"))
        if any(k in os.environ for k, _ in limits):
            now = telemetry(self.out, self.device)
            for key, field in limits:
                if key in os.environ and now.get(field, 0) > float(os.environ[key]):
                    raise MemoryError(f"Watchdog: {field}={now[field]:.2f} > {os.environ[key]}")

    def step(self, batch, rows, epoch, index, global_step, batches=None):
        self.optimizer.zero_grad(set_to_none=True)
        thresh = int(self.cfg.get("micro_width_threshold", 0))
        if thresh and batches is not None and batch.execution_layout["max_nodes"] >= thresh and len(rows) >= 2:
            mid = len(rows) // 2
            parts = [(to_device(batches._build(r), self.device), r) for r in (rows[:mid], rows[mid:])]
            counts = [max(float(b.valid_mol.sum()), 0.0) for b, _ in parts]
            total_v = sum(counts) or float(len(rows))
            ws = [c / total_v for c in counts]
        else:
            parts, ws = [(batch, rows)], [1.0]
        total_loss, metrics = None, {}
        for k, ((part_b, part_r), w) in enumerate(zip(parts, ws)):
            loss, m = self.task.loss(part_b, part_r, epoch * 1_000_000 + index * 2 + k if len(parts) > 1 else epoch * 1_000_000 + index)
            scaled = loss * w
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            total_loss = scaled.detach() if total_loss is None else total_loss + scaled.detach()
            for mk, mv in m.items():
                metrics[mk] = metrics.get(mk, 0.0) + mv * w
        skipped = 0
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
            before = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scale = self.scaler.get_scale()
            skipped = int(scale < before)
            if scale < 2.0 ** -10:  # from 1024: at least 20 more skipped than recovered steps, so the values themselves are bad
                raise RuntimeError(f"FP16 training is not learning: loss scale fell to {scale:g} because loss or gradients keep being NaN/inf "
                                   f"(pass {epoch + 1}, step {index}). Check the data and learning rate, or run --set precision='\"fp32\"'")
        else:
            norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
            self.optimizer.step()
        if not skipped:
            with torch.no_grad():  # EMA warmup: converges to the configured decay
                self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
                self.ema.update(self.model)
        return total_loss, norm, metrics, skipped

    def run(self, batches, wall_seconds=0, stop=lambda: False):
        """True when all passes are complete, False when paused (the last pass boundary is the resume point)."""
        passes = self.cfg["passes"]
        if not len(batches):
            raise ValueError("No training batches: the data selection is empty, nothing would be trained")
        started, last_pass = time.perf_counter(), 0.0
        print(f"PASSES {self.completed} of {passes} already done in {self.out}" + (": nothing left to train" if self.completed >= passes else ""), flush=True)
        for epoch in range(self.completed, passes):
            if stop() or (wall_seconds and time.perf_counter() - started + 1.05 * last_pass > wall_seconds):
                atomic_json_write(dict(status="PAUSED", completed=self.completed, passes=passes), self.out / "PAUSED.json")
                return False
            pass_start = time.perf_counter()
            self.model.train()
            seed = self.cfg["seed"] * 100_003 + epoch
            torch.manual_seed(seed)
            if self.device != "cpu":
                torch.cuda.manual_seed(seed)
            lr = self.lr_at(epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            totals, graphs, grad_norm, skips = {}, 0, 0.0, 0
            order = np.random.default_rng(self.cfg["seed"] + epoch).permutation(len(batches))
            lam_end = self.cfg.get("lambda_end")
            total_steps = max(1, passes * len(batches))
            for index, b in enumerate(order):
                if lam_end is not None and "lambda_denoise" in self.cfg:
                    prog = (epoch * len(batches) + index) / max(1, total_steps - 1)
                    self.task.current_lambda = self.cfg["lambda_denoise"] + (lam_end - self.cfg["lambda_denoise"]) * prog
                cpu, rows = batches[b]
                batch = to_device(cpu, self.device)
                loss, norm, metrics, sk = self.step(batch, rows, epoch, index, epoch * len(batches) + index, batches)
                skips += sk
                if index < 5 or index % 100 == 0:
                    self.guard()
                    if self.scaler is None and not (torch.isfinite(loss) and torch.isfinite(norm)):
                        raise RuntimeError(f"Non-finite loss/gradient at pass {epoch + 1} step {index}")
                graphs += len(rows)
                grad_norm = norm
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0.0) + value * len(rows)
            if self.device != "cpu":
                torch.cuda.synchronize()
            record = dict(epoch=epoch + 1, lr=lr, train_seconds=time.perf_counter() - pass_start, graphs=graphs,
                          grad_norm=float(grad_norm), **{f"train_{k}": float(v) / graphs for k, v in totals.items()})
            if self.scaler is not None:
                record["gradscaler_skips"] = skips
            with self.view.use(self.model, self.ema, "ema"), torch.no_grad():
                record.update(self.task.evaluate())
            if bad := [k for k, v in record.items() if "mae" in k and not np.isfinite(v)]:
                raise RuntimeError(f"Pass {epoch + 1} ended with non-finite {bad}; the last good checkpoint is kept")
            record.update(telemetry(self.out, self.device))
            self.completed = epoch + 1
            self.logs.append(record)
            ckpt = dict(identity=self.identity, completed=self.completed, model=self.model.state_dict(),
                        ema=self.ema.state_dict(), optimizer=self.optimizer.state_dict(), logs=self.logs,
                        torch_version=torch.__version__.split("+")[0])
            if self.scaler is not None:
                ckpt["scaler"] = self.scaler.state_dict()
            atomic_torch_save(ckpt, self.last)
            last_pass = record["pass_seconds"] = time.perf_counter() - pass_start
            with (self.out / "train_log.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print("TRAIN_LOG " + json.dumps(record), flush=True)
        atomic_torch_save(dict(model=self.ema.state_dict(), weights="ema", passes=passes, identity=self.identity),
                          self.out / "final_ema.pt")
        atomic_json_write(dict(status="COMPLETE", completed=passes), self.out / "completion.json")
        (self.out / "PAUSED.json").unlink(missing_ok=True)
        return True
