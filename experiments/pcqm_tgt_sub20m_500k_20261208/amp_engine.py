"""Resumable fp16/fp32 trainer on top of the baseline Engine: GradScaler, grad accumulation, skip-aware EMA,
best/final EMA checkpoints, atomic last checkpoint, PAUSED.json wall-budget pause. Dev evaluation is always strict FP32."""
import sub20m_models  # noqa: F401  (path bootstrap; sets CUBLAS before torch via baseline engine)

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from engine import Engine, telemetry
from molgap.distillation import atomic_json_write, atomic_torch_save
from molgap.family_training_recipe import ScheduleSpec
from molgap.gptrans_execution_hotpath import BoundForeachEMA, ReusedWeightView
from sidecar import to_device

HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("sub20m_models.py", "amp_engine.py", "train_sub20m.py", "train_config.json")
MAX_CONSECUTIVE_SKIPS = 200


def source_sha():
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        digest.update((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


class AmpEngine(Engine):
    """task contract: model, loss(batch, rows, step) -> (loss, metrics), evaluate() -> dict, identity(), extra_state(),
    load_extra_state(), select_key (dev metric whose minimum defines best_ema.pt; diagnostic only)."""

    def __init__(self, task, cfg, out):
        self.task, self.cfg, self.out = task, cfg, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if cfg["precision"] not in ("fp16", "fp32"):
            raise ValueError("precision must be fp16 or fp32")
        self.amp, self.accum = cfg["precision"] == "fp16", int(cfg.get("grad_accum", 1))
        self.model = task.model
        self.params = tuple(p for p in self.model.parameters() if p.requires_grad)
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.ema = BoundForeachEMA(self.model, cfg["ema"])
        self.view = ReusedWeightView()
        self.schedule = ScheduleSpec("warmup_cosine_epoch", cfg["passes"], warmup_units=cfg["warmup"]) if cfg["warmup"] else None
        self.identity = dict(cfg, source_sha256=source_sha(), task=task.identity())
        self.torch_version = torch.__version__.split("+")[0]
        self.last = self.out / "last_checkpoint.pt"
        self.completed, self.logs, self.updates, self.skipped = 0, [], 0, 0
        self.best = dict(value=float("inf"), epoch=0)
        if self.last.is_file():
            self.resume()

    def state(self):
        return dict(super().state(), scaler=self.scaler.state_dict(), updates=self.updates, skipped=self.skipped, best=self.best)

    def resume(self):
        saved = torch.load(self.last, map_location="cpu", weights_only=False)
        if saved["identity"] != self.identity:
            raise ValueError("Checkpoint training identity changed")
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scaler.load_state_dict(saved["scaler"])
        self.ema.load_state_dict(saved["ema"])
        self.task.load_extra_state(saved["task"])
        self.completed, self.logs = saved["completed"], saved["logs"]
        self.updates, self.skipped, self.best = saved["updates"], saved["skipped"], saved["best"]
        if saved.get("torch_version") != self.torch_version:
            print(f"WARNING resuming a torch {saved.get('torch_version')} checkpoint under torch {self.torch_version}", flush=True)

    def optimizer_step(self, group, epoch):
        """One accumulated update. Returns (grad_norm, applied). A scaler-skipped step touches neither EMA nor counters."""
        self.optimizer.zero_grad(set_to_none=True)
        totals = {}
        for index, (cpu, rows) in group:
            batch = to_device(cpu)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                loss, metrics = self.task.loss(batch, rows, epoch * 1_000_000 + int(index))
            self.scaler.scale(loss / len(group)).backward()
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value * len(rows)
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
        if not self.amp and not bool(torch.isfinite(norm)):
            raise RuntimeError("Non-finite gradient in fp32")
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        applied = not (self.amp and self.scaler.get_scale() < before)
        if applied:
            self.updates += 1
            with torch.no_grad():
                self.ema.decay = min(self.cfg["ema"], (1.0 + self.updates) / (10.0 + self.updates))
                self.ema.update(self.model)
        return norm, applied, totals

    def run(self, batches, passes=None, wall_seconds=0, stop=lambda: False):
        """True when complete; False when paused at a pass boundary (the resume point)."""
        passes = passes or self.cfg["passes"]
        started, last_pass = time.perf_counter(), 0.0
        for epoch in range(self.completed, passes):
            if stop() or (wall_seconds and time.perf_counter() - started + 1.05 * last_pass > wall_seconds):
                atomic_json_write(dict(status="PAUSED", completed=self.completed, passes=passes), self.out / "PAUSED.json")
                return False
            pass_start = time.perf_counter()
            self.model.train()
            self.seed_pass(epoch)
            lr = self.lr_at(epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            order = np.random.default_rng(self.cfg["seed"] + epoch).permutation(len(batches))
            totals, graphs, norm, skips, run_skips, steps = {}, 0, 0.0, 0, 0, 0
            for start in range(0, len(order), self.accum):
                group = [(b, batches[b]) for b in order[start:start + self.accum]]
                norm, applied, step_totals = self.optimizer_step(group, epoch)
                steps += 1
                skips, run_skips = skips + (not applied), 0 if applied else run_skips + 1
                if run_skips > MAX_CONSECUTIVE_SKIPS:
                    raise RuntimeError(f"{run_skips} consecutive scaler-skipped steps at pass {epoch + 1}: diverged")
                for name, value in step_totals.items():
                    totals[name] = totals.get(name, 0.0) + value
                graphs += sum(len(rows) for _, (_, rows) in group)
                if steps <= 5 or steps % 100 == 0:
                    self.guard()
            torch.cuda.synchronize()
            self.skipped += skips
            record = dict(epoch=epoch + 1, lr=lr, train_seconds=time.perf_counter() - pass_start, graphs=graphs,
                          grad_norm=float(norm), skipped_steps=skips, loss_scale=self.scaler.get_scale() if self.amp else None,
                          **{f"train_{k}": float(v) / graphs for k, v in totals.items()})
            eval_start = time.perf_counter()
            with self.view.use(self.model, self.ema, "ema"), torch.no_grad():  # strict FP32: no autocast here
                record.update(self.task.evaluate())
            record.update(eval_seconds=time.perf_counter() - eval_start, **telemetry(self.out))
            key = self.task.select_key
            if key in record and record[key] < self.best["value"]:
                self.best = dict(value=float(record[key]), epoch=epoch + 1, key=key)
                atomic_torch_save(dict(model=self.ema.state_dict(), weights="ema", epoch=epoch + 1, diagnostic_only=True,
                                       identity=self.identity), self.out / "best_ema.pt")
            self.completed = epoch + 1
            self.logs.append(record)
            atomic_torch_save(self.state(), self.last)
            record["pass_seconds"] = last_pass = time.perf_counter() - pass_start
            with (self.out / "train_log.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print("TRAIN_LOG " + json.dumps(record), flush=True)
        atomic_torch_save(dict(model=self.ema.state_dict(), weights="ema", passes=passes, identity=self.identity),
                          self.out / "final_ema.pt")
        atomic_json_write(dict(status="COMPLETE", completed=passes, best=self.best, skipped_steps=self.skipped),
                          self.out / "completion.json")
        (self.out / "PAUSED.json").unlink(missing_ok=True)
        return True
