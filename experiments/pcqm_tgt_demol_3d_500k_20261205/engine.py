"""Shared fast trainer: size-sorted fixed batches, AdamW + warmup-cosine, FP32, EMA under no_grad,
atomic per-pass checkpoints with seed-per-pass resume, telemetry, wall-budget pause, startup preflight."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from molgap.distillation import atomic_json_write, atomic_torch_save
from molgap.family_training_recipe import ScheduleSpec
from molgap.gptrans_execution_hotpath import BoundForeachEMA, ReusedWeightView

from sidecar import DEV_START, DEV_STOP, TRAIN_ROWS, to_device

SOURCE_FILES = ("cells.py", "sidecar.py", "noise.py", "m1_models.py", "demol3d.py", "engine.py", "eval_gates.py",
                "stage2_train.py", "stage3_train.py", "kernel_stage2.py", "build_stage2_kaggle.py", "verify.py",
                "train_config.json", "costs/planned.json")


def source_sha():
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in SOURCE_FILES:
        digest.update((here / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def telemetry(path="."):
    """RSS, cgroup memory, VRAM and disk, Linux (/proc, cgroup) or Windows (psutil)."""
    out = {}
    try:
        import psutil
        out["rss_gb"] = psutil.Process().memory_info().rss / 1e9
    except ImportError:
        out["rss_gb"] = next((int(l.split()[1]) / 1e6 for l in open("/proc/self/status") if l.startswith("VmRSS")), None)
    for name, key in (("/sys/fs/cgroup/memory.current", "cgroup_gb"), ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "cgroup_gb")):
        if Path(name).is_file():
            out[key] = int(Path(name).read_text()) / 1e9
            break
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update(vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9, vram_used_gb=(total - free) / 1e9)
    out["disk_free_gb"] = shutil.disk_usage(path).free / 1e9
    return out


def preflight():
    """SDPA / speed preflight: confirms the fused attention kernels are available on this GPU."""
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                flash=torch.backends.cuda.flash_sdp_enabled(), mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled())
    q = torch.randn(8, 8, 64, 32, device="cuda")
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        F.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    info["sdpa_ms"] = (time.perf_counter() - t) * 50
    return info


class Engine:
    def __init__(self, task, cfg, out):
        self.task, self.cfg, self.out = task, cfg, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = task.model
        self.params = tuple(p for p in self.model.parameters() if p.requires_grad)
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
        self.ema = BoundForeachEMA(self.model, cfg["ema"])
        self.view = ReusedWeightView()
        self.schedule = ScheduleSpec("warmup_cosine_epoch", cfg["passes"], warmup_units=cfg["warmup"])             if cfg["warmup"] else None
        if cfg["precision"] != "fp32":  # stock backbone fails under fp16 autocast (index_add_ dtype); see verification.json
            raise ValueError("DeMol3D training requires FP32")
        self.identity = dict(cfg, source_sha256=source_sha(), task=task.identity())
        self.torch_version = torch.__version__.split("+")[0]  # logged only: a Kaggle image bump must not kill a resume
        self.last = self.out / "last_checkpoint.pt"
        self.completed = 0
        self.logs = []
        self.session_started = time.monotonic()
        if self.last.is_file():
            self.resume()

    def state(self):
        return dict(identity=self.identity, completed=self.completed, model=self.model.state_dict(),
                    ema=self.ema.state_dict(), optimizer=self.optimizer.state_dict(),
                    logs=self.logs, torch_version=self.torch_version, task=self.task.extra_state())

    def resume(self):
        saved = torch.load(self.last, map_location="cpu", weights_only=False)
        if saved["identity"] != self.identity:
            raise ValueError("Checkpoint training identity changed")
        self.model.load_state_dict(saved["model"], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.ema.load_state_dict(saved["ema"])
        self.task.load_extra_state(saved["task"])
        self.completed, self.logs = saved["completed"], saved["logs"]
        if saved.get("torch_version") != self.torch_version:
            print(f"WARNING resuming a torch {saved.get('torch_version')} checkpoint under torch {self.torch_version}", flush=True)
        del saved

    def lr_at(self, epoch):
        """Warmup + cosine (the GPTrans-T 500K schedule); without warmup the same cosine to min_lr from pass 0."""
        if self.schedule is not None:
            return self.schedule.pre_update_lr(epoch, self.cfg["lr"])
        import math
        progress = epoch / max(1, self.cfg["passes"] - 1)
        return self.cfg["min_lr"] + (self.cfg["lr"] - self.cfg["min_lr"]) * 0.5 * (1 + math.cos(math.pi * progress))

    def guard(self):
        """Local watchdog: abort before the desktop freezes (limits come from the environment; unset on Kaggle)."""
        limits = (("TGT_RSS_LIMIT_GB", "rss_gb"), ("TGT_VRAM_LIMIT_GB", "vram_used_gb"))
        if any(k in os.environ for k, _ in limits):
            now = telemetry(self.out)
            for key, field in limits:
                if key in os.environ and now.get(field, 0) > float(os.environ[key]):
                    raise MemoryError(f"Watchdog: {field}={now[field]:.2f} > {os.environ[key]}")

    def seed_pass(self, epoch):
        seed = self.cfg["seed"] * 100_003 + epoch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def step(self, batch, rows, epoch, index, global_step):
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.task.loss(batch, rows, epoch * 1_000_000 + index)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["clip"])
        self.optimizer.step()
        with torch.no_grad():
            self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))  # EMA warmup: converges to cfg decay
            self.ema.update(self.model)
        return loss.detach(), norm, metrics

    def run(self, batches, wall_seconds=0, stop=lambda: False, pause_after=None):
        """Returns True when all passes are complete, False when paused (the last pass boundary is the resume point)."""
        passes = self.cfg["passes"]
        last_pass = self.logs[-1]["pass_seconds"] if self.logs else 0.0
        for epoch in range(self.completed, passes):
            if (stop() or (pause_after is not None and self.completed >= pause_after)
                    or (wall_seconds and time.monotonic() - self.session_started + 1.05 * last_pass > wall_seconds)):
                atomic_json_write(dict(status="PAUSED", completed=self.completed, passes=passes), self.out / "PAUSED.json")
                return False
            pass_start = time.perf_counter()
            self.model.train()
            self.seed_pass(epoch)
            lr = self.lr_at(epoch)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            totals, graphs, grad_norm = {}, 0, 0.0
            order = np.random.default_rng(self.cfg["seed"] + epoch).permutation(len(batches))
            for index, b in enumerate(order):
                if stop() or (wall_seconds and time.monotonic() - self.session_started >= wall_seconds):
                    atomic_json_write(dict(status="PAUSED", completed=self.completed, passes=passes), self.out / "PAUSED.json")
                    return False
                cpu, rows = batches[b]
                batch = to_device(cpu)
                loss, norm, metrics = self.step(batch, rows, epoch, index, epoch * len(batches) + index)
                if index < 5 or index % 100 == 0:
                    self.guard()
                    if not (torch.isfinite(loss) and torch.isfinite(norm)):
                        raise RuntimeError(f"Non-finite loss/gradient at pass {epoch + 1} step {index}")
                n = len(rows)
                graphs += n
                grad_norm = norm
                for name, value in metrics.items():
                    totals[name] = totals.get(name, 0.0) + value * n
            torch.cuda.synchronize()
            train_seconds = time.perf_counter() - pass_start
            record = dict(epoch=epoch + 1, lr=lr, train_seconds=train_seconds, graphs=graphs, grad_norm=float(grad_norm),
                          **{f"train_{k}": float(v) / graphs for k, v in totals.items()})
            eval_start = time.perf_counter()
            with self.view.use(self.model, self.ema, "ema"), torch.no_grad():
                record.update(self.task.evaluate())
            record.update(eval_seconds=time.perf_counter() - eval_start, **telemetry(self.out))
            self.completed = epoch + 1
            self.logs.append(record)
            last_pass = time.perf_counter() - pass_start
            record["pass_seconds"] = last_pass
            atomic_torch_save(self.state(), self.last)
            with (self.out / "train_log.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print("TRAIN_LOG " + json.dumps(record), flush=True)
        ema = self.ema.state_dict()
        atomic_torch_save(dict(model=ema, weights="ema", passes=passes, identity=self.identity), self.out / "final_ema.pt")
        atomic_json_write(dict(status="COMPLETE", completed=passes), self.out / "completion.json")
        return True


# ---------------------------------------------------------------- shared CLI / data plumbing
HERE = Path(__file__).resolve().parent
LOCAL = dict(
    fixed="D:/molgap-artifacts/stage1b-matched-500k-20261202/fixed",  # D:/molgap-data/pcqm_fixed_500k_v1 holds only the manifest
    sidecar_dir="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121",
    train_manifest="D:/molgap-artifacts/dft_sidecar_500k_v3_20261121/manifest.json",
    dev_dir="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123",
    dev_manifest="D:/molgap-artifacts/dft_dev_sidecar_500k_550k_20261123/manifest.json")


def load_config(stage):
    base = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))
    return {**{k: v for k, v in base.items() if not k.startswith("stage")}, **base[stage]}


def add_data_args(parser):
    for key, value in LOCAL.items():
        parser.add_argument("--" + key.replace("_", "-"), default=value)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--seed", type=int, choices=(42, 43), default=None)
    parser.add_argument("--pause-after", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--rows", type=int, default=None, help="smoke: first N train molecules")
    parser.add_argument("--dev-rows", type=int, default=None)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--passes", type=int, default=None)
    parser.add_argument("--precision", choices=("fp32",), default=None)
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--deterministic", action="store_true")


def load_data(args):
    from sidecar import Cohort, sidecar_shards
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    train = Cohort(args.fixed, shards, "train", rows=args.rows, cells=args.cells)
    dev = Cohort(args.fixed, shards, "development", rows=args.dev_rows, cells=args.cells)
    labels = train.labels[:train.num_rows]
    norm = (float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64)))
    return train, dev, norm


def merge_args(cfg, args):
    cfg = dict(cfg)
    for name, limit in (("rows", TRAIN_ROWS), ("dev_rows", DEV_STOP - DEV_START)):
        count = getattr(args, name)
        if count is not None and not 1 <= count <= limit:
            raise ValueError(f"{name} must be in [1, {limit}]")
    if args.passes is not None and args.passes < 1:
        raise ValueError("passes must be positive")
    if args.wall_seconds < 0:
        raise ValueError("wall_seconds must be nonnegative")
    for key in ("passes", "precision", "seed"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg["rows"], cfg["dev_rows"] = args.rows, args.dev_rows
    cfg["deterministic"] = args.deterministic
    if cfg["warmup"] >= cfg["passes"]:  # short smoke schedules keep a cosine tail
        cfg["warmup"] = max(cfg["passes"] // 2, 1)
    return cfg


def install_stop():
    import signal
    state = {"stop": False}

    def handler(*_):
        state["stop"] = True

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
    return lambda: state["stop"]


def finish(engine, batches, args, stop):
    """Run, then exit code 0 (complete) or 2 (paused at a pass boundary)."""
    torch.use_deterministic_algorithms(args.deterministic)
    done = engine.run(batches, wall_seconds=args.wall_seconds, stop=stop, pause_after=args.pause_after)
    return 0 if done else 2
