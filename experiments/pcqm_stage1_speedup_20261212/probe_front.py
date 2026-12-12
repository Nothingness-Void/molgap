"""Timing probe for the front trainer step on train shard 0: is a step launch-bound (CPU enqueue ~ wall) or GPU-bound?

  probe_front.py --fast 0|1 [--rows 25600] [--passes 3] [--deterministic] --out DIR
Runs the real Engine (fused AdamW, foreach EMA, clip) on size-sorted B=256 batches, pass order shuffled as in training.
fast=1 installs fast_cache first. Writes DIR/probe.json: per-pass seconds, CPU enqueue seconds, per-L step times, weight hashes.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import fast_cache

parser = argparse.ArgumentParser()
parser.add_argument("--fast", type=int, default=0)
parser.add_argument("--graph", type=int, default=0)
parser.add_argument("--tf32", action="store_true")
parser.add_argument("--rows", type=int, default=25600)
parser.add_argument("--passes", type=int, default=3)
parser.add_argument("--deterministic", action="store_true")
parser.add_argument("--arm", default="base")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(fast_cache.CEILING))
if args.fast:
    fast_cache.install(cache_c1_batches=False)
import light_data  # noqa: E402

import torch  # noqa: E402

import train as T  # noqa: E402  (module body only defines; main() is guarded)
from engine import Engine, load_config  # noqa: E402

if args.deterministic:
    torch.use_deterministic_algorithms(True, warn_only=True)
if args.tf32:
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True


class Task(T.Task):
    def evaluate(self):
        return {}


cohort = light_data.train_shard0(rows=args.rows)
cfg = load_config("stage1")
cfg.update(passes=args.passes, rows=args.rows, dev_rows=None, arm=args.arm, warmup=1)
torch.manual_seed(cfg["seed"])
task = Task(args.arm, [], None)
args.out.mkdir(parents=True, exist_ok=True)
eng = Engine(task, cfg, args.out / "run")
task.engine = eng
batches = cohort.batches(cfg["batch_size"], cfg["seed"])
graph_step = None
if args.graph:
    import padded
    graph_step = padded.attach(eng, batches)
timing = dict(enqueue=0.0, steps=0, losses=[], per_L={})
original_step = eng.step


def step(batch, rows, epoch, index, global_step):
    t = time.perf_counter()
    out = original_step(batch, rows, epoch, index, global_step)
    timing["enqueue"] += time.perf_counter() - t
    timing["steps"] += 1
    if len(timing["losses"]) < 8:
        timing["losses"].append(float(out[0]))  # sync, first 8 steps only (identical in both arms)
    return out


eng.step = step
eng.run(batches, passes=args.passes)
sha = lambda state: hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()  # noqa: E731
ema_after_run, model_after_run = sha(eng.ema.state_dict()), sha(eng.model.state_dict())
log = [json.loads(line) for line in (args.out / "run" / "train_log.jsonl").read_text().splitlines()]
# Second look: per-L step cost with a sync around every step, one batch per distinct L (weights keep training, cost only).
seen = {}
for cpu, rows in batches:
    seen.setdefault(cpu.execution_layout["max_nodes"], (cpu, rows))
eng.model.train()
for L, (cpu, rows) in sorted(seen.items()):
    batch = fast_cache.sys.modules["sidecar"].to_device(cpu)
    for _ in range(2):
        eng.step(batch, rows, 0, 0, 10_000)
    torch.cuda.synchronize()
    wall = enq = 0.0
    for _ in range(5):
        t0 = time.perf_counter()
        eng.step(batch, rows, 0, 0, 10_000)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        wall += time.perf_counter() - t0
        enq += t1 - t0
    timing["per_L"][L] = dict(wall_ms=wall / 5 * 1e3, enqueue_ms=enq / 5 * 1e3, atoms=int(batch.x.shape[0]))
steps_per_pass = len(batches)
result = dict(fast=args.fast, rows=args.rows, batches=steps_per_pass, deterministic=args.deterministic,
              pass_seconds=[r["train_seconds"] for r in log], enqueue_total_s=timing["enqueue"],
              steps_timed=timing["steps"], first_losses=timing["losses"], per_L=timing["per_L"],
              cache=fast_cache.STATS if args.fast else None, graph=graph_step.stats if graph_step else None, tf32=args.tf32,
              vram_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
              ema_sha=ema_after_run, model_sha=model_after_run,
              train_ce=[r.get("train_ce_molmean") for r in log])
(args.out / "probe.json").write_text(json.dumps(result, indent=1))
print(json.dumps({k: v for k, v in result.items() if k != "per_L"}))
