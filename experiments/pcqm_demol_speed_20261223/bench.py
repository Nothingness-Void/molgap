"""Time and check one DeMol training step variant against the production step.

Modes: `base` is engine.Engine.step on PyG batches (the production back-end path). `eager` is the padded
GPU collation without graph capture, `graph` the captured step. Suffixes `+compile`, `+fp16`, `+m1fp16`.
`--parity` also removes every random draw (DropPath 0, M1 argmax and eval) and compares the trained
weights and losses of each mode with `base`, next to base-vs-base as the noise floor.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastdemol  # noqa: E402,F401  (puts the reference experiment on sys.path)

import engine as engine_module  # noqa: E402  (sets CUBLAS_WORKSPACE_CONFIG)
from engine import Engine, LOCAL, load_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cells import attach_batch  # noqa: E402
from demol3d import DeMol3D  # noqa: E402
from eval_gates import M1_LOCAL, load_sampler  # noqa: E402
from sidecar import Cohort, sidecar_shards, to_device  # noqa: E402
from stage2_train import Stage2Task  # noqa: E402
from stage3_train import Stage3Task  # noqa: E402
from molgap.demol_cin import DeMolCIN  # noqa: E402

from fastdemol import GraphStep, PureTask, Stage2Fast, Stage3Fast, Store  # noqa: E402
from fastengine import batch_rows, make_plan  # noqa: E402


class PureBase:
    """The pure-2D DeMol-CIN L1 step, in the task interface of engine.Engine."""

    def __init__(self, cfg, norm, model):
        self.cfg, self.norm, self.model = cfg, norm, model

    def identity(self):
        return dict(stage="pure", norm=self.norm)

    def extra_state(self):
        return {}

    def loss(self, batch, rows, step):
        mean, std = self.norm
        loss = torch.nn.functional.l1_loss(self.model(batch), (batch.y - mean) / std)
        return loss, dict(gap_l1=loss.detach())


def build(args, cfg, mode, out, parity):
    """A fresh model, engine and step function. Every mode starts from the same weights."""
    options = mode.split("+")
    torch._dynamo.reset()  # no compile cache carried over from the previous mode
    if args.task == "stage3":  # the frozen M1 is shared by all modes: drop a previous mode's compiled blocks
        for block in args.sampler.m1.backbone.blocks:
            block.core.__dict__.pop("forward", None)
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"])
    if args.task == "pure":
        model = DeMolCIN(drop_path=0.0 if parity else 0.10).cuda()
        task = PureBase(cfg, args.norm, model)
    else:
        model = DeMol3D(use_through_space=True).cuda()
        if args.m2:
            model.load_state_dict(torch.load(args.m2, map_location="cpu", weights_only=True)["model"])
        if parity:
            model.drop_path = 0.0
        if args.task == "stage2":
            task = Stage2Task(cfg, args.norm, None, arm="D3_full", model=model)
        else:
            task = Stage3Task(cfg, args.norm, None, model=model, sampler=args.sampler, arm="D3_full", stage2_sha=None)
            if parity:
                task.distances = lambda batch, step: args.sampler.distances(
                    engine_module_pure2d(batch), stochastic=False)
    engine = Engine(task, cfg, out / mode.replace("+", "_"))
    if "base" in options:
        return engine, None
    if args.task == "pure":
        fast = PureTask(model, args.norm)
    elif args.task == "stage2":
        fast = Stage2Fast(model, args.norm, cfg)
    else:
        m1 = args.sampler.m1
        fast = Stage3Fast(model, args.norm, cfg, m1, torch.float16 if "m1fp16" in options else None)
        fast.sample = not parity
    if "compile" in options:
        for block in model.blocks:
            block.forward = torch.compile(block.forward, dynamic=args.task != "pure")
    if "m1compile" in options:
        for block in m1.backbone.blocks:
            block.core.forward = torch.compile(block.core.forward, dynamic=True)
    step = GraphStep(fast, args.store, engine.optimizer, engine.params, cfg["clip"], graph="graph" in options,
                     amp=torch.float16 if "fp16" in options else None, scale=1024.0 if "fp16" in options else 1.0)
    return engine, step


def engine_module_pure2d(batch):
    from sidecar import to_device_pure2d
    return to_device_pure2d(batch)


def run(args, cfg, mode, out, steps, parity):
    """Returns the engine, the loss of every step and the timing of the steps after warm-up."""
    engine, step = build(args, cfg, mode, out, parity)
    engine.model.train()
    engine.seed_pass(0)
    for option in mode.split("+"):  # "+rng1": another DropPath stream, same batches and noise
        if option.startswith("rng"):
            torch.cuda.manual_seed(cfg["seed"] + 1000 * int(option[3:]))
    for group in engine.optimizer.param_groups:
        group["lr"] = engine.lr_at(0)
    capture_seconds = 0.0
    if step is not None:
        started = time.perf_counter()
        step.capture(args.plan)
        capture_seconds = time.perf_counter() - started
    losses, started = [], None
    for index in range(steps):
        if index == args.warmup:
            torch.cuda.synchronize()
            started = time.perf_counter()
        which = args.order[index % len(args.order)]
        decay = min(cfg["ema"], (1.0 + index) / (10.0 + index))
        if step is None:
            batch = to_device(args.cpu_batches[which])
            loss, _, _ = engine.step(batch, args.lists[which], 0, index, index)
        else:
            if args.task == "stage2":
                engine.task.generator.manual_seed(cfg["seed"] * 1_000_003 + index)
            result = step(args.keys[which], args.rows_gpu[which], getattr(engine.task, "generator", None))
            loss = result["loss"]
            with torch.no_grad():
                engine.ema.decay = decay
                engine.ema.update(engine.model)
        losses.append(loss.detach().clone())
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - started) / max(1, steps - args.warmup)
    return engine, torch.stack(losses).cpu().numpy(), dict(
        ms_per_step=1000 * seconds, capture_seconds=capture_seconds,
        peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)


def weights(engine):
    return torch.cat([p.detach().float().flatten().cpu() for p in engine.params])


def prepare(args, cfg, cohort, *, with_cpu, store=None):
    """The same `args.steps` batches of one pass for every mode: GPU row ids, buckets and (base) PyG batches."""
    sorted_by_size = args.task != "pure"
    lists = batch_rows(cohort, args.batch_size, cfg["seed"], sorted_by_size)
    if not sorted_by_size:
        lists = [rows for rows in lists if len(rows) == args.batch_size]
    order = np.random.default_rng(cfg["seed"]).permutation(len(lists))[:args.steps]
    args.lists, args.order = [lists[i] for i in order], np.arange(len(order))
    args.store = store or Store(cohort)
    args.keys, args.plan = make_plan(args.store, args.lists, sorted_by_size)
    args.rows_gpu = [torch.from_numpy(rows).cuda() for rows in args.lists]
    args.cpu_batches = None
    if with_cpu:
        args.cpu_batches = [attach_batch(cohort.make_batch(rows), [cohort.cell(int(r)) for r in rows])
                            for rows in args.lists]
    args.sampler = load_sampler(args.m1) if args.task == "stage3" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("pure", "stage2", "stage3"), required=True)
    parser.add_argument("--modes", nargs="+", default=["base", "eager", "graph"])
    for name, value in LOCAL.items():
        parser.add_argument("--" + name.replace("_", "-"), default=value)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--m1", type=Path, default=M1_LOCAL, help="Frozen M1 checkpoint (stage3)")
    parser.add_argument("--m2", type=Path, help="Starting DeMol3D weights (a Stage 2 final_ema.pt)")
    parser.add_argument("--rows", type=int, default=25600)
    parser.add_argument("--batch-size", type=int, default=None, help="default: 128 pure, 256 back end")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--vram-fraction", type=float, default=0.85)
    parser.add_argument("--out", type=Path, required=True, help="JSON lines are appended to <out>/bench.jsonl")
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    args.batch_size = args.batch_size or (128 if args.task == "pure" else 256)
    cfg = dict(load_config("stage3" if args.task == "stage3" else "stage2"))
    cfg.update(seed=42, deterministic=False, rows=args.rows, dev_rows=None)
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    cohort = Cohort(args.fixed, shards, "train", rows=args.rows, cells=args.cells)
    labels = cohort.labels[:cohort.num_rows]
    args.norm = (float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64)))
    prepare(args, cfg, cohort, with_cpu="base" in args.modes or args.parity)
    totals = [args.store.totals(rows) for rows in args.lists]
    waste = {level: round(1 - sum(t[level] for t in totals) / sum(args.plan[k][0][level] for k in args.keys), 4)
             for level in ("atom", "bond", "lg", "ring")}
    print(json.dumps(dict(prepare_seconds=round(time.perf_counter() - started, 1), buckets=len(args.plan),
                          batches=len(args.lists), store_mb=round(args.store.bytes() / 1e6, 1),
                          padding_fraction=waste, gpu=torch.cuda.get_device_name())), flush=True)

    record_path = args.out / "bench.jsonl"
    scratch = Path(tempfile.mkdtemp(dir=args.out))
    modes = list(args.modes)
    if args.parity:
        modes = ["base", "base"] + [m for m in modes if m != "base"]
    reference = None
    for number, mode in enumerate(modes):
        torch.cuda.reset_peak_memory_stats()
        record = dict(task=args.task, mode=mode, batch_size=args.batch_size, steps=args.steps,
                      rows=args.rows, parity=args.parity, torch=torch.__version__,
                      gpu=torch.cuda.get_device_name())
        try:
            engine, losses, timing = run(args, cfg, mode, scratch / str(number), args.steps, args.parity)
            record.update(timing, loss_first=float(losses[0]), loss_last=float(losses[-1]),
                          loss_mean_last50=float(np.mean(losses[-50:])))
            if args.parity:
                current = (losses, weights(engine))
                if reference is None:
                    reference = current
                else:
                    delta = (current[1] - reference[1]).abs()
                    gap = np.abs(current[0] - reference[0])
                    record.update(loss_diff_step1=float(gap[0]), loss_diff_max=float(gap.max()),
                                  loss_diff_mean=float(gap.mean()), weight_diff_rms=float(delta.square().mean().sqrt()),
                                  weight_diff_max=float(delta.max()))
            del engine
        except Exception as error:  # one failing variant must not lose the others
            record["error"] = f"{type(error).__name__}: {str(error)[:800]}"
            import traceback
            traceback.print_exc()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print(json.dumps(record), flush=True)
        with record_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    sys.exit(main())
