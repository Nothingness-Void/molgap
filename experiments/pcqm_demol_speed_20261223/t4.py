"""One T4 lane: build the 500K inputs, then time the reference and fast training steps on the same card.

`--task stage3` also trains one pass of the DeMol3D Stage 3 finetune three times from the Stage 2 weights:
reference, fast, and reference with another RNG stream (the noise floor of the same-seed comparison).
`--task pure` times single DeMol-CIN and runs one full fast pass. Appends JSON lines to <out>/bench.jsonl.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastdemol  # noqa: E402,F401  (puts the reference experiment on sys.path)

from engine import Engine, atomic_json_write, load_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bench  # noqa: E402
from cells import build_cache  # noqa: E402
from demol3d import DeMol3D  # noqa: E402
from eval_gates import M1_LOCAL, load_sampler  # noqa: E402
from sidecar import Cohort, fixed_items, sidecar_shards  # noqa: E402
from stage3_train import Stage3Task  # noqa: E402
from fastdemol import PureTask, Stage3Fast, Store  # noqa: E402
from fastengine import FastEngine, batch_rows  # noqa: E402

TIMING = dict(
    stage3=["base", "eager", "graph", "graph+compile", "graph+m1fp16", "graph+compile+m1compile",
            "graph+compile+m1compile+m1fp16",
            "graph+compile+fp16+m1compile+m1fp16"],
    stage2=["base", "eager", "graph", "graph+compile"],
    pure=["base", "eager", "graph", "eager+compile", "graph+compile", "graph+fp16", "graph+compile+fp16"])


def emit(path, record):
    print("BENCH " + json.dumps(record), flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def time_modes(args, task, cohort, store, out, deadline):
    bargs = SimpleNamespace(**vars(args))
    bargs.task = task
    bargs.batch_size = 128 if task == "pure" else 256
    bargs.m1, bargs.m2 = args.m1, args.m2 if task == "stage3" else None
    cfg = dict(load_config("stage3" if task == "stage3" else "stage2"))
    cfg.update(seed=42, deterministic=False, rows=None, dev_rows=None)
    bench.prepare(bargs, cfg, cohort, with_cpu=True, store=store)
    for number, mode in enumerate(TIMING[task]):
        record = dict(kind="timing", task=task, mode=mode, batch_size=bargs.batch_size, steps=args.steps,
                      warmup=args.warmup, buckets=len(bargs.plan), gpu=torch.cuda.get_device_name(),
                      torch=torch.__version__)
        if time.monotonic() > deadline:
            emit(out, dict(record, error="skipped: lane time budget"))
            continue
        torch.cuda.reset_peak_memory_stats()
        try:
            engine, losses, timing = bench.run(bargs, cfg, mode, out.parent / f"t_{task}_{number}", args.steps, False)
            record.update(timing, loss_first=float(losses[0]), loss_last=float(losses[-1]),
                          finite=bool(np.isfinite(losses).all()))
            del engine
        except Exception as error:  # one failing variant must not lose the others
            record["error"] = f"{type(error).__name__}: {str(error)[:600]}"
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        emit(out, record)


def stage3_pass(args, train, dev, norm, store, lists, mode, rng_offset, out):
    """One production pass (schedule of 20) from the Stage 2 weights, then the deterministic K=1 dev MAE."""
    cfg = dict(load_config("stage3"))
    cfg.update(seed=42, deterministic=False, rows=None, dev_rows=None)
    torch.manual_seed(cfg["seed"])
    model = DeMol3D(use_through_space=True).cuda()
    model.load_state_dict(torch.load(args.m2, map_location="cpu", weights_only=True)["model"])
    sampler = load_sampler(args.m1)
    task = Stage3Task(cfg, norm, dev, model=model, sampler=sampler, arm="D3_full", stage2_sha=mode)
    target = out.parent / f"pass_{mode}_{rng_offset}"
    started = time.perf_counter()
    if mode == "base":
        engine = Engine(task, cfg, target)
        batches = args.cpu_batches
    else:
        torch._dynamo.reset()
        if "compile" in mode.split("+"):
            for block in model.blocks:
                block.forward = torch.compile(block.forward, dynamic=True)
        if "m1compile" in mode.split("+"):
            for block in sampler.m1.backbone.blocks:
                block.core.forward = torch.compile(block.core.forward, dynamic=True)
        engine = FastEngine(task, cfg, target, store=store, lists=lists,
                            fast_task=Stage3Fast(model, norm, cfg, sampler.m1,
                                                 torch.float16 if "m1fp16" in mode else None))
        batches = engine.batch_list
    setup = time.perf_counter() - started
    seed_pass = engine.seed_pass
    engine.seed_pass = lambda epoch: seed_pass(epoch + 1000 * rng_offset)  # same batches, other random draws
    engine.run(batches, pause_after=1)
    log = engine.logs[-1]
    started = time.perf_counter()
    again = task.evaluate()  # raw (not EMA) weights; its time shows the cost once evaluation is compiled
    second = time.perf_counter() - started
    record = dict(kind="pass", task="stage3", eval_again_seconds=second, dev_k1_mae_meV_raw_weights=again["dev_k1_mae_meV"], mode=mode, rng_offset=rng_offset, setup_seconds=setup,
                  train_seconds=log["train_seconds"], eval_seconds=log["eval_seconds"],
                  dev_k1_mae_meV=log["dev_k1_mae_meV"], train_gap_l1=log["train_gap_l1"],
                  train_denoise_ce=log["train_denoise_ce"], steps=len(lists))
    del engine
    torch.cuda.empty_cache()
    shutil.rmtree(target, ignore_errors=True)
    return record


def pure_full_pass(args, train, norm, store, mode, out):
    """One full shuffled B128 pass of single DeMol-CIN with the captured step (collation on the GPU)."""
    from molgap.demol_cin import DeMolCIN

    cfg = dict(load_config("stage2"))
    cfg.update(seed=42, deterministic=False, rows=None, dev_rows=None, lr=4e-4, passes=60, batch_size=128)
    lists = [rows for rows in batch_rows(train, 128, 42, sorted_by_size=False) if len(rows) == 128]
    torch.manual_seed(42)
    model = DeMolCIN(drop_path=0.10).cuda()
    torch._dynamo.reset()
    if "compile" in mode:
        for block in model.blocks:
            block.forward = torch.compile(block.forward, dynamic=False)
    task = bench.PureBase(cfg, norm, model)
    task.evaluate = lambda: {}
    started = time.perf_counter()
    engine = FastEngine(task, cfg, out.parent / "pure_pass", fast_task=PureTask(model, norm), store=store,
                        lists=lists, amp=torch.float16 if "fp16" in mode else None,
                        scale=1024.0 if "fp16" in mode else 1.0)
    setup = time.perf_counter() - started
    engine.run(engine.batch_list, pause_after=1)
    log = engine.logs[-1]
    record = dict(kind="pass", task="pure", mode=mode, setup_seconds=setup, train_seconds=log["train_seconds"],
                  train_gap_l1=log["train_gap_l1"], steps=len(lists))
    del engine
    torch.cuda.empty_cache()
    shutil.rmtree(out.parent / "pure_pass", ignore_errors=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("stage3", "pure"), required=True)
    for name in ("fixed", "sidecar-dir", "train-manifest", "dev-manifest", "dev-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--cells", type=Path, default=Path("/tmp/demol_cells"))
    parser.add_argument("--m1", type=Path, default=M1_LOCAL)
    parser.add_argument("--m2", type=Path, help="Stage 2 final_ema.pt (stage3)")
    parser.add_argument("--fast-mode", default="graph+compile", help="variant trained in the stage3 pass")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=210)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rows", type=int, default=None, help="smoke: first N train molecules")
    parser.add_argument("--budget-seconds", type=float, default=5400)
    parser.add_argument("--wall-seconds", type=float, default=0, help="accepted from the pair runner; unused")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    deadline = started + args.budget_seconds
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "bench.jsonl"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    items = fixed_items(args.fixed)
    if args.rows:
        items = [i for i in items if i["role"] == "development" or i["source_idx_min"] < args.rows]
    workers = 1 if sys.platform == "win32" else 4
    emit(out, dict(kind="cells", **build_cache(args.fixed, args.cells, items, workers)))
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    train = Cohort(args.fixed, shards, "train", rows=args.rows, cells=args.cells)
    labels = train.labels[:train.num_rows]
    norm = (float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64)))
    args.norm = norm
    store = Store(train)
    emit(out, dict(kind="load", seconds=time.monotonic() - started, store_mb=store.bytes() / 1e6,
                   rows=train.num_rows, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                   cpus=os.cpu_count()))
    if args.ready_file:  # the other lane starts its build after this one
        args.ready_file.write_text("ready", encoding="utf-8")
    if args.task == "pure":
        time_modes(args, "pure", train, store, out, deadline)
        for mode in ("graph", "graph+compile", "graph+compile+fp16"):
            try:
                emit(out, pure_full_pass(args, train, norm, store, mode, out))
            except Exception as error:
                emit(out, dict(kind="pass", task="pure", mode=mode, error=f"{type(error).__name__}: {str(error)[:600]}"))
    else:
        dev_cohort = Cohort(args.fixed, shards, "development", rows=None if not args.rows else 5000,
                            cells=args.cells)
        development = dev_cohort.batches(256)
        lists = batch_rows(train, 256, 42)
        args.cpu_batches = train.batches(256, 42)
        def run_pass(mode, offset):
            try:
                emit(out, stage3_pass(args, train, development, norm, store, lists, mode, offset, out))
                return True
            except Exception as error:
                traceback.print_exc()
                emit(out, dict(kind="pass", task="stage3", mode=mode, rng_offset=offset,
                               error=f"{type(error).__name__}: {str(error)[:600]}"))
                torch.cuda.empty_cache()
                return False

        if not run_pass(args.fast_mode, 0):
            run_pass("graph", 0)
        run_pass("base", 0)
        run_pass("base", 1)
        args.cpu_batches = None
        train._batches.clear()
        time_modes(args, "stage3", train, store, out, deadline)
        time_modes(args, "stage2", train, store, out, deadline)
    atomic_json_write(dict(status="COMPLETE", seconds=time.monotonic() - started), args.out / "completion.json")


if __name__ == "__main__":
    sys.exit(main())
