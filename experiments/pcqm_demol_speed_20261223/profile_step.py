"""Where one step's time goes: captured prefixes of the step (pure GPU time) against the eager step (GPU + host).

Takes one median batch of the pass. Prints one JSON line per task: milliseconds of each cumulative stage as a
replayed graph, the eager time of the same full step, and the profiler's kernel count and GPU busy time.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fastdemol  # noqa: E402,F401  (puts the reference experiment on sys.path)

from engine import LOCAL, load_config  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import bench  # noqa: E402
from eval_gates import M1_LOCAL  # noqa: E402
from sidecar import Cohort, sidecar_shards  # noqa: E402
from fastdemol import collate  # noqa: E402


def timed(function, repeats):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - started) / repeats


def captured(function, repeats):
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            function()
    torch.cuda.current_stream().wait_stream(warm)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()
    return timed(graph.replay, repeats)


def stages(step, bucket):
    task, store = step.task, step.store

    def make():
        return collate(store, bucket["rows"], bucket["caps"], dense=task.dense, pairs=task.pairs, edges=task.edges)

    def distances():
        batch = make()
        if task.dense:
            with torch.no_grad():
                task.distances(batch, bucket["noise"])

    def forward():
        task.loss(make(), bucket["noise"])

    def backward():
        step.optimizer.zero_grad(set_to_none=True)
        task.loss(make(), bucket["noise"])[0].backward()

    names = [("collate", make)]
    if task.dense:
        names.append(("+distances", distances))
    return names + [("+forward", forward), ("+backward", backward), ("+clip+adamw", lambda: step.body(bucket))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", choices=("pure", "stage2", "stage3"), default=["pure", "stage2", "stage3"])
    for name, value in LOCAL.items():
        parser.add_argument("--" + name.replace("_", "-"), default=value)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--m1", type=Path, default=M1_LOCAL)
    parser.add_argument("--m2", type=Path)
    parser.add_argument("--rows", type=int, default=25600)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    shards = sidecar_shards(args.sidecar_dir, args.train_manifest, args.dev_manifest, args.dev_dir)
    cohort = Cohort(args.fixed, shards, "train", rows=args.rows, cells=args.cells)
    labels = cohort.labels[:cohort.num_rows]
    norm = (float(labels.mean(dtype=np.float64)), float(labels.std(dtype=np.float64)))
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.tasks:
        cfg = dict(load_config("stage3" if name == "stage3" else "stage2"))
        cfg.update(seed=42, deterministic=False, rows=None, dev_rows=None)
        args.task, args.batch_size, args.steps, args.norm = name, 128 if name == "pure" else 256, 40, norm
        bench.prepare(args, cfg, cohort, with_cpu=False)
        engine, step = bench.build(args, cfg, "graph", Path(tempfile.mkdtemp(dir=args.out)), False)
        engine.model.train()
        # One bucket in the middle of the size range, so the batch is typical.
        key = sorted(args.plan, key=lambda k: args.plan[k][0]["atom"])[len(args.plan) // 2]
        step.graph = False  # build the bucket only; this script captures its own prefixes
        step.capture({key: args.plan[key]})
        bucket = step.buckets[key]
        if bucket["noise"] is not None:
            bucket["noise"].normal_()
        record = dict(kind="profile", task=name, batch=len(bucket["rows"]), caps=bucket["caps"],
                      eager_ms=timed(lambda: step.body(bucket), args.repeats))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as trace:
            step.body(bucket)
            torch.cuda.synchronize()
        events = trace.events()
        kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
        record["kernels_per_step"] = len(kernels)
        record["kernel_busy_ms"] = sum(e.time_range.elapsed_us() for e in kernels) / 1000
        totals = {}
        for event in kernels:
            short = event.name.split("<")[0][:60]
            count, micro = totals.get(short, (0, 0.0))
            totals[short] = (count + 1, micro + event.time_range.elapsed_us())
        record["top_kernels"] = {k: [c, round(us / 1000, 2)] for k, (c, us) in
                                 sorted(totals.items(), key=lambda kv: -kv[1][1])[:12]}
        step.optimizer.zero_grad(set_to_none=True)
        print(json.dumps(record), flush=True)
        record["graph_ms"] = {}
        for label, function in stages(step, bucket):
            record["graph_ms"][label] = round(captured(function, args.repeats), 2)
        print(json.dumps(record), flush=True)
        with (args.out / "profile.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        del engine, step
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
