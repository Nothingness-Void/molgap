"""Item 1 timing on the frozen, train-only DeMol-CIN DropPath 0.10 recipe."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "platforms" / "ims")]
import fastpath
from family_recipe_run import _dataset_mount
from molgap import training_reproducibility as tr
from molgap.family_training_data import load_training_data
from molgap.family_training_kernel import ContractSchedule, FamilyKernel
from molgap.family_training_loaders import FamilyLoaders
from molgap.family_training_policy import mode_policy
from molgap.family_training_runner import read_recipe
from molgap.gptrans_execution_tuning import ExecutionTuning

ARMS = ("S", "N", "G", "NG")
FIXED = Path("D:/molgap-artifacts/ims_weekend_20261120/local_fixed_root")
ORIGINAL_FILL = tr.deterministic_memory_fill_context


def write_report(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def timing_summary(runs):
    summary = {}
    for arm in ARMS:
        samples = [r for r in runs if r["arm"] == arm]
        if samples:
            summary[arm] = {
                "repeats": len(samples),
                "p50_s_per_step": statistics.median(r["p50_s_per_step"] for r in samples),
                "mean_s_per_step": statistics.median(r["mean_s_per_step"] for r in samples),
                "max_reserved_vram_mib": max(r["max_vram_mib"]["reserved"] for r in samples),
                "max_allocated_vram_mib": max(r["max_vram_mib"]["allocated"] for r in samples),
                "finite": all(r["finite"] for r in samples),
            }
    if "S" in summary:
        baseline = summary["S"]["mean_s_per_step"]
        for row in summary.values():
            row["speedup_vs_S"] = baseline / row["mean_s_per_step"]
    return summary


def summarize(path, telemetry_path, ragged_path):
    report = json.loads(path.read_text(encoding="utf-8"))
    telemetry = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8-sig").splitlines()]
    pinned_threads = len(report["isolation"]["affinity"])
    report["contention_limits"] = {
        "idle_median_system_cpu_pct": 25, "idle_peak_system_cpu_pct": 40,
        "idle_peak_gpu_pct": 20, "idle_min_free_vram_mib": 2500,
        "timed_max_external_pinned_cpu_pct_upper_bound": 20,
        "timed_max_external_gpu_engine_pct": 20, "timed_min_gpu_engine_samples": 3,
    }
    for run in report["runs"]:
        if run["status"] != "ok":
            continue
        busy = []
        for sample in telemetry:
            if run["start_unix"] <= sample["unix"] <= run["end_unix"]:
                engines = {}
                for row in sample["samples"]:
                    engine = row["engine"]
                    if not engine.startswith(f'pid_{report["pid"]}_') and re.search(r"engtype_(3d|compute|cuda)$", engine):
                        device_engine = engine.split("_", 2)[2]
                        engines[device_engine] = engines.get(device_engine, 0) + row["pct"]
                busy.append(max(engines.values(), default=0))
        run["external_gpu_engine_samples"] = len(busy)
        run["external_gpu_engine_max_pct"] = max(busy, default=None)
        cpu_capacity = pinned_threads * run["warm_steps"] * run["mean_s_per_step"]
        # Any external scheduler time on the assigned logical CPUs must fit
        # within the capacity the pinned benchmark process did not consume.
        cpu_bound = max(0, 100 * (1 - run["process_cpu_seconds"] / cpu_capacity))
        run["external_pinned_cpu_pct_upper_bound"] = cpu_bound
        run["clean"] = len(busy) >= 3 and max(busy) <= 20 and cpu_bound <= 20
    summary = timing_summary([r for r in report["runs"] if r.get("clean")])
    report["observed_timing_including_contended_runs"] = timing_summary(
        [r for r in report["runs"] if r["status"] == "ok"]
    )
    graph_failure = any(
        r["arm"] in ("G", "NG") and r["status"] in ("graph_failed", "nonfinite")
        for r in report["runs"]
    )
    if ragged_path:
        report["ragged_check"] = json.loads(ragged_path.read_text(encoding="utf-8"))
        graph_failure |= any(r["status"] == "failed" for r in report["ragged_check"])
    speed_candidates = [
        arm for arm in ARMS[1:] if summary.get(arm, {}).get("speedup_vs_S", 0) >= 1.5
        and summary[arm]["repeats"] == 2 and summary["S"]["repeats"] == 2
        and summary[arm]["max_reserved_vram_mib"] < 6 * 1024
    ]
    report["summary"] = summary
    report["gate"] = {"minimum_speedup": 1.5, "maximum_dev_mae_diff_mev": 0.5,
                      "graph_failed": graph_failure, "speed_candidates": speed_candidates,
                      "parity": "NOT_RUN"}
    if graph_failure or (all(summary.get(a, {}).get("repeats") == 2 for a in ARMS) and not speed_candidates):
        report["verdict"] = "FALLBACK_TO_DETERMINISTIC_FAST_BASELINE"
    elif speed_candidates:
        report["verdict"] = "PARITY_PENDING"
        fastest = max(speed_candidates, key=lambda arm: summary[arm]["speedup_vs_S"])
        report["gate"]["estimated_parity_train_step_seconds"] = 2343 * (
            summary["S"]["mean_s_per_step"] + 2 * summary[fastest]["mean_s_per_step"]
        )
    else:
        report["verdict"] = "TIMING_INCOMPLETE"
    report["selected_training_path"] = "FALLBACK_TO_DETERMINISTIC_FAST_BASELINE"
    write_report(path, report)
    print(json.dumps({"verdict": report["verdict"], "summary": summary, "gate": report["gate"]}, indent=2))


def gpu_sample():
    result = subprocess.check_output([
        "nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ], text=True)
    return list(map(int, result.strip().split(",")))


def quiet_samples(deadline):
    samples = []
    while time.time() < deadline:
        cpu = psutil.cpu_percent(interval=1)
        gpu, used, total = gpu_sample()
        samples.append({"cpu_pct": cpu, "gpu_pct": gpu, "vram_mib": used})
        window = samples[-5:]
        if (len(window) == 5 and statistics.median(s["cpu_pct"] for s in window) <= 25
                and max(s["cpu_pct"] for s in window) <= 40 and max(s["gpu_pct"] for s in window) <= 20
                and total - max(s["vram_mib"] for s in window) >= 2500):
            return window
    raise TimeoutError(f"No quiet CPU/GPU window; last samples: {samples[-5:]}")


def setup(arm, recipe, initial, caps):
    tr.configure_fp32_determinism(recipe.seed)
    deterministic = arm in ("S", "G")
    if not deterministic:
        torch.use_deterministic_algorithms(False)
    tr.deterministic_memory_fill_context = (
        ORIGINAL_FILL if deterministic else lambda *, enabled: contextlib.nullcontext()
    )
    kernel = FamilyKernel(recipe, initial, device="cuda")
    ContractSchedule(kernel).before_pass(0, 0)
    graph = fastpath.GraphStep(kernel, kernel.step, caps) if arm in ("G", "NG") else None
    return kernel, graph


def timed(arm, recipe, loaders, initial, caps, steps, deadline):
    kernel, graph = setup(arm, recipe, initial, caps)
    step = kernel.step if graph is None else graph
    batches = iter(loaders.train(0, 0))
    peak = {}
    start_event = torch.cuda.Event(enable_timing=True)
    events, losses, cpu_samples = [], [], []
    process = psutil.Process()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for index in range(steps):
        if time.time() >= deadline:
            raise TimeoutError(f"Benchmark deadline at {arm}, completed {index} steps")
        if index == 100:
            torch.cuda.synchronize()
            start_cpu = sum(process.cpu_times()[:2])
            psutil.cpu_percent(None)
            start = time.perf_counter()
            start_event.record()
        batch = next(batches)
        loss, _, _ = step(batch, check_finite=(index + 1) % recipe.finite_check_every == 0)
        losses.append(loss.detach())
        if index >= 100:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append(event)
            if (index + 1) % 50 == 0:
                cpu_samples.append(psutil.cpu_percent(None))
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    cpu_seconds = sum(process.cpu_times()[:2]) - start_cpu
    intervals = [a.elapsed_time(b) / 1000 for a, b in zip([start_event, *events], events)]
    peak["reserved"] = torch.cuda.max_memory_reserved() / 2**20
    peak["allocated"] = torch.cuda.max_memory_allocated() / 2**20
    finite = bool(torch.isfinite(torch.stack(losses)).all()) and all(
        bool(torch.isfinite(p).all()) for p in kernel.model.parameters()
    )
    return {
        "warm_steps": len(events), "p50_s_per_step": statistics.median(intervals),
        "mean_s_per_step": wall / len(events),
        "stream_mean_s_per_step": statistics.mean(intervals),
        "cpu_samples_pct": cpu_samples, "process_cpu_seconds": cpu_seconds,
        "max_vram_mib": peak, "finite": finite,
        **({"replays": graph.replays, "eager_fallbacks": graph.fallbacks} if graph else {}),
    }


def check_ragged(data, recipe, loaders, initial, caps, path, deadline):
    from torch_geometric.data import Batch

    decomp = [torch.diff(getattr(data.train, fastpath.PTRS[key])) for key in fastpath.LEVELS]
    rng = torch.Generator().manual_seed(12345)
    for _ in range(100):
        order = torch.randperm(len(data.train), generator=rng)[:781 * 128].view(-1, 128)
        over = torch.stack([values[order].sum(dim=1) >= caps[key]
                            for key, values in zip(fastpath.LEVELS, decomp)]).any(dim=0)
        if bool(over.any()):
            over_ids = order[over][0].tolist()
            break
    else:
        raise RuntimeError("No naturally over-cap B128 batch in the sampled orders")
    oversized = Batch.from_data_list([data.train[i] for i in over_ids])
    batches = iter(loaders.train(0, 0))
    first, second = next(batches), next(batches)
    partial = Batch.from_data_list(first.to_data_list()[:-1])
    evidence = []
    for arm in ("G", "NG"):
        if time.time() >= deadline:
            break
        row = {"arm": arm, "over_cap_counts": fastpath.real_counts(oversized)}
        try:
            kernel, graph = setup(arm, recipe, initial, caps)
            revision = kernel.training_state.raw_revision
            rows, losses = [], []
            for batch in (first, oversized, partial, second):
                loss, _, count = graph(batch, check_finite=True)
                rows.append(count)
                losses.append(float(loss))
            optimizer_steps = int(next(iter(kernel.optimizer.state.values()))["step"])
            ema_updates = kernel.training_state.raw_revision - revision
            ok = (rows == [128, 128, 127, 128] and graph.replays == graph.fallbacks == 2
                  and optimizer_steps == ema_updates == 4)
            row.update(status="ok" if ok else "failed", rows=rows, losses=losses,
                       replays=graph.replays, eager_fallbacks=graph.fallbacks,
                       optimizer_steps=optimizer_steps, ema_updates=ema_updates)
            del kernel, graph
        except RuntimeError as exc:
            row.update(status="failed", error=str(exc))
        evidence.append(row)
        write_report(path, evidence)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--deadline", type=float, help="Unix time at which GPU work must stop")
    mode.add_argument("--summarize", type=Path, metavar="GPU_TELEMETRY_JSONL")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--ragged-check", type=Path, help="Measure fallback and replay on naturally over-cap and partial batches")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output, args.summarize, args.ragged_check)
        return
    if not 100 < args.steps <= 781:
        parser.error("--steps must include at least one timed step and fit in the first pass")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(4)
    report = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "pid": os.getpid(), "isolation": fastpath.isolate(), "runs": [],
              "setup": {"precision": "FP32", "tf32": False, "batch_size": 128,
                        "drop_path": 0.10, "rings": "legacy_capped", "training_workers": 0}}
    start = time.perf_counter()
    recipe_path = HERE / "recipes" / "droppath010.recipe.json"
    _, recipe = read_recipe(recipe_path)
    report["recipe_sha256"] = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
    report["train_manifest_sha256"] = recipe.dataset.manifest_sha256
    report["train_rows"] = recipe.train_rows
    work = args.output.parent / "item1_work"
    data = load_training_data(_dataset_mount(FIXED, recipe.dataset, work), recipe.dataset)
    data = mode_policy(recipe.family, recipe.mode).attach_inputs(FIXED, None, data)
    caps, report["caps_stats"] = fastpath.compute_caps(data.train, len(data.train))
    initial = work / "initial_state_placeholder.pt"
    tr.atomic_torch_save(initial, {"unused_standalone_model_builds_from_seed": torch.zeros(1)})
    loaders = FamilyLoaders(recipe, data, ExecutionTuning(
        independent_models=1, training_workers=0, total_cpu_budget=4,
    ))
    report["data_build_s"] = time.perf_counter() - start
    if args.ragged_check:
        check_ragged(data, recipe, loaders, initial, caps, args.ragged_check, args.deadline)
        return
    write_report(args.output, report)
    print("Train-only inputs ready", flush=True)
    errors = set()
    for rep in range(2):
        for arm in ARMS:
            if arm in errors:
                continue
            run = {"arm": arm, "repeat": rep + 1}
            try:
                try:
                    run["idle_samples"] = quiet_samples(min(args.deadline, time.time() + 50))
                except TimeoutError as exc:
                    run.update(error=str(exc), status="contended")
                    report["runs"].append(run)
                    write_report(args.output, report)
                    continue
                run["start_unix"] = time.time()
                run.update(timed(arm, recipe, loaders, initial, caps, args.steps, args.deadline))
                run["status"] = "ok" if run["finite"] else "nonfinite"
            except RuntimeError as exc:
                if arm not in ("G", "NG"):
                    raise
                run.update(status="graph_failed", error=str(exc), finite=None)
                errors.add(arm)
            except TimeoutError as exc:
                run.update(status="deadline", error=str(exc))
            run["end_unix"] = time.time()
            report["runs"].append(run)
            write_report(args.output, report)
            print(json.dumps(run), flush=True)
            if run["status"] == "deadline":
                return
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
