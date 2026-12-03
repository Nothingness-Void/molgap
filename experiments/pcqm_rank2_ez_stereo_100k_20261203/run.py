"""Rank #2 CPU admission, RTX 5060 smoke and pinned dual-T4 execution."""
import argparse
from copy import deepcopy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from molgap.training.core import normalized_gap_update
from molgap.training_reproducibility import atomic_json, atomic_torch_save, sha256_file
from molgap.v4_runtime import read_frozen_state_artifact

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DATASETS, DEV_START, EZ_ASSETS, batch_of, prepare, resolve_mount, tensors
from cpu import score_cpu
from model import ARMS, BASE_SHA, CHAINS, ExperimentModel
from decision import decide


BATCH, SEED, PASSES = 256, 42, 60
WALL_LIMIT = 4.5 * 3600
GPU_QUERY = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]


def batches(buckets, device, arm, epoch=None):
    plan = []
    rng = np.random.default_rng(SEED + epoch) if epoch is not None else None
    for i, bucket in enumerate(buckets):
        count = len(bucket["y"])
        order = np.arange(count) if rng is None else rng.permutation(count)
        plan.extend((i, order[start:start + BATCH]) for start in range(0, count, BATCH))
    if rng is not None:
        rng.shuffle(plan)
    for i, ids in plan:
        yield batch_of(buckets[i], ids, device, arm)


class EMA:
    def __init__(self, model):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.targets = list(self.model.parameters())
        self.sources = list(model.parameters())

    @torch.no_grad()
    def update(self, model):
        torch._foreach_lerp_(self.targets, self.sources, 0.001)


@torch.inference_mode()
def evaluate(model, dev, mean, std, arm):
    count = sum(len(b["y"]) for b in dev)
    predictions, targets = np.empty(count, np.float32), np.empty(count, np.float32)
    for batch in batches(dev, "cuda", arm):
        idx = batch.rows - DEV_START
        predictions[idx] = (model(batch) * std + mean).cpu().numpy()
        targets[idx] = batch.y.cpu().numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite EMA predictions")
    return dict(prediction=predictions, target=targets,
                rows=np.arange(DEV_START, DEV_START + count))


def lr_at(epoch):
    if epoch < 4:
        return 0.001 * (epoch + 1) / 4
    return 1e-6 + 0.5 * (0.001 - 1e-6) * (1 + math.cos(math.pi * (epoch - 4) / 55))


def train(arm, store, output, smoke, deadline, initial_state, init_info):
    folder = output / arm
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    train_buckets, dev = store["train"], store["development"]
    y = np.concatenate([b["y"] for b in train_buckets]).astype(np.float64)
    mean, std = float(y.mean()), float(y.std(ddof=1))
    total_steps = sum(math.ceil(len(b["y"]) / BATCH) for b in train_buckets)
    passes = 2 if smoke else PASSES
    arm_began = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = ExperimentModel(arm, initial_state).to(device="cuda", memory_format=torch.channels_last)
    ema = EMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05, fused=True)
    trace = []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if (state["arm"], state["passes"], state["seed"], state["init_sha256"]) != (
                arm, passes, SEED, model.init_sha):
            raise ValueError(f"Mismatched resume checkpoint {checkpoint}")
        model.load_state_dict(state["model"], strict=True)
        ema.model.load_state_dict(state["ema"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        trace = state["trace"]
        del state
    for epoch in range(len(trace), passes):
        if time.time() >= deadline:
            raise TimeoutError(f"Wall limit reached before {arm} pass {epoch + 1}")
        # Reseed at the pass boundary so checkpoint resume preserves dropout and sample order.
        torch.manual_seed(SEED + epoch)
        optimizer.param_groups[0]["lr"] = lr_at(epoch)
        print(f"GPU worker {os.environ['CUDA_VISIBLE_DEVICES']} {arm} pass {epoch + 1}/{passes} started",
              flush=True)
        loss_sum = torch.zeros((), device="cuda")
        began = time.perf_counter()
        for step, batch in enumerate(batches(train_buckets, "cuda", arm, epoch), 1):
            loss = normalized_gap_update(model, optimizer, batch, mean, std, forward=ExperimentModel.forward,
                clip_norm=1.0, check_finite=smoke or step % 50 == 1, cast_target_float=False, ema=ema)
            loss_sum += loss.detach() * len(batch.y)
            if epoch == 0 and step in (1, 10, 50, 100):
                print(f"GPU worker {os.environ['CUDA_VISIBLE_DEVICES']} {arm} pass 1 "
                      f"update {step}/{total_steps} loss={float(loss):.6f}", flush=True)
        loss_eV = float(loss_sum) * std / len(y)
        if not math.isfinite(loss_eV):
            raise FloatingPointError(f"{arm} reached non-finite training MAE")
        row = dict(pass_index=epoch + 1, train_mae_eV=loss_eV, updates=total_steps,
                   train_seconds=time.perf_counter() - began, learning_rate=lr_at(epoch))
        trace.append(row)
        atomic_torch_save(checkpoint, dict(arm=arm, passes=passes, seed=SEED, init_sha256=model.init_sha,
            trace=trace, model=model.state_dict(), ema=ema.model.state_dict(), optimizer=optimizer.state_dict()))
        atomic_json(folder / "trace.json", trace)
        print(f"TRAIN_LOG {arm} {json.dumps(row)}", flush=True)
    began = time.perf_counter()
    result = evaluate(ema.model, dev, mean, std, arm)
    dev_seconds = time.perf_counter() - began
    np.savez(folder / "ema_predictions.npz", **result)
    summary = dict(arm=arm, completed_passes=passes, smoke=smoke, train_rows=len(y),
        development_rows=len(result["rows"]), target_mean_eV=mean, target_std_eV=std,
        backbone_init_sha256=model.init_sha, initialization_file_sha256=init_info["file_sha256"],
        device=torch.cuda.get_device_name(), updates=total_steps * passes,
        finite_gradients_all_updates=smoke, dev_mae_eV=float(np.abs(result["prediction"] - result["target"]).mean()),
        peak_reserved_GB=torch.cuda.max_memory_reserved() / 1e9,
        peak_allocated_GB=torch.cuda.max_memory_allocated() / 1e9, dev_seconds=dev_seconds,
        arm_wall_seconds=time.perf_counter() - arm_began,
        train_mae_eV=[r["train_mae_eV"] for r in trace], train_seconds=[r["train_seconds"] for r in trace])
    atomic_json(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def smoke_training_passed(records):
    return (set(records) == set(ARMS)
            and {r["backbone_init_sha256"] for r in records.values()} == {BASE_SHA}
            and len({r["initialization_file_sha256"] for r in records.values()}) == 1
            and all(r["completed_passes"] == 2 and r["train_rows"] == 100_000
                    and r["development_rows"] == 50_000 and r["updates"] == 790
                    and r["finite_gradients_all_updates"] and r["peak_reserved_GB"] < 7.0
                    and r["train_mae_eV"][1] < r["train_mae_eV"][0] for r in records.values()))


def launch(args, smoke):
    names = [line.strip() for line in subprocess.check_output(GPU_QUERY, text=True).splitlines()]
    if smoke:
        if len(names) != 1 or "RTX 5060" not in names[0]:
            raise RuntimeError(f"Local smoke requires the RTX 5060, observed {names}")
        gpu_query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                     "--format=csv,noheader,nounits"]
        samples = []
        for _ in range(5):
            samples.append(list(map(int, subprocess.check_output(gpu_query, text=True).strip().split(","))))
            time.sleep(0.4)
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True).splitlines()
        idle = float(np.median([s[0] for s in samples])) <= 10
        atomic_json(args.output / "gpu_idle.json", dict(names=names, gpu_util_mem_mib=samples,
                                                       reported_compute_processes=processes, idle=idle))
        if not idle:
            raise RuntimeError(f"RTX 5060 busy before smoke: {samples}")
        with (args.output / "cpu_prechecks.json").open(encoding="utf-8") as file:
            admission = json.load(file)
        if (admission["passed"] is not True
                or admission["topology_sha256"] != sha256_file(args.cache)
                or admission["stereo_cache_sha256"] != sha256_file(args.assets / "ez_cache.npz")):
            raise RuntimeError("Smoke requires the passing CPU gate for these data")
    elif names != ["Tesla T4", "Tesla T4"]:
        raise RuntimeError(f"Expected ['Tesla T4', 'Tesla T4'], observed {names}")
    print(f"GPU allocation: {names}", flush=True)
    start = time.time()
    if not smoke:
        asset_root = resolve_mount(EZ_ASSETS, "ez_cache.npz")
        pins = json.loads(args.pinned_assets.read_text(encoding="utf-8"))
        for name, expected in pins.items():
            if sha256_file(asset_root / name) != expected:
                raise ValueError(f"Pinned E/Z asset differs: {name}")
        args.assets = asset_root
        roots = tuple(resolve_mount(slug, "manifest.json") for slug in DATASETS)
        prep_seconds = prepare(args.cache, args.assets / "ez_cache.npz", roots)
        atomic_json(args.output / "allocation.json", dict(names=names, worker_chains=CHAINS,
            preprocessing_seconds=prep_seconds, started_unix=start, asset_sha256=pins))

    workers = []
    destination = args.output / "smoke" if smoke else args.output
    try:
        for gpu, chain in enumerate(CHAINS):
            env = os.environ | dict(CUDA_VISIBLE_DEVICES="0" if smoke else str(gpu),
                OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONHASHSEED=str(SEED))
            command = [sys.executable, "-u", __file__, "worker", "--cache", str(args.cache),
                       "--output", str(destination), "--chain", str(gpu),
                       "--assets", str(args.assets),
                       "--deadline", str(start + (24 * 3600 if smoke else WALL_LIMIT))]
            if smoke:
                subprocess.run([*command, "--local-smoke"], env=env, check=True)
            else:
                workers.append(subprocess.Popen(command, env=env))
        while workers:
            results = [work.poll() for work in workers]
            if any(code not in (None, 0) for code in results):
                raise RuntimeError(f"Kaggle worker failure: {results}")
            if all(code == 0 for code in results):
                break
            time.sleep(2)
    finally:
        for work in workers:
            if work.poll() is None:
                work.terminate()
                work.wait()

    if smoke:
        records = {arm: json.loads((destination / arm / "summary.json").read_text()) for arm in ARMS}
        # Retained Rank 1 uses the same FP32 GPTrans and batching. Its baseline ran
        # 60.62 s on T4 and 35.05 s on RTX 5060 at pass 2.
        t4_factor = 60.623432676 / 35.0487146
        pass2 = {arm: r["train_seconds"][1] for arm, r in records.items()}
        overhead = {arm: 100 * (seconds / pass2[ARMS[0]] - 1) for arm, seconds in pass2.items()}
        wall_hours = max(sum(t4_factor * (sum(r["train_seconds"]) + (PASSES - 2) * pass2[arm]
            + r["dev_seconds"]) + (r["arm_wall_seconds"] - sum(r["train_seconds"]) - r["dev_seconds"])
            * PASSES / 2 for arm in chain for r in (records[arm],)) for chain in CHAINS) / 3600
        passed = smoke_training_passed(records) and wall_hours * 3600 <= WALL_LIMIT
        report = dict(passed=passed, arms=records, pass2_overhead_percent=overhead,
                      projected_T4x2_wall_hours=wall_hours, T4_to_RTX5060_pass2_factor=t4_factor,
                      topology_sha256=admission["topology_sha256"],
                      stereo_cache_sha256=admission["stereo_cache_sha256"])
        atomic_json(destination / "proof.json", report)
        print(json.dumps(report), flush=True)
        if not passed:
            raise RuntimeError("RTX 5060 smoke gate failed")
    else:
        decide(destination, args.assets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "smoke", "kaggle", "worker"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/rank2-topology.pt"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/experiment"))
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--pinned-assets", type=Path)
    parser.add_argument("--chain", type=int, choices=(0, 1))
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode != "kaggle" and args.assets is None:
        parser.error("--assets is required for local checks and workers")
    if args.mode in ("cpu", "worker"):
        state, init_info = read_frozen_state_artifact(args.assets / "initialization.pt", expected_state_sha256=BASE_SHA)
    if args.mode == "cpu":
        score_cpu(args.cache, args.assets, args.output, state, init_info)
    elif args.mode == "worker":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Worker requires exactly one visible CUDA device")
        store = tensors(args.cache)
        for arm in CHAINS[args.chain]:
            train(arm, store, args.output, args.local_smoke, args.deadline, state, init_info)
    else:
        launch(args, smoke=args.mode == "smoke")


if __name__ == "__main__":
    main()
