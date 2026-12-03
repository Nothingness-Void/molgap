"""Rank #1 CPU admission, RTX 5060 smoke and pinned dual-T4 execution."""
import argparse
from copy import deepcopy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from molgap.training.core import normalized_gap_update
from molgap.training_reproducibility import atomic_json, atomic_torch_save, sha256_file
from molgap.v4_runtime import read_frozen_state_artifact

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEV_START, OWNER, PATH_ASSETS, build_bucket, prepare, resolve_mount
from model import ADDON_PARAMS, ARMS, BASE_PARAMS, BASE_SHA, CHAINS, ExperimentModel
from decision import decide


BATCH, SEED, PASSES = 256, 42, 60
WALL_LIMIT = 4.5 * 3600
GPU_QUERY = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]


def tensors(path):
    store = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {role: [{k: v.numpy() for k, v in b.items()} for b in buckets]
            for role, buckets in store.items()}


def batches(buckets, device, epoch=None):
    rng = np.random.default_rng(None if epoch is None else SEED + epoch)
    plan = []
    for i, bucket in enumerate(buckets):
        count = len(bucket["y"])
        order = np.arange(count) if epoch is None else rng.permutation(count)
        plan.extend((i, order[start:start + BATCH]) for start in range(0, count, BATCH))
    if epoch is not None:
        rng.shuffle(plan)
    for i, ids in plan:
        yield batch_of(buckets[i], ids, device)


def batch_of(bucket, ids, device):
    bond = bucket["bond"][ids]
    graph, u, v = np.nonzero(bond)
    code = bond[graph, u, v] - 1
    edges = np.stack((graph, u, v, code // 12, code // 2 % 6, code % 2))
    paths = bucket["paths"][ids]
    row, slot = np.nonzero(paths[:, :, 4])
    path_values = np.column_stack((row, paths[row, slot])).astype(np.int32)

    def upload(value):
        return torch.from_numpy(value).to(device=device)

    packed = upload(edges)
    return SimpleNamespace(atom=upload(bucket["atom"][ids]), edges=tuple(packed[:3]),
        edge_attr=packed[3:].T, layout=tuple(upload(bucket[k][ids]) for k in ("valid", "degree", "distance")),
        paths=upload(path_values).long(), y=upload(bucket["y"][ids]), rows=bucket["rows"][ids])


def score_cpu(cache, output, initial_state):
    store = tensors(cache)
    rng = np.random.default_rng(SEED)
    models = {arm: ExperimentModel(arm, initial_state).eval() for arm in ARMS}
    counts = {arm: sum(p.numel() for p in model.parameters() if p.requires_grad)
              for arm, model in models.items()}
    if counts != {arm: BASE_PARAMS + (ADDON_PARAMS if arm != "B0_backbone" else 0) for arm in ARMS}:
        raise ValueError(f"Unexpected trainable parameter counts: {counts}")

    examples, unique = [], set()
    for bucket in reversed(store["development"]):
        for i in rng.permutation(np.flatnonzero(bucket["cells"] >= 0)):
            atom = bucket["atom"][i, bucket["valid"][i]]
            family = tuple(np.bincount(atom[:, 0], minlength=119)) + (int(atom[:, 4].sum()),)
            if family in unique or len(examples) >= 64:
                continue
            unique.add(family)
            examples.append((bucket, i))
    errors = {arm: dict(reversal=0., relabeling=0., prediction_relabeling=0.)
              for arm in ARMS if arm != "B0_backbone"}
    varying = []
    with torch.inference_mode():
        for bucket, i in examples:
            ids = np.array([i])
            batch = batch_of(bucket, ids, "cpu")
            n = int(bucket["valid"][i].sum())
            bond = bucket["bond"][i]
            # Independent DFS counts all unordered-endpoint simple paths, including repeated endpoint pairs.
            expected = []
            def walk(path):
                if len(path) > 1 and path[0] < path[-1]:
                    expected.append((path[0], path[-1], len(path) - 1))
                if len(path) < 4:
                    for neighbor in np.flatnonzero(bond[path[-1]]):
                        if neighbor not in path:
                            walk([*path, neighbor])
            for atom in range(n):
                walk([atom])
            if sorted(expected) != sorted(map(tuple, batch.paths[:, [1, 2, 5]].tolist())):
                raise ValueError(f"Path enumeration differs from DFS at row {batch.rows[0]}")
            permutation = np.r_[rng.permutation(n), np.arange(n, len(bond))]
            permuted = build_bucket(bucket["atom"][ids][:, permutation],
                bond[None][:, permutation][:, :, permutation], bucket["valid"][ids],
                bucket["y"][ids], bucket["rows"][ids])
            perm_batch = batch_of(permuted, np.array([0]), "cpu")
            pools = {}
            for arm in errors:
                model = models[arm]
                captured = []
                handle = model.backbone.blocks[-1].register_forward_hook(
                    lambda mod, args, out: captured.append(out[0][:, 1:]))
                first, second = model(batch), model(perm_batch)
                handle.remove()
                pool = model.path_readout.pool
                value = pool(captured[0], batch.paths)
                reverse = pool(captured[0], batch.paths[:, [0, 2, 1, 4, 3, 5]].flip(0))
                relabel = pool(captured[0][:, permutation], perm_batch.paths)
                for name, diff in (("reversal", value - reverse), ("relabeling", value - relabel),
                                   ("prediction_relabeling", first - second)):
                    errors[arm][name] = max(errors[arm][name], float(diff.abs().max()))
                pools[arm] = value
            if all(float((a - b).abs().max()) > 1e-6 for i, a in enumerate(pools.values())
                   for b in list(pools.values())[i + 1:]):
                varying.append(int(batch.rows[0]))

    result = dict(cache_sha256=sha256_file(cache), parameters=counts,
        added_parameters={arm: count - BASE_PARAMS for arm, count in counts.items()}, invariance=errors,
        nonaromatic_families=len(examples), varying_nonaromatic_families=len(varying),
        varying_family_representative_rows=varying, backbone_init_sha256=models["B0_backbone"].init_sha)
    result["passed"] = (len(varying) >= 30 and all(max(e.values()) < 1e-6 for e in errors.values()))
    atomic_json(output / "cpu_prechecks.json", result)
    print(json.dumps(result), flush=True)
    if not result["passed"]:
        raise RuntimeError("CPU pre-check gate failed")


class EMA:
    def __init__(self, model):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.targets = list(self.model.parameters())
        self.sources = list(model.parameters())

    @torch.no_grad()
    def update(self, model):
        torch._foreach_lerp_(self.targets, self.sources, 0.001)


@torch.inference_mode()
def evaluate(model, dev, mean, std):
    count = sum(len(b["y"]) for b in dev)
    predictions, targets = np.empty(count, np.float32), np.empty(count, np.float32)
    cells = np.empty(count, np.int8)
    for b in dev:
        cells[b["rows"] - DEV_START] = b["cells"]
    for batch in batches(dev, "cuda"):
        idx = batch.rows - DEV_START
        predictions[idx] = (model(batch) * std + mean).cpu().numpy()
        targets[idx] = batch.y.cpu().numpy()
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite EMA predictions")
    return dict(prediction=predictions, target=targets, cells=cells,
                rows=np.arange(DEV_START, DEV_START + count))


def lr_at(epoch):
    if epoch < 4:
        return 0.001 * (epoch + 1) / 4
    return 1e-6 + 0.5 * (0.001 - 1e-6) * (1 + math.cos(math.pi * (epoch - 4) / 55))


def train(arm, store, output, smoke, deadline, initial_state):
    folder = output / arm
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    train_buckets, dev = store["train"], store["development"]
    y = np.concatenate([b["y"] for b in train_buckets]).astype(np.float64)
    mean, std = float(y.mean()), float(y.std(ddof=1))
    total_steps = sum(math.ceil(len(b["y"]) / BATCH) for b in train_buckets)
    passes = 2 if smoke else PASSES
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
        for step, batch in enumerate(batches(train_buckets, "cuda", epoch), 1):
            loss = normalized_gap_update(model, optimizer, batch, mean, std, forward=ExperimentModel.forward,
                clip_norm=1.0, check_finite=smoke or step % 50 == 1, cast_target_float=False, ema=ema)
            loss_sum += loss * len(batch.y)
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
    result = evaluate(ema.model, dev, mean, std)
    np.savez(folder / "ema_predictions.npz", **result)
    summary = dict(arm=arm, completed_passes=passes, smoke=smoke, train_rows=len(y),
        development_rows=len(result["rows"]), target_mean_eV=mean, target_std_eV=std,
        backbone_init_sha256=model.init_sha, device=torch.cuda.get_device_name(),
        finite_gradients_all_updates=smoke, dev_mae_eV=float(np.abs(result["prediction"] - result["target"]).mean()),
        peak_reserved_GB=torch.cuda.max_memory_reserved() / 1e9, dev_seconds=time.perf_counter() - began,
        train_mae_eV=[r["train_mae_eV"] for r in trace], train_seconds=[r["train_seconds"] for r in trace])
    atomic_json(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def launch(args, smoke):
    names = [line.strip() for line in subprocess.check_output(GPU_QUERY, text=True).splitlines()]
    if smoke:
        if len(names) != 1 or "RTX 5060" not in names[0]:
            raise RuntimeError(f"Local smoke requires the RTX 5060, observed {names}")
        with (args.output / "cpu_prechecks.json").open(encoding="utf-8") as file:
            admission = json.load(file)
        if not admission["passed"] or admission["cache_sha256"] != sha256_file(args.cache):
            raise RuntimeError("Smoke requires the passing CPU gate for these data")
    elif names != ["Tesla T4", "Tesla T4"]:
        raise RuntimeError(f"Expected ['Tesla T4', 'Tesla T4'], observed {names}")
    print(f"GPU allocation: {names}", flush=True)
    start = time.time()
    if not smoke:
        asset_root = resolve_mount(PATH_ASSETS, "paths.bin")
        pins = json.loads(args.pinned_assets.read_text(encoding="utf-8"))
        for name, expected in pins.items():
            if sha256_file(asset_root / name) != expected:
                raise ValueError(f"Pinned path asset differs: {name}")
        print(f"Verified mount {OWNER}/{PATH_ASSETS} version=1 path={asset_root}", flush=True)
        args.initialization = asset_root / "gptrans.pt"
        with np.load(asset_root / "paths.bin") as cached_paths:
            prep_seconds = prepare(args.cache, None, cached_paths)
        atomic_json(args.output / "allocation.json", dict(names=names, worker_chains=CHAINS,
            preprocessing_seconds=prep_seconds, started_unix=start))

    workers = []
    destination = args.output / "smoke" if smoke else args.output
    try:
        for gpu, chain in enumerate(CHAINS):
            env = os.environ | dict(CUDA_VISIBLE_DEVICES="0" if smoke else str(gpu),
                OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONHASHSEED=str(SEED))
            command = [sys.executable, "-u", __file__, "worker", "--cache", str(args.cache),
                       "--output", str(destination), "--chain", str(gpu),
                       "--initialization", str(args.initialization),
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
        # FP32 throughput ratio estimate, rounded conservatively relative to the nominal GPUs.
        t4_factor = 2.40
        wall_hours = t4_factor * max(sum(60 * max(records[arm]["train_seconds"]) +
            records[arm]["dev_seconds"] for arm in chain) for chain in CHAINS) / 3600
        passed = (len({r["backbone_init_sha256"] for r in records.values()}) == 1
                  and all(r["finite_gradients_all_updates"] and r["peak_reserved_GB"] < 7.0
                          and r["train_mae_eV"][1] < r["train_mae_eV"][0] for r in records.values())
                  and wall_hours <= 4.5)
        report = dict(passed=passed, arms=records, estimated_T4_to_RTX5060_FP32_factor=t4_factor,
                      projected_T4x2_wall_hours=wall_hours,
                      peak_reserved_GB=max(r["peak_reserved_GB"] for r in records.values()))
        atomic_json(destination / "proof.json", report)
        print(json.dumps(report), flush=True)
        if not passed:
            raise RuntimeError("RTX 5060 smoke gate failed")
    else:
        decide(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "smoke", "kaggle", "worker"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/rank1-topology.pt"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/experiment"))
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--pinned-assets", type=Path)
    parser.add_argument("--chain", type=int, choices=(0, 1))
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode != "kaggle" and args.initialization is None:
        parser.error("--initialization is required for local checks and workers")
    if args.mode in ("cpu", "worker"):
        state, _ = read_frozen_state_artifact(args.initialization, expected_state_sha256=BASE_SHA)
    if args.mode == "cpu":
        score_cpu(args.cache, args.output, state)
    elif args.mode == "worker":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Worker requires exactly one visible CUDA device")
        store = tensors(args.cache)
        for arm in CHAINS[args.chain]:
            train(arm, store, args.output, args.local_smoke, args.deadline, state)
    else:
        launch(args, smoke=args.mode == "smoke")


if __name__ == "__main__":
    main()
