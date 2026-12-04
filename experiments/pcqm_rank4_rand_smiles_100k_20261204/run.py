"""Train one arm or supervise the two Kaggle device lanes."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
import random
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import ASSET_FILES, DEV, TRAIN, SequenceData, sha256
from molgap.training_reproducibility import atomic_json, atomic_torch_save, capture_rng_state, restore_rng_state

CONFIG = json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))
ARMS = tuple(arm for lane in CONFIG["assignments"] for arm in lane)
TESLAS = ["Tesla T4", "Tesla T4"]


def verified_assets(root, pins):
    if set(pins) != set(ASSET_FILES):
        raise ValueError("Sequence asset manifest is incomplete")
    if {name: sha256(root / name) for name in ASSET_FILES} != pins:
        raise ValueError("Sequence asset differs from the pinned bytes")
    return hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()


def telemetry(torch, output):
    proc = Path("/proc/self/status")
    if proc.is_file():
        fields = dict(line.split(":", 1) for line in proc.read_text().splitlines() if ":" in line)
        rss, peak_rss = (int(fields[key].split()[0]) * 1024 for key in ("VmRSS", "VmHWM"))
        group = Path("/sys/fs/cgroup")
        if (group / "memory.current").is_file():
            cgroup = {"version": 2, **{key: (group / f"memory.{key}").read_text().strip()
                                     for key in ("current", "max")}}
        elif (group / "memory/memory.usage_in_bytes").is_file():
            cgroup = {"version": 1, "current": (group / "memory/memory.usage_in_bytes").read_text().strip(),
                      "max": (group / "memory/memory.limit_in_bytes").read_text().strip()}
        else:
            cgroup = None
    else:
        import psutil
        mem = psutil.Process().memory_info()
        rss, peak_rss, cgroup = mem.rss, mem.peak_wset, None
    vram_free, vram_total = torch.cuda.mem_get_info()
    return dict(rss_bytes=rss, peak_rss_bytes=peak_rss, cgroup=cgroup,
                vram_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                vram_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                vram_free_bytes=vram_free, vram_total_bytes=vram_total,
                disk_free_bytes=shutil.disk_usage(output).free)


def gpu_batches(torch, dataset, rows, cfg, pass_index, *, randomize, shuffle):
    batches = dataset.batches(rows, seed=cfg["seed"], pass_index=pass_index, randomize=randomize,
                              batch_size=cfg["batch_size"], shuffle=shuffle)
    order = np.concatenate([indices for indices, _ in batches])
    tokens = np.concatenate([ids.ravel() for _, ids in batches])
    # Queue one contiguous copy per pass. RDKit and per-batch CPU queues stay outside training.
    gpu_tokens = torch.from_numpy(tokens).pin_memory().to("cuda", non_blocking=True)
    target = torch.from_numpy(dataset.targets[order]).pin_memory().to("cuda", non_blocking=True)
    token_at, row_at = 0, 0
    for indices, ids in batches:
        yield indices, gpu_tokens[token_at:token_at + ids.size].view(ids.shape), target[row_at:row_at + len(indices)]
        token_at += ids.size
        row_at += len(indices)


def learning_rate(cfg, exposure):
    warmup, peak, low = cfg["warmup_passes"], cfg["peak_lr"], cfg["minimum_lr"]
    if exposure <= warmup:
        return peak * exposure / warmup
    fraction = (exposure - warmup) / (cfg["passes"] - warmup)
    return low + (peak - low) * (1 + math.cos(math.pi * fraction)) / 2


def sdpa_preflight(torch, F, SDPBackend, sdpa_kernel, output, enforce):
    """Time MATH against EFFICIENT_ATTENTION on a representative shape, so a silent MATH fallback fails fast."""
    cfg = CONFIG["model"]
    b, n, h = CONFIG["batch_size"], 32, cfg["heads"]
    gen = torch.Generator("cuda").manual_seed(0)  # Leaves the global RNG stream untouched.
    q, k, v = (torch.randn(b, h, n, cfg["width"] // h, device="cuda", dtype=torch.float16, generator=gen,
                           requires_grad=True) for _ in range(3))
    mask = torch.zeros(b, 1, 1, n, device="cuda", dtype=torch.float16)
    mask[:, :, :, n - 3:] = -torch.inf

    def milliseconds(backend):
        with sdpa_kernel(backend):
            for step in range(4):  # Step 0 is warm-up; steps 1-3 are timed.
                if step == 1:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask).float().sum().backward()
            torch.cuda.synchronize()
        return (time.perf_counter() - started) * 1000 / 3

    math_ms = milliseconds(SDPBackend.MATH)
    try:
        efficient_ms = milliseconds(SDPBackend.EFFICIENT_ATTENTION)
    except RuntimeError as error:
        raise RuntimeError(f"EFFICIENT_ATTENTION is unavailable on this device: {error}") from error
    result = dict(shape=[b, h, n, cfg["width"] // h], math_ms=math_ms, efficient_ms=efficient_ms,
                  speedup=math_ms / efficient_ms)
    print(json.dumps(dict(sdpa_preflight=result)), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "sdpa_preflight.json", result)
    if enforce and result["speedup"] < 1.5:
        raise RuntimeError(f"EFFICIENT_ATTENTION is only {result['speedup']:.2f}x faster than MATH (< 1.5x)")


def train(args):
    started = time.perf_counter()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from model import SequenceTransformer

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False  # All allocated tensors are initialized before use.
    sdpa_preflight(torch, F, SDPBackend, sdpa_kernel, args.output, enforce=True)
    torch.manual_seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one assigned CUDA device")
    hardware = torch.cuda.get_device_name()
    expected = "NVIDIA GeForce RTX 5060" if args.smoke else "Tesla T4"
    if hardware != expected:
        raise RuntimeError(f"Expected {expected}, observed {hardware}")

    asset = SequenceData(args.assets)
    if asset.meta["seed"] != CONFIG["seed"]:
        raise ValueError("Sequence pool RNG seed differs from the training seed")
    max_length = (max(asset.meta["max_lengths"].values()) + 7) // 8 * 8
    model = SequenceTransformer(len(asset.meta["vocab"]), max_length, args.arm.rsplit("_", 1)[1],
                                **CONFIG["model"]).cuda()
    ema = deepcopy(model).requires_grad_(False).eval()
    parameters = list(model.parameters())
    ema_parameters = list(ema.parameters())
    opt = torch.optim.AdamW(parameters, lr=CONFIG["peak_lr"], weight_decay=CONFIG["weight_decay"], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, growth_interval=500)
    train_rows = np.arange(TRAIN[1])
    dev_rows = np.arange(TRAIN[1], len(asset.rows))
    limit = args.smoke or CONFIG["passes"]
    mean, std = asset.meta["mean_eV"], asset.meta["std_eV"]
    randomize = "_rand_" in args.arm
    start_pass, trace = 1, []
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pt"
    code = ("run.py", "data.py", "model.py", "tokenizer.py", "train_config.json")
    runtime = dict(arm=args.arm, asset_identity=args.asset_identity, limit=limit, gpu=hardware,
                   torch=str(torch.__version__), torch_cuda=torch.version.cuda, numpy=np.__version__,
                   code={name: sha256(HERE / name) for name in code})
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["runtime"] != runtime:
            raise ValueError("Checkpoint runtime, arm, data or code differs from this invocation")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        restore_rng_state(state["rng"])
        trace = state["trace"]
        start_pass = trace[-1]["pass_index"] + 1
        del state
    if args.ready is not None:
        args.ready.touch()

    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        for pass_index in range(start_pass, limit + 1):
            # Both lanes pause at their own pass boundary. An arm failure has no sibling signal.
            if args.deadline is not None:
                remaining = args.deadline - time.time()
                if remaining <= 0 or (trace and remaining < 1.15 * trace[-1]["train_seconds"] + 15):
                    atomic_json(args.output / "pause.json", dict(completed_passes=pass_index - 1,
                                                                reason="wall_budget", remaining_seconds=remaining))
                    return 75
            pass_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            totals = torch.zeros(4, device="cuda", dtype=torch.float32)
            seen, updates, lr = 0, 0, 0.0
            for _, ids, y in gpu_batches(torch, asset, train_rows, CONFIG, pass_index, randomize=randomize, shuffle=True):
                seen += len(ids)
                lr = learning_rate(CONFIG, pass_index - 1 + seen / len(train_rows))
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    estimate = model(ids)
                loss = F.l1_loss(estimate.float(), (y - mean) / std)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad = torch.nn.utils.clip_grad_norm_(parameters, CONFIG["gradient_clip"], foreach=True)
                scaler.step(opt)
                scaler.update()
                with torch.no_grad():
                    # EMA follows the FP32 master weights presented after each batch.
                    torch._foreach_lerp_(ema_parameters, parameters, 1 - CONFIG["ema_decay"])
                    totals[0].add_(loss * len(ids))
                    totals[1].add_(~torch.isfinite(loss))
                    totals[2].add_(~torch.isfinite(grad))
                    torch.maximum(totals[3], torch.where(torch.isfinite(grad), grad, 0), out=totals[3])
                updates += 1
                if args.interrupt and pass_index == 2 and updates == 1:
                    torch.cuda.synchronize()
                    args.interrupt.touch()
                    # The verifier terminates this live worker mid-pass.
                    while True:
                        time.sleep(1)
            loss_sum, bad_losses, skipped, max_grad = totals.tolist()
            if bad_losses:
                raise FloatingPointError(f"Non-finite normalized loss in {args.arm} pass {pass_index}")
            trace.append(dict(pass_index=pass_index, examples=seen, batches=updates, lr=lr,
                              train_normalized_l1=loss_sum / seen, train_mae_eV=std * loss_sum / seen,
                              nonfinite_losses=int(bad_losses), nonfinite_grad_batches=int(skipped),
                              grad_norm_max=max_grad, grad_scale=scaler.get_scale(),
                              train_seconds=time.perf_counter() - pass_started, **telemetry(torch, args.output)))
            atomic_torch_save(checkpoint, dict(runtime=runtime, model=model.state_dict(), ema=ema.state_dict(),
                              optimizer=opt.state_dict(), scaler=scaler.state_dict(), rng=capture_rng_state(), trace=trace))
            atomic_json(args.output / "trace.json", trace)
            print(json.dumps(dict(arm=args.arm, **trace[-1])), flush=True)

        # A restart between the last checkpoint and evaluation regenerates the same endpoint.
        dev_started = time.perf_counter()
        dev_pred = torch.empty(len(dev_rows), device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            for indices, ids, _ in gpu_batches(torch, asset, dev_rows, CONFIG, limit, randomize=False, shuffle=False):
                with torch.autocast("cuda", dtype=torch.float16):
                    estimate = ema(ids)
                dev_pred[torch.as_tensor(indices - TRAIN[1], device="cuda")] = estimate.float() * std + mean
        predictions = dev_pred.cpu().numpy()
        if not np.isfinite(predictions).all():
            raise FloatingPointError(f"Non-finite EMA development prediction for {args.arm}")
        dev_seconds = time.perf_counter() - dev_started
    name = f"dev_preds_pass{limit}.npy"
    temporary = args.output / f".{name}.tmp"
    with temporary.open("wb") as stream:
        np.save(stream, predictions, allow_pickle=False)
    os.replace(temporary, args.output / name)
    atomic_json(args.output / "trace.json", trace)
    atomic_json(args.output / "summary.json",
                dict(runtime=runtime, completed_passes=limit, dev_bounds=DEV, dev_rows=len(dev_rows),
                     dev_view="single_canonical_isomeric", dev_prediction_sha256=sha256(args.output / name),
                     dev_mae_eV=float(np.mean(np.abs(predictions - asset.targets[dev_rows]), dtype=np.float64)),
                     params=sum(p.numel() for p in parameters), dev_seconds=dev_seconds,
                     wall_seconds=time.perf_counter() - started, **telemetry(torch, args.output)))
    (args.output / "pause.json").unlink(missing_ok=True)
    return 0


def worker_command(assets, output, arm, asset_identity):
    return [sys.executable, "-B", str(HERE / "run.py"), "--assets", str(assets), "--output", str(output),
            "--arm", arm, "--asset-identity", asset_identity]


def supervise(assets, output, asset_identity):
    names = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    if names.splitlines() != TESLAS:
        raise RuntimeError(f"Expected {TESLAS!r}, got {names.splitlines()!r}")
    output.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + CONFIG["wall_limit_seconds"]
    report = dict(hardware=TESLAS, assignments=CONFIG["assignments"], arms={})
    workers = {}
    remaining = [iter(lane) for lane in CONFIG["assignments"]]

    def launch(lane):
        arm = next(remaining[lane], None)
        if arm is None:
            return
        arm_output = output / arm
        arm_output.mkdir(exist_ok=True)
        ready = arm_output / ".ready"
        ready.unlink(missing_ok=True)
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(lane)}
        cmd = worker_command(assets, arm_output, arm, asset_identity)
        process = subprocess.Popen(cmd + ["--ready", str(ready), "--deadline", str(deadline)], env=env)
        workers[lane] = arm, process
        report["arms"][arm] = {"device_index": lane, "state": "running", "pid": process.pid}
        atomic_json(output / "execution.json", report)
        while not ready.exists() and process.poll() is None:
            time.sleep(0.25)

    for lane in range(len(remaining)):
        launch(lane)
    while workers:
        for lane, (arm, process) in list(workers.items()):
            result = process.poll()
            if result is None:
                continue
            del workers[lane]
            report["arms"][arm].update(returncode=result,
                                       state={0: "complete", 75: "paused"}.get(result, "failed"))
            atomic_json(output / "execution.json", report)
            # A failed arm frees its lane for its successor. A budget pause consumes that lane.
            if result != 75 and time.time() < deadline:
                launch(lane)
        time.sleep(0.25)
    report["complete"] = len(report["arms"]) == len(ARMS) and all(
        arm["state"] == "complete" for arm in report["arms"].values())
    atomic_json(output / "execution.json", report)
    # Preserve normal Kaggle outputs (including survivors and checkpoints) on arm failures.
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--asset-identity", required=True)
    parser.add_argument("--smoke", type=int, choices=[2])
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--interrupt", type=Path)
    raise SystemExit(train(parser.parse_args()))
