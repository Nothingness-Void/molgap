"""Run the locked RTX 5060 smoke and compare interrupted and uninterrupted state."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import reference_residuals
from data import TRAIN, SequenceData
from run import ARMS, ASSET_FILES, CONFIG, atomic_json, sha256, verified_assets, worker_command


def same(left, right, torch):
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(value, right[key], torch) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(a, b, torch) for a, b in zip(left, right))
    return left == right


def acquire(lock):
    deadline = time.monotonic() + 300
    while True:
        try:
            return os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for the RTX 5060 lock: {lock}")
            time.sleep(1)


def gpu_samples():
    samples = []
    for _ in range(3):
        reading = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True).strip().split(",")
        name, util, used, total = (value.strip() for value in reading)
        samples.append(dict(name=name, utilization_percent=int(util), used_MiB=int(used), total_MiB=int(total)))
        time.sleep(1)
    if any(sample["name"] != "NVIDIA GeForce RTX 5060" or sample["utilization_percent"] > 10
           or sample["used_MiB"] > 1024 for sample in samples):
        raise RuntimeError(f"RTX 5060 failed the idle check: {samples}")
    return samples


def locked_smoke(assets, output, lock, identity):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    handle = acquire(lock)
    try:
        os.write(handle, str(os.getpid()).encode())
        idle = gpu_samples()
        arms = {}
        for arm in ARMS:
            destination = output / arm
            cmd = worker_command(assets, destination, arm, identity) + ["--smoke", "2"]
            # Reuse a finished arm only when it ran this exact code, data and device. An arm with
            # a checkpoint but no summary resumes inside the worker (bit-exact by the resume gate).
            done = destination / "summary.json"
            reusable = done.is_file() and (lambda r: r["limit"] == 2 and r["asset_identity"] == identity
                and r["gpu"] == "NVIDIA GeForce RTX 5060" and r["code"] == {
                    name: sha256(Path(__file__).resolve().parent / name)
                    for name in r["code"]})(json.loads(done.read_text(encoding="utf-8"))["runtime"])
            if not reusable:
                subprocess.run(cmd, env=env, check=True)
            summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
            trace = json.loads((destination / "trace.json").read_text(encoding="utf-8"))
            arms[arm] = dict(summary=summary, trace=trace, rss_growth_bytes=trace[1]["rss_bytes"] - trace[0]["rss_bytes"])
            atomic_json(output / "progress.json", dict(idle=idle, arms=arms))

        arm = "B_rand_rope"
        destination = output / "killed_B_rand_rope"
        marker = destination / "interrupted"
        cmd = worker_command(assets, destination, arm, identity) + ["--smoke", "2"]
        with subprocess.Popen(cmd + ["--interrupt", str(marker)], env=env) as child:
            while not marker.exists() and child.poll() is None:
                time.sleep(0.25)
            if not marker.exists():
                raise RuntimeError(f"Interrupted worker exited early with status {child.returncode}")
            child.kill()
            returncode = child.wait()
        preserved = sha256(destination / "checkpoint.pt")
        import torch

        state = torch.load(destination / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert [item["pass_index"] for item in state["trace"]] == [1]
        del state
        subprocess.run(cmd, env=env, check=True)
        uninterrupted = output / arm
        resumed_state = torch.load(destination / "checkpoint.pt", map_location="cpu", weights_only=False)
        original_state = torch.load(uninterrupted / "checkpoint.pt", map_location="cpu", weights_only=False)
        exact = {key: same(resumed_state[key], original_state[key], torch)
                 for key in ("runtime", "model", "ema", "optimizer", "scaler", "rng")}
        exact["pass_metrics"] = all(
            x[key] == y[key] for x, y in zip(resumed_state["trace"], original_state["trace"])
            for key in ("train_normalized_l1", "grad_norm_max", "grad_scale", "nonfinite_grad_batches", "lr"))
        exact["predictions"] = sha256(destination / "dev_preds_pass2.npy") == sha256(uninterrupted / "dev_preds_pass2.npy")
        return idle, arms, dict(arm=arm, interrupted_pass=2, interrupted_after_update=1, kill_exitcode=returncode,
                                preserved_pass1_sha256=preserved, fields_bit_exact=exact, passed=all(exact.values()))
    finally:
        os.close(handle)
        lock.unlink()


def cpu_audit(assets):
    dataset = SequenceData(assets)

    def encoded(view):
        lo, hi = dataset.view_tokens[view:view + 2]
        return dataset.tokens[lo:hi].tobytes()

    dev = {encoded(view) for view in dataset.row_views[TRAIN[1]:-1]}
    canonical_overlap, augmented_overlap = 0, 0
    diversity = np.zeros(5, dtype=np.int64)
    for row in range(TRAIN[1]):
        start, stop = dataset.row_views[row:row + 2]
        canonical = encoded(start)
        variants = [encoded(view) for view in range(start + 1, stop)]
        if canonical in variants or len(variants) != len(set(variants)):
            raise ValueError(f"Non-distinct randomized view in the stored pool, row {row}")
        diversity[len(variants)] += 1
        canonical_overlap += canonical in dev
        augmented_overlap += sum(view in dev for view in variants)
    if augmented_overlap:
        raise ValueError("A randomized training view aliases a canonical dev string")
    truth = dataset.targets[TRAIN[1]:].astype(np.float64)
    baseline = reference_residuals(assets.parent.parent, dataset.rows[TRAIN[1]:], truth)
    return dict(stored_randomized_pool_histogram=diversity.tolist(),
                canonical_train_rows_matching_dev_string=canonical_overlap,
                randomized_views_matching_dev_string=augmented_overlap,
                aligned_baseline_dev_mae_meV={name: float(np.abs(values).mean() * 1000)
                                              for name, values in baseline.items()})


def verify(assets, output, lock, report_path):
    output.mkdir(parents=True, exist_ok=True)
    pins = {name: sha256(assets / name) for name in ASSET_FILES}
    identity = verified_assets(assets, pins)
    meta = json.loads((assets / "dataset.json").read_text(encoding="utf-8"))
    idle, arms, resume = locked_smoke(assets, output, lock, identity)
    smoke_passed = all(
        item["summary"]["completed_passes"] == 2 and item["summary"]["dev_rows"] == 50_000
        and item["rss_growth_bytes"] <= 64 * 1024**2
        and all(p["examples"] == 100_000 and p["nonfinite_losses"] == p["nonfinite_grad_batches"] == 0
                for p in item["trace"])
        for item in arms.values())
    # Rank 1's matched T4/5060 baseline gives a conservative host-to-host multiplier.
    # Use the slower local full pass and charge all measured non-training overhead per pass.
    ratio = 60.623432676 / 35.0487146
    projected = {}
    for arm, record in arms.items():
        summary = record["summary"]
        timings = [item["train_seconds"] for item in record["trace"]]
        fixed = max(0, summary["wall_seconds"] - sum(timings) - summary["dev_seconds"])
        projected[arm] = (max(timings) * ratio + fixed / 2) * CONFIG["passes"] + summary["dev_seconds"] * ratio
    hours = (60 + max(sum(projected[arm] for arm in lane) for lane in CONFIG["assignments"])) / 3600
    budget_passed = 0 < hours <= CONFIG["wall_limit_seconds"] / 3600
    meta["vocab_size"] = len(meta.pop("vocab"))
    meta["passed"] = meta["unk_tokens"] == meta["truncations"] == 0 and meta["raw_roundtrip_rows"] == 150_000
    meta.update(cpu_audit(assets))
    report = dict(schema="molgap-rank4-local-verification-v1", completed_at=datetime.now(timezone.utc).isoformat(),
                  asset_sha256=pins, asset_identity=identity, cpu=meta, gpu=dict(idle_samples=idle, arms=arms, passed=smoke_passed),
                  resume=resume, projection=dict(ratio=ratio, ratio_basis="Rank 1 matched T4/RTX 5060 Graph FP32 pass-2 ratio",
                                                  startup_margin_seconds=60, arm_seconds=projected,
                                                  wall_hours=hours, limit_hours=6.0, passed=budget_passed),
                  passed=meta["passed"] and smoke_passed and resume["passed"] and budget_passed)
    atomic_json(report_path, report)
    print(json.dumps(dict(passed=report["passed"], projected_wall_hours=hours, resume=resume)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock-file", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "verification.json")
    args = parser.parse_args()
    verify(args.assets, args.output, args.lock_file, args.report)
