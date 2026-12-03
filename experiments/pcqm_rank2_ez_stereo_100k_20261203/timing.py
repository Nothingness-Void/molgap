"""Measure end-to-end update overhead on matched, interleaved RTX 5060 windows."""
import argparse
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from molgap.training.core import normalized_gap_update
from molgap.training_reproducibility import atomic_json, sha256_file
from molgap.v4_runtime import read_frozen_state_artifact

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import tensors
from model import ARMS, BASE_SHA, ExperimentModel
from run import EMA, batches, lr_at


def time_updates(cache, assets, output):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.device_count() != 1 or "RTX 5060" not in torch.cuda.get_device_name():
        raise RuntimeError("Timing requires one visible RTX 5060")
    query = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    idle = [int(subprocess.check_output(query, text=True).strip()) for _ in range(5)]
    if np.median(idle) > 10:
        raise RuntimeError(f"RTX 5060 busy before matched timing: {idle}")

    state, _ = read_frozen_state_artifact(assets / "initialization.pt", expected_state_sha256=BASE_SHA)
    train = tensors(cache)["train"]
    target = np.concatenate([bucket["y"] for bucket in train]).astype(np.float64)
    mean, std = float(target.mean()), float(target.std(ddof=1))
    models = {arm: ExperimentModel(arm, state).to(device="cuda", memory_format=torch.channels_last)
              for arm in ARMS}
    optimizers = {arm: torch.optim.AdamW(model.parameters(), lr=lr_at(1), weight_decay=0.05, fused=True)
                  for arm, model in models.items()}
    emas = {arm: EMA(model) for arm, model in models.items()}
    sequences = {arm: batches(train, "cuda", arm, epoch=1) for arm in ARMS}
    seconds = {arm: [] for arm in ARMS}

    for window in range(9):
        order = ARMS[window % len(ARMS):] + ARMS[:window % len(ARMS)]
        for arm in order:
            torch.manual_seed(4200 + window)
            torch.cuda.synchronize()
            began = time.perf_counter()
            for batch in islice(sequences[arm], 16):
                normalized_gap_update(models[arm], optimizers[arm], batch, mean, std,
                    forward=ExperimentModel.forward, clip_norm=1.0, check_finite=True,
                    cast_target_float=False, ema=emas[arm])
            torch.cuda.synchronize()
            if window:
                seconds[arm].append(time.perf_counter() - began)
        print(f"Timing window {window}/8 complete", flush=True)

    estimates = {arm: float(np.median(np.array(times) / seconds[ARMS[0]] - 1) * 100)
                 for arm, times in seconds.items()}
    passed = max(estimates.values()) < 5
    atomic_json(output, dict(passed=passed, cuda_device=torch.cuda.get_device_name(),
        pre_run_gpu_util_percent=idle, topology_sha256=sha256_file(cache),
        steps_per_window=16, measured_windows=8, warmup_windows=1, window_seconds=seconds,
        median_paired_overhead_percent=estimates))
    print(json.dumps(estimates), flush=True)
    if not passed:
        raise RuntimeError("Matched step-time overhead exceeds 5%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    time_updates(args.cache, args.assets, args.output)
