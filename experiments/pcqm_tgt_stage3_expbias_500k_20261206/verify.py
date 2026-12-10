"""Verify both Experiment D arms on an RTX 5060 with 256 train and 64 dev rows."""
import argparse
from copy import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))

from expbias_train import ARMS, CHECKPOINTS, CalibratedFrozenSampler, ExpBiasTask, config_for, run_arm

import numpy as np
import torch

from engine import LOCAL
from eval_gates import gate3_inference, load_ema, pure2d_predictions
from molgap.gptrans_execution_hotpath import development_cpu_view
from molgap.research_memory.schemas import validate_trajectory
from sidecar import (DEV_START, FIXED_SHA, SHARD_FORMAT, Cohort, PackedGraphDataset, pair_index, read_json,
                     sha256_file, shortest_paths, sidecar_shards, to_device_pure2d)

TRAIN_N, DEV_N = 256, 64
ROOT = HERE.parents[1]
STAGED = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/kaggle_stage3_molmean/dataset")
PREDICTION_SEEDS = {"k1": 0, "k8_sample_m1_m2_dropout": 1, "k8_sample_m1_only_dropout": 2}


def cohort_slice(role, start, count):
    fixed = Path(LOCAL["fixed"])
    assert sha256_file(fixed / "manifest.json") == FIXED_SHA
    item = next(i for i in read_json(fixed / "manifest.json")["geometry_shards"] if i["role"] == role)
    shard = fixed / item["file"]
    assert sha256_file(shard) == item["sha256"]
    graphs = PackedGraphDataset(shard, mmap=True).topology_only()
    data, spans = graphs._data, graphs.slices
    expected = np.arange(start, start + count)
    np.testing.assert_array_equal(data.source_idx[:count].reshape(-1).numpy(), expected)
    cohort = Cohort.__new__(Cohort)
    cohort.role, cohort.start, cohort.num_rows = role, start, count
    cohort.xptr, cohort.eptr = (spans[key][:count + 1].numpy().copy() for key in ("x", "edge_index"))
    nodes, edges = cohort.xptr[-1], cohort.eptr[-1]
    cohort.x = data.x[:nodes].numpy().copy()
    cohort.edge = data.edge_index[:, :edges].numpy().copy()
    cohort.bond = data.edge_attr[:edges].numpy().copy()
    cohort.labels = data.y[:count].reshape(-1).float().numpy().copy()
    if role == "train":
        side_path, entry = sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"],
                                         LOCAL["dev_manifest"], LOCAL["dev_dir"])[0]
        assert sha256_file(side_path) == entry["sha256"]
        side = torch.load(side_path, map_location="cpu", weights_only=True, mmap=True)
        assert side["format"] == SHARD_FORMAT
        np.testing.assert_array_equal(side["source_idx"][:count].numpy(), expected)
        np.testing.assert_array_equal(side["atom_offsets"][:count + 1].numpy(), cohort.xptr)
        cohort.valid = side["valid"][:count].numpy().copy()
        pos = side["pos"][:nodes].numpy()
        finite = np.isfinite(pos).all(axis=1)
        assert not (np.logical_or.reduceat(~finite, cohort.xptr[:-1]) & cohort.valid).any()
        cohort.pos = np.where(finite[:, None], pos, 0.0).astype(np.float32)
    else:
        cohort.pos = np.zeros((nodes, 3), dtype=np.float32)
        cohort.valid = np.zeros(count, dtype=bool)
    return cohort


def inputs():
    train = cohort_slice("train", 0, TRAIN_N)
    dev = cohort_slice("development", DEV_START, DEV_N)
    norm = float(train.labels.mean(dtype=np.float64)), float(train.labels.std(dtype=np.float64))
    return train, dev, norm


def require_pure2d(model, args):
    assert "pos" not in args[0] and "valid_mol" not in args[0]


@torch.no_grad()
def verify_calibration(train, dev, norm):
    cfg = config_for(argparse.Namespace(passes=2, precision=None, rows=TRAIN_N, dev_rows=DEV_N, deterministic=True))
    gpu_batch = to_device_pure2d(development_cpu_view(train.batches(cfg["batch_size"])[0][0]))
    pairs = pair_index(gpu_batch, only_valid=False)
    spd = shortest_paths(gpu_batch)[pairs]
    near, far = (spd == 1) | (spd == 2), spd >= 3
    assert bool(near.any()) and bool(far.any())
    m1 = load_ema("m1", STAGED / "m1.pt")
    m2 = load_ema("m2", STAGED / "m2_arm1.pt")
    _, pair = m1.eval()(gpu_batch)
    raw = m1.logits(pair, *pairs)
    dev_batches = dev.batches(cfg["batch_size"])
    poisoned = []
    for batch, rows in dev_batches:
        altered = copy(batch)
        altered.pos = torch.full_like(batch.pos, float("nan"))
        poisoned.append((altered, rows))

    with m1.register_forward_pre_hook(require_pure2d), m2.register_forward_pre_hook(require_pure2d):
        for arm, calibration in ARMS.items():
            sampler = CalibratedFrozenSampler(m1, **calibration)
            count = len(sampler.orig)
            assert count == 49 and len(sampler.drop_path_orig) == 12
            if sampler.temp_ge3 != 1.0:
                logits = sampler.calibrated_logits(raw.clone(), gpu_batch, *pairs)
                assert_bitwise(logits[near], raw[near])
                assert_bitwise(logits[far], raw[far] / 2.15)
                print(f"D1_LOGITS PASS near_pairs={int(near.sum())} far_pairs={int(far.sum())}", flush=True)
            else:
                failure = RuntimeError("injected calibration error")
                for injected in (False, True):
                    try:
                        with sampler.training_calibration():
                            assert all(getattr(m, f) == 0.40 for m, f, _ in sampler.orig)
                            assert all(m.probability == p for m, p in sampler.drop_path_orig)
                            if injected:
                                raise failure
                    except RuntimeError as error:
                        assert error is failure
                    assert all(getattr(m, f) == 0.10 for m, f, _ in sampler.orig)
                print(f"D2_RATES PASS modules={count} scheduled_drop_path=12 restored_on_exception=true", flush=True)

            clean_task = ExpBiasTask(cfg, norm, dev_batches, model=m2, sampler=sampler, arm=arm)
            poison_task = ExpBiasTask(cfg, norm, poisoned, model=m2, sampler=sampler, arm=arm)
            clean, _ = gate3_inference(sampler, m2, clean_task.dev, norm)
            altered, _ = gate3_inference(sampler, m2, poison_task.dev, norm)
            for label in clean:
                np.testing.assert_array_equal(clean[label], altered[label])
            for label, seed in PREDICTION_SEEDS.items():
                draws = 1 if label == "k1" else 8
                torch.manual_seed(seed)
                expected = pure2d_predictions(sampler, m2, clean_task.dev, norm, draws,
                                              label == "k8_sample_m1_m2_dropout", "argmax" if draws == 1 else "sample")
                np.testing.assert_array_equal(clean[label], expected.numpy())
            assert sampler.assert_restored() and sampler.assert_unchanged()
            max_diff = max(float(np.abs(clean[label] - altered[label]).max()) for label in clean)
            print(f"PURE_2D PASS arm={arm} max_diff={max_diff} seeds=0,1,2 m1_unchanged=true", flush=True)


def worker(args):
    train, dev, norm = inputs()
    args.rows, args.dev_rows, args.passes = TRAIN_N, DEV_N, 2
    args.deterministic, args.precision, args.wall_seconds = True, None, 0
    args.m1, args.m2 = STAGED / "m1.pt", STAGED / "m2_arm1.pt"
    args.ready_file = args.out / f"{args.arm}.ready"

    def stop(eng):
        def at_pass_boundary():
            if args.stop_marker and eng.completed == 1:
                args.stop_marker.touch()
                threading.Event().wait()
            return False
        return at_pass_boundary

    return run_arm(args, config_for(args), train, dev, norm, stop)


def assert_bitwise(left, right):
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype
        assert torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8))
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_bitwise(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_bitwise(a, b)
    else:
        assert left == right


def load_checkpoint(folder, name="last_checkpoint.pt"):
    return torch.load(folder / name, map_location="cpu", weights_only=True)


def verify_resume(arm, root):
    direct, resumed, marker = root / "direct", root / "resumed", root / "pass1.ready"
    command = [sys.executable, "-B", "-u", "platforms/local/run.py", "--script", HERE.relative_to(ROOT).as_posix()
               + "/verify.py", "--", "--arm", arm]
    subprocess.run([*command, "--out", str(direct)], check=True)
    # Spawn the worker itself so kill targets the actual training process.
    worker_command = [sys.executable, "-B", "-u", str(HERE / "verify.py"), "--arm", arm]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    process = subprocess.Popen([*worker_command, "--out", str(resumed), "--stop-marker", str(marker)], env=env)
    try:
        deadline = time.monotonic() + 300
        while not marker.exists():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"{arm} did not reach pass 1 boundary, worker exit {process.poll()}")
            time.sleep(0.05)
        assert process.poll() is None
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
    a, b = direct / arm, resumed / arm
    assert (direct / f"{arm}.ready").is_file() and (resumed / f"{arm}.ready").is_file()
    assert load_checkpoint(b)["completed"] == 1
    subprocess.run([*command, "--out", str(resumed)], check=True)
    reference, replay = load_checkpoint(a), load_checkpoint(b)
    assert reference["completed"] == replay["completed"] == 2
    for key in ("identity", "model", "ema", "optimizer"):
        assert_bitwise(reference[key], replay[key])
    assert_bitwise(load_checkpoint(a, "final_ema.pt"), load_checkpoint(b, "final_ema.pt"))
    for folder in (a, b):
        logs = [json.loads(line) for line in (folder / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [record["epoch"] for record in logs] == [1, 2]
        for record in logs:
            assert record["m1_drop_restored"] is record["m1_unchanged"] is True
            assert record["train_dev_gap_meV"] == record["dev_k1_mae_meV"] - (
                record["train_gap_l1"] * reference["identity"]["task"]["norm"][1] * 1000)
        gate = read_json(folder / "gate3_cloud.json")
        assert gate["m1_drop_restored"] is gate["m1_unchanged"] is True
        assert gate["gate3_seeds"] == PREDICTION_SEEDS
    for left, right in zip(reference["logs"], replay["logs"]):
        for key in ("lr", "train_gap_l1", "train_denoise_ce", "grad_norm", "dev_k1_mae_meV", "train_dev_gap_meV"):
            assert left[key] == right[key]
    with np.load(a / "dev_predictions.npz") as left, np.load(b / "dev_predictions.npz") as right:
        np.testing.assert_array_equal(left["source_idx"], np.arange(DEV_START, DEV_START + DEV_N))
        assert set(left.files) == set(right.files)
        assert set(PREDICTION_SEEDS) | {"truth_eV", "source_idx"} <= set(left.files)
        for name in set(left.files) - {"metadata_json"}:
            np.testing.assert_array_equal(left[name], right[name])
    print(f"KILL_RESUME PASS arm={arm} passes=2 weights_ema_optimizer_and_predictions=bitwise", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stop-marker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    assert torch.cuda.is_available() and "RTX 5060" in torch.cuda.get_device_name()
    torch.use_deterministic_algorithms(True)
    if args.arm:
        assert args.out.resolve().is_relative_to(HERE)
        assert not args.stop_marker or args.stop_marker.resolve().is_relative_to(HERE)
        return worker(args)
    for filename, digest in CHECKPOINTS.items():
        assert sha256_file(STAGED / filename) == digest
    validate_trajectory(read_json(HERE / "trajectory.json"))
    verify_calibration(*inputs())
    torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory(prefix=".verify-", dir=HERE) as temp:
        for arm in ARMS:
            verify_resume(arm, Path(temp) / arm)
    print("ROWS PASS train=[0,256) dev=[500000,500064) protected_rows=0", flush=True)
    subprocess.run([sys.executable, "-B", "platforms/local/run.py", "--script",
                    (HERE / "build_kaggle_expbias.py").relative_to(ROOT).as_posix(),
                    "--", "--overwrite", "--check-access"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
