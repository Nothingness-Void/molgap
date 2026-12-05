"""Verify distillation on the RTX 5060 using only the registered 1,000 train and 500 dev rows."""
import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from copy import copy
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import distill_train as distill
from distill_train import CHECKPOINTS, M1, M2, bind_rows, config_for, grad_norm, make_task

import numpy as np
import torch

from build_kaggle import add_dataset_args, check_access, dataset_refs
from engine import LOCAL, Engine
from eval_gates import gate3_inference
from models import weight_hash
from sidecar import DEV_START, FIXED_SHA, SDF_SHA, SHARD_FORMAT, Cohort, PackedGraphDataset, read_json, sha256_file, to_device
from stage3_train import Stage3Task

ARM = "M3_distill_l05"
TRAIN_N, DEV_N = 1000, 500
FIXED = Path("D:/molgap-data/pcqm_fixed_500k_v1")


def verify_source(source, start, count):
    assert not bool((source >= 3_250_000).any()), "Protected source_idx observed"
    assert torch.equal(source.reshape(-1), torch.arange(start, start + count)), "Unexpected source_idx"


def cohort_slice(args, role, start, count):
    manifest_item = next(item for item in read_json(args.fixed / "manifest.json")["geometry_shards"]
                         if item["role"] == role)
    shard = args.fixed / manifest_item["file"]
    if not shard.is_file() and args.fixed == FIXED:
        materialized = Path(LOCAL["fixed"])
        if sha256_file(materialized / "manifest.json") != FIXED_SHA:
            raise ValueError("Materialized fixed manifest differs")
        shard = materialized / manifest_item["file"]
    graphs = PackedGraphDataset(shard, mmap=True).topology_only()
    data, spans = graphs._data, graphs.slices
    verify_source(data.source_idx[:count], start, count)
    cohort = Cohort.__new__(Cohort)
    cohort.role, cohort.start, cohort.num_rows = role, start, count
    cohort.xptr, cohort.eptr = (spans[field][: count + 1].numpy().copy() for field in ("x", "edge_index"))
    nodes, edges = cohort.xptr[-1], cohort.eptr[-1]
    cohort.x = data.x[:nodes].numpy().copy()
    cohort.edge = data.edge_index[:, :edges].numpy().copy()
    cohort.bond = data.edge_attr[:edges].numpy().copy()
    cohort.labels = data.y[:count].reshape(-1).float().numpy().copy()
    if role == "train":
        manifest = read_json(args.train_manifest)
        entry = manifest["shards"][0]
        assert manifest["source"]["archive_sha256"] == SDF_SHA and entry["source_idx_start"] == start
        side = torch.load(args.sidecar_dir / entry["file"], map_location="cpu", weights_only=True, mmap=True)
        assert side["format"] == SHARD_FORMAT
        verify_source(side["source_idx"][:count], start, count)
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


def inputs(args):
    if sha256_file(args.fixed / "manifest.json") != FIXED_SHA:
        raise ValueError("Expected the fixed 500K manifest")
    train = cohort_slice(args, "train", 0, TRAIN_N)
    dev = cohort_slice(args, "development", DEV_START, DEV_N)
    cfg = config_for(ARM, argparse.Namespace(passes=2, precision=None, rows=TRAIN_N, dev_rows=DEV_N))
    norm = (float(train.labels.mean(dtype=np.float64)), float(train.labels.std(dtype=np.float64)))
    training = bind_rows(train.batches(cfg["batch_size"], cfg["seed"]), 0, TRAIN_N)
    development = bind_rows(dev.batches(cfg["batch_size"], cfg["seed"]), DEV_START, DEV_START + DEV_N)
    return cfg, norm, training, development


def verify_task(args):
    cfg, norm, training, development = inputs(args)
    task = make_task(cfg, norm, development, ARM, args.m1, args.m2)
    cpu, rows = training[0]
    batch = to_device(cpu)
    captures = {}

    def capture_own(label, model, other, output):
        assert model._pair is output[1] and other._pair is None
        captures[label] = output[1].data_ptr()

    with (
        task.teacher.backbone.blocks[-1].register_forward_hook(
            lambda m, a, out: capture_own("teacher", task.teacher, task.model, out)),
        task.model.backbone.blocks[-1].register_forward_hook(
            lambda m, a, out: capture_own("student", task.model, task.teacher, out)),
    ):
        # Hold the teacher pair alive to eliminate allocator pointer reuse in the isolation check.
        teacher_output = []
        with task.teacher.register_forward_hook(lambda m, a, out: teacher_output.append(out[1])):
            torch.manual_seed(42)
            gap, denoise, feat = task.distill_terms(batch, 1)
            assert set(captures) == {"teacher", "student"} and captures["teacher"] != captures["student"]
            assert task.teacher._pair is None and task.model._pair is None
        teacher_output.clear()
    feature_grad = float(grad_norm(feat, task.model.backbone))
    assert np.isfinite(feature_grad) and feature_grad > 0 and float(feat) > 0
    expected = (gap + cfg["lambda_denoise"] * denoise).detach()
    del gap, denoise, feat
    baseline = Stage3Task(cfg, norm, development, model=task.model, sampler=task.sampler,
                          arm=ARM, train_dist_mode="sample")
    lambda_feat = cfg["lambda_feat"]
    cfg["lambda_feat"] = 0.0
    with torch.no_grad(), patch.object(task, "teacher_features", side_effect=AssertionError("Zero-weight teacher forward")):
        torch.manual_seed(42)
        original, original_metrics = baseline.loss(batch, rows, 1)
        torch.manual_seed(42)
        zero, zero_metrics = task.loss(batch, rows, 1)
        torch.testing.assert_close(zero, original, rtol=0, atol=0)
        torch.testing.assert_close(zero_metrics, original_metrics, rtol=0, atol=0)
        torch.testing.assert_close(expected, original, rtol=0, atol=0)
    cfg["lambda_feat"] = lambda_feat
    torch.manual_seed(42)
    loss, metrics = task.loss(batch, rows, 0)
    assert {"gap_l1", "denoise_ce", "feat_mse"} == metrics.keys()
    assert np.isfinite(task.grad_ratio_feat) and task.grad_ratio_feat > 0
    del loss

    poisoned = []
    for cpu, rows in development:
        altered = copy(cpu)
        altered.pos = torch.full_like(cpu.pos, float("nan"))
        poisoned.append((altered, rows))
    with (
        patch.object(task.teacher, "forward", side_effect=AssertionError("Teacher used during dev")),
        patch.object(distill, "dense_positions", side_effect=AssertionError("Dev geometry read")),
        patch("sidecar.dense_positions", side_effect=AssertionError("Dev geometry read")),
    ):
        assert distill.assert_pure2d(task)
        record = task.evaluate()
        a, _ = gate3_inference(task.sampler, task.model, development, norm)
        b, _ = gate3_inference(task.sampler, task.model, poisoned, norm)
        for label in a:
            np.testing.assert_array_equal(a[label], b[label])
    assert record["teacher_unchanged"] and record["m1_unchanged"]
    assert weight_hash(task.teacher) == task.teacher_sha and weight_hash(task.sampler.m1) == task.sampler.sha
    print("TASK_CHECKS " + json.dumps(dict(record, feature_grad_norm=feature_grad, hook_isolation=True,
                                          zero_distill_equivalence=True, pure2d_invariant=True)), flush=True)


def worker(args):
    cfg, norm, training, development = inputs(args)
    task = make_task(cfg, norm, development, ARM, args.m1, args.m2)
    eng = Engine(task, cfg, args.worker_out)

    def stop():
        if args.stop_marker and eng.completed == 1:
            args.stop_marker.touch()
            threading.Event().wait()  # The parent kills the process at the durable boundary.
        return False

    assert eng.run(training, stop=stop)
    assert task.assert_teacher_unchanged() and task.sampler.assert_unchanged()


def assert_bitwise(a, b):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_bitwise(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert_bitwise(left, right)
    else:
        assert a == b


def verify_resume(args):
    with tempfile.TemporaryDirectory(prefix=".verify-", dir=HERE) as directory:
        root = Path(directory)
        direct, resumed, marker = root / "direct", root / "resumed", root / "pass1.ready"
        command = [sys.executable, "-B", "-u", __file__, "--fixed", str(args.fixed), "--sidecar-dir", str(args.sidecar_dir),
                   "--train-manifest", str(args.train_manifest), "--m1", str(args.m1), "--m2", str(args.m2)]
        subprocess.run([*command, "--worker-out", str(direct)], check=True)
        proc = subprocess.Popen([*command, "--worker-out", str(resumed), "--stop-marker", str(marker)])
        deadline = time.monotonic() + 900
        try:
            while not marker.exists():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Pass-1 boundary not reached, worker exit code: {proc.poll()}")
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        load = lambda folder, name: torch.load(folder / name, map_location="cpu", weights_only=True)
        assert load(resumed, "last_checkpoint.pt")["completed"] == 1
        subprocess.run([*command, "--worker-out", str(resumed)], check=True)
        reference, replay = (load(path, "last_checkpoint.pt") for path in (direct, resumed))
        assert reference["completed"] == replay["completed"] == 2
        for key in ("model", "ema", "optimizer", "identity"):
            assert_bitwise(reference[key], replay[key])
        for a, b in zip(reference["logs"], replay["logs"]):
            for key in ("train_gap_l1", "train_denoise_ce", "train_feat_mse", "grad_ratio_feat", "dev_k1_mae_meV"):
                assert a[key] == b[key]
            assert a["teacher_unchanged"] and b["teacher_unchanged"] and a["m1_unchanged"] and b["m1_unchanged"]
        assert_bitwise(load(direct, "final_ema.pt"), load(resumed, "final_ema.pt"))
    print("KILL_RESUME PASS: pass 1 to 2, bitwise model, EMA and optimizer", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=FIXED)
    parser.add_argument("--sidecar-dir", type=Path, default=Path(LOCAL["sidecar_dir"]))
    parser.add_argument("--train-manifest", type=Path, default=Path(LOCAL["train_manifest"]))
    parser.add_argument("--m1", type=Path, default=M1)
    parser.add_argument("--m2", type=Path, default=M2)
    add_dataset_args(parser)
    parser.add_argument("--local-only", action="store_true", help="Run RTX checks without the authenticated Kaggle file listing")
    parser.add_argument("--worker-out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stop-marker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "RTX 5060" not in torch.cuda.get_device_name():
        raise RuntimeError("Verification requires a CUDA-enabled RTX 5060")
    torch.use_deterministic_algorithms(True)
    if args.worker_out:
        if not args.worker_out.resolve().is_relative_to(HERE) or (
                args.stop_marker and not args.stop_marker.resolve().is_relative_to(HERE)):
            parser.error("Worker outputs must stay under this experiment")
        return worker(args)
    assert sha256_file(args.m1) == CHECKPOINTS["m1.pt"] and sha256_file(args.m2) == CHECKPOINTS["m2_arm1.pt"]
    verify_task(args)
    torch.cuda.empty_cache()
    verify_resume(args)
    print("SOURCE_IDX PASS: train [0, 1000), dev [500000, 500500), protected rows 0", flush=True)
    if not args.local_only:
        check_access(args.credentials, dataset_refs(args))


if __name__ == "__main__":
    main()
