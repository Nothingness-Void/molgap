"""CPU invariance checks and locked split-worker RTX 5060 smoke."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import torch
from torch_geometric.data import Batch, Data

from molgap.distillation import atomic_json_write
from molgap.gptrans_execution_backend import prepare_layout, prepared_forward

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cohorts import DEV_STOP, DEV_START, TRAIN_ROWS
from model import SEED, WEIGHT, JointModel, PositionHead, backbone
from train import ARMS, PASSES

LOCK = Path("D:/molgap-artifacts/.rtx5060.lock")


@torch.inference_mode()
def cpu_checks():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model = JointModel().eval()
    head = PositionHead(256, model.backbone.pair_channels).eval()
    graphs = []
    for count in (4, 3):
        edges = torch.arange(count - 1)
        edges = torch.stack((torch.cat((edges, edges + 1)), torch.cat((edges + 1, edges))))
        graphs.append(Data(x=torch.zeros((count, 9), dtype=torch.long), edge_index=edges,
                           edge_attr=torch.zeros((edges.shape[1], 3), dtype=torch.long)))
    batch = prepare_layout(Batch.from_data_list(graphs))
    real = batch.execution_layout["mask"]
    pairs = (real[:, :, None] & real[:, None, :]).nonzero(as_tuple=True)
    pos = torch.randn(2, 4, 3)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3))
    rotation[:, -1] *= torch.linalg.det(rotation).sign()
    translation = torch.tensor([1.3, -0.7, 2.4])
    # Exercise geometry propagation through a nonzero P1 bias.
    model.distance.mlp[2].weight.normal_(std=0.05)
    _, correction = model(batch, (pos, pairs), head)
    _, translated = model(batch, (pos + translation, pairs), head)
    _, rotated = model(batch, (pos @ rotation.T + translation, pairs), head)
    translation_error = float((translated - correction).norm())
    rotation_error = float((rotated - correction @ rotation.T).norm())
    clean = backbone().eval()
    clean.load_state_dict(model.backbone.state_dict(), strict=True)
    equal = torch.equal(model(batch, head=head), prepared_forward(clean, batch))
    if max(translation_error, rotation_error) >= 1e-5 or not equal or not correction.abs().any():
        raise ValueError(f"CPU invariance failed: {translation_error=}, {rotation_error=}, {equal=}")
    return dict(translation_error_l2=translation_error, rotation_translation_error_l2=rotation_error,
                pure_2d_reload_bitwise=equal)


@contextmanager
def rtx_lock():
    print(f"Waiting for exclusive RTX lock at {LOCK}", flush=True)
    while True:
        try:
            handle = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stamp = LOCK.stat()
                if time.time() - stamp.st_mtime > 1800:
                    content = json.loads(LOCK.read_text(encoding="utf-8"))
                    pid = content["pid"] if isinstance(content, dict) else content
                    if isinstance(pid, int) and not psutil.pid_exists(pid) and LOCK.stat() == stamp:
                        LOCK.unlink()
                        continue
            except (FileNotFoundError, json.JSONDecodeError):
                pass
            time.sleep(5)
        else:
            break
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(dict(pid=os.getpid(), experiment="stage1c"), stream)
        print("Acquired exclusive RTX lock", flush=True)
        yield
    finally:
        LOCK.unlink()


def gate(root):
    cpu = json.loads((root / "cpu-checks.json").read_bytes())
    smoke = json.loads((root / "smoke-fp32" / "summary.json").read_bytes())
    if (max(cpu["translation_error_l2"], cpu["rotation_translation_error_l2"]) >= 1e-5
            or not cpu["pure_2d_reload_bitwise"] or set(smoke) != set(ARMS)
            or len({item["initialization_sha256"] for item in smoke.values()}) != 1):
        raise ValueError("CPU or arm coverage check failed")
    walls = []
    for arm in ARMS:
        item = smoke[arm]
        first, second = item["passes"]
        if (not item["finite_gradients_all_updates"] or not item["pure_2d_reload_bitwise"]
                or item["precision"] != "FP32" or item["device"] != "NVIDIA GeForce RTX 5060"
                or item["peak_reserved_bytes"] >= 7_500_000_000
                or any(row["train_rows"] != TRAIN_ROWS or row["joint_rows"] != 49_920 for row in (first, second))
                or second["normalized_gap_l1"] >= first["normalized_gap_l1"]):
            raise ValueError(f"FP32 smoke gate failed for {arm}")
        if arm == ARMS[1] and (second["coordinate_mse"] >= 0.99 * first["coordinate_mse"]
                or any(WEIGHT * row["coordinate_mse"] >= row["normalized_gap_l1"] for row in (first, second))):
            raise ValueError("Coordinate MSE must fall by at least 1% and its weighted term must stay below gap L1")
        walls.extend(row["wall_seconds"] for row in (first, second))
    decision = json.loads((root / "smoke-fp32" / "decision.json").read_bytes())
    if (decision["pass_index"], decision["dev_rows"]) != (2, [DEV_START, DEV_STOP]):
        raise ValueError("Split-call finalizer did not verify the smoke endpoint")
    estimate = ((max(walls) + 2) * 2.5 * PASSES + 300) / 3600
    if estimate > 3.5:
        raise ValueError(f"Estimated T4x2 walltime exceeds 3.5 h: {estimate:.2f} h")
    return dict(t4_estimated_hours=estimate, gpu_parallelism=2, slowdown_factor=2.5,
                checkpoint_seconds_per_pass=2, startup_seconds=300,
                initialization_sha256=smoke[ARMS[0]]["initialization_sha256"],
                coordinate_sha256=smoke[ARMS[0]]["dataset"]["coordinate_sha256"])


def smoke(root, train):
    evidence = cpu_checks()
    atomic_json_write(evidence, root / "cpu-checks.json")
    print(json.dumps(evidence), flush=True)
    repo = HERE.parents[1]
    entry = (HERE / "train.py").relative_to(repo).as_posix()
    command = [sys.executable, str(repo / "platforms" / "local" / "run.py"),
               "--script", entry, "--", "--dev", str(root / "fixed-dev"),
               "--output", str(root / "smoke-fp32")]
    with rtx_lock():
        for arm in ARMS:
            subprocess.run([*command, "--arm", arm, "--train", str(train), "--coords",
                            str(root / "coordinate-dataset"), "--smoke"], cwd=repo, check=True)
    subprocess.run([*command, "--finalize-only"], cwd=repo, check=True)
    release = gate(root)
    atomic_json_write(release, root / "smoke-gate.json")
    print(json.dumps(release), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--train", type=Path)
    args = parser.parse_args()
    if args.train:
        smoke(args.root, args.train)
    else:
        result = cpu_checks()
        atomic_json_write(result, args.root / "cpu-checks.json")
        print(json.dumps(result), flush=True)
