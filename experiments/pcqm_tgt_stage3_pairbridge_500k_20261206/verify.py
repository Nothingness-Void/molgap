"""Verify both Experiment E arms on 256 train and 64 development rows on RTX 5060."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from copy import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pairbridge_train as trainer

import numpy as np
import torch
from build_kaggle_pairbridge import OUTPUT, DATASETS, KERNEL
from eval_gates import load_ema
from sidecar import DEV_START, sha256_file, shortest_paths
from molgap.research_memory.schemas import validate_trajectory

TRAIN_ROWS, DEV_ROWS = 256, 64
INTERRUPTED = 75


@torch.no_grad()
def check_zero_init(task, m2_path):
    cpu, _ = task.dev[0]
    batch = trainer.topology_on_device(cpu)
    assert "pos" not in batch and "pos" in cpu
    model = task.model.eval()
    bare = load_ema("m2", m2_path).eval()
    mask = batch.execution_layout["mask"]
    calls = []
    hook = task.sampler.m1.register_forward_hook(lambda *_: calls.append(1))
    distance, pair = task.sampler.sample_with_pair(batch, False)
    hook.remove()
    assert len(calls) == 1 and not pair.requires_grad
    assert pair.shape == (len(mask), 32, mask.shape[1] + 1, mask.shape[1] + 1)
    base_delta = bare.dist_in(distance, mask)
    delta = model.dist_in(distance, mask) + model.pair_bridge(pair, mask)
    base_outputs = bare(batch, delta=base_delta)
    bridge_outputs = model(batch, delta=delta)
    max_diff = max(float((base - out).abs().max()) for base, out in zip(base_outputs, bridge_outputs))
    assert max_diff == 0.0
    for base, out in zip(base_outputs, bridge_outputs):
        assert torch.equal(base.view(torch.int32), out.view(torch.int32))
    print(f"{task.arm} STEP_0 max_diff={max_diff:.1f} M1_forwards={len(calls)}", flush=True)


@torch.no_grad()
def check_trained_bridge(task):
    cpu, rows = task.dev[0]
    batch = trainer.topology_on_device(cpu)
    mask = batch.execution_layout["mask"]
    _, pair = task.sampler.sample_with_pair(batch, False)
    real = mask[:, :, None] & mask[:, None, :]
    far = (real & (shortest_paths(batch) >= 3)).triu(diagonal=1)
    assert torch.equal(trainer.far_pairs(batch), far) and (~real).any()
    for training in (False, True):
        task.model.train(training)
        residual = task.model.pair_bridge(pair, mask)
        assert torch.count_nonzero(residual) > 0
        assert torch.count_nonzero(residual.diagonal(dim1=2, dim2=3)) == 0
        assert torch.count_nonzero(residual.permute(0, 2, 3, 1)[~real]) == 0
        assert torch.equal(residual, residual.transpose(2, 3))

    mutated = copy(cpu)
    mutated.pos = torch.full_like(cpu.pos, float("nan"))
    original = task.dev
    for label, draws, mode, m2_dropout in trainer.K_CONFIGS:
        torch.manual_seed(42)
        base, _, _ = trainer.predictions(task, draws, mode, m2_dropout)
        task.dev = [(mutated, rows)]
        torch.manual_seed(42)
        changed, _, _ = trainer.predictions(task, draws, mode, m2_dropout)
        task.dev = original
        assert task.model.training == (draws > 1 and m2_dropout)
        assert task.model.pair_bridge.dropout.training == task.model.training
        assert task.sampler.m1.training == (draws > 1)
        np.testing.assert_array_equal(base.view(np.uint32), changed.view(np.uint32))
        print(f"{task.arm} PURE_2D {label} max_diff={np.max(np.abs(base - changed)):.1f}", flush=True)
    assert task.sampler.assert_unchanged()
    assert all(p.grad is None and not p.requires_grad for p in task.sampler.m1.parameters())
    print(f"{task.arm} MASK_SYMMETRY train_and_eval PASS", flush=True)


def run_worker(args):
    cloud_eval = trainer.cloud_eval

    class AuditedEngine(trainer.BridgeEngine):
        def __init__(self, task, cfg, out):
            super().__init__(task, cfg, out)
            assert torch.are_deterministic_algorithms_enabled()
            if args.worker == "resume":
                assert self.completed == 1
                self.check_lrs(self.lr_at(0))
            if args.worker == "full":
                m2_path, _ = trainer.CHECKPOINTS["m2"]
                check_zero_init(task, trainer.ARTIFACTS / m2_path)
            self.optimizer.register_step_pre_hook(self.audit_update)

        def check_lrs(self, expected):
            base, bridge = self.optimizer.param_groups
            assert base["lr"] == expected and bridge["lr"] == 3 * expected
            assert base["weight_decay"] == bridge["weight_decay"] == 0.05
            return base["lr"], bridge["lr"]

        def audit_update(self, optimizer, args, kwargs):
            rates = self.check_lrs(self.lr_at(self.completed))
            grad = self.model.pair_bridge.proj.weight.grad
            assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
            print(f"{self.task.arm} UPDATE pass={self.completed + 1} "
                  f"base_lr={rates[0]:.9g} bridge_lr={rates[1]:.9g} grad_l2={float(grad.norm()):.9g}", flush=True)

        def seed_pass(self, epoch):
            if args.worker == "kill" and epoch == 1:
                os._exit(INTERRUPTED)
            super().seed_pass(epoch)

    def audited_eval(eng, task, m1_path, final):
        cloud_eval(eng, task, m1_path, final)
        if args.worker == "full":
            check_trained_bridge(task)

    trainer.BridgeEngine = AuditedEngine
    trainer.cloud_eval = audited_eval
    return trainer.main(["--arm", args.arm, "--out", str(args.out), "--ready-file", str(args.out / "ready"),
                         "--rows", str(TRAIN_ROWS), "--dev-rows", str(DEV_ROWS), "--passes", "2", "--deterministic"])


def load_checkpoint(output, name):
    return torch.load(output / name, map_location="cpu", weights_only=False)


def check_results(arm, full, resumed):
    expected_keys = ("k1", "k8_sample_m1_only_dropout", "k8_sample_m1_m2_dropout")
    saved = load_checkpoint(full, "last_checkpoint.pt")
    recovered = load_checkpoint(resumed, "last_checkpoint.pt")
    final = load_checkpoint(full, "final_ema.pt")
    recovered_final = load_checkpoint(resumed, "final_ema.pt")
    assert saved["completed"] == recovered["completed"] == final["passes"] == 2
    assert saved["identity"] == recovered["identity"] == final["identity"] == recovered_final["identity"]
    for key in ("model", "ema", "optimizer"):
        torch.testing.assert_close(saved[key], recovered[key], rtol=0, atol=0)
    torch.testing.assert_close(final["model"], recovered_final["model"], rtol=0, atol=0)
    torch.testing.assert_close(final["model"], saved["ema"], rtol=0, atol=0)
    for key in trainer.BRIDGE_KEYS:
        assert torch.count_nonzero(final["model"][key]) > 0
    first = saved["logs"][0]
    assert first["bridge_norm_ge3_train"] > 0 and first["bridge_norm_ge3_dev"] > 0
    for log in saved["logs"] + recovered["logs"]:
        assert log["m1_unchanged"]
        assert all(np.isfinite(log[key]) for key in ("train_gap_l1", "dev_k1_mae_meV",
                                                     "bridge_norm_ge3_train", "bridge_norm_ge3_dev"))
    gate = json.loads((full / "gate3_cloud.json").read_bytes())
    resumed_gate = json.loads((resumed / "gate3_cloud.json").read_bytes())
    for measured in (gate, resumed_gate):
        assert measured["m1_unchanged"] and measured["bridge_norm_ge3_dev"] > 0
        assert measured["k8_sample_distance_std_angstrom"] > 0
    assert gate["m1_sha256"] == resumed_gate["m1_sha256"]
    with np.load(full / "dev_predictions.npz") as reference, np.load(resumed / "dev_predictions.npz") as replay:
        np.testing.assert_array_equal(reference["source_idx"], np.arange(DEV_START, DEV_START + DEV_ROWS))
        for key in (*expected_keys, "truth_eV", "source_idx", *(f"{k}_draws_eV" for k, *_ in trainer.K_CONFIGS)):
            assert np.isfinite(reference[key]).all()
            np.testing.assert_array_equal(reference[key], replay[key])
    print(f"{arm} KILL_RESUME model/EMA/optimizer/dev_predictions exact "
          f"pass1_train_norm={first['bridge_norm_ge3_train']:.9g} pass1_dev_norm={first['bridge_norm_ge3_dev']:.9g} "
          f"distance_spread_A={gate['k8_sample_distance_std_angstrom']:.9g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("full", "kill", "resume"), help=argparse.SUPPRESS)
    parser.add_argument("--arm", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return run_worker(args)
    validate_trajectory(json.loads((trainer.HERE / "trajectory.json").read_bytes()))
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".verify-pairbridge-", dir=OUTPUT.parent) as directory:
        root = Path(directory)
        for arm in trainer.train_config()["arms"]:
            full, resumed = root / f"{arm}-full", root / f"{arm}-resume"
            full.mkdir()
            resumed.mkdir()
            for mode, out, expected in (("full", full, 0), ("kill", resumed, INTERRUPTED), ("resume", resumed, 0)):
                command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", mode,
                           "--arm", arm, "--out", str(out)]
                proc = subprocess.run(command, check=False)
                assert proc.returncode == expected, (arm, mode, proc.returncode)
                assert (out / "ready").read_text(encoding="utf-8") == "ready"
                if mode == "kill":
                    assert load_checkpoint(out / arm, "last_checkpoint.pt")["completed"] == 1
                    assert not (out / arm / "final_ema.pt").exists()
            check_results(arm, full / arm, resumed / arm)
    subprocess.run([sys.executable, "-B", str(trainer.HERE / "build_kaggle_pairbridge.py"),
                    "--overwrite", "--check-access"], check=True)
    receipt = json.loads((OUTPUT / "build_receipt.json").read_bytes())
    assert receipt["dataset_access_checked"] and not receipt["pushed"]
    assert receipt["kernel"] == KERNEL and receipt["datasets"] == DATASETS
    assert receipt["kernel_py_sha256"] == sha256_file(OUTPUT / "kernel.py")
    print("VERIFY PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
