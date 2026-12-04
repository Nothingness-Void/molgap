"""Stage 3: finetune M2 against a frozen stochastic M1 (Dropout on, no grad), then pure-2D K=1 / K=8 inference."""
import engine  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from engine import Engine, add_data_args, atomic_json_write, finish, install_stop, load_config, load_data, merge_args, preflight
from eval_gates import dev_truth, gap_mae_mev, gate3, gate3_inference, gate3_metrics, load_ema
from models import FrozenSampler, weight_hash
from sidecar import DEV_START, DEV_STOP, TRAIN_ROWS, sha256_file
from stage2_train import Stage2Task


class Stage3Task(Stage2Task):
    def __init__(self, cfg, norm, dev_batches, *, model, sampler, arm, train_dist_mode):
        super().__init__(cfg, norm, dev_batches, model=model, sampler=sampler, m1_sha=sampler.sha, arm=arm)
        self.m2_init_sha = weight_hash(model)
        self.train_dist_mode = train_dist_mode

    def identity(self):
        return dict(stage="stage3", arm=self.arm, m1_sha256=self.m1_sha, m2_init_sha256=self.m2_init_sha,
                    train_dist_mode=self.train_dist_mode, lambda_denoise=self.cfg["lambda_denoise"],
                    lr=self.cfg["lr"], norm=self.norm,
                    stage2_train_sha256=sha256_file(Path(__file__).with_name("stage2_train.py")),
                    stage3_train_sha256=sha256_file(__file__))

    def distances(self, batch, step):
        return self.sampler.distances(batch, stochastic=True, mode=self.train_dist_mode)

    def evaluate(self):
        """Per-pass K=1 deterministic pure-2D dev MAE (the K=8 gate runs once at the end)."""
        return dict(dev_k1_mae_meV=gap_mae_mev(self.model, self.dev, self.norm,
                                               lambda b: self.sampler.distances(b, stochastic=False)),
                    m1_unchanged=self.sampler.assert_unchanged())


def cloud_eval(eng, task, truth, m1_path, final):
    inference = gate3_inference(task.sampler, task.model, task.dev, task.norm)
    metrics, preds = gate3_metrics(truth, inference)
    task.sampler.assert_unchanged()
    record = dict(eng.identity["task"], m3_weight_sha256=weight_hash(task.model), **metrics)
    record.update(m1_checkpoint_sha256=sha256_file(m1_path), m3_checkpoint_sha256=sha256_file(final))
    draws = {f"{label}_draws_eV": values for label, values in inference[0].items()}
    path = eng.out / "dev_predictions.npz"
    temporary = eng.out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temporary, source_idx=np.arange(DEV_START, DEV_START + len(truth)), truth_eV=truth,
                        metadata_json=json.dumps(record), **preds, **draws)
    temporary.replace(path)
    atomic_json_write(record, eng.out / "gate3_cloud.json")
    print("GATE3_CLOUD " + json.dumps(record), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--m1", required=True, type=str, help="Stage 1 final_ema.pt")
    parser.add_argument("--m2", required=True, type=str, help="Stage 2 final_ema.pt")
    parser.add_argument("--stage2-lr", type=float, default=None)
    parser.add_argument("--arm", default="M3")
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--train-dist-mode", choices=("argmax", "sample"), default="argmax")
    parser.add_argument("--cloud-eval", action="store_true", help="Write pure-2D predictions and cloud metrics for desktop Gate 3")
    args = parser.parse_args(argv)
    if Path(args.arm).name != args.arm or args.arm in ("", ".", "..") or "/" in args.arm or "\\" in args.arm:
        parser.error("--arm must be a single directory name")
    if args.rows is not None and not 1 <= args.rows <= TRAIN_ROWS:
        parser.error(f"--rows must be between 1 and {TRAIN_ROWS}")
    if args.dev_rows is not None and not 1 <= args.dev_rows <= DEV_STOP - DEV_START:
        parser.error(f"--dev-rows must be between 1 and {DEV_STOP - DEV_START}")
    if args.passes is not None and args.passes < 1:
        parser.error("--passes must be positive")
    cfg = merge_args(load_config("stage3"), args)
    cfg["lr"] = (args.stage2_lr or cfg["lr"]) * cfg["lr_multiplier"]
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    sampler = FrozenSampler(load_ema("m1", args.m1))
    m2 = load_ema("m2", args.m2)
    dev_batches = dev.batches(cfg["batch_size"])
    task = Stage3Task(cfg, norm, dev_batches, model=m2, sampler=sampler, arm=args.arm, train_dist_mode=args.train_dist_mode)
    eng = Engine(task, cfg, args.out / args.arm)
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    stop = install_stop()
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    code = finish(eng, task, batches, args, stop)
    if code == 0:
        sampler.assert_unchanged()
        final = eng.out / "final_ema.pt"
        m2.load_state_dict(torch.load(final, map_location="cpu", weights_only=False)["model"], strict=True)
        truth = dev_truth(dev_batches)
        if args.cloud_eval:
            cloud_eval(eng, task, truth, args.m1, final)
        else:
            out, _ = gate3(sampler, m2, dev_batches, truth, norm)
            out["m1_sha256"] = sampler.sha
            atomic_json_write(out, eng.out / "gate3.json")
        (eng.out / "PAUSED.json").unlink(missing_ok=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
