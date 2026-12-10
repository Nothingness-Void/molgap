"""Finetune one DeMol3D arm on frozen stochastic M1 distances and save pure-2D dev predictions."""
from engine import Engine, add_data_args, atomic_json_write, finish, install_stop, load_config, load_data, merge_args, preflight

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from demol3d import DeMol3D
from eval_gates import M1_LOCAL, dev_truth, gap_mae_mev, gate3_inference, gate3_metrics, load_sampler
from m1_models import weight_hash
from sidecar import DEV_START, DEV_STOP, TRAIN_ROWS, alignment_audit, sha256_file, to_device_pure2d
from stage2_train import ARMS, Stage2Task


class Stage3Task(Stage2Task):
    def __init__(self, cfg, norm, dev_batches, *, model, sampler, arm, stage2_sha):
        super().__init__(cfg, norm, dev_batches, model=model, arm=arm)
        self.sampler, self.stage2_sha = sampler, stage2_sha

    def identity(self):
        return dict(stage="stage3", arm=self.arm, m1_sha256=self.sampler.sha,
                    stage2_checkpoint_sha256=self.stage2_sha, norm=self.norm)

    def distances(self, batch, step):
        return self.sampler.distances(to_device_pure2d(batch), stochastic=True, mode=self.cfg["train_dist_mode"])

    def evaluate(self):
        return dict(dev_k1_mae_meV=gap_mae_mev(self.model, self.dev, self.norm,
                                               lambda b: self.sampler.distances(b, stochastic=False), pure2d=True))


def cloud_eval(eng, task, truth, m1_path, final):
    inference = gate3_inference(task.sampler, task.model, task.dev, task.norm)
    metrics, preds = gate3_metrics(truth, inference)
    record = dict(eng.identity["task"], m3_weight_sha256=weight_hash(task.model),
                  m1_unchanged=task.sampler.assert_unchanged(), **metrics)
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
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--m1", type=Path, default=M1_LOCAL)
    parser.add_argument("--m2", required=True, type=Path, help="Stage 2 final_ema.pt")
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--smoke", action="store_true", help="Allow a failed Gate 2 on a reduced train/dev cohort")
    parser.add_argument("--cloud-eval", action="store_true", help="Write raw pure-2D dev draws (default)")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args(argv)
    stop = install_stop()
    cfg = merge_args(load_config("stage3"), args)
    saved = torch.load(args.m2, map_location="cpu", weights_only=True)
    identity = saved["identity"]
    if identity["task"]["stage"] != "stage2" or identity["task"]["arm"] != args.arm:
        raise ValueError("Stage 2 checkpoint belongs to a different arm")
    if any(identity[key] != cfg[key] for key in ("rows", "dev_rows")):
        raise ValueError("Stage 2 checkpoint belongs to a different cohort")
    gate = json.loads(args.m2.with_name("gate2.json").read_bytes())
    diagnostic = (args.smoke and args.rows is not None and args.rows < TRAIN_ROWS
                  and args.dev_rows is not None and args.dev_rows < DEV_STOP - DEV_START)
    if not (diagnostic or gate["pass"]):
        raise ValueError("Stage 3 requires a passing Gate 2, or --smoke with explicit reduced row counts")
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    if tuple(identity["task"]["norm"]) != norm:
        raise ValueError("Stage 2/3 target normalization differs")
    torch.manual_seed(cfg["seed"])
    batches, development = train.batches(cfg["batch_size"], cfg["seed"]), dev.batches(cfg["batch_size"])
    report = alignment_audit(train, dev, batches, development, cfg["seed"])
    del train, dev
    model = DeMol3D(use_through_space=ARMS[args.arm]).cuda()
    model.load_state_dict(saved["model"])
    if weight_hash(model) != gate["m2_weight_sha256"]:
        raise ValueError("Stage 2 checkpoint weights differ from the Gate 2 record")
    del saved
    sampler = load_sampler(args.m1)
    task = Stage3Task(cfg, norm, development, model=model, sampler=sampler, arm=args.arm, stage2_sha=sha256_file(args.m2))
    eng = Engine(task, cfg, args.out / args.arm)
    eng.session_started = started
    eng.guard()
    atomic_json_write(report, eng.out / "alignment.json")
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    code = finish(eng, batches, args, stop)
    if code == 0:
        final = eng.out / "final_ema.pt"
        model.load_state_dict(torch.load(final, map_location="cpu", weights_only=True)["model"])
        cloud_eval(eng, task, dev_truth(development), args.m1, final)
        (eng.out / "PAUSED.json").unlink(missing_ok=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

