"""Run frozen-front C1 with the pair lane's predeclared two-half CE schedule."""
import argparse
import json
import shutil
from pathlib import Path

import exrbf_train as owner
from indep_common import patch_backbone
import numpy as np
import torch
from engine import atomic_json_write, install_stop
from schedules import weights
from sidecar import Cohort, sha256_file


FIRST_DEV_ROW = 501000
DEV_STOP = 550000
INIT_SHA = {
    "m1": "f00ebc9888203c730f9dafc8402f1b7000b010ac661bdf2d955e3fa21c196e2f",
    "m2": "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68",
}


class ScheduledEngine(owner.ExpectedEngine):
    def seed_pass(self, epoch):
        super().seed_pass(epoch)
        # Use the absolute pass on resume; never mutate the checkpoint identity.
        strength = self.cfg["denoise_by_pass"][epoch]
        self.task.cfg = dict(self.cfg, lambda_denoise=strength)
        print(f"C1_PASS {epoch + 1} lambda={strength}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    owner.rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ready-file", required=True, type=Path)
    parser.add_argument("--wall-seconds", required=True, type=float)
    args = parser.parse_args()

    schedule = weights(args.out.name)
    cfg = dict(owner.train_config(), denoise_by_pass=schedule, deterministic=False)
    del cfg["lambda_denoise"]
    if (cfg["passes"], cfg["seed"], cfg["precision"], cfg["batch_size"], owner.NBINS) != (
            len(schedule), 42, "fp32", 256, 64):
        raise ValueError("Unexpected C1 recipe")
    for role, digest in INIT_SHA.items():
        owner.rt.CHECKPOINTS[role] = (str(getattr(args, role)), digest)
    owner.rt.configure_precision(cfg["precision"])
    print("PLATFORM " + json.dumps(owner.rt.hardware()), flush=True)

    shards = owner.rt.load_shards(args)
    train = Cohort(args.fixed, shards, "train")
    dev = Cohort(args.fixed, shards, "development")
    if (train.start, train.num_rows, dev.start, dev.start + dev.num_rows) != (0, 500000, 500000, DEV_STOP):
        raise ValueError("Fixed training or development cohort changed")
    offset = FIRST_DEV_ROW - dev.start
    dev_rows = np.arange(offset, dev.num_rows)
    dev_batches = [(batch, rows - offset) for batch, rows in owner.rt.Batches(
        dev, cfg["batch_size"], rows=dev_rows)]
    identity = {"fixed": sha256_file(args.fixed / "manifest.json"),
                "train_dft": sha256_file(args.train_manifest),
                "dev_dft": sha256_file(args.dev_manifest),
                "scored_rows": [FIRST_DEV_ROW, DEV_STOP],
                "adapter_sha256": sha256_file(Path(__file__)),
                "schedule_sha256": sha256_file(Path(__file__).with_name("schedules.py")),
                "init_file_sha256": INIT_SHA}
    torch.manual_seed(cfg["seed"])
    patch_backbone(cfg["seed"])
    m1 = owner.rt.accepted_model("m1", args.m1)
    m2 = owner.rt.accepted_model("m2", args.m2)
    task = owner.ExpectedTask(cfg, owner.rt.normalization(train), dev_batches, m1, m2,
                              owner.ARMS[0], identity, dev.labels[offset:])
    engine = ScheduledEngine(task, cfg, args.out)
    batches = owner.rt.Batches(train, cfg["batch_size"], cfg["seed"])
    args.ready_file.touch()
    print(f"C1_READY schedule={schedule} resume_pass={engine.completed}", flush=True)
    if not engine.run(batches, wall_seconds=args.wall_seconds, stop=install_stop()):
        return 2

    final = args.out / "final_ema.pt"
    shutil.copyfile(final, args.out / "selected_model.pt")
    task.model.load_state_dict(engine.ema.state_dict(), strict=True)
    task.assert_frozen()
    predictions = owner.predictions(task.m1, task.model, task.dev, task.norm, 1)[0]
    truth = task.truth
    if not np.isfinite(predictions).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite final K=1 predictions or targets")
    record = dict(engine.identity, platform=owner.rt.hardware(), passes=engine.completed,
                  optimizer_steps=engine.completed * len(batches),
                  sample_presentations=engine.completed * train.num_rows,
                  checkpoint_sha256=sha256_file(final),
                  inference_dev_rows=len(truth), frozen_m1_unchanged=True,
                  mae_k1_single_meV=owner.mae_mev(predictions, truth))
    temp = args.out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temp, source_idx=np.arange(FIRST_DEV_ROW, DEV_STOP), truth_eV=truth,
                        k1_single=predictions, metadata_json=json.dumps(record))
    temp.replace(args.out / "dev_predictions.npz")
    atomic_json_write(record, args.out / "gate3_cloud.json")
    (args.out / "PAUSED.json").unlink(missing_ok=True)
    print("C1_FINAL " + json.dumps(record), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
