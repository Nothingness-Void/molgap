"""Calibrate frozen M1 train sampling while retaining the Stage 3 inference contract."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASELINE = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASELINE))

from engine import Engine, add_data_args, atomic_json_write, install_stop, load_data, merge_args, preflight

import numpy as np
import torch
from torch import nn

from eval_gates import GATE3_SEED, dev_truth, gap_mae_mev, gate3_inference, gate3_metrics, load_ema
from models import FrozenSampler, weight_hash
from molgap.gptrans import DropPath
from molgap.gptrans_execution_hotpath import development_cpu_view
from sidecar import (DEV_START, DEV_STOP, TRAIN_ROWS, centers_to_distance, pair_index, read_json,
                     sha256_file, shortest_paths, to_device_pure2d)
from stage3_train import Stage3Task

CONFIG_PATH = HERE / "train_config.json"
CONFIG = read_json(CONFIG_PATH)
ARMS = CONFIG["arms"]
DROPOUT_COUNT = 49
CHECKPOINTS = {
    "m1.pt": "cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f",
    "m2_arm1.pt": "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68",
}


class CalibratedFrozenSampler(FrozenSampler):
    def __init__(self, m1, temp_ge3, m1_drop_scale):
        super().__init__(m1)
        self.temp_ge3, self.m1_drop_scale = temp_ge3, m1_drop_scale
        self.orig = []
        self.drop_path_orig = []
        for module in m1.modules():
            if isinstance(module, nn.Dropout):
                self.orig.append((module, "p", module.p))
            elif isinstance(module, DropPath):
                self.drop_path_orig.append((module, module.probability))
        assert len(self.orig) == DROPOUT_COUNT and all(value == 0.10 for _, _, value in self.orig), (
            "M1 must have the 49 original p=0.10 modules used in the calibration probe"
        )

    def assert_restored(self):
        assert all(getattr(module, field) == value for module, field, value in self.orig), "M1 rates were not restored"
        assert all(m.probability == value for m, value in self.drop_path_orig), "M1's original DropPath schedule changed"
        return True

    @contextmanager
    def training_calibration(self):
        self.assert_restored()
        try:
            if self.m1_drop_scale != 1.0:
                for module, field, value in self.orig:
                    setattr(module, field, value * self.m1_drop_scale)
            yield
        finally:
            for module, field, value in self.orig:
                setattr(module, field, value)

    def calibrated_logits(self, logits, batch, graph, i, j):
        spd_ge3 = shortest_paths(batch)[graph, i, j] >= 3
        logits[spd_ge3] = logits[spd_ge3] / self.temp_ge3
        return logits

    @torch.no_grad()
    def distances(self, batch, stochastic=True, mode="sample", calibrated=False):
        if "pos" in batch:
            batch = to_device_pure2d(development_cpu_view(batch), batch.x.device)
        assert "pos" not in batch, "M1 requires a geometry-free batch"
        assert mode in ("argmax", "sample")
        if not calibrated:
            self.assert_restored()
            return super().distances(batch, stochastic, mode)

        assert stochastic, "Calibration is only for stochastic train sampling"
        with self.training_calibration():
            if self.temp_ge3 == 1.0:
                return super().distances(batch, stochastic, mode)
            self.m1.train()
            _, pair = self.m1(batch)
            graph, i, j = pair_index(batch, only_valid=False)
            logits = self.calibrated_logits(self.m1.logits(pair, graph, i, j), batch, graph, i, j)
            bins = logits.argmax(-1) if mode == "argmax" else torch.distributions.Categorical(logits=logits).sample()
            distance = centers_to_distance(bins)
            size, width = batch.execution_layout["mask"].shape
            dense = logits.new_zeros((size, width, width))
            dense[graph, i, j] = distance
            dense[graph, j, i] = distance
            return dense


class ExpBiasTask(Stage3Task):
    def __init__(self, cfg, norm, dev_batches, *, model, sampler, arm):
        dev_batches = [(development_cpu_view(batch), rows) for batch, rows in dev_batches]
        super().__init__(cfg, norm, dev_batches, model=model, sampler=sampler, arm=arm,
                         train_dist_mode=cfg["train_dist_mode"])
        self.train_gap_sum = 0.0
        self.train_graphs = 0

    def identity(self):
        return dict(super().identity(), **ARMS[self.arm], m1_dropout_modules=len(self.sampler.orig),
                    m1_scheduled_drop_path_modules=len(self.sampler.drop_path_orig),
                    expbias_train_sha256=sha256_file(__file__))

    def distances(self, batch, step):
        return self.sampler.distances(batch, stochastic=True, mode=self.train_dist_mode, calibrated=True)

    def loss(self, batch, rows, step):
        loss, metrics = super().loss(batch, rows, step)
        self.train_gap_sum += metrics["gap_l1"] * len(rows)
        self.train_graphs += len(rows)
        return loss, metrics

    def evaluate(self):
        self.sampler.assert_restored()
        self.sampler.assert_unchanged()
        dev = gap_mae_mev(self.model, self.dev, self.norm,
                          lambda batch: self.sampler.distances(batch, stochastic=False, mode="argmax"))
        train_mev = float(self.train_gap_sum / self.train_graphs) * self.norm[1] * 1000
        self.train_gap_sum, self.train_graphs = 0.0, 0
        return dict(dev_k1_mae_meV=dev, train_dev_gap_meV=dev - train_mev,
                    m1_drop_restored=self.sampler.assert_restored(), m1_unchanged=self.sampler.assert_unchanged())


def config_for(args):
    cfg = merge_args({k: v for k, v in CONFIG.items() if k != "arms"}, args)
    return dict(cfg, deterministic=args.deterministic)


def cloud_eval(eng, task, m1_path, final):
    task.sampler.assert_restored()
    task.sampler.assert_unchanged()
    truth = dev_truth(task.dev)
    inference = gate3_inference(task.sampler, task.model, task.dev, task.norm)
    metrics, predictions = gate3_metrics(truth, inference)
    primary = "k8_sample_m1_only_dropout"
    secondary = "k8_sample_m1_m2_dropout"
    record = dict(eng.identity["task"], **metrics, m3_weight_sha256=weight_hash(task.model),
                  primary_metric=f"mae_{primary}_mean_meV",
                  m1_checkpoint_sha256=sha256_file(m1_path), m3_checkpoint_sha256=sha256_file(final),
                  gate3_seeds={"k1": GATE3_SEED, secondary: GATE3_SEED + 1, primary: GATE3_SEED + 2},
                  m1_drop_restored=task.sampler.assert_restored(), m1_unchanged=task.sampler.assert_unchanged())
    draws = {f"{label}_draws_eV": values for label, values in inference[0].items()}
    temporary = eng.out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temporary, source_idx=np.arange(DEV_START, DEV_START + len(truth)), truth_eV=truth,
                        k1=predictions["k1_single"], **{label: predictions[f"{label}_mean"] for label in (primary, secondary)},
                        metadata_json=json.dumps(record), **predictions, **draws)
    temporary.replace(eng.out / "dev_predictions.npz")
    atomic_json_write(record, eng.out / "gate3_cloud.json")
    print("GATE3_CLOUD " + json.dumps(record), flush=True)


def run_arm(args, cfg, train, dev, norm, stop):
    if cfg["deterministic"]:
        torch.use_deterministic_algorithms(True)
    sampler = CalibratedFrozenSampler(load_ema("m1", args.m1), **ARMS[args.arm])
    m2 = load_ema("m2", args.m2)
    task = ExpBiasTask(cfg, norm, dev.batches(cfg["batch_size"]), model=m2, sampler=sampler, arm=args.arm)
    eng = Engine(task, cfg, args.out / args.arm)
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    done = eng.run(batches, wall_seconds=args.wall_seconds, stop=stop(eng))
    if done:
        final = eng.out / "final_ema.pt"
        m2.load_state_dict(torch.load(final, map_location="cpu", weights_only=True)["model"], strict=True)
        cloud_eval(eng, task, args.m1, final)
        (eng.out / "PAUSED.json").unlink(missing_ok=True)
    return 0 if done else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--m1", required=True, type=Path)
    parser.add_argument("--m2", required=True, type=Path)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    for field, limit in (("rows", TRAIN_ROWS), ("dev_rows", DEV_STOP - DEV_START), ("passes", CONFIG["passes"])):
        value = getattr(args, field)
        if value is not None and not 1 <= value <= limit:
            parser.error(f"--{field.replace('_', '-')} must be between 1 and {limit}")
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    stop = install_stop()
    train, dev, norm = load_data(args)
    return run_arm(args, config_for(args), train, dev, norm, lambda eng: stop)


if __name__ == "__main__":
    sys.exit(main())
