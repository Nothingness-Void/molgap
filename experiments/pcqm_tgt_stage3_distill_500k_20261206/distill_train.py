"""Distill Stage 3 pair features from a frozen clean-DFT M2."""
import argparse
import json
import sys
from copy import copy
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.path.insert(0, str(BASELINE))

from engine import Engine, add_data_args, finish, install_stop, load_config, load_data, merge_args, preflight

import numpy as np
import torch
from torch.nn import functional as F

from eval_gates import dev_truth, load_ema, pure2d_predictions
from models import FrozenSampler, molecule_mean_ce, weight_hash
from sidecar import DEV_START, DEV_STOP, TRAIN_ROWS, dense_positions, pair_index, read_json, sha256_file, true_bins
from stage3_train import Stage3Task, cloud_eval

CONFIG = read_json(HERE / "train_config.json")
ARMS = CONFIG["arms"]
ARTIFACTS = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204")
M1 = ARTIFACTS / "retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt"
M2 = ARTIFACTS / "retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt"
CHECKPOINTS = {
    "m1.pt": "cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f",
    "m2_arm1.pt": "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68",
}


def config_for(arm, args):
    cfg = merge_args(load_config("stage3"), args)
    cfg["lr"] = load_config("stage2")["lr"] * cfg["lr_multiplier"]
    cfg["lambda_feat"] = ARMS[arm]
    return cfg


def pair_features(pair, graph, i, j):
    table = pair.permute(0, 2, 3, 1)
    sym = 0.5 * (table[graph, i + 1, j + 1] + table[graph, j + 1, i + 1])
    return F.layer_norm(sym, (sym.shape[-1],), weight=None, bias=None)


def grad_norm(term, backbone):
    params = tuple(p for p in backbone.parameters() if p.requires_grad)
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum(g.float().square().sum() for g in grads if g is not None))


def bind_rows(batches, start, stop):
    indices = np.concatenate([rows for _, rows in batches]) + start
    if stop > 3_250_000 or not np.array_equal(np.sort(indices), np.arange(start, stop)):
        raise ValueError(f"Batches must contain exactly source rows [{start}, {stop})")
    for batch, rows in batches:
        batch.source_idx = torch.from_numpy(rows + start)
    return batches


def assert_pure2d(task):
    cpu, rows = task.dev[0]
    probe = copy(cpu)
    probe.pos = torch.full_like(cpu.pos, float("nan"))
    local = np.arange(len(rows))
    clean = pure2d_predictions(task.sampler, task.model, [(cpu, local)], task.norm, 1)
    altered = pure2d_predictions(task.sampler, task.model, [(probe, local)], task.norm, 1)
    torch.testing.assert_close(clean, altered, rtol=0, atol=0)
    return True


class DistillTask(Stage3Task):
    def __init__(self, cfg, norm, dev_batches, *, model, sampler, teacher, arm):
        super().__init__(cfg, norm, dev_batches, model=model, sampler=sampler, arm=arm,
                         train_dist_mode=CONFIG["train_dist_mode"])
        if teacher is model:
            raise ValueError("Teacher and student must be separate M2 instances")
        self.teacher = teacher.requires_grad_(False).eval()
        self.teacher_sha = weight_hash(teacher)
        assert self.teacher_sha == self.m2_init_sha, "Teacher and student must start from the same M2 weights"
        self.grad_ratio_feat = 0.0

    def identity(self):
        return dict(super().identity(), lambda_feat=self.cfg["lambda_feat"], teacher_sha256=self.teacher_sha,
                    distill_train_sha256=sha256_file(__file__))

    @torch.no_grad()
    def teacher_features(self, batch, pairs):
        source = batch.source_idx
        if not bool(((source >= 0) & (source < TRAIN_ROWS)).all()):
            raise ValueError("Clean DFT teacher accepts training rows only")
        assert not self.teacher.training, "Frozen teacher must stay in eval mode"
        pos = dense_positions(batch)
        clean = torch.cdist(pos, pos) * batch.valid_mol[:, None, None]
        _, pair = self.teacher(batch, delta=self.teacher.dist_in(clean, batch.execution_layout["mask"]))
        return pair_features(pair, *pairs).detach()

    def distill_terms(self, batch, step):
        pairs = pair_index(batch, only_valid=True)
        graph = pairs[0]
        target = self.teacher_features(batch, pairs)
        mask = batch.execution_layout["mask"]
        gap, pair = self.model(batch, delta=self.model.dist_in(self.distances(batch, step), mask))
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = (F.l1_loss(gap.float(), (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
        _, bins = true_bins(batch, *pairs)
        denoise, _ = molecule_mean_ce(self.model.logits(pair, *pairs), bins, graph, batch.num_graphs)
        mse = (pair_features(pair, *pairs) - target).square().mean(dim=-1)
        count = torch.bincount(graph, minlength=batch.num_graphs)
        per_mol = mse.new_zeros(batch.num_graphs).index_add_(0, graph, mse) / count.clamp_min(1)
        return gap_l1, denoise, per_mol.sum() / (count > 0).sum().clamp_min(1)

    def loss(self, batch, rows, step):
        if self.cfg["lambda_feat"] == 0:
            return super().loss(batch, rows, step)
        gap, denoise, feat = self.distill_terms(batch, step)
        weighted_feat = self.cfg["lambda_feat"] * feat
        if step % 1_000_000 == 0:
            # The first train batch of each pass supplies the diagnostic on its actual update graph.
            main_norm = grad_norm(gap, self.model.backbone)
            feat_norm = grad_norm(weighted_feat, self.model.backbone)
            self.grad_ratio_feat = float(feat_norm / main_norm.clamp_min(1e-12))
            if not np.isfinite(self.grad_ratio_feat):
                raise RuntimeError("Non-finite feature gradient ratio")
        return gap + self.cfg["lambda_denoise"] * denoise + weighted_feat, {
            "gap_l1": gap.detach(), "denoise_ce": denoise.detach(), "feat_mse": feat.detach(),
        }

    def assert_teacher_unchanged(self):
        assert not self.teacher.training and all(not p.requires_grad for p in self.teacher.parameters())
        assert weight_hash(self.teacher) == self.teacher_sha, "Frozen teacher weights changed"
        return True

    def evaluate(self):
        pred = pure2d_predictions(self.sampler, self.model, self.dev, self.norm, 1)
        mae = float((pred[0] - torch.from_numpy(dev_truth(self.dev))).abs().mean()) * 1000
        return dict(dev_k1_mae_meV=mae, grad_ratio_feat=self.grad_ratio_feat,
                    teacher_unchanged=self.assert_teacher_unchanged(), m1_unchanged=self.sampler.assert_unchanged())


def make_task(cfg, norm, dev, arm, m1, m2):
    return DistillTask(cfg, norm, dev, model=load_ema("m2", m2), sampler=FrozenSampler(load_ema("m1", m1)),
                       teacher=load_ema("m2", m2), arm=arm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--m1", type=Path, default=M1)
    parser.add_argument("--m2", type=Path, default=M2)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    if args.rows is not None or args.dev_rows is not None or args.passes is not None:
        parser.error("Use verify.py for local slices. The training entry point runs the full 20-pass contract.")
    cfg = config_for(args.arm, args)
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    train_batches = bind_rows(train.batches(cfg["batch_size"], cfg["seed"]), 0, TRAIN_ROWS)
    dev_batches = bind_rows(dev.batches(cfg["batch_size"]), DEV_START, DEV_STOP)
    for batch, _ in dev_batches:
        batch.pos = torch.zeros_like(batch.pos)
    del train, dev
    cfg["train_manifest_sha256"] = sha256_file(args.train_manifest)
    cfg["dev_manifest_sha256"] = sha256_file(args.dev_manifest)
    task = make_task(cfg, norm, dev_batches, args.arm, args.m1, args.m2)
    eng = Engine(task, cfg, args.out / args.arm)
    stop = install_stop()
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    code = finish(eng, task, train_batches, args, stop)
    if code == 0:
        final = eng.out / "final_ema.pt"
        task.model.load_state_dict(torch.load(final, map_location="cpu", weights_only=True)["model"], strict=True)
        checks = dict(pure2d_invariant=assert_pure2d(task), m1_unchanged=task.sampler.assert_unchanged(),
                      teacher_unchanged=task.assert_teacher_unchanged())
        eng.identity = dict(eng.identity, task=dict(eng.identity["task"], **checks))
        cloud_eval(eng, task, dev_truth(dev_batches), args.m1, final)
        task.assert_teacher_unchanged()
        (eng.out / "PAUSED.json").unlink(missing_ok=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
