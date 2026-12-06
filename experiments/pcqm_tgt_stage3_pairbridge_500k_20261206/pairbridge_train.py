"""Stage 3 finetuning with a residual from frozen M1 pair features."""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")
sys.dont_write_bytecode = True
sys.path[:0] = [str(BASELINE), str(HERE.parents[1] / "src")]

import engine  # Sets CUBLAS_WORKSPACE_CONFIG before torch.
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_gates import GATE3_SEED, K_CONFIGS, dev_truth, gate3_metrics, load_ema
from models import FrozenSampler, TGTNet, molecule_mean_ce, weight_hash
from sidecar import (DEV_START, DEV_STOP, TRAIN_ROWS, centers_to_distance, pair_index, sha256_file,
                     to_device_pure2d, true_bins)
from stage2_train import Stage2Task

ARTIFACTS = Path("D:/molgap-artifacts/tgt-neural-dist-500k-20261204")
CHECKPOINTS = {
    "m1": ("retrieved_stage1_v2/tgt_m1_500k/M1_molmean/final_ema.pt",
           "cf926dfea29abd3f60d989763c8995dfbc18f88bd754d4a78be8e5033bab1f4f"),
    "m2": ("retrieved_stage2_v1/tgt_m2_500k/M2_sigma015/final_ema.pt",
           "00165a4ebf9dfad9b41bc61e38769d4bd91c3b24867e9035ab50093829616e68"),
}
BRIDGE_KEYS = {"pair_bridge.proj.weight", "pair_bridge.proj.bias"}
HEADLINE = "k8_sample_m1_only_dropout"


def train_config():
    return json.loads((HERE / "train_config.json").read_text(encoding="utf-8"))


class PairBridge(nn.Module):
    def __init__(self, channels=32, dropout=0.0):
        super().__init__()
        self.proj = nn.Linear(channels, channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.dropout = nn.Dropout(dropout)

    def features(self, pair_m1):
        p = pair_m1[:, :, 1:, 1:].permute(0, 2, 3, 1)
        p = 0.5 * (p + p.transpose(1, 2))
        p = F.layer_norm(p, (self.proj.in_features,))
        p = self.dropout(p)
        if self.dropout.training and self.dropout.p:
            # Use one sampled dropout mask for both directions of each pair.
            upper = torch.ones(p.shape[1:3], device=p.device, dtype=torch.bool).triu()
            p = torch.where(upper[None, :, :, None], p, p.transpose(1, 2))
        return p

    def project(self, p, mask):
        diagonal = torch.eye(mask.shape[1], device=mask.device, dtype=torch.bool)
        real = mask[:, :, None] & mask[:, None, :] & ~diagonal
        return self.proj(p).masked_fill(~real[..., None], 0.0).permute(0, 3, 1, 2)

    def forward(self, pair_m1, mask):
        return self.project(self.features(pair_m1), mask)


class BridgedTGTNet(TGTNet):
    def __init__(self, bridge_dropout):
        super().__init__("m2")
        assert self.backbone.pair_channels == 32
        self.pair_bridge = PairBridge(dropout=bridge_dropout)

    def load_stage2(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        missing, unexpected = self.load_state_dict(saved["model"], strict=False)
        assert set(missing) == BRIDGE_KEYS and unexpected == [], (missing, unexpected)
        assert all(torch.count_nonzero(p).item() == 0 for p in self.pair_bridge.parameters())


class BridgeSampler(FrozenSampler):
    @torch.no_grad()
    def sample_with_pair(self, batch, stochastic=True, mode="argmax"):
        assert mode in ("argmax", "sample")
        self.m1.train(stochastic)
        _, pair = self.m1(batch)
        mask = batch.execution_layout["mask"]
        g, i, j = pair_index(batch, only_valid=False)
        logits = self.m1.logits(pair, g, i, j)
        bins = logits.argmax(-1) if mode == "argmax" else torch.distributions.Categorical(logits=logits).sample()
        values = centers_to_distance(bins)
        distance = values.new_zeros((*mask.shape, mask.shape[1]))
        distance[g, i, j] = distance[g, j, i] = values
        return distance, pair.detach()

    def distances(self, batch, stochastic=True, mode="argmax"):
        return self.sample_with_pair(batch, stochastic, mode)[0]


def topology_on_device(cpu, device="cuda"):
    batch = to_device_pure2d(cpu, device)
    # The shared transfer allowlist leaves omitted PyG attributes on the host.
    del batch.pos
    return batch


def far_pairs(batch):
    """Real i < j pairs outside one- and two-bond reach, including disconnected pairs."""
    layout = batch.execution_layout
    mask = layout["mask"]
    adjacency = torch.zeros((*mask.shape, mask.shape[1]), device=mask.device)
    adjacency[layout["edges"]] = 1
    near = adjacency.bool() | (torch.bmm(adjacency, adjacency) > 0)
    return (mask[:, :, None] & mask[:, None, :] & ~near).triu(diagonal=1)


class BridgeTask(Stage2Task):
    def __init__(self, cfg, norm, dev_batches, *, model, sampler, arm):
        super().__init__(cfg, norm, dev_batches, model=model, sampler=sampler, m1_sha=sampler.sha, arm=arm)
        self.m2_init_sha = weight_hash(model)
        self.train_norm_sum = torch.zeros((), device="cuda", dtype=torch.float64)
        self.train_pair_count = torch.zeros((), device="cuda", dtype=torch.int64)

    def identity(self):
        return dict(stage="stage3_pairbridge", arm=self.arm, m1_sha256=self.m1_sha,
                    m2_init_sha256=self.m2_init_sha, norm=self.norm,
                    stage2_train_sha256=sha256_file(BASELINE / "stage2_train.py"),
                    pairbridge_train_sha256=sha256_file(__file__))

    def terms(self, batch, step):
        topology = topology_on_device(batch)
        mask = topology.execution_layout["mask"]
        distance, pair_m1 = self.sampler.sample_with_pair(topology, True, self.cfg["train_dist_mode"])
        bridge = self.model.pair_bridge
        features = bridge.features(pair_m1)
        residual = bridge.project(features, mask)
        self.train_pairs = features.detach(), far_pairs(topology)
        gap, pair = self.model(topology, delta=self.model.dist_in(distance, mask) + residual)
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = (F.l1_loss(gap.float(), (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        return gap_l1, denoise

    @torch.no_grad()
    def record_train_norm(self):
        features, far = self.train_pairs
        del self.train_pairs
        # Project the exact inputs from the training forward with the updated weights.
        residual = self.model.pair_bridge.proj(features[far])
        self.train_norm_sum += residual.norm(dim=-1).sum(dtype=torch.float64)
        self.train_pair_count += len(residual)

    def evaluate(self):
        raw, dev_norm, _ = predictions(self, 1, "argmax", False)
        result = dict(dev_k1_mae_meV=float(np.abs(raw[0] - dev_truth(self.dev)).mean() * 1000),
                      bridge_norm_ge3_train=float(self.train_norm_sum / self.train_pair_count.clamp_min(1)),
                      bridge_norm_ge3_dev=dev_norm, m1_unchanged=self.sampler.assert_unchanged())
        self.train_norm_sum.zero_()
        self.train_pair_count.zero_()
        return result


class BridgeEngine(engine.Engine):
    def __init__(self, task, cfg, out):
        super().__init__(task, cfg, out)
        if self.completed == 0:
            self.split_groups()

    def split_groups(self):
        bridge = list(self.model.pair_bridge.parameters())
        bridge_ids = {id(p) for p in bridge}
        base = self.optimizer.param_groups[0]
        base["params"] = [p for p in base["params"] if id(p) not in bridge_ids]
        base["lr_mult"] = 1.0
        mult = self.cfg["bridge_lr_mult"]
        self.optimizer.add_param_group(dict(params=bridge, lr=base["lr"] * mult, lr_mult=mult))

    def resume(self):
        self.split_groups()
        super().resume()

    def step(self, batch, rows, epoch, index, global_step):
        base, bridge = self.optimizer.param_groups
        bridge["lr"] = base["lr"] * bridge["lr_mult"]
        result = super().step(batch, rows, epoch, index, global_step)
        self.task.record_train_norm()
        return result


@torch.no_grad()
def predictions(task, draws, mode, m2_dropout, *, measure_spread=False):
    model, sampler = task.model, task.sampler
    mean, std = task.norm
    stochastic = draws > 1
    model.train(stochastic and m2_dropout)
    raw = torch.empty(draws, sum(len(rows) for _, rows in task.dev))
    norm_sum = spread_sum = 0.0
    norm_count = spread_count = 0
    for batch_index, (cpu, rows) in enumerate(task.dev):
        batch = topology_on_device(cpu)
        mask = batch.execution_layout["mask"]
        spread_indices = pair_index(batch, only_valid=False) if measure_spread and batch_index % 10 == 0 else None
        sampled_pairs = []
        for draw in range(draws):
            distance, pair = sampler.sample_with_pair(batch, stochastic, mode)
            residual = model.pair_bridge(pair, mask)
            gap, _ = model(batch, delta=model.dist_in(distance, mask) + residual)
            raw[draw, rows] = (gap.float() * std + mean).cpu()
            if spread_indices is not None:
                sampled_pairs.append(distance[spread_indices])
            if draws == 1:
                norms = residual.permute(0, 2, 3, 1)[far_pairs(batch)].norm(dim=-1)
                norm_sum += float(norms.sum(dtype=torch.float64))
                norm_count += len(norms)
        if sampled_pairs:
            spread = torch.stack(sampled_pairs).std(dim=0)
            spread_sum += float(spread.sum(dtype=torch.float64))
            spread_count += len(spread)
    return raw.numpy(), norm_sum / max(norm_count, 1), spread_sum / max(spread_count, 1)


def cloud_eval(eng, task, m1_path, final):
    truth = dev_truth(task.dev)
    arrays, latency = {}, {}
    for index, (label, draws, mode, m2_dropout) in enumerate(K_CONFIGS):
        torch.manual_seed(GATE3_SEED + index)
        start = time.perf_counter()
        arrays[label], norm, spread = predictions(task, draws, mode, m2_dropout, measure_spread=label == HEADLINE)
        latency[label] = (time.perf_counter() - start) * 1000 / len(truth)
        if draws == 1:
            dev_norm = norm
        if label == HEADLINE:
            distance_spread = spread
    measurements = dict(bridge_norm_ge3_dev=dev_norm, k8_sample_distance_std_angstrom=distance_spread,
                        inference_dev_rows=len(truth), latency=latency)
    metrics, preds = gate3_metrics(truth, (arrays, measurements))
    headline = f"{HEADLINE}_mean"
    metrics.update(headline=headline, headline_mae_meV=metrics[f"mae_{headline}_meV"],
                   k8_minus_k1_meV=metrics[f"mae_{headline}_meV"] - metrics["mae_k1_single_meV"])
    record = dict(eng.identity["task"], **metrics, m1_unchanged=task.sampler.assert_unchanged(),
                  m1_checkpoint_sha256=sha256_file(m1_path), m3_checkpoint_sha256=sha256_file(final),
                  m3_weight_sha256=weight_hash(task.model), train_dist_mode=task.cfg["train_dist_mode"])
    aliases = {label: preds[f"{label}_mean"] for label in (HEADLINE, "k8_sample_m1_m2_dropout")}
    draws = {f"{label}_draws_eV": array for label, array in arrays.items()}
    temporary = eng.out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temporary, source_idx=np.arange(DEV_START, DEV_START + len(truth)), truth_eV=truth,
                        metadata_json=json.dumps(record), k1=preds["k1_single"], **aliases, **preds, **draws)
    temporary.replace(eng.out / "dev_predictions.npz")
    engine.atomic_json_write(record, eng.out / "gate3_cloud.json")
    print("GATE3_CLOUD " + json.dumps(record), flush=True)


def main(argv=None):
    config = train_config()
    arms = config.pop("arms")
    parser = argparse.ArgumentParser(description=__doc__)
    engine.add_data_args(parser)
    for role, (path, _) in CHECKPOINTS.items():
        parser.add_argument(f"--{role}", type=Path, default=ARTIFACTS / path)
    parser.add_argument("--arm", choices=tuple(arms), required=True)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args(argv)
    if args.rows is not None and not 1 <= args.rows <= TRAIN_ROWS:
        parser.error(f"--rows must be between 1 and {TRAIN_ROWS}")
    if args.dev_rows is not None and not 1 <= args.dev_rows <= DEV_STOP - DEV_START:
        parser.error(f"--dev-rows must be between 1 and {DEV_STOP - DEV_START}")
    if args.passes is not None and args.passes < 1:
        parser.error("--passes must be positive")
    cfg = engine.merge_args(dict(config, **arms[args.arm]), args)
    torch.use_deterministic_algorithms(args.deterministic)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg["seed"])
    print("PREFLIGHT " + json.dumps(engine.preflight()), flush=True)
    for role, (_, digest) in CHECKPOINTS.items():
        if sha256_file(getattr(args, role)) != digest:
            raise ValueError(f"Unexpected pretrained {role} checkpoint")
    train, dev, norm = engine.load_data(args)
    sampler = BridgeSampler(load_ema("m1", args.m1))
    model = BridgedTGTNet(cfg["bridge_dropout"]).cuda()
    model.load_stage2(args.m2)
    dev_batches = dev.batches(cfg["batch_size"])
    task = BridgeTask(cfg, norm, dev_batches, model=model, sampler=sampler, arm=args.arm)
    eng = BridgeEngine(task, cfg, args.out / args.arm)
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    stop = engine.install_stop()
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    if not eng.run(batches, wall_seconds=args.wall_seconds, stop=stop):
        return 2
    final = eng.out / "final_ema.pt"
    model.load_state_dict(torch.load(final, map_location="cpu", weights_only=False)["model"], strict=True)
    cloud_eval(eng, task, args.m1, final)
    (eng.out / "PAUSED.json").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
