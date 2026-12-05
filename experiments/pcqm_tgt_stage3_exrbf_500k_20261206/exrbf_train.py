"""Experiment C. Stage 3 Expected-RBF finetuning with frozen or KL-anchored M1."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import runtime as rt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from engine import SOURCE_FILES, Engine, atomic_json_write, atomic_torch_save, install_stop
from eval_gates import GATE3_SEED
from infer_diag import exposure_metrics, mae_mev
from models import DistanceInput, RBF_CENTERS, RBF_MAX, TGTNet, molecule_mean_ce, weight_hash
from molgap.gptrans_execution_hotpath import BoundForeachEMA, ReusedWeightView, development_cpu_view
from sidecar import BIN_CENTERS, DEV_START, NBINS, Cohort, pair_index, sha256_file, to_device_pure2d, true_bins

ARMS = ("C1_exrbf_frozen", "C2_exrbf_unfrozen")


class ExpectedRBFDistanceInput(DistanceInput):
    def __init__(self, channels, *, device=None):
        super().__init__(channels)
        self.mlp[0] = nn.Linear(RBF_CENTERS + 2, channels)
        with torch.no_grad():
            self.mlp[0].weight[:, RBF_CENTERS:].zero_()
        self.to(device)
        bins = BIN_CENTERS.to(self.centers.device)
        difference = (bins.clamp(0.0, RBF_MAX)[:, None] - self.centers) / (RBF_MAX / (RBF_CENTERS - 1))
        self.register_buffer("rbf_table", torch.exp(-0.5 * difference.square()), persistent=False)
        self.register_buffer("bin_centers", bins, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_pretrained(cls, original):
        linear = original.mlp[0]
        result = cls(linear.out_features, device=linear.weight.device)
        result.mlp[0].weight[:, :RBF_CENTERS].copy_(linear.weight)
        result.mlp[0].bias.copy_(linear.bias)
        result.mlp[2].load_state_dict(original.mlp[2].state_dict())
        return result

    def features(self, probs):
        with torch.autocast(probs.device.type, enabled=False):
            expected_rbf = probs @ self.rbf_table
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1, keepdim=True) / math.log(NBINS)
            mean = (probs * self.bin_centers).sum(-1, keepdim=True)
            variance = (probs * (self.bin_centers - mean).square()).sum(-1, keepdim=True)
            std = variance.clamp_min(1e-12).sqrt() / 2.0
        return torch.cat((expected_rbf, entropy, std), dim=-1)

    def forward(self, probs, mask, indices):
        graph, i, j = indices
        encoded = self.mlp(self.features(probs))
        delta = encoded.new_zeros((*mask.shape, mask.shape[1], encoded.shape[-1]))
        delta[graph, i, j] = delta[graph, j, i] = encoded
        return delta.permute(0, 3, 1, 2)


def pair_log_probs(m1, batch, indices):
    _, pair = m1(batch)
    return m1.logits(pair, *indices).log_softmax(-1)


def cast_bond_update(_module, _inputs, output):
    # Shared BondLocalBlock sums updates into a buffer with the FP32 node dtype.
    return output.float()


@torch.no_grad()
def predictions(m1, m3, batches, norm, draws, *, precision="fp32"):
    torch.manual_seed(GATE3_SEED)
    m1.train(draws > 1)
    m3.eval()
    raw = np.empty((draws, sum(len(rows) for _, rows in batches)), dtype=np.float32)
    for cpu, rows in batches:
        batch = to_device_pure2d(development_cpu_view(cpu))
        mask = batch.execution_layout["mask"]
        indices = pair_index(batch, only_valid=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            for draw in range(draws):
                probs = pair_log_probs(m1, batch, indices).exp()
                gap, _ = m3(batch, delta=m3.dist_in(probs, mask, indices))
                raw[draw, rows] = (gap.float() * norm[1] + norm[0]).cpu().numpy()
    return raw


def normalized_source_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


class ExpectedTask:
    def __init__(self, cfg, norm, dev, m1, m3, arm, data_identity, truth):
        self.cfg, self.norm, self.dev, self.arm = cfg, norm, dev, arm
        self.m1, self.model = m1, m3
        self.m1_sha = weight_hash(m1)
        self.m2_sha = weight_hash(m3)
        m3.dist_in = ExpectedRBFDistanceInput.from_pretrained(m3.dist_in)
        self.anchor = None
        self.data_identity, self.truth = data_identity, truth
        if arm == ARMS[0]:
            self.m1.requires_grad_(False)
        else:
            # TGTNet hooks close over their owner. Construct a new network before copying weights.
            self.anchor = TGTNet("m1").cuda().eval().requires_grad_(False)
            self.anchor.load_state_dict(m1.state_dict(), strict=True)
            self.m1_ema = BoundForeachEMA(m1, cfg["ema"])
            self.m1_view = ReusedWeightView()
        if cfg["precision"] == "bf16":
            models = (m1, m3) if self.anchor is None else (m1, m3, self.anchor)
            for model in models:
                for block in model.backbone.blocks:
                    block.output.register_forward_hook(cast_bond_update)

    def identity(self):
        return dict(stage="stage3_expected_rbf", arm=self.arm, m1_sha256=self.m1_sha, m2_init_sha256=self.m2_sha,
                    norm=list(self.norm), data=self.data_identity,
                    source={name: hashlib.sha256(normalized_source_bytes(rt.HERE / name)).hexdigest()
                            for name in ("exrbf_train.py", "infer_diag.py", "runtime.py", "train_config.json")})

    def assert_frozen(self):
        model = self.m1 if self.anchor is None else self.anchor
        if weight_hash(model) != self.m1_sha or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen M1 weights or gradients changed")
        return True

    def extra_state(self):
        if self.anchor is None:
            return {}
        return dict(m1=self.m1.state_dict(), m1_ema=self.m1_ema.state_dict())

    def load_extra_state(self, state):
        if self.anchor is not None:
            self.m1.load_state_dict(state["m1"], strict=True)
            self.m1_ema.load_state_dict(state["m1_ema"])

    def terms(self, batch):
        self.m1.train()
        mask = batch.execution_layout["mask"]
        indices = pair_index(batch, only_valid=False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg["precision"] == "bf16"):
            log_probs = pair_log_probs(self.m1, batch, indices)
            probs = log_probs.exp()
            gap, pair = self.model(batch, delta=self.model.dist_in(probs, mask, indices))
            mean, std = self.norm
            valid = batch.valid_mol.float()
            errors = (gap.float() - (batch.y - mean) / std).abs()
            gap_l1 = (errors * valid).sum() / valid.sum().clamp_min(1)
            g, i, j = pair_index(batch)
            _, bins = true_bins(batch, g, i, j)
            denoise, _ = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
            if self.anchor is not None:
                with torch.no_grad():
                    anchor_log_probs = pair_log_probs(self.anchor, batch, indices)
        kl = gap_l1.new_zeros(())
        if self.anchor is not None:
            graph = indices[0]
            counts = torch.bincount(graph, minlength=batch.num_graphs)
            pair_kl = (probs * (log_probs - anchor_log_probs)).sum(-1)
            molecule_kl = probs.new_zeros(batch.num_graphs).index_add_(0, graph, pair_kl) / counts.clamp_min(1)
            kl = molecule_kl.sum() / (counts > 0).sum().clamp_min(1)
        return gap_l1, denoise, kl

    def loss(self, batch, _rows, _step):
        gap, denoise, kl = self.terms(batch)
        loss = gap + self.cfg["lambda_denoise"] * denoise + self.cfg["beta_kl"] * kl
        return loss, dict(gap_l1=gap.detach(), denoise_ce=denoise.detach(), kl=kl.detach())

    def evaluate(self):
        if self.anchor is None:
            pred = predictions(self.m1, self.model, self.dev, self.norm, 1, precision=self.cfg["precision"])
        else:
            with self.m1_view.use(self.m1, self.m1_ema, "ema"):
                pred = predictions(self.m1, self.model, self.dev, self.norm, 1, precision=self.cfg["precision"])
        return dict(dev_k1_mae_meV=mae_mev(pred[0], self.truth), frozen_m1_unchanged=self.assert_frozen())


class ExpectedEngine(Engine):
    """Keep the parent's pass schedule, logging, EMA and atomic checkpoint protocol."""

    def __init__(self, task, cfg, out):
        self.task, self.cfg, self.out = task, cfg, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = task.model
        groups = [{"params": list(self.model.parameters())}]
        if task.anchor is not None:
            groups.append({"params": list(task.m1.parameters()), "lr": cfg["m1_lr_ratio"] * cfg["lr"]})
        self.params = tuple(param for group in groups for param in group["params"])
        self.optimizer = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
        self.ema = BoundForeachEMA(self.model, cfg["ema"])
        self.view = ReusedWeightView()
        self.schedule = None  # Accepted Stage 3 cosine schedule starts without warmup.
        parent_source = b"".join(normalized_source_bytes(rt.PARENT / name) for name in SOURCE_FILES)
        self.identity = dict(cfg, source_sha256=hashlib.sha256(parent_source).hexdigest(), task=task.identity())
        self.torch_version = torch.__version__.split("+")[0]
        self.last = self.out / "last_checkpoint.pt"
        self.completed, self.logs = 0, []
        if self.last.is_file():
            self.resume()

    def step(self, batch, rows, epoch, index, global_step):
        if self.task.anchor is not None and index == 0:
            groups = self.optimizer.param_groups
            groups[1]["lr"] = groups[0]["lr"] * self.cfg["m1_lr_ratio"]
        result = super().step(batch, rows, epoch, index, global_step)
        if self.task.anchor is not None:
            with torch.no_grad():
                self.task.m1_ema.decay = self.ema.decay
                self.task.m1_ema.update(self.task.m1)
        return result


def train_config():
    return json.loads((rt.HERE / "train_config.json").read_text(encoding="utf-8"))


def finalize(engine):
    task = engine.task
    task.model.load_state_dict(engine.ema.state_dict(), strict=True)
    task.assert_frozen()
    record = dict(engine.identity, platform=rt.hardware(), gate3_seed=GATE3_SEED)
    if task.anchor is not None:
        final_m1 = engine.out / "final_m1_ema.pt"
        atomic_torch_save(dict(model=task.m1_ema.state_dict(), weights="ema", passes=engine.completed,
                               identity=engine.identity), final_m1)
        task.m1.load_state_dict(task.m1_ema.state_dict(), strict=True)
        audit = exposure_metrics(task.m1, task.dev)
        anchor_audit = exposure_metrics(task.anchor, task.dev)
        redlines = dict(mae_ge4=0.02, ce_pair=0.05)
        baseline = {key: anchor_audit[key] for key in redlines}
        delta = {key: audit[key] - value for key, value in baseline.items()}
        record["m1_drift"] = dict(baseline=baseline, current=audit, delta=delta, limits=redlines,
                                  passed=all(delta[key] <= limit for key, limit in redlines.items()))
        record["final_m1_checkpoint_sha256"] = sha256_file(final_m1)
    k1 = predictions(task.m1, task.model, task.dev, task.norm, 1, precision=task.cfg["precision"])
    k8 = predictions(task.m1, task.model, task.dev, task.norm, 8, precision=task.cfg["precision"])
    truth = task.truth
    mean, median = k8.astype(np.float64).mean(0), np.median(k8.astype(np.float64), axis=0)
    record.update(inference_dev_rows=len(truth), mae_k1_single_meV=mae_mev(k1[0], truth),
                  mae_k8_m1_dropout_mean_meV=mae_mev(mean, truth), mae_k8_m1_dropout_median_meV=mae_mev(median, truth),
                  frozen_m1_unchanged=task.assert_frozen(), m1_weight_sha256=weight_hash(task.m1),
                  m3_weight_sha256=weight_hash(task.model),
                  m3_checkpoint_sha256=sha256_file(engine.out / "final_ema.pt"))
    temp = engine.out / ".dev_predictions.tmp.npz"
    np.savez_compressed(temp, source_idx=np.arange(DEV_START, DEV_START + len(truth)), truth_eV=truth,
                        k1_single=k1[0], k8_m1_dropout_mean=mean, k8_m1_dropout_median=median,
                        k1_draws_eV=k1, k8_m1_dropout_draws_eV=k8, metadata_json=json.dumps(record))
    temp.replace(engine.out / "dev_predictions.npz")
    atomic_json_write(record, engine.out / "gate3_cloud.json")
    (engine.out / "PAUSED.json").unlink(missing_ok=True)
    print("GATE3_CLOUD " + json.dumps(record), flush=True)


def launch_both(argv):
    count = min(2, torch.cuda.device_count())
    if not count:
        raise RuntimeError("A CUDA GPU is required")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    jobs = []
    for idx, arm in enumerate(ARMS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible[idx % count])
        command = [sys.executable, "-B", __file__, *argv, "--arm", arm]
        if count == 1:
            code = subprocess.call(command, env=env)
            if code:
                return code
        else:
            jobs.append(subprocess.Popen(command, env=env))
    codes = [job.wait() for job in jobs]
    return next((code if code > 0 else 128 - code for code in codes if code), 0)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1", "m2")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", choices=(*ARMS, "both"), default="both")
    parser.add_argument("--precision", choices=("fp32", "tf32", "bf16"))
    parser.add_argument("--allow-c2-bf16", action="store_true",
                        help="Explicitly opt in to bf16 training for C2.")
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args(argv)
    cfg = train_config()
    cfg["precision"] = args.precision or cfg["precision"]
    if cfg["precision"] == "bf16" and args.arm != ARMS[0] and not args.allow_c2_bf16:
        parser.error("C2 with bf16 requires --allow-c2-bf16")
    if args.arm == "both":
        return launch_both(argv)
    rt.resolve_bundle(args)
    rt.configure_precision(cfg["precision"])
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    cfg["deterministic"] = args.deterministic
    print("PLATFORM " + json.dumps(rt.hardware()), flush=True)
    shards = rt.load_shards(args)
    train = Cohort(args.fixed, shards, "train")
    dev = Cohort(args.fixed, shards, "development")
    data_identity = {name: sha256_file(path) for name, path in (
        ("fixed", args.fixed / "manifest.json"), ("train_dft", args.train_manifest), ("dev_dft", args.dev_manifest))}
    m1 = rt.accepted_model("m1", args.m1)
    m2 = rt.accepted_model("m2", args.m2)
    task = ExpectedTask(cfg, rt.normalization(train), list(rt.Batches(dev, cfg["batch_size"])),
                        m1, m2, args.arm, data_identity, dev.labels)
    engine = ExpectedEngine(task, cfg, args.out / args.arm)
    if not engine.run(rt.Batches(train, cfg["batch_size"], cfg["seed"]),
                      wall_seconds=args.wall_seconds, stop=install_stop()):
        return 2
    finalize(engine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
