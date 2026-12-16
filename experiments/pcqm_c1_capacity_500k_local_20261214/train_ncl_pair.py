"""Train two control-shape C1 backs jointly on one frozen M1 front, optionally with negative correlation learning (NCL).

Recipe, data, batch order and checkpoint protocol are train_c1_arm.py's (exrbf 500K recipe, gap L1 + 0.5 denoise CE, EMA 0.999,
cosine, clip 1). The members differ in init seed (--init-seeds: backbone and head); both see the same batches and one shared M1 forward per batch.
Loss of member i (gap p_i on the normalised target, pbar = mean of the members):
    recipe_i + lam * penalty_i,  penalty_i = mean_valid[(p_i - pbar) * sum_{j!=i}(p_j - pbar)]
This is the Liu-Yao (1999) form with pbar and the other members' terms held constant, so autograd gives their gradient
-(p_i - pbar) per molecule. Because the deviations sum to zero, penalty_i = -(p_i - pbar)^2 in value; for two members the
gradient also equals that of -lam*(p_i - pbar)^2 with pbar differentiated (d/dp_i = 2(p_i - pbar)(1 - 1/2)). lam = 0 is the plain
joint pair. Gradient clipping is per member. Dev MAE is logged each pass for monitoring only.
Exit code: 0 complete, 2 paused at a pass boundary (rerun the same command to resume).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_c1_arm as arm  # noqa: E402  # sets up the exrbf / 500K parent import paths
import numpy as np  # noqa: E402
import runtime as rt  # noqa: E402
import torch  # noqa: E402

import engine as parent_engine  # noqa: E402
from molgap.router import assert_disjoint_split  # noqa: E402
from sidecar import Cohort, DEV_START, sha256_file  # noqa: E402

ex = arm.ex
ARM = arm.ARM


class PairTask(arm.CapacityTask):
    def __init__(self, cfg, norm, dev, m1, members, data_identity, truth):
        super().__init__(cfg, norm, dev, m1, members[0], ARM, data_identity, truth)  # converts members[0].dist_in
        for member in members[1:]:
            member.dist_in = ex.ExpectedRBFDistanceInput.from_pretrained(member.dist_in)
        for member in members:
            arm.assert_params(member, "control")
        self.shape, self.members, self.lam = "control", members, cfg["lam"]
        self.model = torch.nn.ModuleList(members)
        self.member_sha = [ex.weight_hash(m) for m in members]

    def identity(self):
        record = super().identity()
        record["capacity_source"]["train_ncl_pair.py"] = hashlib.sha256((HERE / "train_ncl_pair.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        record["member_init_sha256"] = self.member_sha
        return record

    def micro_loss(self, batches, weights):
        """Yield (loss, metrics) per micro-batch; metrics are molecule-share weighted so they sum to full-batch means."""
        mean, std = self.norm
        self.m1.train()
        for batch, (w_gap, w_den) in zip(batches, weights):
            mask, indices = batch.execution_layout["mask"], ex.pair_index(batch, only_valid=False)
            probs = ex.pair_log_probs(self.m1, batch, indices).exp()  # one M1 draw shared by all members
            outs = [m(batch, delta=m.dist_in(probs, mask, indices)) for m in self.members]
            valid = batch.valid_mol.float()
            count = valid.sum().clamp_min(1)
            target = (batch.y - mean) / std
            pred = torch.stack([gap.float() for gap, _ in outs])  # (members, molecules), normalised gap
            gap_l1 = torch.stack([((gap.float() - target).abs() * valid).sum() / count for gap, _ in outs])
            deviation = pred - pred.mean(0)
            penalty = ((pred - pred.mean(0).detach()) * (deviation.sum(0) - deviation).detach() * valid).sum(1) / count
            g, i, j = ex.pair_index(batch)
            _, bins = ex.true_bins(batch, g, i, j)
            denoise = torch.stack([ex.molecule_mean_ce(m.logits(pair, g, i, j), bins, g, batch.num_graphs)[0]
                                   for m, (_, pair) in zip(self.members, outs)])
            loss = (w_gap * (gap_l1 + self.lam * penalty) + self.cfg["lambda_denoise"] * w_den * denoise).sum()
            metrics = {"spread": -w_gap * penalty.detach().mean()}  # mean (p_i - pbar)^2, normalised units
            for k in range(len(self.members)):
                metrics[f"gap_l1_m{k}"], metrics[f"denoise_ce_m{k}"] = w_gap * gap_l1[k].detach(), w_den * denoise[k].detach()
            yield loss, metrics

    def evaluate(self):
        """Monitoring only (never used to pick a checkpoint): member and pair dev MAE, residual correlation."""
        preds = [ex.predictions(self.m1, m, self.dev, self.norm, 1, precision="fp32")[0].astype(np.float64) for m in self.members]
        out = {f"dev_k1_mae_meV_m{k}": ex.mae_mev(p, self.truth) for k, p in enumerate(preds)}
        out["dev_pair_mae_meV"] = ex.mae_mev(np.mean(preds, 0), self.truth)
        if len(preds) == 2:
            out["dev_resid_corr"] = float(np.corrcoef(preds[0] - self.truth, preds[1] - self.truth)[0, 1])
        return dict(out, frozen_m1_unchanged=self.assert_frozen())


class PairEngine(arm.CapacityEngine):
    def accumulate(self, micro):
        valid = [b.valid_mol.sum().float() for b in micro]
        pairs = [((b.execution_layout["mask"].sum(1) >= 2) & b.valid_mol).sum().float() for b in micro]
        n_gap, n_den = sum(valid).clamp_min(1), sum(pairs).clamp_min(1)
        total, sums = 0.0, {}
        for loss, metrics in self.task.micro_loss(micro, [(v / n_gap, p / n_den) for v, p in zip(valid, pairs)]):
            loss.backward()
            total = total + loss.detach()
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + value
        return total, sums

    def step(self, batch, rows, epoch, index, global_step):
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.accumulate(batch if isinstance(batch, list) else [batch])
        norms = [torch.nn.utils.clip_grad_norm_(list(m.parameters()), self.cfg["clip"]) for m in self.task.members]  # per member
        self.optimizer.step()
        with torch.no_grad():
            self.ema.decay = min(self.cfg["ema"], (1.0 + global_step) / (10.0 + global_step))
            self.ema.update(self.model)
        return loss, torch.stack(norms).sum(), dict(metrics, **{f"grad_norm_m{k}": n for k, n in enumerate(norms)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lam", required=True, type=float, help="NCL weight: 0 = plain joint pair (J0), 1 = NCL (JN)")
    parser.add_argument("--init-seeds", type=int, nargs="+", default=[42, 43], help="one member per seed (1 member needs --lam 0)")
    parser.add_argument("--seed", type=int, help="batch-order and dropout seed; default is the recipe seed (42)")
    parser.add_argument("--rows", type=int, help="proof only: first N training rows")
    parser.add_argument("--dev-rows", type=int, default=arm.SCORE_ROWS, help="proof only: scored dev rows after the 1000-row gap")
    parser.add_argument("--passes", type=int, help="proof only")
    parser.add_argument("--accum", type=int, default=1, help="micro-batches per batch of 256 (1 = recipe default)")
    parser.add_argument("--probe-only", action="store_true", help="run the largest-batch VRAM probe and exit")
    parser.add_argument("--wall-seconds", type=float, default=0)
    parser.add_argument("--memory-fraction", type=float, default=0.9)
    args = parser.parse_args(argv)
    if args.lam and len(args.init_seeds) < 2:
        parser.error("--lam > 0 needs at least two members")
    os.environ.setdefault("TGT_VRAM_LIMIT_GB", "7.6")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    cfg = ex.train_config()
    if cfg["precision"] != "fp32" or cfg["batch_size"] != 256 or cfg["passes"] != 20:
        raise ValueError("exrbf train_config.json no longer holds the recipe this experiment pins")
    cfg = dict(cfg, shape="control", accum=args.accum, lam=args.lam, init_seeds=args.init_seeds, **arm.SHAPES["control"])
    cfg["seed"] = args.seed if args.seed is not None else cfg["seed"]
    cfg["passes"] = args.passes or cfg["passes"]
    rt.configure_precision(cfg["precision"])
    print("PLATFORM " + json.dumps(rt.hardware()), flush=True)
    shards = rt.load_shards(args)
    train = Cohort(args.fixed, shards, "train", rows=args.rows)
    dev = Cohort(args.fixed, shards, "development")
    rows = np.arange(arm.SCORE_OFFSET, arm.SCORE_OFFSET + args.dev_rows)
    assert_disjoint_split(np.arange(arm.TRAIN_ROWS), DEV_START + rows)
    data_identity = {name: sha256_file(path) for name, path in (
        ("fixed", args.fixed / "manifest.json"), ("train_dft", args.train_manifest), ("dev_dft", args.dev_manifest))}
    data_identity.update(train_rows=train.num_rows, score_rows=[int(DEV_START + rows[0]), int(DEV_START + rows[-1] + 1)])
    m1 = rt.accepted_model("m1", args.m1)
    members = []
    for seed in args.init_seeds:
        torch.manual_seed(seed)  # head init; the backbone init gets the same seed (shaped_backbone hard-seeded 42 before)
        members.append(arm.build_back(arm.SHAPES["control"], seed).to("cuda"))
    task = PairTask(cfg, rt.normalization(train), arm.score_batches(dev, rows), m1, members, data_identity, dev.labels[rows])
    engine = PairEngine(task, cfg, args.out, accum=args.accum)
    batches = rt.Batches(train, cfg["batch_size"], cfg["seed"]) if args.accum == 1 else \
        arm.MicroBatches(train, cfg["batch_size"], cfg["seed"], args.accum)
    if args.accum > 1:
        arm.install_micro_device()
    probe = engine.probe_largest(train)
    (args.out / "probe_largest.json").write_text(json.dumps(probe, indent=1) + "\n", encoding="utf-8")
    print("PROBE " + json.dumps(probe), flush=True)
    if args.probe_only:
        return 0
    return 0 if engine.run(batches, wall_seconds=args.wall_seconds, stop=parent_engine.install_stop()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
