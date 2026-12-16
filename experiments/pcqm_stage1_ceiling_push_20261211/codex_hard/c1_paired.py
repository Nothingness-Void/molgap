import argparse
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from c1_fine import X, arms, pair_log_probs
from molgap.v4_runtime import state_dict_sha256
from sidecar import TRAIN_ROWS

torch = X.torch
rt = X.rt
METHOD = "fine_seed_consistency_v1"
STRIDE = 4
BETA_EV = 0.025
WEIGHT = 0.5
BASELINE_PARAMS = 11_770_690  # M1 (5,883,745) + Expected-RBF C1 (5,886,945)


def guard():
    X.Engine.guard(SimpleNamespace(out=Path.cwd()))


def configure_device():
    for key, default in (("TGT_RSS_LIMIT_GB", "9"), ("TGT_VRAM_LIMIT_GB", "7.4")):
        limit = float(os.environ.setdefault(key, default))
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError(f"Invalid {key}={limit}")
    fraction = float(os.environ.get("C1_MEMFRAC", "0.6"))
    if not 0 < fraction <= 1:
        raise ValueError(f"Invalid C1_MEMFRAC={fraction}")
    torch.cuda.set_per_process_memory_fraction(fraction)
    rt.configure_precision("fp32")
    guard()


def fine_state(path, seed):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = saved["identity"]
    if (saved["weights"], saved["passes"], cfg["passes"], cfg["arm"], cfg["seed"]) != (
            "ema", 60, 60, "fine", seed) or cfg["task"]["experiment"] != HERE.parent.name:
        raise ValueError(f"Expected a completed fine EMA for seed {seed}: {path}")
    if cfg["rows"] not in (None, 500_000) or cfg.get("rows_lo", 0) != 0:
        raise ValueError(f"Expected front training rows [0, 500000): {path}")
    # DistanceNet consumes the last pair state and discards the scalar graph readout.
    return {k: v for k, v in saved["model"].items() if not k.startswith("core.backbone.readout.")}


def load_front(path):
    front = arms.DistanceNet("fine")
    front.core.backbone.readout = torch.nn.Identity()
    front.load_state_dict(fine_state(path, 42), strict=True)
    return front.cuda().eval().requires_grad_(False)


def parameter_count(front, back):
    total = sum(p.numel() for model in (front, back) for p in model.parameters())
    if total > BASELINE_PARAMS:
        raise ValueError(f"Parameter budget exceeded: {total} > {BASELINE_PARAMS}")
    return total


class PairedTask(X.ExpectedTask):
    def __init__(self, cfg, norm, front, back, data_identity, peer):
        super().__init__(cfg, norm, (), front, back, X.ARMS[0], data_identity, None)
        self.peer = peer
        self.peer_hash = state_dict_sha256(peer)
        if self.peer_hash == self.m1_sha:
            raise ValueError("The two fine checkpoints have identical pair predictors")

    def identity(self):
        task = super().identity()
        task["source"].update({p.name: X.sha256_file(p) for p in (
            Path(__file__), HERE.parent / "arms.py", HERE.parent / "c1_fine.py")})
        return dict(task, peer_sha256=self.peer_hash, parameters=parameter_count(self.m1, self.model))

    def evaluate(self):
        # Dev is scored once from the saved final EMA in score_paired.py.
        if state_dict_sha256(self.peer) != self.peer_hash:
            raise RuntimeError("Training-only seed 43 weights changed")
        return dict(frozen_m1_unchanged=self.assert_frozen())

    def loss(self, batch, rows, step):
        if step % STRIDE:
            return super().loss(batch, rows, step)

        mask = batch.execution_layout["mask"]
        indices = X.pair_index(batch, only_valid=False)
        with torch.no_grad():
            self.m1.eval()
            logits, _ = self.m1(batch, *indices)
            p = arms.coarse(logits.softmax(-1))
            del logits
            logits, _ = torch.func.functional_call(self.m1, self.peer, (batch, *indices), strict=True)
            q = arms.coarse(logits.softmax(-1))
            del logits
            if (step // STRIDE) % 2:
                p, q = q, p

            # Replay C1 dropout and drop-path masks. Only the supervised pass retains activations.
            with torch.random.fork_rng(devices=[batch.x.device.index]):
                target = self.model(batch, delta=self.model.dist_in(q, mask, indices))[0].float()

        gap, pair = self.model(batch, delta=self.model.dist_in(p, mask, indices))
        mean, std = self.norm
        valid = batch.valid_mol.float()
        count = valid.sum().clamp_min(1)
        gap_l1 = ((gap.float() - (batch.y - mean) / std).abs() * valid).sum() / count
        penalty = X.F.smooth_l1_loss(gap.float(), target, beta=BETA_EV / std, reduction="none")
        consistency = WEIGHT * (penalty * valid).sum() / count
        g, i, j = X.pair_index(batch)
        _, bins = X.true_bins(batch, g, i, j)
        denoise, _ = X.molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        loss = gap_l1 + self.cfg["lambda_denoise"] * denoise + consistency
        return loss, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach(),
                          consistency=consistency.detach(), paired_fraction=1.0)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    rt.add_inputs(parser, "m2")
    parser.add_argument("--fine-ckpt", type=Path, required=True)
    parser.add_argument("--peer-ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wall-seconds", type=float, default=0)
    args = parser.parse_args(argv)
    rt.resolve_bundle(args)
    configure_device()
    cfg = dict(X.train_config(), method=METHOD, pair_stride=STRIDE, beta_eV=BETA_EV,
               consistency_weight=WEIGHT, train_rows=TRAIN_ROWS, precision="fp32")
    torch.manual_seed(cfg["seed"])
    X.pair_log_probs = pair_log_probs
    front = load_front(args.fine_ckpt)
    peer = {k: v.cuda() for k, v in fine_state(args.peer_ckpt, 43).items()}
    back = rt.accepted_model("m2", args.m2)
    guard()

    train = X.Cohort(args.fixed, rt.load_shards(args), "train")
    if (train.start, train.num_rows, TRAIN_ROWS) != (0, 500_000, 500_000):
        raise ValueError("Expected training rows [0, 500000)")
    guard()
    data = dict(fixed=X.sha256_file(args.fixed / "manifest.json"), train_dft=X.sha256_file(args.train_manifest))
    task = PairedTask(cfg, rt.normalization(train), front, back, data, peer)
    engine = X.ExpectedEngine(task, cfg, args.out / X.ARMS[0])
    batches = rt.Batches(train, cfg["batch_size"], cfg["seed"])
    engine.guard()
    if not engine.run(batches, wall_seconds=args.wall_seconds, stop=X.install_stop()):
        return 2
    if len(engine.logs) != 20 or any(log["graphs"] != TRAIN_ROWS for log in engine.logs):
        raise RuntimeError("Incomplete 20-pass run")
    engine.guard()
    (engine.out / "PAUSED.json").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
