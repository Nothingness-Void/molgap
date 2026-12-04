"""Stage 2: M2 = gap predictor with noisy DFT distance input and a clean-distance denoising head."""
import engine  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch)

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from engine import Engine, add_data_args, finish, install_stop, load_config, load_data, merge_args, preflight
from eval_gates import gate2
from models import TGTNet, molecule_mean_ce, weight_hash
from noise import noisy_distances
from sidecar import dense_positions, pair_index, true_bins

ARMS = {"M2_sigma020": 0.20, "M2_sigma015": 0.15}


class Stage2Task:
    """Also the Stage 3 loss when `sampler` is given (predicted mode distances replace the noisy DFT ones)."""

    def __init__(self, cfg, norm, dev_batches, model=None, sampler=None, m1_sha=None, arm=None):
        self.cfg, self.norm, self.dev, self.sampler, self.m1_sha = cfg, norm, dev_batches, sampler, m1_sha
        self.arm = arm
        self.model = model if model is not None else TGTNet("m2").cuda()
        self.generator = torch.Generator(device="cuda")

    def identity(self):
        identity = dict(stage="stage3" if self.sampler else "stage2", m1_sha256=self.m1_sha,
                        sigma=self.cfg.get("noise_sigma"), normalize=self.cfg.get("noise_normalize"))
        if self.arm is not None:  # Keep the checkpoint identity for existing unarmed runs.
            identity["arm"] = self.arm
        return identity

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def distances(self, batch, step):
        if self.sampler is not None:
            return self.sampler.distances(batch, stochastic=True)
        self.generator.manual_seed(self.cfg["seed"] * 1_000_003 + step)
        dense, mask = dense_positions(batch), batch.execution_layout["mask"]
        with torch.autocast("cuda", enabled=False):
            noisy = noisy_distances(dense, mask.float(), self.cfg["noise_sigma"], self.generator,
                                    nu=self.cfg["noise_nu"], normalize=self.cfg["noise_normalize"])
        return noisy * batch.valid_mol[:, None, None]  # molecules without DFT coordinates get no distance input

    def terms(self, batch, step):
        mask = batch.execution_layout["mask"]
        gap, pair = self.model(batch, delta=self.model.dist_in(self.distances(batch, step), mask))
        mean, std = self.norm
        valid = batch.valid_mol.float()  # DFT-invalid molecules train neither loss
        gap_l1 = (F.l1_loss(gap.float(), (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = molecule_mean_ce(self.model.logits(pair, g, i, j), bins, g, batch.num_graphs)
        return gap_l1, denoise

    def loss(self, batch, rows, step):
        gap_l1, denoise = self.terms(batch, step)
        return gap_l1 + self.cfg["lambda_denoise"] * denoise, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach())

    def grad_ratio(self, batch, step=0):
        """||grad(lambda * CE)|| / ||grad(gap L1)|| on the shared backbone parameters."""
        self.model.train()
        gap_l1, denoise = self.terms(batch, step)
        shared = [p for p in self.model.backbone.parameters() if p.requires_grad]
        main = torch.autograd.grad(gap_l1, shared, retain_graph=True, allow_unused=True)
        aux = torch.autograd.grad(self.cfg["lambda_denoise"] * denoise, shared, allow_unused=True)
        norm = lambda gs: torch.sqrt(sum(g.float().square().sum() for g in gs if g is not None))  # noqa: E731
        return float(norm(aux) / norm(main)), float(norm(main)), float(norm(aux))

    def evaluate(self):
        out = gate2(self.model, self.dev, self.norm, self.sampler, controls=False)  # 3D-usage controls run once, at the end
        return {f"dev_{k}": v for k, v in out.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--arm", choices=tuple(ARMS), default=None)
    parser.add_argument("--ready-file", type=Path, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--raw-noise", action="store_true", help="unnormalized Eq. 7 sum")
    args = parser.parse_args(argv)
    cfg = merge_args(load_config("stage2"), args)
    if args.arm is not None:
        cfg["noise_sigma"] = ARMS[args.arm]
    elif args.sigma is not None:
        cfg["noise_sigma"] = args.sigma
    if args.raw_noise:
        cfg["noise_normalize"] = False
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    torch.manual_seed(cfg["seed"])
    task = Stage2Task(cfg, norm, dev.batches(cfg["batch_size"]), arm=args.arm)
    eng = Engine(task, cfg, args.out / (args.arm or "M2"))
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    if args.ready_file:
        args.ready_file.write_text("ready")
    code = finish(eng, task, batches, args, install_stop())
    if code == 0:
        task.model.load_state_dict(torch.load(eng.out / "final_ema.pt", weights_only=False)["model"], strict=True)
        metrics = gate2(task.model, task.dev, norm, controls=True)
        record = dict(arm=args.arm, passes=cfg["passes"], sigma=cfg["noise_sigma"],
                      m2_weight_sha256=weight_hash(task.model), norm=norm, **metrics)
        (eng.out / "gate2.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        print("GATE2 " + json.dumps(dict(arm=args.arm, **metrics)), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
