"""Train the Stage 2 DeMol3D gap and clean-distance objectives on noisy DFT distances."""
from engine import Engine, add_data_args, atomic_json_write, finish, install_stop, load_config, load_data, merge_args, preflight

import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from demol3d import DeMol3D
from eval_gates import gate2, load_sampler
from m1_models import molecule_mean_ce, weight_hash
from noise import noisy_distances
from sidecar import alignment_audit, dense_positions, pair_index, true_bins

ARMS = {"D3_full": True, "D3_local": False}


class Stage2Task:
    def __init__(self, cfg, norm, dev_batches, *, arm, model=None):
        self.cfg, self.norm, self.dev, self.arm = cfg, norm, dev_batches, arm
        self.model = model if model is not None else DeMol3D(use_through_space=ARMS[arm]).cuda()
        self.generator = torch.Generator(device="cuda")

    def identity(self):
        return dict(stage="stage2", arm=self.arm, norm=self.norm)

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        if state:
            raise ValueError("Unexpected task checkpoint state")

    def distances(self, batch, step):
        self.generator.manual_seed(self.cfg["seed"] * 1_000_003 + step)
        dense, mask = dense_positions(batch), batch.execution_layout["mask"]
        return noisy_distances(dense, mask.float(), self.cfg["noise_sigma"], self.generator,
                               nu=self.cfg["noise_nu"], normalize=self.cfg["noise_normalize"])

    def terms(self, batch, step):
        distance = self.distances(batch, step) * batch.valid_mol[:, None, None]
        gap, atoms = self.model(batch, distance)
        mean, std = self.norm
        valid = batch.valid_mol.float()
        gap_l1 = (F.l1_loss(gap, (batch.y - mean) / std, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        denoise, _ = molecule_mean_ce(self.model.logits(atoms, g, i, j), bins, g, batch.num_graphs)
        return gap_l1, denoise

    def loss(self, batch, rows, step):
        gap_l1, denoise = self.terms(batch, step)
        return gap_l1 + self.cfg["lambda_denoise"] * denoise, dict(gap_l1=gap_l1.detach(), denoise_ce=denoise.detach())

    def grad_ratio(self, batch, step=0):
        """Use the same shared-backbone gradient norms as the preceding GPTrans experiment."""
        self.model.train()
        gap_l1, denoise = self.terms(batch, step)
        shared = [p for name, p in self.model.named_parameters() if not name.startswith(("head.", "readout."))]
        main = torch.autograd.grad(gap_l1, shared, retain_graph=True, allow_unused=True)
        aux = torch.autograd.grad(self.cfg["lambda_denoise"] * denoise, shared, allow_unused=True)
        def norm(grads):
            return torch.sqrt(sum(g.float().square().sum() for g in grads if g is not None))

        main_norm, aux_norm = norm(main), norm(aux)
        return dict(ratio=float(aux_norm / main_norm), gap_norm=float(main_norm), denoise_norm=float(aux_norm))

    def evaluate(self):
        return {"dev_" + k: v for k, v in gate2(self.model, self.dev, self.norm, controls=False).items()}


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--m1", type=Path, help="Optional frozen M1_molmean for the zero-shot dev check")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args(argv)
    stop = install_stop()
    cfg = merge_args(load_config("stage2"), args)
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    torch.manual_seed(cfg["seed"])
    batches, development = train.batches(cfg["batch_size"], cfg["seed"]), dev.batches(cfg["batch_size"])
    report = alignment_audit(train, dev, batches, development, cfg["seed"])
    del train, dev
    task = Stage2Task(cfg, norm, development, arm=args.arm)
    eng = Engine(task, cfg, args.out / args.arm)
    eng.session_started = started
    eng.guard()
    report["parameters"] = sum(p.numel() for p in task.model.parameters())
    atomic_json_write(report, eng.out / "alignment.json")
    print("ALIGNMENT " + json.dumps(report), flush=True)
    if args.ready_file:
        args.ready_file.write_text("ready", encoding="utf-8")
    code = finish(eng, batches, args, stop)
    if code == 0:
        task.model.load_state_dict(torch.load(eng.out / "final_ema.pt", map_location="cpu", weights_only=True)["model"])
        sampler = load_sampler(args.m1) if args.m1 else None
        metrics = gate2(task.model, task.dev, norm, sampler=sampler)
        if sampler is not None:
            metrics["m1_unchanged"] = sampler.assert_unchanged()
        record = dict(arm=args.arm, passes=cfg["passes"], sigma=cfg["noise_sigma"],
                      m2_weight_sha256=weight_hash(task.model), norm=norm, **metrics)
        atomic_json_write(record, eng.out / "gate2.json")
        (eng.out / "PAUSED.json").unlink(missing_ok=True)
        print("GATE2 " + json.dumps(record), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

