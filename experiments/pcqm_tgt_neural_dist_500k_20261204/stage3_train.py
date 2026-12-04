"""Stage 3: finetune M2 against a frozen stochastic M1 (Dropout on, no grad), then pure-2D K=1 / K=8 inference."""
import engine  # noqa: F401  (sets CUBLAS_WORKSPACE_CONFIG before torch)

import argparse
import json
import sys

import torch

from engine import Engine, add_data_args, finish, install_stop, load_config, load_data, merge_args, preflight
from eval_gates import gate3
from models import FrozenSampler, TGTNet, weight_hash
from stage2_train import Stage2Task


class Stage3Task(Stage2Task):
    def evaluate(self):
        """Per-pass K=1 deterministic pure-2D dev MAE (the K=8 gate runs once at the end)."""
        from eval_gates import gap_mae_mev
        return dict(dev_k1_mae_meV=gap_mae_mev(self.model, self.dev, self.norm,
                                               lambda b: self.sampler.distances(b, stochastic=False)),
                    m1_unchanged=self.sampler.assert_unchanged())


def load_ema(role, path):
    model = TGTNet(role).cuda()
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=False)["model"], strict=True)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--m1", required=True, type=str, help="Stage 1 final_ema.pt")
    parser.add_argument("--m2", required=True, type=str, help="Stage 2 final_ema.pt")
    parser.add_argument("--stage2-lr", type=float, default=None)
    args = parser.parse_args(argv)
    cfg = merge_args(load_config("stage3"), args)
    cfg["lr"] = (args.stage2_lr or cfg["lr"]) * cfg["lr_multiplier"]
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    sampler = FrozenSampler(load_ema("m1", args.m1))
    m2 = load_ema("m2", args.m2)
    dev_batches = dev.batches(cfg["batch_size"])
    task = Stage3Task(cfg, norm, dev_batches, model=m2, sampler=sampler, m1_sha=sampler.sha)
    eng = Engine(task, cfg, args.out / "M3")
    code = finish(eng, task, train.batches(cfg["batch_size"], cfg["seed"]), args, install_stop())
    if code == 0:
        sampler.assert_unchanged()
        m2.load_state_dict(torch.load(eng.out / "final_ema.pt", weights_only=False)["model"], strict=True)
        truth = __import__("numpy").concatenate([b[0].y.numpy() for b in dev_batches])
        order = __import__("numpy").concatenate([b[1] for b in dev_batches])
        out, preds = gate3(sampler, m2, dev_batches, truth[__import__("numpy").argsort(order)], norm)
        out["m1_sha256"] = sampler.sha
        (eng.out / "gate3.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
