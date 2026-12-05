"""Stage 1: pure-2D 64-bin distance predictor M1. One arm per process (one T4 each on Kaggle)."""
import engine  # sets CUBLAS_WORKSPACE_CONFIG before torch

import argparse
import json
import sys
from pathlib import Path

import torch

from engine import Engine, add_data_args, finish, install_stop, load_config, load_data, merge_args, preflight
from eval_gates import fit_lookup, gate1_verdict, m1_metrics
from models import TGTNet, molecule_mean_ce, soft_bin_targets, weight_hash
from sidecar import dense_positions, pair_index, true_bins

ARMS = {"M1_molmean": "molmean", "M1_softbin": "softbin"}


class Stage1Task:
    log_live = True  # the engine logs live-weight dev metrics next to the EMA ones

    def __init__(self, arm, dev_batches, lookup):
        self.arm, self.weighting, self.dev, self.lookup = arm, ARMS[arm], dev_batches, lookup
        self.model = TGTNet("m1").cuda()

    def identity(self):
        return dict(arm=self.arm, weighting=self.weighting)

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def loss(self, batch, rows, step):
        _, pair = self.model(batch)
        g, i, j = pair_index(batch)
        distance, bins = true_bins(batch, g, i, j)
        logits = self.model.logits(pair, g, i, j)
        # Dev metrics always score hard one-hot CE; "softbin" only changes the training target.
        soft = soft_bin_targets(distance) if self.weighting == "softbin" else None
        molmean, pairmean = molecule_mean_ce(logits, bins, g, batch.num_graphs, soft)
        return molmean, dict(ce_molmean=molmean.detach(), ce_pairmean=pairmean.detach())

    def evaluate(self):
        m = m1_metrics(self.model, self.dev, self.lookup)
        return {f"dev_{k}": v for k, v in m.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    add_data_args(parser)
    parser.add_argument("--ready-file", type=Path, default=None, help="touched once data and model are loaded")
    args = parser.parse_args(argv)
    cfg = merge_args(load_config("stage1"), args)
    cfg["arm"] = args.arm
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, norm = load_data(args)
    torch.manual_seed(cfg["seed"])
    lookup = fit_lookup(train, rows=cfg["lookup_rows"])
    dev_batches = dev.batches(cfg["batch_size"])
    task = Stage1Task(args.arm, dev_batches, lookup)
    eng = Engine(task, cfg, args.out / args.arm)
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    if args.ready_file:
        args.ready_file.write_text("ready")
    code = finish(eng, task, batches, args, install_stop())
    if code == 0:
        task.model.load_state_dict(torch.load(eng.out / "final_ema.pt", weights_only=False)["model"], strict=True)
        metrics = m1_metrics(task.model, dev_batches, lookup)
        record = dict(arm=args.arm, passes=cfg["passes"], metrics=metrics, verdict=gate1_verdict(metrics),
                      m1_weight_sha256=weight_hash(task.model), norm=norm)
        (eng.out / "gate1.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        print("GATE1 " + json.dumps({k: record[k] for k in ("arm", "verdict")} | dict(
            mae_ge4=metrics["mae_ge4"], lookup_mae_ge4=metrics["lookup_mae_ge4"], reduction_ge4=metrics["reduction_ge4"])), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
