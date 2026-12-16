"""Train one screening arm with the accepted 500K M1 recipe and engine (train rows [0, 500000), seed 42, 60 passes).

Only final EMA is used afterwards; dev numbers logged per pass are for monitoring and never pick a checkpoint.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"
sys.path[:0] = [str(HERE), str(PARENT)]

import engine  # noqa: E402  # sets CUBLAS_WORKSPACE_CONFIG before torch

import argparse  # noqa: E402
import json  # noqa: E402

import torch  # noqa: E402

from engine import Engine, add_data_args, finish, install_stop, load_config, load_data, merge_args, preflight  # noqa: E402

import arms  # noqa: E402
from sidecar import pair_index, to_device, true_bins  # noqa: E402


class Task:
    log_live = False

    def __init__(self, arm, dev_batches, teacher):
        self.arm, self.dev = arm, dev_batches
        self.model = arms.DistanceNet(arm).cuda()
        self.teacher = teacher

    def identity(self):
        return dict(arm=self.arm, experiment="pcqm_stage1_ceiling_push_20261211")

    def extra_state(self):
        return {}

    def load_extra_state(self, state):
        pass

    def loss(self, batch, rows, step):
        return arms.loss_fn(self.model, batch, self.teacher)

    @torch.no_grad()
    def evaluate(self):
        passes = self.engine.cfg["passes"]
        done = self.engine.completed + 1  # the engine evaluates before it counts the pass
        if done % 10 and done != passes:
            return {}
        training = self.model.training
        self.model.eval()
        total = torch.zeros(5, device="cuda", dtype=torch.float64)  # pairs, nll, mode abs, value abs, mode <= 0.1
        for cpu, _ in self.dev:
            batch = to_device(cpu)
            g, i, j = pair_index(batch)
            distance, bins = true_bins(batch, g, i, j)
            logits, value = self.model(batch, g, i, j, 1)
            keep = distance < 8.0
            if logits.shape[1] == arms.FINE_CLASSES:  # monitor on the 64-bin layout
                logits = arms.coarse(logits.softmax(-1)).clamp_min(1e-12).log()
            nll = -logits.log_softmax(-1).gather(1, bins[:, None])[:, 0]
            mode = (logits.argmax(-1).float() + 0.5) * (8.0 / 63)
            error = (mode - distance).abs()
            other = error if value is None else (value - distance).abs()
            total += torch.stack([keep.sum(), nll[keep].sum(), error[keep].sum(), other[keep].sum(),
                                  (error[keep] <= 0.1).sum()]).double()
        self.model.train(training)
        n, nll, mode, value, hit = total.tolist()
        return dict(dev_ce_pair=nll / n, dev_mode_mae=mode / n, dev_value_mae=value / n, dev_mode_within01=hit / n)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=arms.ARCHS, required=True)
    parser.add_argument("--teacher", type=Path, default=None)
    parser.add_argument("--ready-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    add_data_args(parser)
    args = parser.parse_args(argv)
    cfg = merge_args(load_config("stage1"), args)
    cfg["arm"] = args.arm
    if args.seed is not None:
        cfg["seed"] = args.seed
    print("PREFLIGHT " + json.dumps(preflight()), flush=True)
    train, dev, _ = load_data(args)
    teacher = None
    if args.arm == "distill":
        teacher = arms.load_model("base", args.teacher)
        for p in teacher.parameters():
            p.requires_grad_(False)
    torch.manual_seed(cfg["seed"])
    task = Task(args.arm, dev.batches(cfg["batch_size"]), teacher)
    eng = Engine(task, cfg, args.out / args.arm)
    task.engine = eng
    batches = train.batches(cfg["batch_size"], cfg["seed"])
    if args.ready_file:
        args.ready_file.write_text("ready")
    return finish(eng, task, batches, args, install_stop())


if __name__ == "__main__":
    sys.exit(main())
