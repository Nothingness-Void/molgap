"""Run the accepted C1 finetune with a frozen fine-bin front."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXRBF = HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"
sys.path[:0] = [str(HERE), str(EXRBF), str(HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"), str(HERE.parents[1] / "src")]
sys.dont_write_bytecode = True

import exrbf_train as X
import arms


@X.torch.no_grad()
def pair_log_probs(m1, batch, indices):
    logits, _ = m1(batch, *indices)
    return arms.coarse(logits.softmax(-1)).log()


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fine-ckpt", type=Path, required=True)
    parser.add_argument("--arm", choices=X.ARMS[:1], default=X.ARMS[0])
    options, args = parser.parse_known_args(argv)
    if "C1_MEMFRAC" in os.environ:
        X.torch.cuda.set_per_process_memory_fraction(float(os.environ["C1_MEMFRAC"]))

    accepted_model = X.rt.accepted_model
    train_config = X.train_config

    def load_model(role, path):
        if role == "m1":
            model = arms.load_model("fine", options.fine_ckpt).eval().requires_grad_(False)
            object.__setattr__(model, "backbone", model.core.backbone)
            return model
        return accepted_model(role, path)

    X.rt.accepted_model = load_model
    X.train_config = lambda: {**train_config(), "seed": options.seed}
    X.pair_log_probs = pair_log_probs
    return X.main([*args, "--arm", options.arm])


if __name__ == "__main__":
    raise SystemExit(main())
