"""C1 finetune on train rows [0, 250K) (40 passes) with a frozen 64-bin front from --front-ckpt (arch base). Used for the cross-fit screen."""
import argparse
import os
import sys
from functools import partial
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
    return logits.softmax(-1).clamp_min(1e-30).log()


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--front-ckpt", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=250000)
    parser.add_argument("--passes", type=int, default=40)
    options, args = parser.parse_known_args(argv)
    X.torch.cuda.set_per_process_memory_fraction(float(os.environ.get("C1_MEMFRAC", "0.6")))
    accepted_model = X.rt.accepted_model
    train_config = X.train_config

    def load_model(role, path):
        if role == "m1":
            model = arms.load_model("base", options.front_ckpt).eval().requires_grad_(False)
            object.__setattr__(model, "backbone", model.core.backbone)
            return model
        return accepted_model(role, path)

    X.rt.accepted_model = load_model
    X.train_config = lambda: {**train_config(), "passes": options.passes}
    cohort = X.Cohort
    X.Cohort = lambda fixed, shards, role: cohort(fixed, shards, role, rows=options.rows if role == "train" else None)
    X.pair_log_probs = pair_log_probs
    return X.main([*args, "--arm", "C1_exrbf_frozen"])


if __name__ == "__main__":
    raise SystemExit(main())
