import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
from c1_cf import X, arms, pair_log_probs
from sidecar import TRAIN_ROWS


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--front-ckpt", type=Path, required=True)
    parser.add_argument("--rows-lo", type=int, default=0)
    parser.add_argument("--rows", type=int, default=250000)
    parser.add_argument("--passes", type=int, default=40)
    parser.add_argument("--norm-rows-only", action="store_true")
    options, args = parser.parse_known_args(argv)
    lo, hi = options.rows_lo, options.rows_lo + options.rows
    if not 0 <= lo < hi <= TRAIN_ROWS:
        parser.error(f"train interval [{lo}, {hi}) must be within [0, {TRAIN_ROWS})")

    X.torch.cuda.set_per_process_memory_fraction(float(os.environ.get("C1_MEMFRAC", "0.6")))
    accepted_model = X.rt.accepted_model
    train_config = X.train_config
    batches = X.rt.Batches
    normalization = X.rt.normalization

    def load_model(role, path):
        if role == "m1":
            model = arms.load_model("base", options.front_ckpt).eval().requires_grad_(False)
            object.__setattr__(model, "backbone", model.core.backbone)
            return model
        return accepted_model(role, path)

    def fold_batches(cohort, batch_size, seed=42):
        rows = None
        if cohort.role == "train":
            rows = lo + np.random.default_rng(seed).permutation(options.rows)
        return batches(cohort, batch_size, seed, rows=rows)

    X.rt.accepted_model = load_model
    X.train_config = lambda: dict(train_config(), passes=options.passes, rows_lo=lo, rows_hi=hi,
                                  norm_rows_only=options.norm_rows_only)
    X.rt.Batches = fold_batches
    if options.norm_rows_only:
        X.rt.normalization = lambda train: normalization(SimpleNamespace(labels=train.labels[lo:hi]))
    X.pair_log_probs = pair_log_probs
    return X.main([*args, "--arm", "C1_exrbf_frozen"])


if __name__ == "__main__":
    raise SystemExit(main())
