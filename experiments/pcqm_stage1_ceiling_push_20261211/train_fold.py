"""Train a screening front on train rows [lo, lo+n) instead of [0, n): ROWLO=250000 python train_fold.py <train.py args> (use --rows lo+n)."""
import os
import sys

import numpy as np

import train as T
import engine
from engine import load_data as _load
from sidecar import TRAIN_ROWS

LO = int(os.environ["ROWLO"])


def load_data(args):
    hi = args.rows
    if hi is None or not 0 <= LO < hi <= TRAIN_ROWS:
        raise ValueError(f"Expected 0 <= ROWLO < --rows <= {TRAIN_ROWS}")
    train, dev, norm = _load(args)

    def batches(batch_size, seed=42):
        sizes = np.diff(train.xptr)[:hi]
        order = LO + np.random.default_rng(seed).permutation(hi - LO)
        order = order[np.argsort(sizes[order], kind="stable")]
        return [(train.make_batch(order[o:o + batch_size]), order[o:o + batch_size]) for o in range(0, len(order), batch_size)]

    train.batches = batches
    return train, dev, norm


def finish(eng, task, batches, args, stop):
    code = engine.finish(eng, task, batches, args, stop)
    if code == 0:
        order = np.concatenate([rows for _, rows in batches])
        meta = dict(rows_lo=LO, rows_hi=args.rows, seed=eng.cfg["seed"], arm=args.arm,
                    batch_order_rows_lo=int(order.min()), batch_order_rows_hi=int(order.max()) + 1)
        engine.atomic_json_write(meta, eng.out / "fold_meta.json")
    return code


T.merge_args = lambda cfg, args: dict(engine.merge_args(cfg, args), rows_lo=LO)
T.load_data = load_data
T.finish = finish
sys.exit(T.main())
