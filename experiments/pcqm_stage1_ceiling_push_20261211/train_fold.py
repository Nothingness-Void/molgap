"""Train a screening front on train rows [lo, lo+n) instead of [0, n): ROWLO=250000 python train_fold.py <train.py args> (use --rows lo+n)."""
import os
import sys

import numpy as np

import train as T
import engine
from engine import load_data as _load

LO = int(os.environ["ROWLO"])


def load_data(args):
    train, dev, norm = _load(args)
    hi = args.rows

    def batches(batch_size, seed=42):
        sizes = np.diff(train.xptr)[:hi]
        order = LO + np.random.default_rng(seed).permutation(hi - LO)
        order = order[np.argsort(sizes[order], kind="stable")]
        return [(train.make_batch(order[o:o + batch_size]), order[o:o + batch_size]) for o in range(0, len(order), batch_size)]

    train.batches = batches
    return train, dev, norm


T.load_data = load_data
sys.exit(T.main())
