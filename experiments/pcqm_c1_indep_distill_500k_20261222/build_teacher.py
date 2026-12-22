"""Write teacher_mean_train.npy (mean of the three step-0 teachers on train rows 0..499999, source order).

  build_teacher.py --step0 DIR --out FILE.npy
"""
import argparse
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--step0", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
parts = [np.load(args.step0 / f"train_{n:02d}.npz") for n in range(10)]
assert np.array_equal(np.concatenate([p["source_idx"] for p in parts]), np.arange(500_000))
mean = np.concatenate([(p["m2s42"].astype(np.float64) + p["m2s44"] + p["m2s45"]) / 3 for p in parts]).astype(np.float32)
assert np.isfinite(mean).all()
np.save(args.out, mean)
