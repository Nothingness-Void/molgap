"""Calculate a pass-60 paired error interval on the fixed development rows."""

import argparse
from pathlib import Path
import sys

import numpy as np

from molgap.distillation import atomic_json_write

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import DEV_START, DEV_STOP, PASSES, SEED, read


def paired_report(candidate, reference, output):
    c, r = read(candidate / "summary.json"), read(reference / "summary.json")
    labels = np.load(candidate / "dev_labels.npy")
    if (c["initialization_sha256"] != r["initialization_sha256"] or
            any(len(summary["passes"]) != PASSES for summary in (c, r)) or
            not np.array_equal(labels, np.load(reference / "dev_labels.npy"))):
        raise ValueError("Arm initialization, exposure or development labels differ")
    p, q = (np.load(path / f"dev_preds_pass{PASSES}.npy") for path in (candidate, reference))
    if any(array.shape != (DEV_STOP - DEV_START,) or not np.isfinite(array).all() for array in (labels, p, q)):
        raise ValueError("Invalid fixed development predictions")
    delta = np.abs(p.astype(np.float64) - labels) - np.abs(q.astype(np.float64) - labels)
    rng = np.random.default_rng(SEED)
    means = np.empty(10_000)
    for offset in range(0, len(means), 50):
        indices = rng.integers(len(delta), size=(50, len(delta)), dtype=np.int32)
        means[offset:offset + 50] = delta[indices].mean(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    result = dict(candidate=c["arm"], reference=r["arm"], delta_mae_eV=float(delta.mean()),
                  lower_95_eV=float(lo), upper_95_eV=float(hi), bootstrap_draws=len(means),
                  seed=SEED, pass_index=PASSES, dev_rows=[DEV_START, DEV_STOP])
    atomic_json_write(result, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(paired_report(args.candidate, args.reference, args.output))
