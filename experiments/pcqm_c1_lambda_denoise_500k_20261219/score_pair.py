"""Score the preregistered K=1 endpoint on the two retained prediction files."""
import argparse
import json
from pathlib import Path

import numpy as np

from molgap.router import paired_bootstrap_mean


def read_arm(root, strength):
    record = json.loads((root / "gate3_cloud.json").read_text(encoding="utf-8"))
    if (record["lambda_denoise"], record["passes"], record["optimizer_steps"],
        record["sample_presentations"], record["frozen_m1_unchanged"]) != (
            strength, 20, 39080, 10000000, True):
        raise ValueError(f"Final training identity or progress differs in {root}")
    with np.load(root / "dev_predictions.npz") as data:
        if json.loads(data["metadata_json"].item()) != record:
            raise ValueError(f"Predictions do not match endpoint metadata in {root}")
        rows = data["source_idx"]
        truth = data["truth_eV"].astype(np.float64)
        preds = data["k1_single"].astype(np.float64)
    if (not np.array_equal(rows, np.arange(501000, 550000)) or
        truth.shape != rows.shape or preds.shape != rows.shape or
        not np.isfinite(truth).all() or not np.isfinite(preds).all()):
        raise ValueError(f"Invalid primary development predictions in {root}")
    return record, rows, truth, 1000 * np.abs(preds - truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    control, rows, truth, ref = read_arm(args.control, 0.5)
    candidate, _, other_truth, new = read_arm(args.candidate, 0.1)
    own_metrics = {"lambda_denoise", "mae_k1_single_meV", "checkpoint_sha256"}
    if ({k: v for k, v in control.items() if k not in own_metrics} !=
        {k: v for k, v in candidate.items() if k not in own_metrics} or
        not np.array_equal(truth, other_truth)):
        raise ValueError("Arms disagree on fixed recipe, checkpoint origins or development targets")
    effect = paired_bootstrap_mean(new - ref, rows=rows, block_rows=1000, seed=0, n_bootstrap=2000)
    print(json.dumps(dict(control_mae_meV=float(ref.mean()), candidate_mae_meV=float(new.mean()),
                          effect_meV=effect["delta"], ci95_meV=effect["ci95"],
                          replicate=effect["delta"] <= -1.0 and effect["ci95"][1] < 0)))


if __name__ == "__main__":
    main()
