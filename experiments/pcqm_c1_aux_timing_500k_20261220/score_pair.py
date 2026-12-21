"""Score the preregistered K=1 endpoint on the two retained prediction files."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from molgap.router import paired_bootstrap_mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schedules import PAIRS, weights  # noqa: E402


def read_arm(root):
    record = json.loads((root / "gate3_cloud.json").read_text(encoding="utf-8"))
    if (record["denoise_by_pass"], record["passes"], record["optimizer_steps"],
        record["sample_presentations"], record["frozen_m1_unchanged"]) != (
            weights(root.name), 20, 39080, 10000000, True):
        raise ValueError(f"Final training identity or progress differs in {root}")
    if hashlib.sha256((root / "selected_model.pt").read_bytes()).hexdigest() != record["checkpoint_sha256"]:
        raise ValueError(f"Retained weights differ from the final EMA in {root}")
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
    parser.add_argument("pair", choices=PAIRS)
    parser.add_argument("run", type=Path, help="Retrieved directory containing both lane folders")
    args = parser.parse_args()
    ref_id, new_id = PAIRS[args.pair]
    control, rows, truth, ref = read_arm(args.run / ref_id)
    candidate, _, other_truth, new = read_arm(args.run / new_id)
    own_metrics = {"denoise_by_pass", "mae_k1_single_meV", "checkpoint_sha256"}
    if ({k: v for k, v in control.items() if k not in own_metrics} !=
        {k: v for k, v in candidate.items() if k not in own_metrics} or
        not np.array_equal(truth, other_truth)):
        raise ValueError("Arms disagree on fixed recipe, checkpoint origins or development targets")
    effect = paired_bootstrap_mean(new - ref, rows=rows, block_rows=1000, seed=0, n_bootstrap=2000)
    print(json.dumps(dict(contrast=f"{new_id} minus {ref_id}",
                          control_mae_meV=float(ref.mean()), candidate_mae_meV=float(new.mean()),
                          effect_meV=effect["delta"], ci95_meV=effect["ci95"],
                          screen_pass=effect["delta"] <= -1.0 and effect["ci95"][1] < 0)))


if __name__ == "__main__":
    main()
