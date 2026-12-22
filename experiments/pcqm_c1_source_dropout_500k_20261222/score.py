"""Frozen scorer: arm minus control, dev rows [501000,550000), per-row absolute error in meV.  score.py --arm-dir DIR"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from molgap.router import block_bootstrap_widest  # noqa: E402

CONTROL = Path("D:/molgap-artifacts/front-short35-20261215/c1/C1_exrbf_frozen/dev_predictions.npz")


def load(path):
    z = np.load(path)
    keep = z["source_idx"] >= 501_000
    src = z["source_idx"][keep]
    return src, z["truth_eV"][keep].astype(np.float64), z["k1_single"][keep].astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, truth, control = load(CONTROL)
    rows2, truth2, arm = load(args.arm_dir / "C1_exrbf_frozen/dev_predictions.npz")
    assert np.array_equal(rows, rows2) and np.array_equal(truth, truth2) and len(rows) == 49_000 and rows.max() < 550_000
    delta = (np.abs(arm - truth) - np.abs(control - truth)) * 1000
    ci = block_bootstrap_widest(delta, rows, n_bootstrap=2000, seed=0)["ci95"]
    d = float(delta.mean())
    verdict = "REPLICATE" if d <= -1.0 and ci[1] < 0 else "DROP" if d > -0.4 else "NOT_RESOLVED"
    out = dict(control_mae_meV=float(np.abs(control - truth).mean() * 1000), arm_mae_meV=float(np.abs(arm - truth).mean() * 1000),
               delta_meV=d, ci95_meV=ci, verdict=verdict)
    (args.arm_dir / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
