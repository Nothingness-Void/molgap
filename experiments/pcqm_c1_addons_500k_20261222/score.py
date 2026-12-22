"""Frozen scorer: lane minus stored m2s43 B (same student M2, same batch seed), dev rows [501000,550000), meV.
  score.py --retrieved DIR [--out result.json]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from molgap.router import block_bootstrap_widest  # noqa: E402

CONTROL = Path("D:/molgap-artifacts/c1-indep-m2-kaggle-slot1-retrieved/molgap-c1-indep-m2-slot1-500k/m2s43/B/C1_exrbf_frozen/dev_predictions.npz")


def load(path):
    z = np.load(path)
    keep = z["source_idx"] >= 501_000
    return z["source_idx"][keep], z["truth_eV"][keep].astype(np.float64), z["k1_single"][keep].astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieved", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows, truth, control = load(CONTROL)
    assert len(rows) == 49_000 and rows.max() < 550_000
    result = dict(control_mae_meV=float(np.abs(control - truth).mean() * 1000), lanes={})
    for lane in ("structure", "recipe"):
        base = next(args.retrieved.glob(f"*/{lane}"), None)
        found = [] if base is None else list(base.rglob("C1_exrbf_frozen/completion.json"))
        if not found or json.loads(found[0].read_text())["completed"] != 20:
            result["lanes"][lane] = dict(verdict="INCOMPLETE")
            continue
        task = json.loads(found[0].with_name("gate3_cloud.json").read_text(encoding="utf-8"))["task"]
        control_task = json.loads(CONTROL.with_name("gate3_cloud.json").read_text(encoding="utf-8"))["task"]
        for key in ("m1_sha256", "m2_init_sha256", "norm"):
            assert task[key] == control_task[key], (lane, key, task[key], control_task[key])
        r, t, p = load(found[0].with_name("dev_predictions.npz"))
        assert np.array_equal(r, rows) and np.array_equal(t, truth)
        delta = (np.abs(p - truth) - np.abs(control - truth)) * 1000
        ci = block_bootstrap_widest(delta, rows, n_bootstrap=2000, seed=0)["ci95"]
        d = float(delta.mean())
        verdict = "REPLICATE" if d <= -1.5 and ci[1] < 0 else "DROP" if d > -0.5 else "NOT_RESOLVED"
        result["lanes"][lane] = dict(mae_meV=float(np.abs(p - truth).mean() * 1000), delta_meV=d, ci95_meV=ci, verdict=verdict)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
