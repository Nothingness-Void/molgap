"""Score the 40-pass vs 20-pass C1 pairs under protocol.md. Reads the retrieved dev_predictions.npz files only.

  score_passes.py --root OUT_DIR [--output result.json]      OUT_DIR holds s42/ and s43/ from pair.py retrieve
"""
import argparse
import json
from pathlib import Path

import numpy as np

from molgap.router import block_bootstrap_widest

FIRST_ROW = 501_000  # the protocol's 1000-row gap after the 500K training rows


def errors(path):
    z = np.load(path, allow_pickle=True)
    keep = z["source_idx"] >= FIRST_ROW
    return z["source_idx"][keep], 1000.0 * np.abs(z["k1_single"][keep].astype(np.float64) - z["truth_eV"][keep].astype(np.float64))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = {"rows": f">= {FIRST_ROW}", "fronts": {}}
    for front in ("heavy", "polar"):
        seeds = {}
        for seed in (42, 43):
            base = next((args.root / f"s{seed}").glob(f"*/{front}-s{seed}"))
            rows, e40 = errors(base / "A" / "C1_exrbf_frozen" / "dev_predictions.npz")
            rows20, e20 = errors(base / "B" / "C1_exrbf_frozen" / "dev_predictions.npz")
            if not np.array_equal(rows, rows20):
                raise ValueError("dev rows differ between the two lengths")
            boot = block_bootstrap_widest(e40 - e20, rows)
            seeds[seed] = {"mae40": float(e40.mean()), "mae20": float(e20.mean()), "delta": float((e40 - e20).mean()),
                           "ci95": boot["ci95"], "n": int(rows.size)}
        deltas = [s["delta"] for s in seeds.values()]
        passed = all(s["delta"] < 0 and s["ci95"][1] < 0 for s in seeds.values()) and float(np.mean(deltas)) <= -1.0
        result["fronts"][front] = {"seeds": seeds, "mean_delta": float(np.mean(deltas)), "verdict": "PASS" if passed else "NOT PASS"}
    result["adopt_40_passes"] = all(f["verdict"] == "PASS" for f in result["fronts"].values())
    text = json.dumps(result, indent=1)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
