"""Compiled C1 (FP16 and FP32, seed 42) against the stored FP32 20-pass C1 heavy run; protocol.md freezes the rule.

  score_c1.py --root OUT_DIR [--reference D:/molgap-artifacts/c1-passes40-20261216/out] [--output result.json]
      OUT_DIR is the destination of `pair.py retrieve pair_acc.json`
"""
import argparse
import json
from pathlib import Path

import numpy as np

from molgap.router import block_bootstrap_widest

FIRST_ROW, LIMIT_MEV = 501_000, 0.5


def one(root, pattern):
    found = list(root.glob(pattern))
    if len(found) != 1:
        raise ValueError(f"Expected one {pattern} under {root}, found {len(found)}")
    return found[0]


def read(run):
    z = np.load(run / "dev_predictions.npz", allow_pickle=True)
    keep = z["source_idx"] >= FIRST_ROW
    error = 1000.0 * np.abs(z["k1_single"][keep].astype(np.float64) - z["truth_eV"][keep].astype(np.float64))
    log = [json.loads(line) for line in (run / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    seconds = float(np.median([r["train_seconds"] for r in log]))
    return z["source_idx"][keep], error, seconds, json.loads((run / "gate3_cloud.json").read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("D:/molgap-artifacts/c1-passes40-20261216/out"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    modes, seed = {}, 42
    for mode in ("fp16", "fp32"):
        bits = mode[2:]
        rows, fast, fast_s, new = read(one(args.root, f"**/c1fast{bits}-s{seed}/**/C1_exrbf_frozen"))
        stored, base, base_s, old = read(one(args.reference, f"s{seed}/*/heavy-s{seed}/B/C1_exrbf_frozen"))
        if not np.array_equal(rows, stored):
            raise ValueError("Dev rows differ")
        same = ("seed", "passes", "batch_size", "lr", "weight_decay", "ema", "lambda_denoise", "source_sha256")
        differ = [k for k in same if new[k] != old[k]] + [k for k in ("m1_sha256", "m2_init_sha256", "data", "source")
                                                          if new["task"][k] != old["task"][k]]
        if differ:
            raise ValueError(f"{mode} is not like-for-like: {differ}")
        modes[mode] = dict(mae_fast=float(fast.mean()), mae_fp32=float(base.mean()), delta=float((fast - base).mean()),
                           ci95=block_bootstrap_widest(fast - base, rows)["ci95"], n=int(rows.size),
                           train_s_per_pass_fast=fast_s, train_s_per_pass_fp32=base_s, speedup=base_s / fast_s)
    for row in modes.values():
        row["verdict"] = "PASS" if row["delta"] <= LIMIT_MEV else "NOT PASS"
    text = json.dumps(dict(rows=f">= {FIRST_ROW}", limit_meV=LIMIT_MEV, seed=seed, modes=modes), indent=1)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
