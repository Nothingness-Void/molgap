"""Scorer of protocol.md (CPU).  score.py --new DIR [--out result.json]   DIR holds polar-s45 and polar-s46."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.with_name("pcqm_c1_polar_lambda_500k_20261223"))]
import score_local  # noqa: E402

CONTROL = Path("D:/molgap-artifacts/c1-polar-lambda-20261223/local")
SAME = ("seed", "batch_size", "passes", "precision", "lr", "ema", "source_sha256", "fast_backbone")


def pair(new, old, weights=(0.0, 0.1)):
    read, dev, err = score_local.stack.read, score_local.stack.dev, score_local.err
    a, b = read(new / "gate3_cloud.json"), read(old / "gate3_cloud.json")
    for key in SAME:
        assert a.get(key) == b.get(key), key
    for key in ("m1_sha256", "m2_init_sha256", "norm", "data", "source"):
        assert a["task"][key] == b["task"][key], key
    assert (a["lambda_denoise"], b["lambda_denoise"]) == weights
    x, y = dev(new), dev(old)
    assert np.array_equal(x[0], y[0]) and np.allclose(x[2], y[2], atol=1e-6) and np.isfinite(x[1]).all()
    return err(x) - err(y), round(float(err(x).mean()), 3), round(float(err(y).mean()), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    lanes = {s: (score_local.kaggle.new_lane(args.new, s), score_local.kaggle.new_lane(CONTROL, s)) for s in (45, 46)}
    if None in [lane for both in lanes.values() for lane in both]:
        print(json.dumps(dict(verdict="INCOMPLETE")))
        return
    got = {s: pair(*both) for s, both in lanes.items()}
    primary = score_local.summary([g[0] for g in got.values()])
    low, high = primary["ci95_meV"]
    verdict = "ADOPT_0" if high < 0 else "KEEP_0.1" if primary["delta_meV"] >= 0 else "NOT_PROVEN"
    result = dict(verdict=verdict, primary=primary, seeds={
        s: dict(new_meV=n, control_meV=c, **score_local.summary([d])) for s, (d, n, c) in got.items()})
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
