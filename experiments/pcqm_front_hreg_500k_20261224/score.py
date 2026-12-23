"""Frozen scorer (protocol.md owns the rule). Dev rows [501000, 550000) only; no tail, official valid or test row.

  score.py --step check                       CPU: the stored comparators load; print their MAE on the scored rows
  score.py --step judge --runs DIR [--out result.json]    CPU: apply the rule. DIR holds s43/ and s44/
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("score_stack", HERE.with_name("pcqm_stack_polar_half_500k_20261223") / "score.py")
stack = importlib.util.module_from_spec(spec)  # replicate_lane, dev, ROWS
spec.loader.exec_module(stack)
SEEDS = (43, 44)


def err(pred):
    return 1000 * np.abs(pred[1] - pred[2])


def stored():
    return {name: {s: stack.dev(stack.replicate_lane(s, name)[2]) for s in SEEDS} for name in ("polar", "heavy")}


def mae(by_seed):
    return {s: round(float(err(p).mean()), 3) for s, p in by_seed.items()}


def hreg_c1(runs, seed):
    """C1 folder of a finished seed, else None."""
    front, c1 = Path(runs) / f"s{seed}/front/M1_molmean", Path(runs) / f"s{seed}/c1/C1_exrbf_frozen"
    for folder, passes in ((front, 35), (c1, 20)):
        if not (folder / "completion.json").is_file() or stack.read(folder / "completion.json")["completed"] != passes:
            return None
    return c1 if (c1 / "dev_predictions.npz").is_file() else None


def same_run(c1, seed):
    """The new C1 differs from the stored ones only in its front and the compiled forward."""
    record = stack.read(c1 / "gate3_cloud.json")
    heavy = stack.read(stack.replicate_lane(seed, "heavy")[2] / "gate3_cloud.json")
    polar = stack.read(stack.replicate_lane(seed, "polar")[2] / "gate3_cloud.json")
    for key in ("m2_init_sha256", "norm", "data", "source"):
        assert record["task"][key] == heavy["task"][key], key
    for key in ("norm", "data", "source"):
        assert record["task"][key] == polar["task"][key], key
    for key in ("seed", "batch_size", "passes", "precision", "lr", "ema", "source_sha256", "lambda_denoise"):
        assert record[key] == heavy[key] == polar[key], key
    assert record["lambda_denoise"] == 0.5 and record["fast_backbone"] == "compile"
    assert record["task"]["m1_sha256"] not in (heavy["task"]["m1_sha256"], polar["task"]["m1_sha256"])


def check():
    print(json.dumps({name: mae(by_seed) for name, by_seed in stored().items()}))


def judge(args):
    sys.path.insert(0, str(ROOT / "src"))
    from molgap.router import assert_disjoint_split, block_bootstrap_widest

    assert_disjoint_split(np.arange(500_000), stack.ROWS)
    preds, new = stored(), {}
    for seed in SEEDS:
        c1 = hreg_c1(args.runs, seed)
        if c1 is None:
            print(json.dumps(dict(verdict="INCOMPLETE", missing_seed=seed)))
            return
        same_run(c1, seed)
        new[seed] = stack.dev(c1)

    def compare(a, b, seeds):
        for s in seeds:
            assert np.array_equal(a[s][0], b[s][0]) and np.allclose(a[s][2], b[s][2], atol=1e-6), "rows or labels differ"
        d = np.mean([err(a[s]) - err(b[s]) for s in seeds], axis=0)
        ci = block_bootstrap_widest(d, stack.ROWS, sizes=(500, 1000, 2000))["ci95"]
        return dict(delta_meV=round(float(d.mean()), 3), ci95_meV=[round(float(v), 3) for v in ci])

    def table(a, b):
        return dict(mean=compare(a, b, SEEDS), **{f"s{s}": compare(a, b, [s]) for s in SEEDS})

    dev = dict(polar_minus_hreg=table(preds["polar"], new), hreg_minus_heavy=table(new, preds["heavy"]),
               polar_minus_heavy=table(preds["polar"], preds["heavy"]))
    primary = dev["polar_minus_hreg"]["mean"]
    go = primary["delta_meV"] < 0 and primary["ci95_meV"][1] < 0
    result = dict(verdict="GO" if go else "NO_GO", primary=primary,
                  mae_meV=dict(hreg=mae(new), **{name: mae(v) for name, v in preds.items()}), dev=dev)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=("check", "judge"), required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step == "judge" and not args.runs:
        parser.error("--runs is required")
    check() if args.step == "check" else judge(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
