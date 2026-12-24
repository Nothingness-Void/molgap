"""Frozen scorer (protocol.md owns the rule). Dev rows [501000, 550000) only; no tail, official valid or test row.

  score.py --step check                       CPU: the stored comparators load and match their pinned inputs
  score.py --step judge --runs DIR [--out result.json]    CPU: apply the rule. DIR holds s45/ and s46/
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
stack = importlib.util.module_from_spec(spec)  # dev, read, ROWS
spec.loader.exec_module(stack)
SEEDS = (45, 46)
COMPARATOR = Path("D:/molgap-artifacts/c1-polar-lambda-20261223/local")


def err(pred):
    return 1000 * np.abs(pred[1] - pred[2])


def comparator(seed):
    return COMPARATOR / f"polar-s{seed}/C1_exrbf_frozen"


def mae(by_seed):
    return {s: round(float(err(p).mean()), 3) for s, p in by_seed.items()}


def finished(runs, seed):
    """C1 folder of a finished seed, else None."""
    front, c1 = Path(runs) / f"s{seed}/front/M1_molmean", Path(runs) / f"s{seed}/c1/C1_exrbf_frozen"
    for folder, passes in ((front, 35), (c1, 20)):
        if not (folder / "completion.json").is_file() or stack.read(folder / "completion.json")["completed"] != passes:
            return None
    return c1 if (c1 / "dev_predictions.npz").is_file() else None


def same_run(c1, seed):
    """The new C1 differs from the stored one only in its front."""
    record, stored = stack.read(c1 / "gate3_cloud.json"), stack.read(comparator(seed) / "gate3_cloud.json")
    for key in ("m2_init_sha256", "norm", "data", "source"):
        assert record["task"][key] == stored["task"][key], key
    for key in ("seed", "batch_size", "passes", "precision", "lr", "ema", "source_sha256", "lambda_denoise",
                "fast_backbone"):
        assert record[key] == stored[key], key
    assert record["lambda_denoise"] == 0.1 and record["fast_backbone"] == "compile"
    assert record["task"]["m1_sha256"] != stored["task"]["m1_sha256"]


def check():
    """The comparator's recorded inputs are the stored polar M1 / M2 files that c1_local.py pins."""
    sys.path.insert(0, str(HERE.with_name("pcqm_c1_polar_lambda_500k_20261223")))
    import c1_local

    import torch

    import sidecar
    from molgap.v4_runtime import state_dict_sha256

    for seed in SEEDS:
        record = stack.read(comparator(seed) / "gate3_cloud.json")
        for path, pinned, key in zip(c1_local.lane(seed), (c1_local.M1_SHA[seed], c1_local.M2_SHA[seed]),
                                     ("m1_sha256", "m2_init_sha256")):
            assert sidecar.sha256_file(path) == pinned, path
            weights = state_dict_sha256(torch.load(path, map_location="cpu", weights_only=False)["model"])
            assert weights == record["task"][key], (seed, key)
        assert record["lambda_denoise"] == 0.1 and record["fast_backbone"] == "compile" and record["passes"] == 20
        print(f"CHECK_COMPARATOR s{seed} M1 and M2 files and weights match")
    print(json.dumps(dict(comparator_mae_meV=mae({s: stack.dev(comparator(s)) for s in SEEDS}))))


def judge(args):
    sys.path.insert(0, str(ROOT / "src"))
    from molgap.router import assert_disjoint_split, block_bootstrap_widest

    assert_disjoint_split(np.arange(500_000), stack.ROWS)
    folders = {s: finished(args.runs, s) for s in SEEDS}
    missing = [s for s, c1 in folders.items() if c1 is None]
    if missing:
        print(json.dumps(dict(verdict="INCOMPLETE", missing_seeds=missing)))
        return
    for seed, c1 in folders.items():
        same_run(c1, seed)
    new = {s: stack.dev(c1) for s, c1 in folders.items()}
    old = {s: stack.dev(comparator(s)) for s in SEEDS}

    def compare(seeds):
        for s in seeds:
            assert np.array_equal(new[s][0], old[s][0]) and np.allclose(new[s][2], old[s][2], atol=1e-6), "rows differ"
        d = np.mean([err(new[s]) - err(old[s]) for s in seeds], axis=0)
        ci = block_bootstrap_widest(d, stack.ROWS, sizes=(500, 1000, 2000))["ci95"]
        return dict(delta_meV=round(float(d.mean()), 3), ci95_meV=[round(float(v), 3) for v in ci])

    primary = compare(SEEDS)
    adopt = primary["delta_meV"] < 0 and primary["ci95_meV"][1] < 0
    result = dict(verdict="ADOPT" if adopt else "NOT_ADOPTED", primary=primary,
                  mae_meV=dict(polar_hreg=mae(new), polar=mae(old)), seeds={f"s{s}": compare([s]) for s in SEEDS})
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
