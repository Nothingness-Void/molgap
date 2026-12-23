"""Frozen scorer (protocol.md owns the rule). Dev rows [501000, 550000) only; no tail, official valid or test row.

  score.py --step check                        CPU: the stored comparators load; print their MAE on the scored rows
  score.py --step judge --retrieved DIR [--out result.json]    CPU: apply the rule. DIR = pair.py retrieve destination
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
stack = importlib.util.module_from_spec(spec)  # replicate_lane, dev, hours, ROWS, CONTROL
spec.loader.exec_module(stack)
SEEDS = (43, 44)


def err(pred):
    return 1000 * np.abs(pred[1] - pred[2])


def stored():
    return {name: {s: stack.dev(stack.replicate_lane(s, lane)[2]) for s in SEEDS}
            for name, lane in (("polar", "polar"), ("heavy", "heavy"))} | {
        "stored92": {s: stack.dev(stack.CONTROL) for s in SEEDS}}


def new_lane(retrieved, seed):
    """C1 folder of a finished lane, else None."""
    for found in Path(retrieved).rglob("C1_exrbf_frozen/completion.json"):
        if f"polar-s{seed}" in found.parts and stack.read(found)["completed"] == 20 \
                and (found.parent / "dev_predictions.npz").is_file():
            return found.parent
    return None


def check():
    print(json.dumps({name: {s: round(float(err(p).mean()), 3) for s, p in by_seed.items()}
                      for name, by_seed in stored().items()}))


def judge(args):
    sys.path.insert(0, str(ROOT / "src"))
    from molgap.router import assert_disjoint_split, block_bootstrap_widest

    assert_disjoint_split(np.arange(500_000), stack.ROWS)
    preds, new, chains, passes = stored(), {}, {}, {}
    for seed in SEEDS:
        c1 = new_lane(args.retrieved, seed)
        if c1 is None:
            print(json.dumps(dict(verdict="INCOMPLETE", missing_seed=seed)))
            return
        a, b, c = stack.replicate_lane(seed, "polar")
        record, old = stack.read(c1 / "gate3_cloud.json"), stack.read(c / "gate3_cloud.json")
        for key in ("m1_sha256", "m2_init_sha256", "norm", "data", "source"):
            assert record["task"][key] == old["task"][key], key
        for key in ("seed", "batch_size", "passes", "precision", "lr", "ema", "source_sha256"):
            assert record[key] == old[key], key
        assert (record["lambda_denoise"], old["lambda_denoise"], record["fast_backbone"]) == (0.1, 0.5, "compile")
        new[seed] = stack.dev(c1)
        shared = stack.hours(a, 50) + stack.hours(b, 35)
        chains[seed] = dict(m2_and_front=shared, c1_new=stack.hours(c1, 20), c1_stored=stack.hours(c, 20),
                            total_new=shared + stack.hours(c1, 20), total_stored=shared + stack.hours(c, 20))
        passes[seed] = {n: round(float(np.median([r["pass_seconds"] for r in stack.log(f)])), 1)
                        for n, f in (("c1_new", c1), ("c1_stored", c))}

    def compare(other, seeds):
        for s in seeds:
            x, y = new[s], preds[other][s]
            assert np.array_equal(x[0], y[0]) and np.allclose(x[2], y[2], atol=1e-6), "rows or labels differ"
        d = np.mean([err(new[s]) - err(preds[other][s]) for s in seeds], axis=0)
        ci = block_bootstrap_widest(d, stack.ROWS, sizes=(500, 1000, 2000))["ci95"]
        return dict(delta_meV=round(float(d.mean()), 3), ci95_meV=[round(float(v), 3) for v in ci])

    dev = {f"new_minus_{o}": dict(mean=compare(o, SEEDS), **{f"s{s}": compare(o, [s]) for s in SEEDS}) for o in preds}
    primary = dev["new_minus_polar"]["mean"]
    mean = lambda key: float(np.mean([chains[s][key] for s in SEEDS]))
    not_longer = mean("total_new") <= mean("total_stored")
    flags = [name for name, on in (
        ("SEED_NOT_BELOW", any(dev["new_minus_polar"][f"s{s}"]["delta_meV"] >= 0 for s in SEEDS)),
        ("NOT_BELOW_HEAVY", dev["new_minus_heavy"]["mean"]["delta_meV"] >= 0),
        ("NOT_BELOW_STORED_92", dev["new_minus_stored92"]["mean"]["delta_meV"] >= 0)) if on]
    result = dict(
        verdict="ADOPT" if primary["delta_meV"] < 0 and not_longer else "DO_NOT_ADOPT",
        primary=dict(primary, total_time_not_longer=not_longer,
                     claim="interval excludes 0" if primary["ci95_meV"][1] < 0 else "not proven (interval reaches 0)"),
        flags=flags,
        mae_meV=dict(new={s: round(float(err(p).mean()), 3) for s, p in new.items()},
                     **{n: {s: round(float(err(p).mean()), 3) for s, p in v.items()} for n, v in preds.items()}),
        dev=dev, chain_hours={s: {k: round(v, 3) for k, v in chains[s].items()} for s in SEEDS},
        median_pass_seconds=passes)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=("check", "judge"), required=True)
    parser.add_argument("--retrieved", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.step == "judge" and not args.retrieved:
        parser.error("--retrieved is required")
    check() if args.step == "check" else judge(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
