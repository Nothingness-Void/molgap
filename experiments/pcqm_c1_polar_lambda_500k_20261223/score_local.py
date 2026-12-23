"""Frozen scorer of protocol_addendum_1.md part A (seeds 45 / 46) and its four-seed secondary number. CPU only.

  score_local.py --local DIR [--retrieved KAGGLE_DIR] [--out result_local.json]
DIR holds polar-s45/C1_exrbf_frozen (and polar-s46/...); KAGGLE_DIR is the pair.py retrieve destination.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("score_kaggle", HERE / "score.py")
kaggle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaggle)
stack, err = kaggle.stack, kaggle.err


def stored_c1(seed):
    suffix = {43: "", 44: "44", 45: "45", 46: "46"}[seed]
    return next(stack.REPLICATE.glob(f"out_resume/s{seed}/*/polar{suffix}/C/C1_exrbf_frozen"))


def delta(folder, seed):
    """Per-molecule |error| new minus stored on the scored rows, after the identity checks."""
    record, old = stack.read(folder / "gate3_cloud.json"), stack.read(stored_c1(seed) / "gate3_cloud.json")
    for key in ("m1_sha256", "m2_init_sha256", "norm", "data", "source"):
        assert record["task"][key] == old["task"][key], key
    for key in ("seed", "batch_size", "passes", "precision", "lr", "ema", "source_sha256"):
        assert record[key] == old[key], key
    assert (record["lambda_denoise"], old["lambda_denoise"]) == (0.1, 0.5)
    new, ref = stack.dev(folder), stack.dev(stored_c1(seed))
    assert np.array_equal(new[0], ref[0]) and np.allclose(new[2], ref[2], atol=1e-6), "rows or labels differ"
    mode = "compiled" if record.get("fast_backbone") == "compile" else "EAGER_LOCAL"
    return err(new) - err(ref), mode, dict(new=round(float(err(new).mean()), 3), stored=round(float(err(ref).mean()), 3))


def summary(deltas):
    from molgap.router import block_bootstrap_widest

    d = np.mean(deltas, axis=0)
    ci = [round(float(v), 3) for v in block_bootstrap_widest(d, stack.ROWS, sizes=(500, 1000, 2000))["ci95"]]
    return dict(delta_meV=round(float(d.mean()), 3), ci95_meV=ci,
                claim="interval excludes 0" if ci[1] < 0 else "not proven (interval reaches 0)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--retrieved", type=Path, help="Kaggle retrieve destination, for the four-seed secondary number")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(kaggle.ROOT / "src"))
    done = {s: f for s in (45, 46) if (f := kaggle.new_lane(args.local, s)) is not None}
    if not done:
        print(json.dumps(dict(verdict="INCOMPLETE")))
        return 0
    local = {s: delta(f, s) for s, f in done.items()}
    primary = summary([v[0] for v in local.values()])
    result = dict(verdict="SUPPORTS" if primary["delta_meV"] < 0 else "DOES_NOT_SUPPORT",
                  label="SINGLE_SEED" if len(local) == 1 else "TWO_SEEDS", primary=primary,
                  seeds={s: dict(mode=m, mae_meV=mae, **summary([d])) for s, (d, m, mae) in local.items()})
    if args.retrieved:
        t4 = {s: f for s in (43, 44) if (f := kaggle.new_lane(args.retrieved, s)) is not None}
        if len(t4) == 2 and len(local) == 2:
            result["four_seed_secondary"] = summary([delta(f, s)[0] for s, f in t4.items()] + [v[0] for v in local.values()])
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
