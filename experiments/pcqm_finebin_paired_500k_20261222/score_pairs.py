"""253-bin minus 64-bin front, one pair per back seed, on dev rows [501000, 550000). CPU only. Rule: protocol.md.

  score_pairs.py            all seeds, verdict from 44 and 45, writes result.json
  score_pairs.py --known    seeds 42 and 43 only (stored runs), no verdict, nothing written
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from molgap.router import assert_disjoint_split, block_bootstrap_widest  # noqa: E402

ART = Path("D:/molgap-artifacts")
ARM = "C1_exrbf_frozen"
FINE = ART / "stage1-ceiling-push-20261211/retrieved_w2/molgap-s1-ceiling-w2-c1fine/molgap-s1-ceiling-w2-c1fine"
NEW = ART / "finebin-paired-20261222"
CONTROL = {
    42: ART / "tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k" / ARM,
    43: ART / "c1-passes40-20261216/out/s43/molgap-c1-passes40-500k-s43/heavy-s43/B" / ARM,
    44: NEW / "s44" / ARM,
    45: NEW / "s45" / ARM,
}
NEW_SEEDS = (44, 45)
ROWS = np.arange(501_000, 550_000)
FRONTS = dict(fine="883f767b", control="39c5563b")
FREE = {"task.m1_sha256", "m1_weight_sha256", "m3_weight_sha256", "m3_checkpoint_sha256"}  # differ by design


def flat(record, prefix=""):
    out = {}
    for key, value in record.items():
        out.update(flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {prefix + key: value})
    return out


def load(folder, seed, front):
    record = flat(json.loads((folder / "gate3_cloud.json").read_text(encoding="utf-8")))
    if (record["seed"], record["passes"]) != (seed, 20) or not record["task.m1_sha256"].startswith(FRONTS[front]):
        raise ValueError(f"{folder}: wrong seed, passes or front")
    z = np.load(folder / "dev_predictions.npz")
    keep = z["source_idx"] >= ROWS[0]
    if not np.array_equal(z["source_idx"][keep], ROWS):
        raise ValueError(f"{folder}: rows differ")
    truth = z["truth_eV"][keep].astype(np.float64)
    return record, truth, np.abs(z["k1_single"][keep].astype(np.float64) - truth) * 1000.0


def boot(delta):
    result = block_bootstrap_widest(delta, ROWS)
    return dict(delta_meV=float(delta.mean()), ci95_meV=[float(v) for v in result["ci95"]], ci_method=result["ci_method"])


def verdict(pairs):
    deltas = [pairs[s]["delta_meV"] for s in NEW_SEEDS]
    mean, below = float(np.mean(deltas)), sum(pairs[s]["ci95_meV"][1] < 0 for s in NEW_SEEDS)
    if mean <= -0.8 and max(deltas) < 0 and 3 * below >= 2 * len(NEW_SEEDS):
        return "PASS"
    return "ABANDON" if mean > -0.4 else "GREY"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--known", action="store_true")
    seeds = (42, 43) if parser.parse_args().known else (42, 43, 44, 45)
    assert_disjoint_split(np.arange(500_000), ROWS)
    pairs, rows = {}, {}
    for seed in seeds:
        fine, truth, fine_err = load(FINE / f"s{seed}" / ARM, seed, "fine")
        control, control_truth, control_err = load(CONTROL[seed], seed, "control")
        if not np.array_equal(truth, control_truth):
            raise ValueError(f"seed {seed}: labels differ")
        differs = sorted(k for k in set(fine) | set(control) if fine.get(k) != control.get(k) and "mae_" not in k and k not in FREE)
        if [k for k in differs if not k.startswith("platform.")]:
            raise ValueError(f"seed {seed}: recipe differs in {differs}")
        rows[seed] = fine_err - control_err
        pairs[seed] = dict(fine_mae_meV=float(fine_err.mean()), control_mae_meV=float(control_err.mean()), **boot(rows[seed]),
                           other_differences={k: [fine.get(k), control.get(k)] for k in differs})
    result = dict(rows=[int(ROWS[0]), int(ROWS[-1]) + 1], pairs=pairs)
    if len(seeds) == 4:
        result.update(new_seeds=list(NEW_SEEDS), new_seed_mean=boot(np.mean([rows[s] for s in NEW_SEEDS], axis=0)),
                      report_only_mean_43_45=boot(np.mean([rows[s] for s in (43, 44, 45)], axis=0)), verdict=verdict(pairs))
        (HERE / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
