"""The pre-registered gate on dev rows [501000,550000), CPU only. Rules: protocol.md.

G1: |error| of (c1@fine + C1') minus the mean over four control pairs (c1@fine + a C1 back from the accepted M2,
seeds 42-45) <= -1.0 meV, and the 95% row-block CI of that difference is below 0.
G2: residual correlation(c1@fine, C1') <= mean correlation of the four control pairs - 0.015.
VALID: the C1' single-model MAE must lie within 1.5 meV of the mean single MAE of the four control backs; outside
it the verdict is INVALID (a weak M2' would fail G1 for quality, not diversity) and the line is not closed.
PASS = VALID, G1 and G2. A valid run that does not pass closes the line.
Report only (not gating): E4 + C1' against E4 and against E4 + the seed-42 control back.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src"),
                "D:/molgap-worktrees/acc1-20261212/experiments/pcqm_acc1_ensemble_20261212"]

from molgap.router import assert_disjoint_split, block_bootstrap_widest  # noqa: E402
from select_and_score import load  # noqa: E402  # ACC-1 loader: full dev range, rows sorted and checked

PREDS = Path("D:/molgap-artifacts/acc1-ensemble-20261212/preds")
BACKS = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/retrieved_w2/molgap-s1-ceiling-w2-c1fine/"
             "molgap-s1-ceiling-w2-c1fine")
SEEDS = (42, 43, 44, 45)
E4 = ("c1@fine", "d3full_s42@m1_molmean", "u1_unified", "s3_smallA_bigB")
DEV, GAP = (500_000, 550_000), 1_000
ROWS = np.arange(DEV[0] + GAP, DEV[1])


def dev_rows(folder):
    pred, truth = load(folder.parent, folder.name, "dev", DEV)
    return pred[GAP:], truth[GAP:]


def mae(members, truth):
    """Per-row |error| in meV of the equal-weight mean of the members."""
    return np.abs(np.mean(members, axis=0) - truth) * 1000.0


def compare(new, old):
    delta = new - old
    boot = block_bootstrap_widest(delta, ROWS)
    return dict(new_mae_meV=float(new.mean()), old_mae_meV=float(old.mean()), delta_meV=float(delta.mean()),
                ci95_meV=boot["ci95"], ci_method=boot["ci_method"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, type=Path, help="folder holding the C1' dev.npz")
    parser.add_argument("--out", type=Path, help="result.json; default: print only")
    args = parser.parse_args(argv)
    assert_disjoint_split(np.arange(500_000), ROWS)
    base, truth = dev_rows(PREDS / "c1@fine")
    new, new_truth = dev_rows(args.candidate.resolve())
    if not np.array_equal(truth, new_truth):
        raise ValueError("Candidate labels differ from the stored dev labels")
    backs = []
    for seed in SEEDS:
        stored = np.load(BACKS / f"s{seed}" / "C1_exrbf_frozen" / "dev_predictions.npz")
        if not np.array_equal(stored["source_idx"][GAP:], ROWS):
            raise ValueError("Control back rows differ")
        backs.append(stored["k1_single"][GAP:].astype(np.float64))
    control_pairs = np.stack([mae([base, back], truth) for back in backs])
    pair = compare(mae([base, new], truth), control_pairs.mean(axis=0))
    control_corr = [float(np.corrcoef(base - truth, back - truth)[0, 1]) for back in backs]
    residual_corr = float(np.corrcoef(base - truth, new - truth)[0, 1])
    corr_limit = float(np.mean(control_corr)) - 0.015
    g1 = bool(pair["delta_meV"] <= -1.0 and pair["ci95_meV"] and pair["ci95_meV"][1] < 0)
    g2 = bool(residual_corr <= corr_limit)
    control_single = [float(mae([back], truth).mean()) for back in backs]
    valid = bool(abs(float(mae([new], truth).mean()) - float(np.mean(control_single))) <= 1.5)
    e4 = [dev_rows(PREDS / name)[0] for name in E4]
    result = dict(
        rows=[int(ROWS[0]), int(ROWS[-1]) + 1], n=len(ROWS), candidate=args.candidate.resolve().as_posix(),
        single_mae_meV=dict(c1_fine=float(mae([base], truth).mean()), candidate=float(mae([new], truth).mean())),
        pair=pair, control_pair_mae_meV=[float(row.mean()) for row in control_pairs],
        residual_corr=residual_corr, control_residual_corr=control_corr, residual_corr_limit=corr_limit,
        control_single_mae_meV=control_single, G1=g1, G2=g2, valid=valid,
        verdict="INVALID" if not valid else "PASS" if g1 and g2 else "END",
        report_only=dict(
            e4_plus_candidate_vs_e4=compare(mae([*e4, new], truth), mae(e4, truth)),
            e4_plus_candidate_vs_e4_plus_control_s42=compare(mae([*e4, new], truth), mae([*e4, backs[0]], truth))))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
