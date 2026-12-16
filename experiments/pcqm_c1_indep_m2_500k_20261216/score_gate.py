"""The pre-registered gate on dev rows [501000,550000), CPU only. Rules: protocol.md.

G1: MAE(c1@fine + C1') <= MAE(c1@fine + c1@fine_s43) - 1.0 meV, and the 95% row-block CI of the difference is below 0.
G2: residual correlation(c1@fine, C1') <= 0.93. PASS = G1 and G2.
END = correlation >= 0.945, or pair gain < 1.0 meV, or the CI is not below 0. Anything else is NOT_PASS.
Report only (not gating): E4 + C1' against E4 + c1@fine_s43, and c1@fine + the C1-on-fine seed 43 back.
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
C1FINE_S43 = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/retrieved_w2/molgap-s1-ceiling-w2-c1fine/"
                  "molgap-s1-ceiling-w2-c1fine/s43/C1_exrbf_frozen/dev_predictions.npz")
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
    control, _ = dev_rows(PREDS / "c1@fine_s43")
    new, new_truth = dev_rows(args.candidate.resolve())
    if not np.array_equal(truth, new_truth):
        raise ValueError("Candidate labels differ from the stored dev labels")
    pair = compare(mae([base, new], truth), mae([base, control], truth))
    residual_corr = float(np.corrcoef(base - truth, new - truth)[0, 1])
    gain, below_zero = -pair["delta_meV"], bool(pair["ci95_meV"] and pair["ci95_meV"][1] < 0)
    g1, g2 = bool(gain >= 1.0 and below_zero), bool(residual_corr <= 0.93)
    ended = residual_corr >= 0.945 or gain < 1.0 or not below_zero
    e4 = [dev_rows(PREDS / name)[0] for name in E4]
    other = np.load(C1FINE_S43)
    if not np.array_equal(other["source_idx"][GAP:], ROWS):
        raise ValueError("C1-on-fine rows differ")
    other = other["k1_single"][GAP:].astype(np.float64)
    result = dict(
        rows=[int(ROWS[0]), int(ROWS[-1]) + 1], n=len(ROWS), candidate=args.candidate.resolve().as_posix(),
        single_mae_meV=dict(c1_fine=float(mae([base], truth).mean()), candidate=float(mae([new], truth).mean())),
        pair=pair, residual_corr=residual_corr, control_residual_corr=float(np.corrcoef(base - truth, control - truth)[0, 1]),
        G1=g1, G2=g2, verdict="PASS" if g1 and g2 else "END" if ended else "NOT_PASS",
        report_only=dict(
            e4_plus_candidate_vs_e4_plus_c1_fine_s43=compare(mae([*e4, new], truth), mae([*e4, control], truth)),
            c1_fine_plus_c1fine_s43=dict(pair_mae_meV=float(mae([base, other], truth).mean()),
                                         residual_corr=float(np.corrcoef(base - truth, other - truth)[0, 1]))))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
