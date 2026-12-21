"""Frozen verdict for pcqm_full_indep_members_colab_20261219 (see protocol.md). Reads only saved K=8 prediction files.

  score_ensemble.py --registered REG.pt --member1 M1.pt --member2 M2.pt --out report.json
Each file holds pred_ev, truth_ev, source_idx (eval_tail_holdout_tgt.py output). Run it once, after both members are scored.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

REFERENCE_MAE_MEV = 81.249
SANITY_BAND_MEV = 2.0
ADOPT_MAX_MEV = 79.75
LIMITED_MAX_MEV = 80.75


def verdict(e3, member_maes):
    """member_maes: list of two MAEs in meV, or None for a member with no number."""
    if any(m is None for m in member_maes):
        return "INCOMPLETE"
    if any(abs(m - REFERENCE_MAE_MEV) > SANITY_BAND_MEV for m in member_maes):
        return "INVALID"
    return "ADOPT" if e3 <= ADOPT_MAX_MEV else "LIMITED" if e3 <= LIMITED_MAX_MEV else "NULL"


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved["pred_ev"].reshape(-1).double(), saved["truth_ev"].reshape(-1).double(), saved["source_idx"].reshape(-1)


def mae_mev(pred, truth):
    from ogb.lsc import PCQM4Mv2Evaluator
    observed = PCQM4Mv2Evaluator().eval({"y_pred": pred, "y_true": truth})["mae"]
    exact = float(np.abs(pred.numpy() - truth.numpy()).mean(dtype=np.float64))
    if not np.isclose(observed, exact, rtol=1e-13, atol=1e-15):
        raise ArithmeticError("OGB MAE differs from the float64 mean absolute error")
    return exact * 1000.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registered", "member1", "member2", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out exists; the verdict is computed once")
    preds, truth, source = {}, None, None
    for name in ("registered", "member1", "member2"):
        pred, t, s = load(getattr(args, name))
        if truth is None:
            truth, source = t, s
        elif not (torch.equal(t, truth) and torch.equal(s, source)):
            raise ValueError(f"{name}: truth or source_idx differs from the first file")
        if not torch.isfinite(pred).all() or pred.shape != truth.shape:
            raise ValueError(f"{name}: invalid predictions")
        preds[name] = pred
    if len(truth) != 128_606 or int(source[0]) != 3_250_000 or int(source[-1]) != 3_378_605:
        raise ValueError("Files do not cover the tail holdout rows")
    singles = {name: mae_mev(pred, truth) for name, pred in preds.items()}
    e3 = mae_mev((preds["registered"] + preds["member1"] + preds["member2"]) / 3.0, truth)
    members_only = mae_mev((preds["member1"] + preds["member2"]) / 2.0, truth)
    diff = (((preds["registered"] + preds["member1"] + preds["member2"]) / 3.0 - truth).abs()
            - (preds["registered"] - truth).abs()).numpy() * 1000.0
    rng = np.random.default_rng(0)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff), dtype=np.int32)].mean() for _ in range(2000)])
    report = dict(
        format="molgap-full-indep-members-verdict-v1", verdict=verdict(e3, [singles["member1"], singles["member2"]]),
        ensemble3_mae_meV=e3, member_mae_meV={k: singles[k] for k in ("member1", "member2")},
        registered_mae_meV=singles["registered"], reference_constant_meV=REFERENCE_MAE_MEV,
        thresholds=dict(adopt_max=ADOPT_MAX_MEV, limited_max=LIMITED_MAX_MEV, sanity_band=SANITY_BAND_MEV),
        report_only=dict(members_only_ensemble_mae_meV=members_only, ensemble3_minus_registered_meV=float(diff.mean()),
                         paired_bootstrap_ci95_meV=np.percentile(boots, [2.5, 97.5]).tolist(), draws=2000, seed=0),
        weights=[1 / 3, 1 / 3, 1 / 3], inputs={n: str(getattr(args, n)) for n in ("registered", "member1", "member2")})
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
