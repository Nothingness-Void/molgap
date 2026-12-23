"""Pre-registered gate scorer for pcqm_c1_indep_m2_kaggle_500k_20261219 (CPU only).

Implements protocol.md on dev rows [501000, 550000), K=1 final EMA, using
molgap.router.block_bootstrap_widest.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from molgap.router import assert_disjoint_split, block_bootstrap_widest  # noqa: E402

GAP = 1_000
ROWS = np.arange(500_000 + GAP, 550_000)
SEEDS = ("m2s42", "m2s43", "m2s44", "m2s45")
SHARED_M2_BACKS = Path(
    "D:/molgap-artifacts/stage1-ceiling-push-20261211/retrieved_w2/"
    "molgap-s1-ceiling-w2-c1fine/molgap-s1-ceiling-w2-c1fine"
)
ACC1_PREDS = Path("D:/molgap-artifacts/acc1-ensemble-20261212/preds")
E4_NAMES = ("c1@fine", "d3full_s42@m1_molmean", "u1_unified", "s3_smallA_bigB")


def mae_vec(preds, truth):
    return np.abs(np.mean(preds, axis=0) - truth) * 1000.0


def resid_corr(a, b, truth):
    return float(np.corrcoef(a - truth, b - truth)[0, 1])


def compare(new_err, old_err):
    delta = new_err - old_err
    boot = block_bootstrap_widest(delta, ROWS)
    return {
        "new_mae_meV": float(new_err.mean()),
        "old_mae_meV": float(old_err.mean()),
        "delta_meV": float(delta.mean()),
        "ci95_meV": boot["ci95"],
        "ci_method": boot["ci_method"],
    }


def load_member(lane_dir: Path, stage: str):
    c1_dir = lane_dir / stage / "C1_exrbf_frozen"
    comp_path = c1_dir / "completion.json"
    if not comp_path.is_file():
        return None
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    if comp.get("status") != "COMPLETE" or comp.get("completed") != 20:
        return None
    g3 = json.loads((c1_dir / "gate3_cloud.json").read_text(encoding="utf-8"))
    npz = np.load(c1_dir / "dev_predictions.npz")
    if not np.array_equal(npz["source_idx"][GAP:], ROWS):
        raise ValueError(f"Row mismatch in {c1_dir}")
    return {
        "path": str(c1_dir),
        "completed": int(comp["completed"]),
        "frozen_m1_unchanged": bool(g3.get("frozen_m1_unchanged", False)),
        "m1_weight_sha256": g3.get("m1_weight_sha256"),
        "m3_weight_sha256": g3.get("m3_weight_sha256"),
        "truth": npz["truth_eV"][GAP:].astype(np.float64),
        "k1": npz["k1_single"][GAP:].astype(np.float64),
        "k8": npz["k8_m1_dropout_mean"][GAP:].astype(np.float64),
    }


def resolve_lane_dirs(slot1: Path, slot2: Path, slot2_resume: Path | None):
    s1_root = slot1 / "molgap-c1-indep-m2-slot1-500k"
    s2_root = slot2 / "molgap-c1-indep-m2-slot2-500k"
    s2r_root = (slot2_resume / "molgap-c1-indep-m2-slot2-500k") if slot2_resume else None
    mapping = {}
    for lane in ("m2s42", "m2s43"):
        mapping[(lane, "B")] = s1_root / lane
        mapping[(lane, "C")] = s1_root / lane
    for lane in ("m2s44", "m2s45"):
        for st in ("B", "C"):
            cand = (s2r_root / lane) if s2r_root is not None else None
            if cand is not None and (cand / st / "C1_exrbf_frozen" / "completion.json").is_file():
                mapping[(lane, st)] = cand
            else:
                mapping[(lane, st)] = s2_root / lane
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot1", required=True, type=Path)
    parser.add_argument("--slot2", required=True, type=Path)
    parser.add_argument("--slot2-resume", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    assert_disjoint_split(np.arange(500_000), ROWS)
    lane_map = resolve_lane_dirs(args.slot1, args.slot2, args.slot2_resume)

    members = {}
    missing = []
    truth = None
    for lane in SEEDS:
        for st in ("B", "C"):
            m = load_member(lane_map[(lane, st)], st)
            if m is None:
                missing.append(f"{lane}/{st}")
            else:
                if truth is None:
                    truth = m["truth"]
                elif not np.array_equal(truth, m["truth"]):
                    raise ValueError(f"Truth mismatch in {lane}/{st}")
                members[(lane, st)] = m

    if missing:
        result = {"verdict": "INCOMPLETE", "missing": missing}
        print(json.dumps(result, indent=1))
        return 2

    all_m1_unchanged = all(m["frozen_m1_unchanged"] for m in members.values())
    m1_hashes = sorted({m["m1_weight_sha256"] for m in members.values()})
    single_mae = {f"{l}/{s}": float(mae_vec([members[(l, s)]["k1"]], truth).mean())
                  for l in SEEDS for s in ("B", "C")}
    mean_single = float(np.mean(list(single_mae.values())))
    max_single_dev = float(max(abs(v - mean_single) for v in single_mae.values()))
    valid = bool(all_m1_unchanged and len(m1_hashes) == 1 and max_single_dev <= 1.5)

    # 4 control pairs: each M2 start paired across C1 seed 42 (B) and seed 43 (C)
    control_errs = {}
    control_corrs = {}
    for l in SEEDS:
        pb, pc = members[(l, "B")]["k1"], members[(l, "C")]["k1"]
        control_errs[f"{l}:B+C"] = mae_vec([pb, pc], truth)
        control_corrs[f"{l}:B+C"] = resid_corr(pb, pc, truth)
    control_mean_err = np.mean(list(control_errs.values()), axis=0)
    control_mean_mae = float(control_mean_err.mean())
    control_mean_corr = float(np.mean(list(control_corrs.values())))

    # 6 cross pairs: unordered pairs of M2 starts, both C1 seed 42 (B)
    cross_errs = {}
    cross_corrs = {}
    for l1, l2 in itertools.combinations(SEEDS, 2):
        p1, p2 = members[(l1, "B")]["k1"], members[(l2, "B")]["k1"]
        key = f"{l1}+{l2}:B"
        cross_errs[key] = mae_vec([p1, p2], truth)
        cross_corrs[key] = resid_corr(p1, p2, truth)
    cross_mean_err = np.mean(list(cross_errs.values()), axis=0)
    cross_mean_mae = float(cross_mean_err.mean())
    cross_mean_corr = float(np.mean(list(cross_corrs.values())))

    pair_contrast = compare(cross_mean_err, control_mean_err)
    each_cross_better = all(float(v.mean()) < control_mean_mae for v in cross_errs.values())
    g1 = bool(
        pair_contrast["delta_meV"] <= -1.0
        and pair_contrast["ci95_meV"][1] < 0.0
        and each_cross_better
    )
    corr_delta = cross_mean_corr - control_mean_corr
    g2 = bool(cross_mean_corr <= control_mean_corr - 0.015)

    verdict = "INVALID" if not valid else ("PASS" if (g1 and g2) else "END")

    # Report-only 4-member ensemble comparisons
    indep4_preds = [members[(l, "B")]["k1"] for l in SEEDS]
    indep4_err = mae_vec(indep4_preds, truth)
    indep4_k8_err = mae_vec([members[(l, "B")]["k8"] for l in SEEDS], truth)
    report_only = {
        "indep4_k1_mae_meV": float(indep4_err.mean()),
        "indep4_k8_mae_meV": float(indep4_k8_err.mean()),
    }
    if all((SHARED_M2_BACKS / f"s{s}" / "C1_exrbf_frozen" / "dev_predictions.npz").is_file() for s in (42, 43, 44, 45)):
        shared4 = []
        for s in (42, 43, 44, 45):
            d = np.load(SHARED_M2_BACKS / f"s{s}" / "C1_exrbf_frozen" / "dev_predictions.npz")
            assert np.array_equal(d["source_idx"][GAP:], ROWS)
            shared4.append(d["k1_single"][GAP:].astype(np.float64))
        shared4_err = mae_vec(shared4, truth)
        report_only["indep4_vs_shared4_k1"] = compare(indep4_err, shared4_err)

    result = {
        "rows": [int(ROWS[0]), int(ROWS[-1]) + 1],
        "n": int(len(ROWS)),
        "all_m1_unchanged": all_m1_unchanged,
        "m1_weight_sha256": m1_hashes[0] if len(m1_hashes) == 1 else m1_hashes,
        "single_mae_meV": single_mae,
        "single_mae_mean_meV": mean_single,
        "single_mae_max_abs_dev_meV": max_single_dev,
        "control_pair_mae_meV": {k: float(v.mean()) for k, v in control_errs.items()},
        "control_pair_mean_mae_meV": control_mean_mae,
        "cross_pair_mae_meV": {k: float(v.mean()) for k, v in cross_errs.items()},
        "cross_pair_mean_mae_meV": cross_mean_mae,
        "each_cross_better_than_control_mean": each_cross_better,
        "pair_contrast": pair_contrast,
        "control_residual_corr": control_corrs,
        "control_residual_corr_mean": control_mean_corr,
        "cross_residual_corr": cross_corrs,
        "cross_residual_corr_mean": cross_mean_corr,
        "residual_corr_delta": corr_delta,
        "residual_corr_limit": control_mean_corr - 0.015,
        "valid": valid,
        "G1": g1,
        "G2": g2,
        "verdict": verdict,
        "report_only": report_only,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
