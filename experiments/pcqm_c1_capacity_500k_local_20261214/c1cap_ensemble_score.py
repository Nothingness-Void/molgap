"""Pre-registered ensemble test (ENSEMBLE_TEST.md): add the big / control C1 back to the 4-member acc1 ensemble.

CPU, numpy only. Loads the acc1 dev predictions with `select_and_score.load` (acc1 worktree, read only), restricts them to
rows [501000, 550000), loads the C1 capacity predictions, scores every variant once, paired against E4 with
`block_bootstrap_widest`, and writes ensemble_result.json next to this script. No weights are fitted.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = (501_000, 550_000)
E4 = ("c1@fine", "d3full_s42@m1_molmean", "u1_unified", "s3_smallA_bigB")
GATE_MEV = -1.0


def load_acc1(acc1_script, preds):
    spec = importlib.util.spec_from_file_location("acc1_select_and_score", acc1_script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out, truth = {}, None
    for name in E4:
        pred, y = module.load(preds, name, "dev", module.DEV)
        keep = slice(ROWS[0] - module.DEV[0], ROWS[1] - module.DEV[0])
        out[name], y = pred[keep], y[keep]
        if truth is not None and not np.array_equal(truth, y):
            raise ValueError(f"{name}: truth differs")
        truth = y
    return out, truth


def load_c1cap(directory, names, truth):
    out = {}
    for name in names:
        z = np.load(directory / f"{name}.npz")
        if not np.array_equal(z["source_idx"], np.arange(*ROWS)):
            raise ValueError(f"{name}: source_idx is not [{ROWS[0]}, {ROWS[1]})")
        if not np.array_equal(z["truth_eV"], truth):
            raise ValueError(f"{name}: truth differs from the acc1 truth on the same rows")
        out[name] = z["pred_eV"].astype(np.float64)
    return out


def ncl_gate(base, y, args, bootstrap):
    """NCL pair test (NEXT_EXPERIMENT_DESIGN.md): pair = mean of its two members, E4 + pair as one 5th member, equal weights.
    G1 = JN pair - J0 pair; G2 = (E4 + JN pair) - (E4 + J0 pair); both paired per row with the widest block bootstrap."""
    names = [f"c1cap_{arm}_m{k}" for arm in ("J0", "JN") for k in (0, 1)]
    arms, source = load_c1cap(args.ncl, names, y), np.arange(*ROWS)
    pair = {arm: (arms[f"c1cap_{arm}_m0"] + arms[f"c1cap_{arm}_m1"]) / 2 for arm in ("J0", "JN")}
    err = {"E4": np.abs(np.mean([base[n] for n in E4], 0) - y) * 1000.0}
    for arm in pair:
        err[f"{arm} pair"] = np.abs(pair[arm] - y) * 1000.0
        err[f"E4+{arm} pair"] = np.abs(np.mean([*(base[n] for n in E4), pair[arm]], 0) - y) * 1000.0

    def paired(a, b):
        d = err[a] - err[b]
        boot = bootstrap(d, source)
        return dict(delta_meV=float(d.mean()), ci95_meV=boot["ci95"], ci_method=boot["ci_method"], probability_better=boot["probability_better"])

    g1, g2 = paired("JN pair", "J0 pair"), paired("E4+JN pair", "E4+J0 pair")
    g1_ok, g2_ok = g1["delta_meV"] <= GATE_MEV and g1["ci95_meV"][1] < 0, g2["delta_meV"] < 0 and g2["ci95_meV"][1] < 0
    crossing = any(g["delta_meV"] < 0 <= g["ci95_meV"][1] for g in (g1, g2))  # design text: "a negative delta whose CI crosses 0"
    verdict = "PASS" if g1_ok and g2_ok else ("SMALL_OR_NULL" if g1_ok or crossing else "NEGATIVE_UNDER_CONTRACT")  # design: "G1 only" -> SMALL_OR_NULL
    result = dict(rows=list(ROWS), n_rows=len(source), mae_meV={k: float(v.mean()) for k, v in err.items()},
                  single_member_mae_meV={n: float(np.abs(arms[n] - y).mean() * 1000) for n in names},
                  resid_corr={arm: float(np.corrcoef(arms[f"c1cap_{arm}_m0"] - y, arms[f"c1cap_{arm}_m1"] - y)[0, 1]) for arm in pair},
                  G1_JN_pair_minus_J0_pair=g1, G2_E4JN_minus_E4J0=g2, G1_pass=bool(g1_ok), G2_pass=bool(g2_ok),
                  JN_pair_vs_E4=paired("E4+JN pair", "E4"), J0_pair_vs_E4=paired("E4+J0 pair", "E4"), verdict=verdict)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1cap", type=Path, default=Path("D:/molgap-artifacts/local500k/c1_capacity_ens/preds"))
    parser.add_argument("--acc1-preds", type=Path, default=Path("D:/molgap-artifacts/acc1-ensemble-20261212/preds"))
    parser.add_argument("--acc1-script", type=Path,
                        default=Path("D:/molgap-worktrees/acc1-20261212/experiments/pcqm_acc1_ensemble_20261212/select_and_score.py"))
    parser.add_argument("--ncl", type=Path, help="NCL mode: directory holding c1cap_{J0,JN}_m{0,1}.npz; scores G1 and G2 instead")
    parser.add_argument("--out", type=Path, help="default: ensemble_result.json, or ncl_result.json with --ncl")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from molgap.router import block_bootstrap_widest  # noqa: E402

    args.out = args.out or HERE / ("ncl_result.json" if args.ncl else "ensemble_result.json")
    base, y = load_acc1(args.acc1_script, args.acc1_preds)
    if args.ncl:
        return ncl_gate(base, y, args, block_bootstrap_widest)
    names = [f"c1cap_{shape}_s{seed}" for shape in ("big", "control") for seed in (42, 43)]
    arms = load_c1cap(args.c1cap, names, y)
    members = {n: p for n, p in base.items()}
    members["big"] = (arms["c1cap_big_s42"] + arms["c1cap_big_s43"]) / 2
    members["control"] = (arms["c1cap_control_s42"] + arms["c1cap_control_s43"]) / 2
    members.update({n: arms[n] for n in names})
    rest = [n for n in E4 if n != "c1@fine"]
    variants = {
        "E4": list(E4),
        "E4+big": [*E4, "big"],
        "E4+big_s42": [*E4, "c1cap_big_s42"],
        "E4+big_s43": [*E4, "c1cap_big_s43"],
        "E4+control": [*E4, "control"],
        "E4+control_s42": [*E4, "c1cap_control_s42"],
        "E4+control_s43": [*E4, "c1cap_control_s43"],
        "E4 with big replacing c1@fine": ["big", *rest],
        "E4 with control replacing c1@fine": ["control", *rest],
    }
    source = np.arange(*ROWS)
    err = {k: np.abs(np.mean([members[m] for m in v], 0) - y) * 1000.0 for k, v in variants.items()}

    def paired(a, b):
        d = err[a] - err[b]
        boot = block_bootstrap_widest(d, source)
        return dict(delta_meV=float(d.mean()), ci95_meV=boot["ci95"], ci_method=boot["ci_method"],
                    probability_better=boot["probability_better"])

    result = dict(rows=list(ROWS), n_rows=len(source), e4_members=list(E4), weights="equal",
                  single_member_mae_meV={n: float(np.abs(members[n] - y).mean() * 1000) for n in
                                         [*E4, "big", "control", *names]},
                  variants={k: dict(members=variants[k], mae_meV=float(err[k].mean()),
                                    vs_E4=paired(k, "E4") if k != "E4" else None) for k in variants},
                  big_member_vs_control_member=paired("E4+big", "E4+control"))
    primary = result["variants"]["E4+big"]["vs_E4"]
    passed = primary["delta_meV"] <= GATE_MEV and primary["ci95_meV"][1] < 0
    small = primary["delta_meV"] < 0 and primary["ci95_meV"][1] < 0
    replace = result["variants"]["E4 with big replacing c1@fine"]["vs_E4"]
    result["verdict"] = "PASS" if passed else ("SMALL_GAIN_BELOW_GATE" if small else "NOT_PASS")
    result["big_replaces_c1fine_better_than_E4"] = bool(replace["delta_meV"] < 0 and replace["ci95_meV"][1] < 0)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for k, v in result["variants"].items():
        d = v["vs_E4"]
        print(f"{k:36s} MAE {v['mae_meV']:8.3f}" + (f"  delta {d['delta_meV']:+.3f}  CI {d['ci95_meV'][0]:+.3f}..{d['ci95_meV'][1]:+.3f}" if d else ""))
    print("big member vs control member:", result["big_member_vs_control_member"])
    print("VERDICT", result["verdict"], "| big replaces c1@fine better than E4:", result["big_replaces_c1fine_better_than_E4"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
