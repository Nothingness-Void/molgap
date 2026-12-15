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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1cap", type=Path, default=Path("D:/molgap-artifacts/local500k/c1_capacity_ens/preds"))
    parser.add_argument("--acc1-preds", type=Path, default=Path("D:/molgap-artifacts/acc1-ensemble-20261212/preds"))
    parser.add_argument("--acc1-script", type=Path,
                        default=Path("D:/molgap-worktrees/acc1-20261212/experiments/pcqm_acc1_ensemble_20261212/select_and_score.py"))
    parser.add_argument("--out", type=Path, default=HERE / "ensemble_result.json")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from molgap.router import block_bootstrap_widest  # noqa: E402

    base, y = load_acc1(args.acc1_script, args.acc1_preds)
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
