"""CPU scorer for evidence/qsweep_preds.npz. Applies protocol.md (gate G0, decision rule) and writes result.json."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Z = np.load(HERE / "evidence" / (sys.argv[1] if len(sys.argv) > 1 else "qsweep_preds.npz"))
full = len(Z["truth_eV"]) == 50_000
# Recorded in experiments/pcqm_distance_oracle_bands_500k_20261219/result.json, dev49000_501000 (C1_P, C1_T_all); frozen in protocol.md.
REF_Q0, REF_Q1, TOL_Q0, TOL_Q1 = 92.00515766289769, 64.76722160407475, 0.10, 0.50
DRAWS, SEED, KILL_FRACTION = 10_000, 0, 0.15
cut = slice(1_000, None) if full else slice(0, None)  # rows [501000, 550000)
truth = Z["truth_eV"].astype(np.float64)[cut]
conds = [k[5:] for k in Z.files if k.startswith("pred_")]
err = {c: np.abs(Z["pred_" + c].astype(np.float64)[cut] - truth) * 1000.0 for c in conds}
mae = {c: float(e.mean()) for c, e in err.items()}
n = len(truth)

rng = np.random.default_rng(SEED)
pairs = {"D25": ("F0_all", "F25_all"), "D50": ("F0_all", "F50_all"), "D1": ("F0_all", "F100_all")}
delta = {k: err[a] - err[b] for k, (a, b) in pairs.items()}
boot = {k: np.empty(DRAWS) for k in (*delta, "r25", "r50")}
for start in range(0, DRAWS, 250):  # same resamples for every contrast
    pick = rng.integers(0, n, (min(250, DRAWS - start), n))
    m = {k: v[pick].mean(1) for k, v in delta.items()}
    sl = slice(start, start + len(pick))
    for k in delta:
        boot[k][sl] = m[k]
    boot["r25"][sl], boot["r50"][sl] = m["D25"] / m["D1"], m["D50"] / m["D1"]


def ci(a):
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


D = {k: float(v.mean()) for k, v in delta.items()}
res = dict(rows=n, scored_rows="[501000, 550000)" if full else "smoke (first rows only)", mae_meV={c: mae[c] for c in conds},
           D_meV={k: dict(value=D[k], ci95=ci(boot[k])) for k in D}, ratio_D25_over_D1=dict(value=D["D25"] / D["D1"], ci95=ci(boot["r25"])),
           ratio_D50_over_D1=dict(value=D["D50"] / D["D1"], ci95=ci(boot["r50"])), meta=json.loads(str(Z["meta_json"])))
res["curve_shape"] = ("linear" if abs(D["D25"] / D["D1"] - 0.25) <= 0.05 and abs(D["D50"] / D["D1"] - 0.5) <= 0.05
                      else "concave (early gain)" if D["D25"] / D["D1"] > 0.25 else "convex (late gain)")
d0, d1 = mae["F0_all"] - REF_Q0, mae["F100_all"] - REF_Q1
if full:  # reproduction on all 50,000 rows against the 91.676 reference (reported, not gated)
    res["q0_mae_dev50000"] = float(np.abs(Z["pred_F0_all"].astype(np.float64) - Z["truth_eV"].astype(np.float64)).mean() * 1000.0)
res["G0"] = dict(q0_mae=mae["F0_all"], q0_ref=REF_Q0, q0_diff=d0, q1_mae=mae["F100_all"], q1_ref=REF_Q1, q1_diff=d1,
                 passed=bool(abs(d0) <= TOL_Q0 and abs(d1) <= TOL_Q1))
if not full:
    res["outcome"] = "SMOKE_NOT_SCORED"
elif not res["G0"]["passed"]:
    res["outcome"] = "INVALID_PIPELINE"
elif D["D25"] < KILL_FRACTION * D["D1"]:
    res["outcome"] = "KILL_INTERPOLATION"
else:
    res["outcome"] = "PROCEED_TO_TRAINING_ARMS"
bands = {}
for b, label in (("h12", "1-2 hops"), ("h3", "3 hops"), ("h46", "4-6 hops"), ("h7p", ">6 hops")):
    if f"F25_{b}" in mae:
        bands[b] = dict(label=label, recovery_meV={f"q{q}": mae["F0_all"] - mae[f"F{q}_{b}"] for q in (25, 50, 100)})
res["per_hop_band"] = bands
res["secondary_distance_level"] = {f"q{q}": dict(mae=mae[f"D{q}_all"], recovery_vs_D0_meV=mae["D0_all"] - mae[f"D{q}_all"]) for q in (25, 50)}
res["secondary_distance_level"]["D0_minus_F0_meV"] = mae["D0_all"] - mae["F0_all"]
(HERE / ("result.json" if full else "smoke_result.json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("rows", "G0", "D_meV", "ratio_D25_over_D1", "ratio_D50_over_D1", "curve_shape", "outcome", "per_hop_band",
                                      "secondary_distance_level")}, indent=1))
print({c: round(v, 3) for c, v in mae.items()})
