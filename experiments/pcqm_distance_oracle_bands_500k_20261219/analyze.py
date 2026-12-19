"""CPU scorer for evidence/oracle_bands_preds.npz. Writes result.json and prints the tables. Applies protocol.md's frozen rule."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Z = np.load(HERE / "evidence" / "oracle_bands_preds.npz")
ROWS = {"dev50000": slice(0, 50_000), "dev49000_501000": slice(1_000, 50_000)}
EDGES = (("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5-7", 5, 7), (">=8", 8, 99))
conds = [k[5:] for k in Z.files if k.startswith("pred_")]
truth = Z["truth_eV"].astype(np.float64)
rot, valid, source = Z["rot"], Z["valid"], Z["source_idx"]
assert source[0] == 500_000 and source[-1] == 549_999 and len(source) == 50_000
err = {c: np.abs(Z["pred_" + c].astype(np.float64) - truth) * 1000.0 for c in conds}


def block_ci(delta, block=1000, draws=2000, seed=0):
    """95% interval of mean(delta) resampling blocks of consecutive source rows."""
    blocks = delta[: len(delta) // block * block].reshape(-1, block).mean(1)
    rng = np.random.default_rng(seed)
    means = blocks[rng.integers(0, len(blocks), (draws, len(blocks)))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize(cut):
    out = dict(rows=int(len(err["C1_P"][cut])))
    out["mae"] = {c: float(err[c][cut].mean()) for c in conds}
    out["mae_valid_only"] = {c: float(err[c][cut][valid[cut]].mean()) for c in conds}
    bands = {}
    for name, lo, hi in EDGES:
        m = (rot[cut] >= lo) & (rot[cut] <= hi)
        bands[name] = dict(rows=int(m.sum()), share=float(m.mean()), mae={c: float(err[c][cut][m].mean()) for c in conds})
    out["rot_bands"] = bands
    p = out["mae"]
    out["recovery"] = {}
    for model, base in (("C1", "C1_P"), ("M2", "M2_Pexp"), ("M3", "M3_P")):
        r = {}
        for part in ("all", "near", "far"):
            delta = err[base][cut] - err[f"{model}_T_{part}"][cut]
            r[part] = dict(meV=float(delta.mean()), ci95=block_ci(delta))
            r[part]["by_rot_band"] = {name: float(delta[(rot[cut] >= lo) & (rot[cut] <= hi)].mean()) for name, lo, hi in EDGES}
        r["quantisation_loss_meV"] = float(p[f"{model}_Q_all"] - p[f"{model}_T_all"])
        out["recovery"][model] = r
    # post-hoc C1 controls: which part of the gain is the distance value and which is the "certain" flag (entropy = std = 0)
    out["c1_controls"] = {}
    for kind, label in (("T", "true RBF + zero uncertainty"), ("Tk", "true RBF + predicted uncertainty kept"), ("Z", "predicted RBF + zero uncertainty")):
        out["c1_controls"][kind] = dict(description=label, recovery_meV={
            part: float(p["C1_P"] - p[f"C1_{kind}_{part}"]) for part in ("all", "near", "far", "h12", "h3", "h46", "h7p")})
    # cross-model readings against the C1 baseline
    out["recovery"]["M2_vs_C1_P"] = {part: float(p["C1_P"] - p[f"M2_T_{part}"]) for part in ("all", "near", "far")}
    out["recovery"]["M3_vs_C1_P"] = {part: float(p["C1_P"] - p[f"M3_T_{part}"]) for part in ("all", "near", "far")}
    return out


res = {name: summarize(cut) for name, cut in ROWS.items()}

# M1 distance error by hop band (valid pairs), overall and per rotatable band
hop = ("1", "2", "3", "4-6", ">6")
def m1_table(cut):
    rows = {}
    groups = {"all": np.ones(len(rot[cut]), bool)}
    groups.update({f"rot {n}": (rot[cut] >= lo) & (rot[cut] <= hi) for n, lo, hi in EDGES})
    for name, m in groups.items():
        e = Z["exp_sum"][cut][m].sum(0)
        c = Z["exp_cnt"][cut][m].sum(0)
        ms, mc = Z["mode_sum"][cut][m].sum(0), Z["mode_cnt"][cut][m].sum(0)
        rows[name] = {h: dict(pairs=int(c[k]), expected_dist_mae_A=float(e[k] / max(c[k], 1)),
                              mode_pairs_lt8A=int(mc[k]), mode_mae_lt8A=float(ms[k] / max(mc[k], 1))) for k, h in enumerate(hop)}
    return rows
res["m1_distance_error_by_hop"] = {"dev50000": m1_table(slice(0, 50_000)), "dev49000_501000": m1_table(slice(1_000, 50_000))}

# frozen rule on the 49,000-row precedent range
main = res["dev49000_501000"]["recovery"]
c_near, c_far = main["C1"]["near"]["meV"], main["C1"]["far"]["meV"]
m_near, m_far = main["M2"]["near"]["meV"], main["M2"]["far"]["meV"]
c1_valid = main["C1"]["all"]["meV"] > 0  # C1 true-distance substitution helps at all
near_ok = (c_near >= 10 and m_near >= 10)
far_ok = (c_far >= 2 * c_near and m_far >= 2 * m_near)
if not c1_valid:
    branch = "C1 substitution void (T_all not better than P); M2 only: " + (
        "near-range" if m_near >= 10 else "far-dominated" if m_far >= 2 * m_near else "mixed")
elif near_ok:
    branch = "NEAR_RANGE_MISSING: triplet-front route first"
elif far_ok:
    branch = "FAR_DOMINATED: triplet-front route closed"
else:
    branch = "MIXED"
m3_near, m3_far = main["M3"]["near"]["meV"], main["M3"]["far"]["meV"]
res["posthoc_robustness"] = dict(
    note="not part of the frozen rule; M2_Pexp is far off-distribution (M2 never saw predicted distances), M3 was fine-tuned on M1 samples",
    R_near_M3=m3_near, R_far_M3=m3_far,
    near_condition_C1_M3=bool(c_near >= 10 and m3_near >= 10), far_condition_C1_M3=bool(c_far >= 2 * c_near and m3_far >= 2 * m3_near))
res["decision"] = dict(rule="protocol.md frozen reading rule, evaluated on dev rows [501000, 550000)", R_near_C1=c_near, R_far_C1=c_far,
                       R_near_M2=m_near, R_far_M2=m_far, near_condition=bool(near_ok), far_condition=bool(far_ok), branch=branch)
res["meta"] = json.loads(str(Z["meta_json"]))
res["reproduction"] = dict(C1_P_mae_dev50000=res["dev50000"]["mae"]["C1_P"], reference_C1=91.676, M2_repro_mae_dev50000=res["dev50000"]["mae"]["M2_repro"],
                           reference_M2=56.931)
(HERE / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

# ---- print
for name in ("dev50000", "dev49000_501000"):
    r = res[name]
    print(f"\n== {name} ({r['rows']} rows) MAE meV")
    print(f"{'cond':10s} {'all':>8s} " + " ".join(f"{b:>8s}" for b, _, _ in EDGES))
    print(f"{'rows':10s} {r['rows']:8d} " + " ".join(f"{r['rot_bands'][b]['rows']:8d}" for b, _, _ in EDGES))
    for c in conds:
        print(f"{c:10s} {r['mae'][c]:8.3f} " + " ".join(f"{r['rot_bands'][b]['mae'][c]:8.2f}" for b, _, _ in EDGES))
    print("recovery:", json.dumps(r["recovery"]))
print("\nM1 distance error (dev49000) expected-distance MAE A [pairs]:")
for g, t in res["m1_distance_error_by_hop"]["dev49000_501000"].items():
    print(f"{g:9s} " + "  ".join(f"{h}:{t[h]['expected_dist_mae_A']:.3f}[{t[h]['pairs']}]" for h in hop))
print("\nC1 controls (recovery meV vs C1_P, dev49000):", json.dumps(res["dev49000_501000"]["c1_controls"]))
print("ROBUSTNESS", json.dumps(res["posthoc_robustness"]))
print("\nDECISION", json.dumps(res["decision"]))
print("REPRO", json.dumps(res["reproduction"]))
