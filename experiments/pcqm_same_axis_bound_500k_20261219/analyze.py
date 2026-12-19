"""CPU scorer for evidence/bound_*.npz. Applies protocol.md's frozen rule. Writes result.json and prints the tables.
Labels: only the harness check reads the oracle-bands evidence file's stored dev truth (protocol.md, 'Harness check')."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORACLE = Path("D:/molgap-worktrees/oracle-bands-20261219/experiments/pcqm_distance_oracle_bands_500k_20261219/evidence/oracle_bands_preds.npz")
VARIANTS = ("same", "strict", "wrong", "same_sym")
EDGES = (("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5-7", 5, 7), (">=8", 8, 99))
STATUS = {0: "covered", 1: "rdkit_mismatch", 2: "no_candidate_pairs", 3: "no_eligible_group", 4: "skipped_exact_tie"}
SETS = {"TRAIN_A": "bound_TRAIN_A.npz", "TRAIN_B": "bound_TRAIN_B.npz", "DEV": "bound_DEV_FULL.npz"}
RULE_MEV = 1.0


def block_ci(values, block=1000, draws=2000, seed=0):
    blocks = values[: len(values) // block * block].reshape(-1, block).mean(1)
    rng = np.random.default_rng(seed)
    means = blocks[rng.integers(0, len(blocks), (draws, len(blocks)))].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def bound_terms(p, q, interaction):
    low, up = np.maximum(0.0, p + q - 1.0), np.minimum(p, q)
    pq = p * q
    width = np.maximum(pq - low, up - pq)
    delta_star = np.where(np.abs(low - pq) > np.abs(up - pq), low - pq, up - pq)
    return np.abs(interaction) * width, interaction * delta_star, width


def quantiles(x):
    return {k: float(v) for k, v in zip(("p05", "p25", "p50", "p75", "p95", "max"), np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95, 1.0]))} if len(x) else {}


def summarize(Z, v, cut, rng):
    status = Z[f"{v}_status"][cut]
    p, q, g = Z[f"{v}_p"][cut], Z[f"{v}_q"][cut], Z[f"{v}_g"][cut]
    rot = Z["rot"][cut]
    cov = status == 0
    inter = np.where(cov, (g[:, 0] - g[:, 1] - g[:, 2] + g[:, 3]) * 1000.0, 0.0)  # meV
    bound, signed, width = bound_terms(p, q, inter)
    bound, signed = np.where(cov, bound, 0.0), np.where(cov, signed, 0.0)
    n = len(status)
    out = dict(molecules=int(n), status_counts={STATUS[s]: int((status == s).sum()) for s in STATUS})
    out["coverage"] = dict(overall=float(cov.mean()), rot_3_7=float(cov[(rot >= 3) & (rot <= 7)].mean()))
    mid = cov & (np.minimum(p, 1 - p) >= 0.05) & (np.minimum(q, 1 - q) >= 0.05)
    out["coverage"]["both_events_between_5_and_95_pct"] = float(mid.mean())
    out["coverage"]["by_band"] = {name: dict(molecules=int(m.sum()), covered=float(cov[m].mean())) for name, lo, hi in EDGES for m in [(rot >= lo) & (rot <= hi)]}
    out["bound_all_molecules_meV"] = dict(mean=float(bound.mean()), ci95=block_ci(bound))
    out["signed_bound_all_molecules_meV"] = dict(mean=float(signed.mean()), ci95=block_ci(signed))
    out["mean_I_covered_meV"] = float(inter[cov].mean()) if cov.any() else None
    out["mean_abs_I_covered_meV"] = float(np.abs(inter[cov]).mean()) if cov.any() else None
    out["mean_bound_covered_meV"] = float(bound[cov].mean()) if cov.any() else None
    out["bound_by_band_all_molecules_meV"] = {name: float(bound[m].mean()) for name, lo, hi in EDGES for m in [(rot >= lo) & (rot <= hi)]}
    out["bound_rot_3_7_all_molecules_meV"] = float(bound[(rot >= 3) & (rot <= 7)].mean())
    out["distribution_covered"] = dict(abs_I_meV=quantiles(np.abs(inter[cov])), p=quantiles(p[cov]), q=quantiles(q[cov]), width=quantiles(width[cov]), bound_meV=quantiles(bound[cov]))
    out["share_of_bound_from_top_10pct_covered"] = float(np.sort(bound[cov])[::-1][: max(1, int(0.1 * cov.sum()))].sum() / max(bound.sum(), 1e-12)) if cov.any() else None
    # shuffle control: permute (p, q) among covered molecules within each band; keep own I
    shuffled = []
    for _ in range(20):
        p2, q2 = p.copy(), q.copy()
        for name, lo, hi in EDGES:
            ids = np.flatnonzero(cov & (rot >= lo) & (rot <= hi))
            perm = rng.permutation(ids)
            p2[ids], q2[ids] = p[perm], q[perm]
        b2, _, _ = bound_terms(p2, q2, inter)
        shuffled.append(float(np.where(cov, b2, 0.0).mean()))
    out["shuffle_control_mean_bound_meV"] = dict(mean=float(np.mean(shuffled)), sd=float(np.std(shuffled)))
    return out


def main():
    rng = np.random.default_rng(0)
    res = dict(rule_mev=RULE_MEV)
    data = {k: np.load(HERE / "evidence" / f) for k, f in SETS.items() if (HERE / "evidence" / f).exists()}
    # harness check first
    if "DEV" in data:
        Z, O = data["DEV"], np.load(ORACLE)
        assert np.array_equal(Z["source_idx"], O["source_idx"]), "dev row order differs from oracle-bands evidence"
        diff = np.abs(Z["base_pred_eV"].astype(np.float64) - O["pred_C1_P"].astype(np.float64))
        truth = O["truth_eV"].astype(np.float64)
        mae = lambda s: float(np.abs(Z["base_pred_eV"][s].astype(np.float64) - truth[s]).mean() * 1000)  # noqa: E731
        res["harness_check"] = dict(max_abs_diff_eV=float(diff.max()), mean_abs_diff_eV=float(diff.mean()), c1_mae_meV_dev50000=mae(slice(None)),
                                    c1_mae_meV_dev49000=mae(slice(1000, None)), reference_meV=91.6757,
                                    passed=bool(diff.max() < 5e-4 and abs(mae(slice(None)) - 91.6757) < 0.05))
        print("HARNESS", json.dumps(res["harness_check"]))
        if not res["harness_check"]["passed"]:
            (HERE / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            raise SystemExit("harness check failed")
    res["meta"] = {k: json.loads(str(Z["meta_json"])) for k, Z in data.items()}
    res["sets"] = {}
    for name, Z in data.items():
        cut = slice(1000, None) if name == "DEV" else slice(None)
        res["sets"][name] = {v: summarize(Z, v, cut, rng) for v in VARIANTS}
    a, b = (res["sets"][k]["same"]["bound_all_molecules_meV"]["mean"] for k in ("TRAIN_A", "TRAIN_B"))
    verdict = "STOP_BOUND_BELOW_1MEV" if a < RULE_MEV and b < RULE_MEV else "CONTINUE_TO_LEARNED_DEPENDENCE" if a >= RULE_MEV and b >= RULE_MEV else "MIXED"
    res["verdict"] = dict(rule="point estimates of the all-molecule mean bound, variant same, TRAIN_A and TRAIN_B", TRAIN_A_meV=a, TRAIN_B_meV=b, verdict=verdict)
    (HERE / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["verdict"]))
    for name in res["sets"]:
        for v in VARIANTS:
            s = res["sets"][name][v]
            print(f"{name:8s} {v:9s} cov {s['coverage']['overall']:.3f} rot3-7 {s['coverage']['rot_3_7']:.3f} bound {s['bound_all_molecules_meV']['mean']:.4f} "
                  f"{[round(x, 4) for x in s['bound_all_molecules_meV']['ci95']]} signed {s['signed_bound_all_molecules_meV']['mean']:.4f} "
                  f"shuffle {s['shuffle_control_mean_bound_meV']['mean']:.4f} meanabsI_cov {s['mean_abs_I_covered_meV']}")


if __name__ == "__main__":
    main()
