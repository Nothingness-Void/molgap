"""Scores the interpolated-distance training arms against their matched controls and applies the frozen rule of protocol.md.

  score_interp.py --seeds 42 [43]      (CPU, reads two dev_predictions.npz per seed, writes result.json)

Metric: C1 dev K=1 final-EMA Gap MAE in meV on rows [501000, 550000). delta = arm - matched control per row; row-level paired
bootstrap, 10,000 resamples, seed 0 (the same resamples for every contrast). Tail, official valid and test rows are never read.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ART = Path("D:/molgap-artifacts")
ARM = ART / "interp-train-20261221"
CONTROLS = {
    42: ART / "front-short35-20261215/c1/C1_exrbf_frozen/dev_predictions.npz",
    43: ART / "polar-h-replicate-20261216/out/s43/molgap-polar-h-replicate-500k-s43/heavy/C/C1_exrbf_frozen/dev_predictions.npz",
}
FIRST_ROW, DRAWS, SEED = 501_000, 10_000, 0
STOP_DELTA, PASS_SEED, PASS_MEAN_UPPER, BELOW_GATE_SEED = -1.0, -3.0, -1.5, -1.0
BANDS = (("diameter<=3", 0, 3), ("diameter 4-6", 4, 6), ("diameter 7-9", 7, 9), ("diameter>=10", 10, 10 ** 6))


def load(path):
    z = np.load(path)
    keep = z["source_idx"] >= FIRST_ROW
    return z["source_idx"][keep], z["truth_eV"][keep].astype(np.float64), {k: z[k][keep].astype(np.float64) for k in ("k1_single", "k8_m1_dropout_mean")}


def diameters(rows):
    """Longest shortest path (hops) of each dev molecule, from the official topology of the development cohort."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import shortest_path

    sys.path[:0] = [str(HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206")]
    import runtime as rt
    from sidecar import Cohort

    paths = SimpleNamespace(**{k: Path(v) for k, v in rt.engine.LOCAL.items()})
    dev = Cohort(paths.fixed, rt.load_shards(paths), "development")
    out = np.empty(len(rows), np.int64)
    for k, row in enumerate(rows - dev.start):
        a, b, c, d = dev.xptr[row], dev.xptr[row + 1], dev.eptr[row], dev.eptr[row + 1]
        n, (src, dst) = int(b - a), dev.edge[:, c:d]
        dist = shortest_path(coo_matrix((np.ones(d - c), (src, dst)), shape=(n, n)).tocsr(), unweighted=True, directed=False)
        out[k] = int(dist[np.isfinite(dist)].max())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--out", type=Path, default=HERE / "result.json")
    args = parser.parse_args()
    if args.seeds not in ([42], [42, 43]):
        parser.error("--seeds must be 42 or 42 43")
    from molgap.router import assert_disjoint_split

    res, err = {}, {}
    for seed in args.seeds:
        rows, truth, arm = load(ARM / f"s{seed}/C1_exrbf_frozen/dev_predictions.npz")
        rows0, truth0, ctl = load(CONTROLS[seed])
        if not (np.array_equal(rows, rows0) and np.allclose(truth, truth0) and len(rows) == 49_000 and rows.max() == 549_999):
            raise ValueError(f"seed {seed}: arm and control rows differ")
        assert_disjoint_split(np.arange(500_000), rows)
        e = {n: np.abs(p["k1_single"] - truth) * 1000.0 for n, p in (("arm", arm), ("control", ctl))}
        err[seed] = e["arm"] - e["control"]
        k8 = {n: float(np.abs(p["k8_m1_dropout_mean"] - truth).mean() * 1000.0) for n, p in (("arm", arm), ("control", ctl))}
        res[seed] = dict(arm_mae_meV=float(e["arm"].mean()), control_mae_meV=float(e["control"].mean()), delta_meV=float(err[seed].mean()),
                         report_only_k8_mae_meV=k8, arm_file=str(ARM / f"s{seed}"), control_file=str(CONTROLS[seed]))
    hops = diameters(rows)
    for seed in args.seeds:
        res[seed]["bands_report_only"] = {name: dict(n=int(m.sum()), delta_meV=float(err[seed][m].mean()))
                                          for name, lo, hi in BANDS for m in [(hops >= lo) & (hops <= hi)] if m.any()}
    rng, n = np.random.default_rng(SEED), len(rows)
    mean_delta = np.mean([err[s] for s in args.seeds], axis=0)
    boot = {**{f"s{s}": [] for s in args.seeds}, "mean": []}
    for start in range(0, DRAWS, 250):
        pick = rng.integers(0, n, (min(250, DRAWS - start), n))
        for s in args.seeds:
            boot[f"s{s}"].append(err[s][pick].mean(1))
        boot["mean"].append(mean_delta[pick].mean(1))
    ci = {k: [float(np.quantile(np.concatenate(v), q)) for q in (0.025, 0.975)] for k, v in boot.items()}
    for s in args.seeds:
        res[s]["ci95"] = ci[f"s{s}"]
    delta = {s: res[s]["delta_meV"] for s in args.seeds}
    out = dict(rows="[501000, 550000)", n=n, metric="C1 dev K=1 final EMA Gap MAE, meV; delta = arm - matched control",
               bootstrap=f"row-level paired, {DRAWS} resamples, seed {SEED}", seeds={str(s): res[s] for s in args.seeds},
               mean_delta_meV=float(mean_delta.mean()), mean_ci95=ci["mean"])
    if len(args.seeds) == 1:
        out["outcome"] = "NULL" if delta[42] > STOP_DELTA else None
        out["note"] = ("s42 delta above -1.0 meV: s43 is not run (early-stop rule); INSUFFICIENT for PASS" if out["outcome"]
                       else "s42 delta <= -1.0 meV: s43 may run; no verdict yet")
    else:
        out["outcome"] = ("PASS" if all(d <= PASS_SEED for d in delta.values()) and ci["mean"][1] < PASS_MEAN_UPPER else
                          "POSITIVE_BELOW_GATE" if all(d <= BELOW_GATE_SEED for d in delta.values()) else "NULL")
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "seeds"}, indent=1))
    for s in args.seeds:
        print(s, {k: v for k, v in res[s].items() if k.endswith("_meV") or k in ("ci95", "bands_report_only")})


if __name__ == "__main__":
    main()
