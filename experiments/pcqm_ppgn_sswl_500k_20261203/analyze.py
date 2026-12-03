"""Apply protocol rules 1-4 to retrieved outputs. Development rows 500,000-549,999 only; fixed endpoints only
(pass 2P/3 and pass P of the EMA), never a best-pass pick. Usage: analyze.py [--passes 60] ROOT [ROOT ...]
(each ROOT holds <arm>/ dirs plus dev_targets.npy and dev_source_idx.npy)."""
import argparse
import json
from pathlib import Path

import numpy as np

# meV. Sources (branch archive): E_100K from experiments/pcqm_{ppgn,sswl}_fullcap_100k_20261202/decision.md; L_100K from the same
# decision.md (PPGN 190.442 -> 182.598) and evidence/paired_pass_metrics.json (SSWL 192.995 -> 189.673); ratios from the decision tables.
REF = {"ppgn": dict(E=-15.599, L=7.844, ratio=1.170, cand="ppgn_matmul", ctrl="ppgn_separable"),
       "sswl": dict(E=-5.809, L=3.322, ratio=1.215, cand="sswl_dual", ctrl="sswl_single")}
GPTT_500K = 101.97  # fast_500k_s42, 60 passes, dev MAE meV (dev_pred_backfill_20261129/headroom_plus.json)
T = lambda x: max(3.0, 0.5 * abs(x))


def load(roots, passes):
    arms, ids = {}, []
    for root in map(Path, roots):
        y, idx = np.load(root / "dev_targets.npy").astype(np.float64), np.load(root / "dev_source_idx.npy")
        ids.append(idx)
        for d in root.iterdir():
            if (d / "train_log.jsonl").is_file():
                rows = len((d / "train_log.jsonl").read_text().splitlines())
                assert rows == passes and (d / "summary.json").is_file(), f"{d}: {rows} passes, summary missing?"
                arms[d.name] = (d, y)
    assert all(np.array_equal(ids[0], i) for i in ids) and np.array_equal(ids[0], np.arange(ids[0][0], ids[0][0] + len(ids[0]))), "dev rows differ"
    return arms


def ci(a, b):
    """Paired row bootstrap (2000, seed 42) of mean(a) - mean(b) in meV: (mean, lo, hi)."""
    rng, d = np.random.default_rng(42), a - b
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return tuple(1000 * float(v) for v in (d.mean(), *np.percentile(boots, [2.5, 97.5])))


def main(roots, passes):
    arms, out, b = load(roots, passes), {}, passes * 2 // 3

    def err(arm, n):
        path = arms[arm][0] / f"dev_preds_pass{n:02d}.npy"
        if not path.exists():  # a hold arm shares passes 1..2P/3 with its base arm
            path = arms[arm.removesuffix("_hold")][0] / path.name
        return np.abs(np.load(path).astype(np.float64) - arms[arm][1])

    for fam, r in REF.items():
        c, k, h = r["cand"], r["ctrl"], r["cand"] + "_hold"
        if not all(a in arms for a in (c, k, h)):
            continue
        E, L, H = ci(err(c, passes), err(k, passes)), ci(err(c, b), err(c, passes)), ci(err(c, b), err(h, passes))
        A = 1000 * float((err(h, passes) - err(c, passes)).mean())
        ratio = 1000 * err(c, passes).mean() / GPTT_500K
        r1 = ("reversed" if E[1] > 0 else "gone" if E[2] >= 0 else "shrunk" if abs(E[0]) < T(r["E"])
              else "grown" if abs(E[0]) >= abs(r["E"]) else "retained")
        r2 = ("not_annealing_only" if H[1] > 0 and H[0] >= T(r["L"]) else
              "annealing_driven" if H[0] < 1 and A >= 0.5 * L[0] and L[0] >= 3 else "mixed")
        r3 = "closes" if ratio <= 1.10 else "keeps_pace" if ratio <= r["ratio"] else "falls_behind"
        if r1 in ("gone", "reversed") or (r1 != "shrunk" and r2 == "annealing_driven" and r3 == "falls_behind"):
            decision = "STOP"
        elif r1 in ("retained", "grown") and r2 == "not_annealing_only" and r3 != "falls_behind":
            decision = "SCALE"
        else:
            decision = "INCONCLUSIVE"
        out[fam] = dict(E_meV=E, L_meV=L, H_meV=H, A_meV=A, ratio_to_gptt=ratio, rule1=r1, rule2=r2, rule3=r3, decision=decision,
                        mae_P_meV={a: 1000 * float(err(a, passes).mean()) for a in (c, k, h)})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=60)
    parser.add_argument("roots", nargs="+")
    args = parser.parse_args()
    main(args.roots, args.passes)
