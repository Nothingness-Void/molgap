"""Apply protocol rules 1-4 to retrieved outputs. Development rows 500,000-549,999 only; fixed endpoints only
(pass 2P/3 = 40 and pass P = 60 of the EMA), never a best-pass pick.

Usage: analyze.py --small-root RETRIEVED_B [--train-fit TRAIN_FIT.json] [--passes 60] ROOT [ROOT ...]
  ROOT         a retrieved kernel output: <arm>/ dirs plus dev_targets.npy and dev_source_idx.npy.
               Supply predecessor before continuation when the same arm appears in both.
  --small-root the retrieved output of kernel b of experiments/pcqm_ppgn_sswl_500k_20261203 (sswl_dual, sswl_dual_hold);
               the accepted small SSWL (fp32, seed 42), cited and not retrained: the reference of every rule. Only if a ROOT
               also holds sswl_small (+ _hold), which exists only in the optional fp16 kernel, that same-kernel control
               becomes the primary reference and the cited one is printed next to it.
  --train-fit  optional output of train_fit_check.py (pass-60 EMA of each base arm on train rows 0-49,999, a separate post-retrieval
               step); it only feeds the attribution field of a STOP, never a rule or the verdict."""
import argparse
import json
from pathlib import Path

import numpy as np

# meV. Cited, not recomputed here: small SSWL dual M(40), M(60), held-LR M(60) from
# experiments/pcqm_ppgn_sswl_500k_20261203/decision.md (branch codex/exp/ppgn-sswl-500k-20261203).
SMALL = dict(m40=121.047, m60=115.335, mh60=118.702)
# GPT-T 12x256 BondLocal+PairNorm, 5,871,201 parameters, rows 0-499,999, B128, 60 passes, final EMA, dev rows 500,000-549,999:
# fast_500k_s42 (D:/molgap-artifacts/dev_pred_backfill_20261129/runs/fast_500k_s42.json). Context: R42 104.625, R43 103.086.
GPTT = 101.972
T = lambda x: max(3.0, 0.5 * abs(x))
E_REF = GPTT - SMALL["m60"]  # the whole distance from small SSWL to GPT-T (-13.36 meV): the effect a scale-up must show a half of
ARMS = {"m": ("sswl_m", "sswl_m_hold"), "x": ("sswl_x", "sswl_x_hold")}
# Experiment verdict = the m arm's decision, in the closure gate's vocabulary (protocol, "Experiment verdict"). The x arm only reports how much.
VERDICT = {"SCALE": "KEEP", "INCONCLUSIVE": "INCONCLUSIVE", "STOP": "STOP"}
# Eval-mode pass-60 EMA of the accepted small SSWL on train rows 0-49,999 (evidence/capacity_check.json): 96.640 meV.
SMALL_TRAIN60, FIT_GATE = 96.640, 3.0


def load(roots, passes):
    arms, ids = {}, []
    for root in map(Path, roots):
        y, idx = np.load(root / "dev_targets.npy").astype(np.float64), np.load(root / "dev_source_idx.npy")
        ids.append(idx)
        for d in root.iterdir():
            if (d / "train_log.jsonl").is_file():
                arms[d.name] = (d, y)
    assert all(np.array_equal(ids[0], i) for i in ids) and np.array_equal(ids[0], np.arange(500_000, 550_000)), "dev rows differ"
    for d, _ in arms.values():
        rows = len((d / "train_log.jsonl").read_text().splitlines())
        assert rows == passes and (d / "summary.json").is_file(), f"{d}: {rows} passes, summary missing?"
    return arms


def ci(a, b):
    """Paired row bootstrap (2000, seed 42) of mean(a) - mean(b) in meV: (mean, lo, hi)."""
    rng, d = np.random.default_rng(42), a - b
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return tuple(1000 * float(v) for v in (d.mean(), *np.percentile(boots, [2.5, 97.5])))


def attribute(decision, fit):
    """Why a STOP: only a better train fit than the small model (by FIT_GATE meV) makes it a data limit; otherwise the arm may simply have
    been optimised badly at the shared learning rate. Never changes a decision."""
    if decision != "STOP":
        return None
    if fit is None:
        return dict(attribution="pending_train_fit", status="insufficient_evidence")
    if fit <= SMALL_TRAIN60 - FIT_GATE:
        return dict(attribution="data_limited", status="supported", train60_meV=fit)
    return dict(attribution="optimization_or_lr_confound", status="insufficient_evidence", train60_meV=fit)


def main(roots, small_root, passes, train_fit=None):
    arms, small = load(roots, passes), load([small_root], passes)
    fits = json.loads(Path(train_fit).read_text()) if train_fit else {}
    assert np.array_equal(next(iter(arms.values()))[1], next(iter(small.values()))[1]), "dev targets differ between new and cited runs"
    b, out = passes * 2 // 3, {}
    for k, (n, v) in dict(m40=(b, SMALL["m40"]), m60=(passes, SMALL["m60"])).items():  # cited arrays must reproduce the cited numbers
        assert abs(1000 * np.abs(np.load(small["sswl_dual"][0] / f"dev_preds_pass{n:02d}.npy") - small["sswl_dual"][1]).mean() - v) < 1e-3, k

    def err(table, arm, n):
        path = table[arm][0] / f"dev_preds_pass{n:02d}.npy"
        if not path.exists():  # a hold stage shares passes 1..2P/3 with its base run
            path = table[arm.removesuffix("_hold")][0] / path.name
        return np.abs(np.load(path).astype(np.float64) - table[arm][1])

    assert abs(1000 * float(err(small, "sswl_dual_hold", passes).mean()) - SMALL["mh60"]) < 1e-3, "mh60"

    same = "sswl_small" in arms and "sswl_small_hold" in arms
    ref_table, ref_base, ref_hold = (arms, "sswl_small", "sswl_small_hold") if same else (small, "sswl_dual", "sswl_dual_hold")
    out["reference"] = dict(source="same_kernel_sswl_small" if same else "cited_sswl_dual",
                            M40=1000 * float(err(ref_table, ref_base, b).mean()), M60=1000 * float(err(ref_table, ref_base, passes).mean()),
                            MH60=1000 * float(err(ref_table, ref_hold, passes).mean()), cited=SMALL)
    if same:  # a mode check, not a verdict: same recipe, different kernel/precision
        out["same_kernel_vs_cited_M60_meV"] = out["reference"]["M60"] - SMALL["m60"]
    for fam, (base, hold) in ARMS.items():
        if base not in arms or hold not in arms:
            continue
        E = ci(err(arms, base, passes), err(ref_table, ref_base, passes))
        C40 = ci(err(arms, base, b), err(ref_table, ref_base, b))
        CH = ci(err(arms, hold, passes), err(ref_table, ref_hold, passes))
        L = ci(err(arms, base, b), err(arms, base, passes))
        A = 1000 * float((err(arms, hold, passes) - err(arms, base, passes)).mean())
        M60 = 1000 * float(err(arms, base, passes).mean())
        r1 = ("reversed" if E[1] > 0 else "gone" if E[2] >= 0 else "below_floor" if abs(E[0]) < 3
              else "partial" if abs(E[0]) < T(E_REF) else "material")
        visible = lambda c: c[2] < 0 and abs(c[0]) >= 3
        r2 = ("capacity_visible_without_annealing" if visible(C40) and visible(CH) else
              "annealing_dependent" if r1 in ("material", "partial") else "none")
        r3 = "parity" if M60 <= GPTT + 3 else "near" if M60 <= 1.10 * GPTT else "behind"
        if r1 in ("gone", "reversed", "below_floor"):
            decision = "STOP"
        elif r1 == "material" and r2 == "capacity_visible_without_annealing" and r3 != "behind":
            decision = "SCALE"
        else:
            decision = "INCONCLUSIVE"
        out[fam] = dict(E60_meV=E, C40_meV=C40, CH_meV=CH, L_meV=L, A_meV=A, M60_meV=M60, M60_over_gptt=M60 / GPTT,
                        rule1=r1, rule2=r2, rule3=r3, decision=decision,
                        attribution=attribute(decision, fits.get(base, {}).get("train_0_49999_mae_meV")))
    m = out.get("m")
    out["experiment_verdict"] = dict(verdict=VERDICT[m["decision"]] if m else None, from_arm="m", attribution=m["attribution"] if m else None,
                                     x_report=out["x"]["decision"] if "x" in out else None)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, default=60)
    parser.add_argument("--small-root", required=True)
    parser.add_argument("--train-fit", help="train_fit_check.py output; only feeds the attribution of a STOP")
    parser.add_argument("roots", nargs="+")
    args = parser.parse_args()
    main(args.roots, args.small_root, args.passes, args.train_fit)
