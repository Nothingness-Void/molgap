"""ACC-1 steps 2-5 (numpy only, CPU): pre-registered greedy selection on Sel rows, then ONE dev scoring.

  python select_and_score.py --preds D:/molgap-artifacts/acc1-ensemble-20261212/preds

Rule (DESIGN.md has it verbatim). Dev files are opened only after selection.json is written and hashed.
Writes <preds>/../selection.json (+ .sha256) and <preds>/../result.json. A second scoring needs --force-rescore.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

SEL, DEV = (600_000, 650_000), (500_000, 550_000)
TIE = 1e-6                 # eV: equal-score tie window
FOURTH_GAIN = 0.0005       # eV: 0.5 meV needed to add a 4th member
GATE_MEV, DRAWS, BLOCK, SEED = 89.33, 10_000, 500, 20261212
REFERENCE = "soup@fine"
RECORDED_SOUP = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/scores/c1fine_soup.npy")
RULE = ("start = lowest single Sel MAE; greedy add the allowed member (one per (front checkpoint, back recipe) pair) with the lowest Sel MAE of "
        "the equal-weight mean until 3; a 4th only if it lowers Sel MAE by >= 0.5 meV vs the 3-set; stop at 4; ties within "
        "1e-6 eV -> lower single Sel MAE, then name; no weights, no calibration, no dev access before the set is frozen")


def say(*text):
    print(*text, flush=True)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def load(preds, name, rows, span):
    z = np.load(Path(preds) / name / f"{rows}.npz")
    idx, pred, truth = z["source_idx"], z["pred_eV"].astype(np.float64), z["truth_eV"].astype(np.float64)
    if len(idx) != span[1] - span[0]:
        raise ValueError(f"{name} {rows}: {len(idx)} rows, expected {span[1] - span[0]}")
    if not (idx.min() >= span[0] and idx.max() < span[1]):
        raise PermissionError(f"{name} {rows}: source_idx outside [{span[0]},{span[1]})")
    if not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        raise ValueError(f"{name} {rows}: non-finite values")
    order = np.argsort(idx, kind="stable")
    idx, pred, truth = idx[order], pred[order], truth[order]
    if not np.array_equal(idx, np.arange(*span)):
        raise ValueError(f"{name} {rows}: source_idx is not the full range")
    return pred, truth


def pick_best(items):
    """items: (score_eV, single_eV, name). Lowest score; scores within TIE -> lower single, then name."""
    floor = min(s for s, _, _ in items)
    return min((i for i in items if i[0] <= floor + TIE), key=lambda i: (i[1], i[2]))


def build_pool(members, preds):
    checks_file = Path(preds) / "checks.json"
    checks = json.loads(checks_file.read_text(encoding="utf-8")) if checks_file.exists() else {}
    pool, excluded = [], {}
    for m in members:
        if m.get("secondary") or "front" not in m:
            excluded[m["name"]] = "secondary (report-only)"
            continue
        name = m["name"]
        if not all((Path(preds) / name / f"{rs}.npz").exists() for rs in ("sel", "dev")):
            excluded[name] = "missing sel.npz or dev.npz"
            continue
        c = checks.get(name)
        if c is None:
            excluded[name] = "no reproduction-check record"
        elif c.get("n") != 50_000:
            excluded[name] = f"reproduction check was not run on all 50,000 dev rows (n={c.get('n')})"
        elif c.get("passed") is False:
            excluded[name] = f"reproduction check failed: {c}"
        else:
            pool.append(dict(name=name, front=m["front"]["name"], pair=m["pair"], front_sha256=m["front"]["sha256"],
                             flag="no reference" if c.get("passed") is None else "reproduced"))
    return pool, excluded


def select(pool, sel):
    y = sel["truth"]
    single = {p["name"]: float(np.abs(sel[p["name"]] - y).mean()) for p in pool}
    front = {p["name"]: p["pair"] for p in pool}  # one member per (front checkpoint, back recipe) pair
    say("step 1: pool", [p["name"] for p in pool])
    for n in sorted(single):
        say(f"   single Sel MAE {n:20s} {single[n] * 1000:8.3f} meV  front={front[n]}")
    floor = min(single.values())
    start = min(n for n in single if single[n] <= floor + TIE)  # ties within 1e-6 eV: name order
    chosen = [start]
    steps = [dict(step=1, added=start, sel_mae_meV=single[start] * 1000)]
    say(f"step 3: start {start}  Sel MAE {single[start] * 1000:.3f} meV")

    def ensemble_mae(names):
        return float(np.abs(np.mean([sel[n] for n in names], 0) - y).mean())

    def candidates():
        used = {front[n] for n in chosen}
        return [(ensemble_mae(chosen + [n]), single[n], n) for n in sorted(single)
                if n not in chosen and front[n] not in used]

    while len(chosen) < 3:
        items = candidates()
        if not items:
            raise SystemExit(f"pool has fewer than 3 members with distinct (front, back recipe) pairs ({chosen}); cannot run the rule")
        score, _, name = pick_best(items)
        for s, sg, n in sorted(items)[:5]:
            say(f"   cand {n:20s} ens Sel MAE {s * 1000:8.3f} meV")
        chosen.append(name)
        steps.append(dict(step=len(chosen), added=name, sel_mae_meV=score * 1000))
        say(f"step 3: add {name}  -> {len(chosen)} members, Sel MAE {score * 1000:.3f} meV")
    three = ensemble_mae(chosen)
    items = candidates()
    if items:
        score, _, name = pick_best(items)
        gain = three - score
        take = gain >= FOURTH_GAIN - 1e-12
        say(f"step 3: 4th candidate {name}: Sel MAE {score * 1000:.3f} meV, gain {gain * 1000:.3f} meV "
            f"(need >= 0.5) -> {'ADD' if take else 'skip'}")
        steps.append(dict(step=4, candidate=name, sel_mae_meV=score * 1000, gain_meV=gain * 1000, added=name if take else None))
        if take:
            chosen.append(name)
    else:
        say("step 3: no 4th candidate (no unused pair)")
    final = ensemble_mae(chosen)
    say(f"selected {chosen}  Sel MAE {final * 1000:.3f} meV")
    return chosen, steps, single, final


def bootstrap(d):
    n = len(d)
    if n % BLOCK:
        raise ValueError(f"{n} rows is not a multiple of the block size {BLOCK}")
    nb = n // BLOCK
    sums = d.reshape(nb, BLOCK).sum(1)  # rows are in source_idx order, so blocks are contiguous
    draws = np.random.default_rng(SEED).integers(0, nb, size=(DRAWS, nb))
    means = sums[draws].sum(1) / n
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(blocks=nb, block_rows=BLOCK, draws=DRAWS, seed=SEED, mean_d_meV=float(d.mean() * 1000),
                ci95_meV=[float(lo * 1000), float(hi * 1000)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", type=Path, default=Path("D:/molgap-artifacts/acc1-ensemble-20261212/preds"))
    parser.add_argument("--members", type=Path, default=Path(__file__).with_name("members.json"))
    parser.add_argument("--out-dir", type=Path, default=None, help="default: parent of --preds")
    parser.add_argument("--recorded-soup", type=Path, default=RECORDED_SOUP)
    parser.add_argument("--force-rescore", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir or args.preds.parent
    members = json.loads(args.members.read_text(encoding="utf-8"))["members"]
    pool, excluded = build_pool(members, args.preds)
    for n, why in excluded.items():
        say(f"step 1: excluded {n}: {why}")
    if REFERENCE not in {p["name"] for p in pool}:
        say(f"warning: reference {REFERENCE} is not in the pool; it is still used as the dev reference if its files load")

    # ---- Sel only (steps 2-3)
    sel = {}
    for p in pool:
        pred, truth = load(args.preds, p["name"], "sel", SEL)
        sel[p["name"]] = pred
        if "truth" in sel:
            if not np.array_equal(sel["truth"], truth):
                raise ValueError(f"{p['name']}: Sel truth differs from the first member's")
        else:
            sel["truth"] = truth
    say("step 2: at most one member per (front checkpoint, back recipe) pair (enforced while adding)")
    chosen, steps, single, sel_final = select(pool, sel)
    best_single = min(single, key=lambda n: (single[n], n))
    selection = dict(rule=RULE, rule_version=1, sel_rows=list(SEL), pool=pool, excluded=excluded, steps=steps,
                     selected=chosen, selected_pairs={p["name"]: p["pair"] for p in pool if p["name"] in chosen},
                     single_sel_mae_meV={n: v * 1000 for n, v in sorted(single.items())},
                     sel_mae_meV=sel_final * 1000,
                     sel_file_sha256={n: sha256_file(Path(args.preds) / n / "sel.npz") for n in chosen})
    selection_path = out_dir / "selection.json"
    text = json.dumps(selection, indent=1, sort_keys=True)
    if selection_path.exists() and selection_path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{selection_path} exists and differs: the selection is frozen. Remove it only by decision.")
    out_dir.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(text, encoding="utf-8")
    digest = sha256_bytes(text.encode("utf-8"))
    (out_dir / "selection.sha256").write_text(f"{digest}  selection.json\n", encoding="utf-8")
    say(f"selection frozen: {selection_path}  sha256 {digest}")

    # ---- step 4: dev, once
    result_path = out_dir / "result.json"
    previous = None
    if result_path.exists():
        if not args.force_rescore:
            raise SystemExit(f"{result_path} exists: step 4 already ran. Use --force-rescore to run it again (logged).")
        previous = sha256_file(result_path)
        keep = out_dir / f"result.prev-{int(time.time())}.json"
        result_path.rename(keep)
        say(f"WARNING --force-rescore: previous result moved to {keep.name} (sha256 {previous})")
    names = sorted({p["name"] for p in pool} | {REFERENCE})
    dev = {}
    for n in names:
        pred, truth = load(args.preds, n, "dev", DEV)
        dev[n] = pred
        if "truth" in dev and not np.array_equal(dev["truth"], truth):
            raise ValueError(f"{n}: dev truth differs")
        dev.setdefault("truth", truth)
    y = dev["truth"]
    mae = lambda p: float(np.abs(p - y).mean() * 1000)  # noqa: E731
    ens = np.mean([dev[n] for n in chosen], 0)
    ens_mae, soup_mae = mae(ens), mae(dev[REFERENCE])
    d = np.abs(ens - y) - np.abs(dev[REFERENCE] - y)
    boot = bootstrap(d)
    ok_mae, ok_ci = ens_mae <= GATE_MEV, boot["ci95_meV"][1] < 0
    verdict = "PASS" if ok_mae and ok_ci else "FAIL"
    say(f"step 4: dev ensemble MAE {ens_mae:.3f} meV (gate <= {GATE_MEV}); reference {REFERENCE} {soup_mae:.3f} meV")
    say(f"        paired d = |ens-y| - |soup-y|: mean {boot['mean_d_meV']:.3f} meV, 95% CI {boot['ci95_meV']} (need upper < 0)")
    say(f"        VERDICT {verdict}  (MAE gate {ok_mae}, CI gate {ok_ci})")

    # ---- step 5: report-only
    best_dev = min((n for n in dev if n != "truth" and n in {p['name'] for p in pool}), key=lambda n: (mae(dev[n]), n))
    recorded = float(np.load(args.recorded_soup).mean() * 1000) if Path(args.recorded_soup).exists() else None
    extras = dict(
        best_single_sel=dict(name=best_single, mae_meV=single[best_single] * 1000),
        best_single_dev=dict(name=best_dev, mae_meV=mae(dev[best_dev])),
        sel_gain_vs_best_single_meV=(single[best_single] - sel_final) * 1000,
        acc2_step0_needs_meV=2.5,
        all_pool_equal_mean_dev_meV=mae(np.mean([dev[p["name"]] for p in pool], 0)),
        dev_mae_by_member_meV={n: mae(dev[n]) for n in sorted(dev) if n != "truth"},
        soup_dev_mae_meV=soup_mae, soup_recorded_meV=90.33, soup_recorded_file_meV=recorded)
    say("step 5 (report only):", json.dumps(extras, indent=1))
    result = dict(verdict=verdict, gate_dev_mae_meV=GATE_MEV, dev_mae_meV=ens_mae, mae_gate_ok=ok_mae, ci_gate_ok=ok_ci,
                  reference=REFERENCE, reference_dev_mae_meV=soup_mae, paired_bootstrap=boot, selected=chosen,
                  selection_sha256=digest, extras=extras, force_rescore=bool(previous), previous_result_sha256=previous,
                  finished=time.strftime("%Y-%m-%d %H:%M:%S"), script_sha256=sha256_file(__file__))
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    say(f"wrote {result_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
