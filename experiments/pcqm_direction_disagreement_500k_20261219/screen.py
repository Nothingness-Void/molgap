"""CPU: cross-fit screening (G0, G1, G2 of protocol.md) and, if all pass, the two final calibrators on combined OOF features.

Run: python screen.py [--suffix _smoke]. Writes screen_result.json (and evidence/final_{control,candidate}.pkl only on a pass).
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import calib  # noqa: E402

HERE = Path(__file__).resolve().parent
EVID = HERE / "evidence"
EMPTY_KEY = int.from_bytes(__import__("hashlib").blake2b(b"", digest_size=8).digest(), "little") >> 1  # unparsable SMILES
HALF = {"A": ((0, 250_000), (250_000, 500_000)), "B": ((250_000, 500_000), (0, 250_000))}  # (training rows, evaluation rows)
KEYS = ("mol", "label", "mn", "mf", "hn", "hf", "ent", "dn", "df", "do", "dn_ws", "df_ws", "do_ws", "tv", "tv_mean", "spd", "a", "c",
        "elem_lo", "elem_hi", "deg_lo", "deg_hi", "ring_lo", "ring_hi")


def load_half(name, suffix):
    z = np.load(EVID / f"pairs_{name}{suffix}.npz")
    return {k: z[k] for k in KEYS}


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


def brier(p, label):
    onehot = np.eye(3, dtype=np.float32)[label]
    return ((p - onehot) ** 2).sum(1)


def per_molecule(mol, value):
    uniq, inv = np.unique(mol, return_inverse=True)
    total = np.bincount(inv, weights=value, minlength=len(uniq))
    count = np.bincount(inv, minlength=len(uniq))
    return uniq, total / count


def boot_ci(mol_ids, diff, reps=2000, seed=1, block=1000):
    """Mean of per-molecule paired differences with a block bootstrap over blocks of `block` consecutive source rows."""
    blocks = mol_ids // block
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(ub))
    counts = np.bincount(inv, minlength=len(ub)).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ub), (reps, len(ub)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(mol, b_first, b_second, mask=None):
    """Molecule-equal mean Brier of two score vectors over the pairs in `mask` and their paired difference second - first."""
    if mask is not None:
        mol, b_first, b_second = mol[mask], b_first[mask], b_second[mask]
    ids, first = per_molecule(mol, b_first)
    _, second = per_molecule(mol, b_second)
    mean, lo, hi = boot_ci(ids, second - first)
    return dict(molecules=int(len(ids)), first=float(first.mean()), second=float(second.mean()), diff=mean, ci=[lo, hi])


def matched_shuffle(test, rng, tercile_edges):
    """Permute (dn, df, do) among test pairs inside cells (element pair, degree pair, hop, tercile of mn); source pair from another molecule."""
    tercile = np.searchsorted(tercile_edges, test["mn"])
    cell = (((test["elem_lo"].astype(np.int64) * 256 + test["elem_hi"]) * 64 + test["deg_lo"] * 8 + test["deg_hi"]) * 8
            + test["spd"]) * 4 + tercile
    order = np.argsort(cell, kind="stable")
    sorted_cell = cell[order]
    starts = np.flatnonzero(np.r_[True, sorted_cell[1:] != sorted_cell[:-1]])
    stops = np.r_[starts[1:], len(order)]
    source = np.arange(len(order))
    mol = test["mol"]
    moved = same = 0
    for s, e in zip(starts, stops):
        n = e - s
        if n < 2:
            continue
        members = order[s:e]
        best, best_same = None, None
        for _ in range(4):
            shift = int(rng.integers(1, n))
            candidate = np.roll(members, shift)
            clash = int((mol[candidate] == mol[members]).sum())
            if best is None or clash < best_same:
                best, best_same = candidate, clash
            if clash == 0:
                break
        source[members] = best
        moved += n
        same += best_same
    out = dict(test)
    for k in ("dn", "df", "do"):
        out[k] = test[k][source]
    return out, moved / len(order), same / max(moved, 1)


def screen_half(name, suffix, dup_graph, groups, report):
    train_rows, eval_rows = HALF[name]
    d = load_half(name, suffix)
    graph_h, group_h = groups["graph"], groups["group"]
    train_mask = np.zeros(len(graph_h), bool)
    train_mask[train_rows[0]:train_rows[1]] = True
    train_graphs = np.unique(graph_h[train_mask & (graph_h != EMPTY_KEY)])
    train_groups = np.unique(group_h[train_mask & (group_h != EMPTY_KEY)])
    mol = d["mol"].astype(np.int64)
    parsed = (graph_h[mol] != EMPTY_KEY)
    duplicate = np.isin(graph_h[mol], train_graphs)
    keep = parsed & ~duplicate
    is_test = (group_h[mol] % 10) < 4
    strict = is_test & ~np.isin(group_h[mol], train_groups)
    info = dict(eligible_pairs=int(len(mol)), dropped_unparsable=int((~parsed).sum()), dropped_duplicate_graph=int((parsed & duplicate).sum()))
    cal, test = subset(d, keep & ~is_test), subset(d, keep & is_test)
    strict_test = strict[keep & is_test]
    info.update(cal_pairs=int(len(cal["mol"])), test_pairs=int(len(test["mol"])), test_molecules=int(len(np.unique(test["mol"]))),
                strict_test_molecules=int(len(np.unique(test["mol"][strict_test]))))
    # G0: how different are the two directions?
    tv = d["tv"]
    info["tv_percentiles_all_eligible"] = {str(q): float(np.percentile(tv, q)) for q in (10, 50, 90, 99)}
    info["tv_mean_vs_pbar_p50"] = float(np.percentile(d["tv_mean"], 50))
    # calibrators
    t0 = time.time()
    models = {arm: calib.fit(cal, arm) for arm in ("control", "candidate")}
    info["fit_seconds"] = time.time() - t0
    info["n_iter"] = {arm: int(m.n_iter_) for arm, m in models.items()}
    prob = {arm: calib.predict(models[arm], test, arm) for arm in models}
    original = np.stack([test["mn"], test["mf"], 1.0 - test["mn"] - test["mf"]], 1).astype(np.float32)
    score = {"original": brier(original, test["label"]), **{arm: brier(prob[arm], test["label"]) for arm in prob}}
    bands = {"3-6": np.ones(len(test["mol"]), bool), "3": test["spd"] == 3, "4-6": test["spd"] >= 4}
    result = {}
    for band, mask in bands.items():
        result[band] = dict(
            pairs=int(mask.sum()),
            candidate_vs_control=paired(test["mol"], score["control"], score["candidate"], mask),
            control_vs_original=paired(test["mol"], score["original"], score["control"], mask),
            candidate_vs_original=paired(test["mol"], score["original"], score["candidate"], mask))
    result["strict_unseen_3-6"] = dict(
        candidate_vs_control=paired(test["mol"], score["control"], score["candidate"], strict_test),
        control_vs_original=paired(test["mol"], score["original"], score["control"], strict_test))
    minor = np.minimum(test["mn"], test["mf"]) >= 0.10
    result["contested_minor_window>=0.10"] = dict(pairs=int(minor.sum()),
                                                  candidate_vs_control=paired(test["mol"], score["control"], score["candidate"], minor),
                                                  control_vs_original=paired(test["mol"], score["original"], score["control"], minor))
    # G2: shuffle check
    edges = np.quantile(test["mn"], [1 / 3, 2 / 3])
    gain = -result["3-6"]["candidate_vs_control"]["diff"]
    shuffled = []
    for seed in (11, 12, 13):
        mixed, moved, same = matched_shuffle(test, np.random.default_rng(seed), edges)
        s_prob = calib.predict(models["candidate"], mixed, "candidate")
        s = paired(test["mol"], score["control"], brier(s_prob, test["label"]))
        shuffled.append(dict(gain=-s["diff"], ci=[-s["ci"][1], -s["ci"][0]], cell_moved_fraction=moved, same_molecule_fraction=same))
    result["shuffle"] = dict(true_gain=gain, shuffled=shuffled, mean_shuffled_gain=float(np.mean([s["gain"] for s in shuffled])))
    info["results"] = result
    report[name] = info
    # keep the cal+test features for the final combined fit
    return subset(d, keep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    groups = dict(np.load(EVID / "mol_groups.npz"))
    report, kept = {}, {}
    for name in "AB":
        kept[name] = screen_half(name, args.suffix, None, groups, report)
        print(name, json.dumps(report[name]["results"]["3-6"]), flush=True)
    # verdict (order G0, G1, G2)
    g0 = all(report[n]["tv_percentiles_all_eligible"]["90"] >= 0.01 for n in "AB")
    g1 = all(report[n]["results"]["3-6"]["candidate_vs_control"]["ci"][1] < 0
             and report[n]["results"]["strict_unseen_3-6"]["candidate_vs_control"]["diff"] < 0 for n in "AB")
    g2 = (all(report[n]["results"]["shuffle"]["mean_shuffled_gain"] <= 0.25 * report[n]["results"]["shuffle"]["true_gain"] for n in "AB")
          if g1 else "not_evaluated (G1 failed; a shuffle check is vacuous without a positive true gain)")
    report["gates"] = dict(G0_direction_signal=g0, G1_brier_better_both_halves=g1, G2_shuffle=g2)
    report["verdict"] = ("STOP_NO_DIRECTION_SIGNAL" if not g0 else "STOP_BRIER_NOT_BETTER" if not g1
                         else "STOP_SHUFFLE_FAIL" if not g2 else "PASS_SCREENING")
    if report["verdict"] == "PASS_SCREENING" and not args.suffix:
        combined = {k: np.concatenate([kept["A"][k], kept["B"][k]]) for k in KEYS}
        for arm in ("control", "candidate"):
            model = calib.fit(combined, arm)
            with open(EVID / f"final_{arm}.pkl", "wb") as stream:
                pickle.dump(model, stream)
        report["final_calibrators"] = dict(pairs=int(len(combined["mol"])), files=["final_control.pkl", "final_candidate.pkl"])
    out = HERE / f"screen_result{args.suffix}.json"
    out.write_text(json.dumps(report, indent=1))
    print("VERDICT", report["verdict"], report["gates"], flush=True)


if __name__ == "__main__":
    main()
