"""Apply protocol rules 1-4 and the truth table to retrieved outputs. Development rows 500,000-549,999 only; fixed readings only
(passes P/3, 2P/3, P of the EMA), never a best-pass pick. Usage: analyze.py [--passes 60] ROOT
(ROOT holds primitive/, atom/, primitive_hold/, atom_hold/ plus dev_targets.npy and dev_source_idx.npy).
Rehearsal flags: --dev-start 100000 --no-slices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = 3.0  # meV, protocol "Fixed readings"
DEV_START, DEV_ROWS = 500_000, 50_000
SLICE_SHA = "112d7b016e90b8145ebfbb5f2077d4a48696ae59c6db056905009f2e9ba5c440"
# Denominators for the auxiliary ratio (protocol "References"): meV, source in protocol.md. This screen reads the fixed
# pass-60 EMA: v4 (epoch 59), the pun best (pass 42) and the two probes (best checkpoints) were picked at a best pass by
# their sources; pun_100k_job_final_rows100k (pass 60) is the same reading.
DENOMINATORS = {"v4_strict_rows100k_best": 156.627, "pun_100k_job_final_rows100k": 139.867,
                "pun_100k_job_best_rows100k": 139.440, "probe_a06f_rows500k": 156.090, "probe_e70c_rows500k": 150.981}


def ci(a, b, rng_seed=42, boot=2000, mask=None):
    """Paired row bootstrap of mean(a) - mean(b) in meV: (mean, lo, hi). Same draws for every call (seed 42)."""
    d = (a - b) if mask is None else (a - b)[mask]
    rng = np.random.default_rng(rng_seed)
    draws = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(boot)]
    return tuple(1000 * float(v) for v in (d.mean(), *np.percentile(draws, [2.5, 97.5])))


def main(root, passes, dev_start, slices):
    root = Path(root)
    y = np.load(root / "dev_targets.npy").astype(np.float64)
    idx = np.load(root / "dev_source_idx.npy")
    if (idx.shape != y.shape or not np.array_equal(idx, np.arange(dev_start, dev_start + len(idx)))
            or not np.isfinite(y).all() or (slices and (passes, dev_start, len(idx)) != (60, DEV_START, DEV_ROWS))):
        raise ValueError("Development targets or row cohort differ from the analysis contract")
    k1, k2, k3 = passes // 3, passes * 2 // 3, passes

    def err(arm, k):
        prefix_arm = arm.removesuffix("_hold") if k <= k2 else arm
        path = root / prefix_arm / f"dev_preds_pass{k:02d}.npy"
        preds = np.load(path).astype(np.float64)
        if preds.shape != y.shape or not np.isfinite(preds).all():
            raise ValueError(f"Invalid development predictions: {path}")
        return np.abs(preds - y)

    arms = ("primitive", "atom", "primitive_hold", "atom_hold")
    logs = {}
    for arm in arms:
        logs[arm] = [json.loads(line) for line in (root / arm / "train_log.jsonl").read_text().splitlines()]
        if ([row["pass_index"] for row in logs[arm]] != list(range(1, passes + 1))
                or not (root / arm / "summary.json").is_file()):
            raise ValueError(f"Incomplete training output: {arm}")
        if arm.endswith("_hold") and logs[arm][:k2] != logs[arm.removesuffix("_hold")][:k2]:
            raise ValueError(f"Hold prefix differs from the base: {arm}")
    M = lambda arm, k: 1000 * float(err(arm, k).mean())
    out = {"M_meV": {a: {k: M(a, k) for k in (k1, k2, k3)} for a in arms}}
    E = ci(err("primitive", k3), err("atom", k3))
    E_hold = ci(err("primitive_hold", k3), err("atom_hold", k3))
    rule1 = lambda e: "reversed" if e[1] > 0 else "gone" if e[2] >= 0 else "small" if abs(e[0]) < T else "real"
    gain = {k: M("atom", k) - M("primitive", k) for k in (k1, k2, k3)}
    shape = "fades" if gain[k1] - gain[k3] >= T else "grows" if gain[k3] - gain[k1] >= T else "stable"
    L = ci(err("primitive", k2), err("primitive", k3))
    H = ci(err("primitive", k2), err("primitive_hold", k3))
    A = 1000 * float((err("primitive_hold", k3) - err("primitive", k3)).mean())
    rule3 = ("unfinished" if H[1] > 0 and H[0] >= T else
             "annealing_driven" if H[0] < 1 and A >= 0.5 * L[0] and L[0] >= T else "mixed")
    out.update(E_meV=E, rule1=rule1(E), E_hold_meV=E_hold, rule1_hold=rule1(E_hold), gain_path_meV=gain, shape=shape,
               L_primitive_meV=L, H_primitive_meV=H, A_primitive_meV=A, hold_label=rule3)
    for arm in ("atom",):
        out["L_atom_meV"] = ci(err("atom", k2), err("atom", k3))
        out["H_atom_meV"] = ci(err("atom", k2), err("atom_hold", k3))
    # train/dev gap at the last pass (reported only)
    gaps = {}
    for arm in ("primitive", "atom"):
        last = logs[arm][-1]
        gaps[arm] = 1000 * (last["dev_mae_eV"] - last["train_mae_eV"])
    out["dev_minus_train_meV"] = gaps
    mp = out["M_meV"]["primitive"][k3]
    ratios = {n: mp / d for n, d in DENOMINATORS.items()}
    out["aux_ratio"] = ratios
    out["aux_label"] = "near" if all(r <= 1.10 for r in ratios.values()) else "far" if all(r > 1.10 for r in ratios.values()) else "ambiguous"
    rule4 = "not_run"
    if slices:
        membership_bytes = (HERE / "slice_membership.json").read_bytes()
        if hashlib.sha256(membership_bytes).hexdigest() != SLICE_SHA:
            raise ValueError("Development slice membership SHA-256 mismatch")
        member = json.loads(membership_bytes)["slices"]
        n = len(y)
        hard = np.zeros(n, bool)
        hard[np.array(member["hard_union"]) - dev_start] = True
        e1, e2 = err("primitive", k3), err("atom", k3)
        Eh, Er = ci(e1, e2, mask=hard), ci(e1, e2, mask=~hard)
        diff = (e1 - e2)
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(2000):
            s = rng.integers(0, n, n)
            h = hard[s]
            draws.append(1000 * (diff[s][h].mean() - diff[s][~h].mean()))
        D = (1000 * float(diff[hard].mean() - diff[~hard].mean()), *np.percentile(draws, [2.5, 97.5]))
        rule4 = ("tradeoff" if Er[0] >= T else "not_targeted" if Eh[0] > -T else "targeted" if D[2] < 0 else "general")
        out.update(E_hard_meV=Eh, E_rest_meV=Er, D_meV=D)
        extra = {}
        for name in ("g_imine_azo", "g_amine_sec", "arom2", "g_carboxylic_acid", "g_amine_tert", "no_arom_ring", "acyclic",
                     "ring_ge7", "stereo_double_bond"):
            m = np.zeros(n, bool)
            m[np.array(member[name]) - dev_start] = True
            extra[name] = (int(m.sum()), *ci(e1, e2, mask=m))
        out["E_slices_meV (n, mean, lo, hi)"] = extra
    out["rule4"] = rule4
    # truth table
    r1, r1h = out["rule1"], out["rule1_hold"]
    if r1 in ("gone", "reversed"):
        decision, mode = "LIMITED_AT_100K", "confounded_change"
    elif r1 == "small":
        decision, mode = "INCONCLUSIVE", "below_gate"
    elif shape == "fades":
        decision, mode = "INCONCLUSIVE", "early_gain_fades"
    elif rule4 not in ("targeted", "general") or r1h != "real" or rule3 != "unfinished":
        decision, mode = "INCONCLUSIVE", "discriminator_missing"
    else:
        decision, mode = "ADVANCE", None
    out.update(decision=decision, failure_mode=mode)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passes", type=int, default=60)
    p.add_argument("--dev-start", type=int, default=DEV_START)
    p.add_argument("--no-slices", action="store_true")
    p.add_argument("root")
    a = p.parse_args()
    main(a.root, a.passes, a.dev_start, not a.no_slices)
