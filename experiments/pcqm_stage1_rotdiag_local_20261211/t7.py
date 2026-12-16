"""T7: peak-selection oracle on dev, C1 (expected-RBF features) and M3 (K=8 samples)."""
import argparse
import time

from common import CACHE, CENTERS, NBINS, d1, load, load_shard, mae_delta, np, save, torch, watchdog
from gpu import (ROT_CODES, Pairs, batch_inputs, c1_gap, cdf_of, inverse_cdf, load_c1, load_m1, load_m3, m3_gap,
                 peaks_mask, truth_features)
from sidecar import centers_to_distance, distance_bins

MODES = ("1_true_peak", "2_other_peak", "3_m1_top_peak", "4b_truth_two_peak")
ARMS = ["base", "4a_truth_all_rot", "4a_truth_spd3"] + [f"{m}|{v}" for m in MODES for v in ("all", "spd3")]
K = 8


def two_peaks(probs, true_bin):
    """Per pair: has two peaks >= 3 bins apart, and the (P, 64) kept-bin masks of arms 1, 2, 3."""
    score = torch.where(peaks_mask(probs), probs, torch.full_like(probs, -1.0))
    value, index = score.topk(2, dim=-1)
    two = (value[:, 1] >= 0) & ((index[:, 0] - index[:, 1]).abs() >= 3)
    lo, hi = index.min(1).values, index.max(1).values
    bins = torch.arange(NBINS, device=probs.device)
    between = (bins >= lo[:, None]) & (bins <= hi[:, None])
    trough = torch.where(between, probs, torch.full_like(probs, 2.0)).argmin(1)
    left = bins <= trough[:, None]
    left_wide, right_wide = bins <= trough[:, None] + 1, bins >= trough[:, None]
    side = lambda is_left: torch.where(is_left[:, None], left_wide, right_wide)  # noqa: E731
    true_left = true_bin <= trough
    top_left = index[:, 0] <= trough
    del left
    return two, (side(true_left), side(~true_left), side(top_left))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-rows", type=int, default=None, help="smoke")
    args = parser.parse_args()
    watchdog()
    started = time.perf_counter()
    dev = load_shard(10)
    if args.dev_rows:
        dev.num_rows = args.dev_rows
    n = dev.num_rows
    table = dict(np.load(CACHE / "dev.npz"))
    del table["probs"]
    pairs = Pairs(table, 50_000)
    m1 = load_m1()
    c1, c1_norm = load_c1()
    m3, m3_norm = load_m3()
    generator = torch.Generator(device="cuda").manual_seed(0)
    c1_pred = {a: np.empty(n) for a in ARMS}
    m3_pred = {a: np.empty(n) for a in ARMS}
    truth = np.empty(n)
    counts = dict(rot_pairs=0, two_peak_pairs=0)
    batches = dev.batches(d1.BATCH)
    for index, (cpu, rows) in enumerate(batches):
        batch, indices, true_d = batch_inputs(cpu)
        g, i, j = indices
        widest = batch.execution_layout["mask"].shape[1]
        cls = pairs.dense(rows, widest, "cls")[g, i, j]
        spd = pairs.dense(rows, widest, "spd")[g, i, j] - 1
        valid = cpu.valid_mol.cuda()[g]
        rot = valid & torch.isin(cls, torch.tensor(ROT_CODES, device="cuda"))
        _, pair = m1(batch)
        probs = m1.logits(pair, *indices).softmax(-1)
        sel = rot.nonzero(as_tuple=True)[0]
        two, keeps = two_peaks(probs[sel], distance_bins(true_d[sel]))
        two_idx = sel[two]
        counts["rot_pairs"] += len(sel)
        counts["two_peak_pairs"] += len(two_idx)
        features = c1.dist_in.features(probs)
        uniforms = torch.rand((len(probs), K), generator=generator, device="cuda", dtype=torch.float64)
        base_bins = inverse_cdf(cdf_of(probs), uniforms)
        base_d = centers_to_distance(base_bins)
        overflow = torch.where(true_d >= 8.0, torch.full_like(true_d, 8.2), true_d)

        def run(arm, feats, distance):
            c1_pred[arm][rows] = c1_gap(c1, c1_norm, batch, indices, feats)
            draws = [m3_gap(m3, m3_norm, batch, indices, distance[:, k]) for k in range(K)]
            m3_pred[arm][rows] = np.mean(draws, axis=0)

        def truth_run(arm, chosen):
            d = base_d.clone()
            d[chosen] = overflow[chosen, None]
            run(arm, truth_features(c1, features, chosen, true_d), d)

        run("base", features, base_d)
        truth_run("4a_truth_all_rot", rot)
        truth_run("4a_truth_spd3", rot & (spd == 3))
        for variant, member in (("all", rot), ("spd3", rot & (spd == 3))):
            use = member[two_idx]
            target = two_idx[use]
            for mode, keep in zip(MODES[:3], keeps):
                changed = probs[target] * keep[two][use]
                changed = changed / changed.sum(-1, keepdim=True).clamp_min(1e-30)
                feats, d = features.clone(), base_d.clone()
                feats[target] = c1.dist_in.features(changed)
                d[target] = centers_to_distance(inverse_cdf(cdf_of(changed), uniforms[target]))
                run(f"{mode}|{variant}", feats, d)
            chosen = torch.zeros_like(rot)
            chosen[target] = True
            truth_run(f"4b_truth_two_peak|{variant}", chosen)
        truth[rows] = cpu.y.numpy()
        if index % 40 == 0:
            print(f"batch {index}/{len(batches)} {time.perf_counter() - started:.0f}s", flush=True)

    result = dict(molecules=n, pairs=counts, seconds=time.perf_counter() - started)
    for label, preds in (("c1", c1_pred), ("m3_k8", m3_pred)):
        result[label] = {arm: dict(mae_meV=float(np.abs(p - truth).mean() * 1000),
                                   **mae_delta(p, preds["base"], truth)) for arm, p in preds.items()}
        for arm, value in result[label].items():
            print(label, arm, round(value["mae_meV"], 3), flush=True)
    rule = load("rotdiag_prereg.json")["validity"]
    got = (result["c1"]["base"]["mae_meV"], result["c1"]["4a_truth_all_rot"]["mae_meV"])
    result["validity"] = dict(c1_base=got[0], c1_arm4a=got[1], passed=bool(
        abs(got[0] - rule["c1_baseline_meV"]) <= rule["tolerance_meV"]
        and abs(got[1] - rule["t7_arm4_all_rotatable_meV"]) <= rule["tolerance_meV"]))
    result["G_peak_meV"] = rule["c1_baseline_meV"] - result["c1"]["1_true_peak|all"]["mae_meV"]
    if not args.dev_rows:
        save("t7_result.json", result)
    print("validity", result["validity"], "G_peak", result["G_peak_meV"])


if __name__ == "__main__":
    main()
