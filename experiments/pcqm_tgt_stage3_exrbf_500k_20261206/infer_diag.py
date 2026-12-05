"""Experiment A. Frozen 500K K scaling, split-half confirmation and M1 exposure bias."""

import argparse
from pathlib import Path

import runtime as rt

import numpy as np
import torch
from torch.nn import functional as F

from engine import atomic_json_write
from eval_gates import GATE3_SEED, K_CONFIGS, paired_bootstrap, pure2d_predictions
from models import FrozenSampler
from sidecar import (
    BIN_CENTERS, DEV_START, NBINS, TRAIN_ROWS, Cohort, centers_to_distance,
    pair_index, shortest_paths, to_device, to_device_pure2d, true_bins,
)

KS = (1, 2, 4, 8, 16, 32)
REFERENCE_MEV = 91.159
TOLERANCE_MEV = 0.15
MAX_PLATFORM_DRIFT_MEV = 0.5
HISTORICAL_SEED = GATE3_SEED + next(
    i for i, config in enumerate(K_CONFIGS) if config[0] == "k8_sample_m1_only_dropout"
)


def stratified_quantiles(pairs, draws, generator):
    device = generator.device
    permutation = torch.rand((pairs, draws), generator=generator, device=device).argsort(dim=-1)
    jitter = torch.rand((pairs, draws), generator=generator, device=device)
    upper = (permutation + 1).to(jitter.dtype) / draws
    return torch.minimum((permutation + jitter) / draws, torch.nextafter(upper, torch.zeros_like(upper)))


def inverse_cdf(probs, quantiles):
    cdf = probs.cumsum(-1)
    cdf[:, -1] = 1.0
    return torch.searchsorted(cdf, quantiles.contiguous(), right=True).clamp_max(NBINS - 1)


def symmetric_distances(bins, indices, mask):
    values = centers_to_distance(bins)
    dense = values.new_zeros((*mask.shape, mask.shape[1]))
    graph, i, j = indices
    dense[graph, i, j] = dense[graph, j, i] = values
    return dense


def tempered_logits(logits, temperature, top_p):
    logits = logits / temperature
    if top_p == 1.0:
        return logits
    sorted_logits, order = logits.sort(dim=-1, descending=True)
    probs = sorted_logits.softmax(-1)
    remove = probs.cumsum(-1) - probs >= top_p
    return logits.scatter(-1, order, sorted_logits.masked_fill(remove, -torch.inf))


@torch.no_grad()
def sweep_draws(m1, m3, batches, norm, draws, seed, *, stratified=False, temperature=1.0, top_p=1.0):
    torch.manual_seed(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    m1.train()
    m3.eval()
    raw = np.empty((draws, sum(len(rows) for _, rows in batches)), dtype=np.float32)
    for cpu, rows in batches:
        batch = to_device_pure2d(cpu)
        mask = batch.execution_layout["mask"]
        indices = pair_index(batch, only_valid=False)
        if stratified:
            quantiles = stratified_quantiles(len(indices[0]), draws, generator)
        for draw in range(draws):
            _, pair = m1(batch)
            logits = tempered_logits(m1.logits(pair, *indices), temperature, top_p)
            if stratified:
                selected = inverse_cdf(logits.softmax(-1), quantiles[:, draw:draw + 1]).squeeze(-1)
            else:
                selected = torch.distributions.Categorical(logits=logits).sample()
            distances = symmetric_distances(selected, indices, mask)
            gap, _ = m3(batch, delta=m3.dist_in(distances, mask))
            raw[draw, rows] = (gap.float() * norm[1] + norm[0]).cpu().numpy()
    return raw


def baseline_draws(sampler, m3, batches, norm, seed, draws=8, first=None):
    if first is None:
        torch.manual_seed(seed)
        first = pure2d_predictions(sampler, m3, batches, norm, 8, False, "sample").numpy()
    if draws <= 8:
        return first[:draws]
    # Continue the RNG stream after the standalone K=8 run. The first eight
    # remain exact even though the parent's RNG consumption is batch-major.
    extra = pure2d_predictions(sampler, m3, batches, norm, draws - 8, False, "sample").numpy()
    return np.concatenate((first, extra))


def aggregate(raw, method):
    raw = raw.astype(np.float64)
    if method == "median":
        return np.median(raw, axis=0)
    if method == "trimmed_mean":
        trim = len(raw) // 10
        if trim:
            raw = np.sort(raw, axis=0)[trim:-trim]
    return raw.mean(axis=0)


@torch.no_grad()
def exposure_metrics(m1, batches):
    m1.eval()
    # Bucket 0 covers all pairs with d < 8 A. Buckets 1-5 use SPD, and bucket 6 covers SPD >= 4.
    counts = torch.zeros(7, dtype=torch.long, device="cuda")
    distance_errors = torch.zeros(7, dtype=torch.float64, device="cuda")
    calibration = torch.zeros((3, 15), dtype=torch.float64, device="cuda")
    totals = torch.zeros(4, dtype=torch.float64, device="cuda")
    for cpu, _ in batches:
        batch = to_device(cpu)
        _, pair = m1(batch)
        g, i, j = pair_index(batch)
        distances, bins = true_bins(batch, g, i, j)
        spd = shortest_paths(batch)[g, i, j]
        logits = m1.logits(pair, g, i, j)
        confidence, mode = logits.softmax(-1).max(-1)
        ce = F.cross_entropy(logits, bins, reduction="none").double()
        pairs = torch.bincount(g, minlength=batch.num_graphs)
        per_mol = ce.new_zeros(batch.num_graphs).index_add_(0, g, ce) / pairs.clamp_min(1)
        totals += torch.stack((ce.sum(), pairs.sum(), per_mol.sum(), (pairs > 0).sum()))
        near = distances < 8.0
        far = near & (spd >= 4)
        bucket = spd[near].clamp_max(5)
        err = (centers_to_distance(mode) - distances).abs().double()
        counts[0] += near.sum()
        counts[1:6] += torch.bincount(bucket, minlength=6)[1:]
        counts[6] += far.sum()
        distance_errors[0] += err[near].sum()
        distance_errors[1:6] += err.new_zeros(6).index_add_(0, bucket, err[near])[1:]
        distance_errors[6] += err[far].sum()
        cal_bin = (confidence * 15).long().clamp_max(14)
        calibration[0] += torch.bincount(cal_bin, minlength=15)
        calibration[1].index_add_(0, cal_bin, confidence.double())
        calibration[2].index_add_(0, cal_bin, (mode == bins).double())
    n = counts.tolist()
    mae = [err / count if count else None for err, count in zip(distance_errors.tolist(), n)]
    ce, pairs, mol_ce, mols = totals.tolist()
    ece = float((calibration[1] - calibration[2]).abs().sum()) / pairs
    return dict(mae_ge4=mae[6], mae_all=mae[0], ce_pair=ce / pairs, ce_molmean=mol_ce / mols,
                by_spd={key: dict(mae=mae[k], pairs=n[k]) for k, key in enumerate(("1", "2", "3", "4", "5+"), 1)},
                ece_15=ece, ce_pairs=int(pairs), ce_molecules=int(mols))


def mae_mev(pred, truth):
    return float(np.abs(pred - truth).mean() * 1000.0)


def split_comparisons(pred, base, truth):
    cuts = {"first": slice(0, 25_000), "second": slice(25_000, None), "full": slice(None)}
    return {
        name: dict(candidate_mae_meV=mae_mev(pred[cut], truth[cut]), baseline_mae_meV=mae_mev(base[cut], truth[cut]),
                   **paired_bootstrap(pred[cut] - truth[cut], base[cut] - truth[cut], draws=2000))
        for name, cut in cuts.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1", "m3")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-platform-drift", action="store_true")
    args = parser.parse_args()
    rt.resolve_bundle(args)
    rt.configure_precision("fp32")
    sampler = FrozenSampler(rt.accepted_model("m1", args.m1))
    m3 = rt.accepted_model("m3", args.m3).eval().requires_grad_(False)
    shards = rt.load_shards(args)
    train = Cohort(args.fixed, shards, "train")
    dev = Cohort(args.fixed, shards, "development")
    norm = rt.normalization(train)
    batches = list(rt.Batches(dev, 256))
    truth = dev.labels.astype(np.float64)
    first = baseline_draws(sampler, m3, batches, norm, HISTORICAL_SEED)
    baseline = aggregate(first, "mean")
    measured = mae_mev(baseline, truth)
    delta = measured - REFERENCE_MEV
    platform = rt.hardware()
    allowed = (args.allow_platform_drift and "T4" not in platform["gpu"].split()
               and abs(delta) <= MAX_PLATFORM_DRIFT_MEV)
    passed = abs(delta) <= TOLERANCE_MEV
    report = dict(platform=platform, dev_source_range=[DEV_START, DEV_START + len(truth)],
                  normalization=list(norm), checkpoint_sha256={role: rt.CHECKPOINTS[role][1] for role in ("m1", "m3")}, reproduction=dict(
                      seed=HISTORICAL_SEED, historical_seed=HISTORICAL_SEED, reference_mae_meV=REFERENCE_MEV,
                      tolerance_meV=TOLERANCE_MEV, max_platform_drift_meV=MAX_PLATFORM_DRIFT_MEV,
                      platform_mae_meV=measured, delta_meV=delta,
                      passed=passed, drift_override_used=not passed and allowed))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = args.out / "infer_diag_summary.json"
    atomic_json_write(report, summary)
    print(f"REPRODUCTION seed={HISTORICAL_SEED} mae_meV={measured:.12f} delta_meV={delta:+.12f}", flush=True)
    if not (passed or allowed):
        raise RuntimeError("K=8 reproduction outside tolerance. See infer_diag_summary.json.")

    raw = baseline_draws(sampler, m3, batches, norm, HISTORICAL_SEED, 32, first=first)
    np.save(args.out / "k32_raw_draws.npy", raw)
    configs = {}
    for k in KS:
        for method in ("mean", "median", "trimmed_mean"):
            configs[f"k{k}_{method}"] = (aggregate(raw[:k], method), dict(kind="naive", k=k, method=method))
    for k in (8, 16):
        pred = sweep_draws(sampler.m1, m3, batches, norm, k, GATE3_SEED, stratified=True)
        configs[f"lhs_k{k}"] = (aggregate(pred, "mean"), dict(kind="lhs", k=k))
    for temperature in (0.7, 0.85, 1.0, 1.2):
        for top_p in (0.9, 1.0):
            options = dict(temperature=temperature, top_p=top_p)
            pred = first if (temperature, top_p) == (1.0, 1.0) else sweep_draws(
                sampler.m1, m3, batches, norm, 8, GATE3_SEED, **options)
            configs[f"k8_t{temperature}_p{top_p}"] = (aggregate(pred, "mean"), dict(kind="tempered", **options))

    scores = {name: dict(options=options, first_mae_meV=mae_mev(pred[:25_000], truth[:25_000]),
                         second_mae_meV=mae_mev(pred[25_000:], truth[25_000:]), full_mae_meV=mae_mev(pred, truth))
              for name, (pred, options) in configs.items()}
    winner = min(scores, key=lambda name: scores[name]["first_mae_meV"])
    pred, options = configs[winner]
    fresh_seed = GATE3_SEED + 1000
    k = options.get("k", 8)
    fresh_raw = baseline_draws(sampler, m3, batches, norm, fresh_seed, max(8, k) if options["kind"] == "naive" else 8)
    fresh_base = aggregate(fresh_raw[:8], "mean")
    if options["kind"] == "naive" or winner == "k8_t1.0_p1.0":
        fresh_pred = aggregate(fresh_raw[:k], options.get("method", "mean"))
    elif options["kind"] == "lhs":
        fresh_pred = aggregate(sweep_draws(sampler.m1, m3, batches, norm, k, fresh_seed, stratified=True), "mean")
    else:
        fresh_pred = aggregate(sweep_draws(sampler.m1, m3, batches, norm, 8, fresh_seed,
                                          temperature=options["temperature"], top_p=options["top_p"]), "mean")
    primary = split_comparisons(pred, baseline, truth)
    fresh = split_comparisons(fresh_pred, fresh_base, truth)
    fresh_confirms = all(fresh[half]["candidate_mae_meV"] - fresh[half]["baseline_mae_meV"] <= -0.4
                         for half in ("first", "second"))
    saved = fresh_confirms and all(primary[half]["candidate_mae_meV"] - primary[half]["baseline_mae_meV"] <= -0.4
                                   for half in ("first", "second"))
    best = args.out / "best_preds.npy"
    if saved:
        np.save(best, pred)
    else:
        best.unlink(missing_ok=True)
    sample_rows = np.random.default_rng(42).choice(TRAIN_ROWS, 20_000, replace=False)
    train_audit = exposure_metrics(sampler.m1, rt.Batches(train, 256, rows=sample_rows))
    dev_audit = exposure_metrics(sampler.m1, batches)
    sampler.assert_unchanged()
    report.update(scaling=dict(raw_draws="k32_raw_draws.npy", aggregation_trim_per_tail=0.1,
                               one_draw_uses_m1_dropout=True, lhs_posterior="one_mc_dropout_forward_per_draw"),
                  configs=scores, confirmation=dict(selected=winner, primary_seed=HISTORICAL_SEED,
                                                    primary=primary, fresh_seed=fresh_seed, fresh=fresh,
                                                    fresh_both_halves_at_least_0_4_meV=fresh_confirms,
                                                    best_predictions_saved=saved),
                  exposure_bias=dict(train_seed=42, train_rows=20_000, train=train_audit, dev=dev_audit,
                                     train_dev_mae_ge4_ratio=train_audit["mae_ge4"] / dev_audit["mae_ge4"]))
    atomic_json_write(report, summary)


if __name__ == "__main__":
    main()
