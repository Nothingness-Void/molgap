"""The three preregistered gates. Everything runs on the 50K dev rows [500000, 550000); no protected role is read.

Post-retrieval desktop gates: use --gate1-local or --gate3-local."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sidecar import (BIN_CENTERS, DEV_START, DEV_STOP, NBINS, TopologyLookup, centers_to_distance, dense_positions, distance_bins,
                     pair_index, shortest_paths, to_device, true_bins)

BASELINES_MEV = {"gptt_500k": 101.97, "demol_500k": 97.43, "demol_gptt_oof_500k": 95.62, "stage1b_500k": 100.27}
GATE3_PASS_MEV, GATE3_STOP_MEV, GATE3_CI_UPPER_MEV = 97.97, 99.5, -3.0
GATE2_MEV, GATE2_USAGE_MARGIN_MEV, GATE1_PASS, GATE1_STOP = 85.0, 5.0, 0.20, 0.15
GATE3_SPREAD_MIN_A, GATE3_SEED = 0.15, 0
BASELINE_PREDICTIONS = {
    "gptt": "D:/molgap-artifacts/dev_pred_backfill_20261129/preds/fast_500k_s42/development_predictions.pt",
    "demol": "D:/molgap-artifacts/retrieved/pcqm-demol-droppath-fast-500k-20261127-s42/v1/version3/droppath010/"
             "development_predictions.pt",
}
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
SPD_BUCKETS = (1, 2, 3, 4, 5)  # 5 = five or more bonds


# ------------------------------------------------------------------ Gate 1
@torch.no_grad()
def fit_lookup(cohort, rows=100_000, device="cuda"):
    """Per-SPD lookup fitted on the first `rows` TRAIN molecules (never dev)."""
    lookup, step = TopologyLookup(), 256
    for start in range(0, min(rows, cohort.num_rows), step):
        batch = to_device(cohort.make_batch(np.arange(start, min(start + step, rows, cohort.num_rows))), device)
        g, i, j = pair_index(batch)
        _, bins = true_bins(batch, g, i, j)
        lookup.accumulate(batch, bins, shortest_paths(batch)[g, i, j])
    return lookup.finalize()


@torch.no_grad()
def m1_metrics(model, dev_batches, lookup, device="cuda"):
    """Mode-distance MAE (d < 8 A, i < j) and CE of M1 vs the topological lookup, overall and for SPD >= 4."""
    model.eval()
    acc = {k: 0.0 for k in ("n", "n4", "np", "m", "l", "m4", "l4", "ce", "lce", "mol_ce", "mol_lce", "mols", "ov_true", "ov_pred")}
    bucket = {b: [0.0, 0.0, 0] for b in SPD_BUCKETS}
    for cpu, _ in dev_batches:
        batch = to_device(cpu, device)
        _, pair = model(batch)
        g, i, j = pair_index(batch)
        d, bins = true_bins(batch, g, i, j)
        spd = shortest_paths(batch)[g, i, j]
        logits = model.logits(pair, g, i, j)
        mode = centers_to_distance(logits.argmax(-1))
        acc["ov_true"] += float((d >= 8.0).sum()); acc["ov_pred"] += float((logits.argmax(-1) == NBINS - 1).sum())
        base = lookup.predict_distance(spd)
        ce, lce = F.cross_entropy(logits, bins, reduction="none"), lookup.cross_entropy(spd, bins)
        near = d < 8.0
        far = near & (spd >= 4)
        em, el = (mode - d).abs(), (base - d).abs()
        acc["n"] += float(near.sum()); acc["n4"] += float(far.sum())
        acc["m"] += float(em[near].sum()); acc["l"] += float(el[near].sum())
        acc["m4"] += float(em[far].sum()); acc["l4"] += float(el[far].sum())
        acc["ce"] += float(ce.sum()); acc["lce"] += float(lce.sum()); acc["np"] += len(ce)
        count = torch.bincount(g, minlength=batch.num_graphs).clamp_min(1)
        for key, value in (("mol_ce", ce), ("mol_lce", lce)):
            acc[key] += float((torch.zeros(batch.num_graphs, device=g.device).index_add_(0, g, value) / count).sum())
        acc["mols"] += float(batch.num_graphs)
        for b in SPD_BUCKETS:
            sel = near & ((spd == b) if b < 5 else (spd >= 5))
            bucket[b][0] += float(em[sel].sum()); bucket[b][1] += float(el[sel].sum()); bucket[b][2] += int(sel.sum())
    pairs = max(acc["n"], 1)
    result = dict(
        mae_all=acc["m"] / pairs, lookup_mae_all=acc["l"] / pairs,
        mae_ge4=acc["m4"] / max(acc["n4"], 1), lookup_mae_ge4=acc["l4"] / max(acc["n4"], 1),
        ce_pair=acc["ce"] / acc["np"], lookup_ce_pair=acc["lce"] / acc["np"],
        pairs=int(acc["n"]), pairs_ge4=int(acc["n4"]),
        overflow_rate=dict(pred=acc["ov_pred"] / acc["np"], true=acc["ov_true"] / acc["np"]))  # bin 63 (d >= 8 A), all valid pairs
    result["by_spd"] = {str(b): dict(mae=v[0] / max(v[2], 1), lookup_mae=v[1] / max(v[2], 1), pairs=v[2])
                        for b, v in bucket.items()}
    result["reduction_ge4"] = 1.0 - result["mae_ge4"] / result["lookup_mae_ge4"]
    result["reduction_all"] = 1.0 - result["mae_all"] / result["lookup_mae_all"]
    result["ce_molmean"], result["lookup_ce_molmean"] = acc["mol_ce"] / acc["mols"], acc["mol_lce"] / acc["mols"]
    return result


def gate1_verdict(m):
    if m["reduction_ge4"] < GATE1_STOP:
        return "STOP"
    ok = (m["mae_all"] < m["lookup_mae_all"] and m["ce_pair"] < m["lookup_ce_pair"]
          and m["reduction_ge4"] >= GATE1_PASS)
    return "PASS" if ok else "FAIL"


def _embed(job):
    """ETKDG (unoptimized) heavy-atom coordinates for one SMILES; None when the atom order cannot be matched."""
    smiles, atomic_numbers = job
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() != len(atomic_numbers):
        return None
    if [a.GetAtomicNum() for a in mol.GetAtoms()] != list(atomic_numbers):
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    return mol.GetConformer().GetPositions()[: len(atomic_numbers)].astype(np.float32)


def read_smiles(count_rows=550_000):
    import pandas as pd
    frame = pd.read_csv(RAW_CSV, nrows=count_rows, usecols=["smiles"])
    return frame["smiles"].tolist()


@torch.no_grad()
def etkdg_compare(model, dev_cohort, lookup, rows, workers=8, device="cuda"):
    """Diagnostic only: M1 vs unoptimized RDKit ETKDG on non-bonded distances and 2.4-3.5 A contacts."""
    from multiprocessing import Pool
    from sklearn.metrics import roc_auc_score
    smiles = read_smiles()
    jobs = [(smiles[dev_cohort.start + r], dev_cohort.x[dev_cohort.xptr[r]:dev_cohort.xptr[r + 1], 0] + 1) for r in rows]
    with Pool(workers) as pool:
        coords = pool.map(_embed, jobs, chunksize=16)
    keep = np.array([c is not None for c in coords])
    model.eval()
    rec = dict(mae_etkdg=[], mae_m1=[], mae_lookup=[], truth_contact=[], m1_score=[], m1_hit=[], etk_score=[], etk_hit=[])
    for start in range(0, int(keep.sum()), 128):
        sel = [r for r, k in zip(rows, keep) if k][start:start + 128]
        batch = to_device(dev_cohort.make_batch(np.array(sel)), device)
        pos_etk = torch.zeros_like(dense_positions(batch))
        for b, r in enumerate(sel):
            c = coords[list(rows).index(r)]
            pos_etk[b, : len(c)] = torch.from_numpy(c).to(device)
        _, pair = model(batch)
        g, i, j = pair_index(batch)
        d, _ = true_bins(batch, g, i, j)
        spd = shortest_paths(batch)[g, i, j]
        logits = model.logits(pair, g, i, j)
        mode = centers_to_distance(logits.argmax(-1))
        dist_etk = (pos_etk[g, i] - pos_etk[g, j]).norm(dim=-1)
        probs = logits.softmax(-1)
        inside = (BIN_CENTERS.to(device) >= 2.4) & (BIN_CENTERS.to(device) <= 3.5)
        far = (spd >= 4) & (d < 8.0)
        contact = (spd >= 4) & (d >= 2.4) & (d <= 3.5)
        rec["mae_etkdg"].append((dist_etk - d).abs()[far].cpu()); rec["mae_m1"].append((mode - d).abs()[far].cpu())
        rec["mae_lookup"].append((lookup.predict_distance(spd) - d).abs()[far].cpu())
        scope = spd >= 4
        rec["truth_contact"].append(contact[scope].cpu())
        rec["m1_score"].append(probs[:, inside].sum(-1)[scope].cpu())
        rec["m1_hit"].append(((mode >= 2.4) & (mode <= 3.5))[scope].cpu())
        rec["etk_score"].append((-(dist_etk - 2.95).abs())[scope].cpu())
        rec["etk_hit"].append(((dist_etk >= 2.4) & (dist_etk <= 3.5))[scope].cpu())
    cat = {k: torch.cat(v).numpy() for k, v in rec.items()}
    truth = cat["truth_contact"]
    return dict(molecules=int(keep.sum()), requested=len(rows),
                mae_ge4=dict(etkdg=float(cat["mae_etkdg"].mean()), m1=float(cat["mae_m1"].mean()),
                             lookup=float(cat["mae_lookup"].mean())),
                contact_auc=dict(m1=float(roc_auc_score(truth, cat["m1_score"])),
                                 etkdg=float(roc_auc_score(truth, cat["etk_score"]))),
                contact_recall=dict(m1=float(cat["m1_hit"][truth].mean()), etkdg=float(cat["etk_hit"][truth].mean())),
                contact_rate=float(truth.mean()))


# ------------------------------------------------------------------ Gate 2
@torch.no_grad()
def gap_mae_mev(m2, dev_batches, norm, distance_fn, device="cuda"):
    """Dev gap MAE (meV) when `distance_fn(batch_on_device) -> (B, L, L)` supplies the M2 distance input."""
    m2.eval()
    errors = []
    mean, std = norm
    for cpu, _ in dev_batches:
        batch = to_device(cpu, device)
        mask = batch.execution_layout["mask"]
        gap, _ = m2(batch, delta=m2.dist_in(distance_fn(batch), mask))
        errors.append((gap.float() * std + mean - batch.y).abs().cpu())
    return float(torch.cat(errors).mean()) * 1000.0


def clean_distance(batch):
    dense = dense_positions(batch)
    return torch.cdist(dense, dense)


def zero_distance(batch):
    mask = batch.execution_layout["mask"]
    return mask.new_zeros(mask.shape + (mask.shape[1],), dtype=torch.float32)


def shuffled_distance(batch, generator):
    """Clean distances with each molecule's real i < j pairs randomly permuted among themselves (geometry destroyed)."""
    dense = clean_distance(batch)
    graph, i, j = pair_index(batch, only_valid=False)
    value = dense[graph, i, j]
    order = torch.argsort(graph.double() + torch.rand(len(graph), dtype=torch.float64, device=graph.device, generator=generator))
    out = torch.zeros_like(dense)
    out[graph, i, j] = value[order]
    out[graph, j, i] = value[order]
    return out


def gate2_verdict(m):
    """Clean MAE <= 85 meV AND the 3D channel is used: min(zero, shuffled) - clean >= 5 meV (when controls were run)."""
    out = dict(clean_pass=bool(m["clean_dft_mae_meV"] <= GATE2_MEV))
    if "zero_distance_mae_meV" in m:
        out["usage_margin_meV"] = min(m["zero_distance_mae_meV"], m["shuffled_distance_mae_meV"]) - m["clean_dft_mae_meV"]
        out["usage_pass"] = bool(out["usage_margin_meV"] >= GATE2_USAGE_MARGIN_MEV)
        out["pass"] = out["clean_pass"] and out["usage_pass"]
    return out


def gate2(m2, dev_batches, norm, sampler=None, controls=True):
    out = dict(clean_dft_mae_meV=gap_mae_mev(m2, dev_batches, norm, clean_distance))
    if controls:
        generator = torch.Generator(device="cuda").manual_seed(GATE3_SEED)
        out["zero_distance_mae_meV"] = gap_mae_mev(m2, dev_batches, norm, zero_distance)
        out["shuffled_distance_mae_meV"] = gap_mae_mev(m2, dev_batches, norm, lambda b: shuffled_distance(b, generator))
    out.update(gate2_verdict(out))
    if sampler is not None:
        out["zero_shot_m1_to_m2_mae_meV"] = gap_mae_mev(
            m2, dev_batches, norm, lambda b: sampler.distances(b, stochastic=False))
    return out


# ------------------------------------------------------------------ Gate 3
K_CONFIGS = (("k1", 1, "argmax", False), ("k8_sample_m1_m2_dropout", 8, "sample", True),
             ("k8_sample_m1_only_dropout", 8, "sample", False), ("k8_argmax_m1_m2_dropout", 8, "argmax", True))
GATE3_HEADLINE = "k8_sample_m1_m2_dropout_mean"


def dev_truth(dev_batches):
    rows = np.concatenate([rows for _, rows in dev_batches])
    return np.concatenate([batch.y.numpy() for batch, _ in dev_batches])[np.argsort(rows)]


def load_ema(role, path):
    from models import TGTNet

    model = TGTNet(role).cuda()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    return model


@torch.no_grad()
def distance_spread(sampler, cpu_batches, draws=8, mode="sample", device="cuda"):
    """Mean over real i < j pairs of the std (Angstrom) across `draws` stochastic M1 distance draws."""
    from sidecar import to_device_pure2d
    spread = []
    for cpu in cpu_batches:
        batch = to_device_pure2d(cpu, device)
        stack = torch.stack([sampler.distances(batch, True, mode) for _ in range(draws)])
        g, i, j = pair_index(batch, only_valid=False)
        spread.append(stack[:, g, i, j].std(0))
    return float(torch.cat(spread).mean())


@torch.no_grad()
def pure2d_predictions(sampler, m2, dev_batches, norm, draws, m2_dropout=True, mode="argmax", device="cuda"):
    """Dev predictions (eV) for K draws, looped at physical batch size to keep T4/5060 VRAM bounded."""
    from sidecar import to_device_pure2d
    mean, std = norm
    size = sum(len(r) for _, r in dev_batches)
    raw = torch.zeros(draws, size)
    stochastic = draws > 1
    for cpu, rows in dev_batches:
        on_device = to_device_pure2d(cpu, device)
        mask = on_device.execution_layout["mask"]
        m2.train(stochastic and m2_dropout)
        row_idx = torch.from_numpy(rows)
        for draw in range(draws):
            D = sampler.distances(on_device, stochastic=stochastic, mode=mode)
            gap, _ = m2(on_device, delta=m2.dist_in(D, mask))
            raw[draw, row_idx] = (gap.float() * std + mean).cpu()
    return raw


def paired_bootstrap(candidate_error, baseline_error, draws=10_000, seed=0):
    """Bootstrap of mean(|cand| - |base|) in meV."""
    diff = torch.from_numpy((np.abs(candidate_error) - np.abs(baseline_error)) * 1000.0).float()
    generator = torch.Generator().manual_seed(seed)
    means = torch.empty(draws)
    for start in range(0, draws, 250):
        pick = torch.randint(0, len(diff), (min(250, draws - start), len(diff)), generator=generator)
        means[start:start + 250] = diff[pick].mean(1)
    low, high = np.percentile(means.numpy(), [2.5, 97.5])
    return dict(delta_mean_meV=float(diff.mean()), ci95=[float(low), float(high)], draws=draws)


def load_baselines(truth):
    out = {}
    for name, path in BASELINE_PREDICTIONS.items():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        n = len(truth)  # smoke runs score the first n dev rows
        if not np.array_equal(np.asarray(saved["source_idx"])[:n], np.arange(500_000, 500_000 + n)):
            raise ValueError(f"Baseline rows differ: {path}")
        out[name] = np.asarray(saved["prediction_eV"], dtype=np.float64)[:n]
        if not np.allclose(np.asarray(saved["target_eV"], dtype=np.float64)[:n], truth, atol=1e-6):
            raise ValueError(f"Baseline targets differ: {path}")
    return out


def oof_blend(columns, truth, folds=5, seed=0):
    """5-fold out-of-fold linear stack (with intercept); returns MAE in meV."""
    x = np.column_stack(columns + [np.ones(len(truth))])
    fold = np.random.default_rng(seed).permutation(len(truth)) % folds
    pred = np.empty(len(truth))
    for k in range(folds):
        train = fold != k
        weights, *_ = np.linalg.lstsq(x[train], truth[train], rcond=None)
        pred[~train] = x[~train] @ weights
    return float(np.abs(pred - truth).mean() * 1000)


def hard_slices(baseline_error):
    """Boolean masks over the 50K dev rows. Chemistry slices follow RDKit SMARTS; hard10 = top-10% GPT-T |error|."""
    from rdkit import Chem
    stop = DEV_START + len(baseline_error)
    smiles = read_smiles(stop)[DEV_START:stop]
    patterns = dict(cooh=Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
                    tertiary_amine=Chem.MolFromSmarts("[NX3;H0;!$(N-C=[O,S,N]);!$(N-a);!$(N-[S,P]=O)]([#6])([#6])[#6]"))
    masks = {k: np.zeros(len(smiles), dtype=bool) for k in ("non_aromatic", "cooh", "tertiary_amine", "ring_ge7")}
    for r, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        masks["non_aromatic"][r] = not any(a.GetIsAromatic() for a in mol.GetAtoms())
        masks["cooh"][r] = mol.HasSubstructMatch(patterns["cooh"])
        masks["tertiary_amine"][r] = mol.HasSubstructMatch(patterns["tertiary_amine"])
        masks["ring_ge7"][r] = any(len(ring) >= 7 for ring in mol.GetRingInfo().AtomRings())
    masks["hard10"] = np.abs(baseline_error) >= np.quantile(np.abs(baseline_error), 0.9)
    return masks


def gate3_inference(sampler, m2, dev_batches, norm, device="cuda"):
    arrays = {}
    for index, (label, draws, mode, m2_dropout) in enumerate(K_CONFIGS):
        torch.manual_seed(GATE3_SEED + index)  # the preregistered headline must be reproducible
        arrays[label] = pure2d_predictions(sampler, m2, dev_batches, norm, draws, m2_dropout, mode, device).numpy()
    torch.manual_seed(GATE3_SEED)
    spread = distance_spread(sampler, [b[0] for b in dev_batches[::10]], 8, "sample", device)
    return arrays, dict(k8_sample_distance_std_angstrom=spread, latency=latency(sampler, m2, dev_batches, device),
                        inference_dev_rows=sum(len(rows) for _, rows in dev_batches))


def gate3_metrics(truth, inference):
    arrays, measurements = inference
    out, preds = dict(measurements), {}
    if truth.ndim != 1 or not np.isfinite(truth).all():
        raise ValueError("Expected a finite one-dimensional dev target vector")
    for label, draws, _, _ in K_CONFIGS:
        raw = arrays[label].astype(np.float64)
        if raw.shape != (draws, len(truth)) or not np.isfinite(raw).all():
            raise ValueError(f"Invalid {label} predictions: expected {draws} draws over {len(truth)} rows")
        stats = dict(mean=raw.mean(0), median=np.median(raw, 0)) if draws > 1 else dict(single=raw[0])
        for kind, p in stats.items():
            preds[f"{label}_{kind}"] = p
            out[f"mae_{label}_{kind}_meV"] = float(np.abs(p - truth).mean() * 1000)
        out[f"draw_spread_{label}_meV"] = float(raw.std(0).mean() * 1000) if draws > 1 else 0.0
    out["draw_spread_ok"] = bool(out["k8_sample_distance_std_angstrom"] >= GATE3_SPREAD_MIN_A)
    out["headline"] = GATE3_HEADLINE
    out["headline_mae_meV"] = out[f"mae_{GATE3_HEADLINE}_meV"]
    out["k8_minus_k1_meV"] = out["headline_mae_meV"] - out["mae_k1_single_meV"]
    return out, preds


def gate3(sampler, m2, dev_batches, truth, norm, device="cuda", bootstrap=10_000, *, inference=None):
    base = load_baselines(truth)
    if inference is None:
        inference = gate3_inference(sampler, m2, dev_batches, norm, device)
    out, preds = gate3_metrics(truth, inference)
    out["references_meV"] = BASELINES_MEV
    cand = preds[GATE3_HEADLINE]
    err_c, err_g, err_d = cand - truth, base["gptt"] - truth, base["demol"] - truth
    out["gptt_mae_meV"], out["demol_mae_meV"] = float(np.abs(err_g).mean() * 1000), float(np.abs(err_d).mean() * 1000)
    out["bootstrap_vs_gptt"] = paired_bootstrap(err_c, err_g, bootstrap)
    out["residual_corr"] = dict(gptt=float(np.corrcoef(err_c, err_g)[0, 1]), demol=float(np.corrcoef(err_c, err_d)[0, 1]))
    out["oof_blend_meV"] = dict(demol_gptt=oof_blend([base["demol"], base["gptt"]], truth),
                                demol_gptt_new=oof_blend([base["demol"], base["gptt"], cand], truth))
    out["oof_blend_delta_vs_two_model_meV"] = out["oof_blend_meV"]["demol_gptt_new"] - out["oof_blend_meV"]["demol_gptt"]
    out["oof_blend_delta_vs_95.62_meV"] = out["oof_blend_meV"]["demol_gptt_new"] - BASELINES_MEV["demol_gptt_oof_500k"]
    out["slices"] = {}
    for name, mask in hard_slices(err_g).items():
        out["slices"][name] = dict(rows=int(mask.sum()), **{
            f"{key}_meV": float(np.abs(error[mask]).mean() * 1000) if mask.any() else None
            for key, error in (("candidate", err_c), ("gptt", err_g), ("demol", err_d))})
    out["pass"] = bool(out["headline_mae_meV"] <= GATE3_PASS_MEV and out["bootstrap_vs_gptt"]["ci95"][1] < GATE3_CI_UPPER_MEV
                       and out["draw_spread_ok"])
    out["stop"] = bool(out["headline_mae_meV"] > GATE3_STOP_MEV)
    return out, preds


@torch.no_grad()
def latency(sampler, m2, dev_batches, device="cuda", repeats=5):
    """End-to-end pure-2D ms per molecule (CPU batch -> prediction) for K=1 and K=8."""
    cpu = dev_batches[len(dev_batches) // 2][0]
    from sidecar import to_device_pure2d
    out = {}
    for draws in (1, 8):
        times = []
        for _ in range(repeats + 1):
            torch.cuda.synchronize()
            t = time.perf_counter()
            on_device = to_device_pure2d(cpu, device)
            mask = on_device.execution_layout["mask"]
            m2.train(draws > 1)
            for _ in range(draws):
                D = sampler.distances(on_device, stochastic=draws > 1, mode="sample" if draws > 1 else "argmax")
                m2(on_device, delta=m2.dist_in(D, mask))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        out[f"k{draws}_ms_per_mol"] = 1000 * float(np.median(times[1:])) / cpu.num_graphs
    out["gpu"], out["batch_molecules"] = torch.cuda.get_device_name(), cpu.num_graphs
    return out


# ------------------------------------------------------------------ post-retrieval desktop Gate 1
def gate1_local(ckpt, out, n_etkdg, workers=4, lookup_rows=None, dev_rows=None):
    """Full dev m1_metrics + verdict + the ETKDG comparison on the first `n_etkdg` dev molecules -> gate1_full.json."""
    from engine import LOCAL, load_config
    from models import TGTNet, weight_hash
    from sidecar import Cohort, sha256_file, sidecar_shards
    cfg = load_config("stage1")
    lookup_rows = lookup_rows or cfg["lookup_rows"]
    shards = sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])
    train = Cohort(LOCAL["fixed"], shards, "train", rows=lookup_rows)
    dev = Cohort(LOCAL["fixed"], shards, "development", rows=dev_rows)
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = TGTNet("m1").cuda()
    model.load_state_dict(saved["model"], strict=True)
    lookup = fit_lookup(train, rows=lookup_rows)
    metrics = m1_metrics(model, dev.batches(cfg["batch_size"]), lookup)
    started = time.perf_counter()
    etkdg = etkdg_compare(model, dev, lookup, np.arange(min(n_etkdg, dev.num_rows)), workers=workers)
    record = dict(ckpt=str(ckpt), ckpt_sha256=sha256_file(ckpt), weights=saved.get("weights"), passes=saved.get("passes"),
                  m1_weight_sha256=weight_hash(model), lookup_rows=lookup_rows, dev_molecules=dev.num_rows,
                  metrics=metrics, verdict=gate1_verdict(metrics), n_etkdg=n_etkdg, etkdg=etkdg,
                  etkdg_seconds=time.perf_counter() - started)
    Path(out).write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def gate3_local(m1, m3, out, preds=None, dev_rows=None, bootstrap=10_000):
    from engine import LOCAL, atomic_json_write, atomic_torch_save
    from sidecar import sha256_file

    checkpoint_hashes = dict(m1_checkpoint_sha256=sha256_file(m1), m3_checkpoint_sha256=sha256_file(m3))
    if preds is not None:
        with np.load(preds, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata_json"].item())
            if any(metadata[key] != digest for key, digest in checkpoint_hashes.items()):
                raise ValueError("Saved predictions were produced by different M1 or M3 checkpoints")
            source_idx, truth = archive["source_idx"], archive["truth_eV"]
            available = len(source_idx)
            if not 5 <= available <= DEV_STOP - DEV_START or not np.array_equal(
                    source_idx, np.arange(DEV_START, DEV_START + available)):
                raise ValueError("Saved predictions must cover a contiguous prefix of the development cohort")
            if truth.shape != (available,) or metadata["inference_dev_rows"] != available:
                raise ValueError("Saved targets or inference measurements cover different development rows")
            if dev_rows is not None and dev_rows > available:
                raise ValueError(f"Requested {dev_rows} dev rows, but predictions contain {available}")
            arrays = {}
            for label, draws, _, _ in K_CONFIGS:
                raw = archive[f"{label}_draws_eV"]
                if raw.shape != (draws, available):
                    raise ValueError(f"Saved {label} draws cover different development rows")
                arrays[label] = raw[:, :dev_rows]
        truth, source_idx = truth[:dev_rows], source_idx[:dev_rows]
        inference = arrays, {key: metadata[key] for key in (
            "k8_sample_distance_std_angstrom", "latency", "inference_dev_rows")}
        record, predictions = gate3(None, None, None, truth, None, bootstrap=bootstrap, inference=inference)
    else:
        from models import FrozenSampler, TGTNet, weight_hash
        from sidecar import Cohort, sidecar_shards

        saved = torch.load(m3, map_location="cpu", weights_only=False)
        sampler = FrozenSampler(load_ema("m1", m1))
        metadata = saved["identity"]["task"]
        if metadata["stage"] != "stage3" or sampler.sha != metadata["m1_sha256"]:
            raise ValueError("M3 does not identify the supplied frozen M1 weights")
        model = TGTNet("m2").cuda()
        model.load_state_dict(saved["model"], strict=True)
        metadata = dict(metadata, m3_weight_sha256=weight_hash(model))
        shards = sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])
        dev = Cohort(LOCAL["fixed"], shards, "development", rows=dev_rows)
        batches = dev.batches(saved["identity"]["batch_size"])
        truth = dev_truth(batches)
        source_idx = np.arange(dev.start, dev.start + len(truth))
        record, predictions = gate3(sampler, model, batches, truth, metadata["norm"], bootstrap=bootstrap)
        sampler.assert_unchanged()
    record.update({key: metadata[key] for key in ("arm", "m1_sha256", "m2_init_sha256", "m3_weight_sha256", "train_dist_mode")})
    record.update(checkpoint_hashes, dev_rows=len(truth), inference_source="saved" if preds is not None else "desktop")
    atomic_torch_save(dict(source_idx=torch.from_numpy(source_idx), target_eV=torch.from_numpy(truth),
                           prediction_eV=torch.from_numpy(predictions[GATE3_HEADLINE])), out / "development_predictions.pt")
    atomic_json_write(record, out / "gate3_full.json")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--gate1-local", action="store_true")
    modes.add_argument("--gate3-local", action="store_true")
    parser.add_argument("--ckpt", type=Path, help="Gate 1 Stage 1 final_ema.pt")
    parser.add_argument("--m1", type=Path, help="Gate 3 Stage 1 final_ema.pt")
    parser.add_argument("--m3", type=Path, help="Gate 3 Stage 3 final_ema.pt")
    parser.add_argument("--preds", type=Path, help="Gate 3 cloud dev_predictions.npz")
    parser.add_argument("--out", required=True, type=Path, help="Gate 1 JSON file or Gate 3 output directory")
    parser.add_argument("--n-etkdg", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lookup-rows", type=int, default=None, help="default: train_config stage1.lookup_rows")
    parser.add_argument("--dev-rows", type=int, default=None, help="default: all 50K dev rows")
    parser.add_argument("--bootstrap", type=int, default=10_000, help="Gate 3 paired bootstrap draws")
    args = parser.parse_args(argv)
    if args.gate3_local:
        if args.m1 is None or args.m3 is None:
            parser.error("--gate3-local requires --m1 and --m3")
        if args.dev_rows is not None and not 5 <= args.dev_rows <= DEV_STOP - DEV_START:
            parser.error("--dev-rows must be between 5 and 50000 for Gate 3")
        if args.bootstrap < 1:
            parser.error("--bootstrap must be positive")
        record = gate3_local(args.m1, args.m3, args.out, args.preds, args.dev_rows, args.bootstrap)
        print("GATE3_LOCAL " + json.dumps(record), flush=True)
        return
    if args.ckpt is None:
        parser.error("--gate1-local requires --ckpt")
    record = gate1_local(args.ckpt, args.out, args.n_etkdg, args.workers, args.lookup_rows, args.dev_rows)
    print("GATE1_LOCAL " + json.dumps(dict(verdict=record["verdict"], reduction_ge4=record["metrics"]["reduction_ge4"],
                                           overflow_rate=record["metrics"]["overflow_rate"],
                                           etkdg_molecules=record["etkdg"]["molecules"])), flush=True)


if __name__ == "__main__":
    main()
