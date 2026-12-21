"""Score frozen 3.25M TGT EMA checkpoints on tail_holdout_v1 in pure 2D."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
# OGB's optional version checker can contact PyPI during import.
outdated = sys.modules.pop("outdated", None)
sys.modules["outdated"] = None
try:
    from ogb.lsc import PCQM4Mv2Evaluator
finally:
    if outdated is None:
        del sys.modules["outdated"]
    else:
        sys.modules["outdated"] = outdated
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_325m_tgt import (
    BIN_CENTERS, NBINS, ExpectedRBFDistanceInput, TGTNet, assert_frozen,
    centers_to_distance, configure_precision, m1_logits, pair_index, sha256_file,
    stratified_quantiles, symmetric_distances, weight_hash,
)
from molgap.gptrans_execution_backend import prepare_layout
from molgap.pcqm_topology import load_packed_topology_shard
from molgap.training_reproducibility import atomic_json, atomic_torch_save

FORMAT = "molgap-tgt-tail-holdout-eval-v1"
TAIL_START, TAIL_END = 3_250_000, 3_378_606
MINUS_TAIL_STATS = (5.69484785548952, 1.1609073178422544)
ARM_K = {"stage3_m3": (1, 8, 32), "stage3_c1": (1, 8)}


def load_models(args, device):
    digests = {"m1": sha256_file(args.m1), args.arm: sha256_file(args.checkpoint)}
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["stage"] != args.arm or saved["weights"] != "ema":
        raise ValueError("Expected a final EMA checkpoint for the selected arm")
    norm = tuple(float(value) for value in saved["norm"])
    if len(norm) != 2 or not all(abs(a - b) <= 1e-6 for a, b in zip(norm, MINUS_TAIL_STATS)):
        raise ValueError(f"Checkpoint normalization differs from MINUS_TAIL_STATS: {norm}")
    identity = saved["identity"]
    train_rows = identity["config"]["rows"]
    if train_rows != TAIL_START and args.rehearsal_slice is None:
        raise ValueError("Tail scoring requires the 3.25M train-prefix checkpoint")
    if digests["m1"] != identity["m1_checkpoint_sha256"]:
        raise ValueError("M1 checkpoint SHA-256 differs from the Stage 3 training identity")
    m1 = TGTNet("m1").float().requires_grad_(False)
    m1.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=True)["model"], strict=True)
    model = TGTNet("m2").float().requires_grad_(False)
    if args.arm == "stage3_c1":
        model.dist_in = ExpectedRBFDistanceInput.from_pretrained(model.dist_in).requires_grad_(False)
    model.load_state_dict(saved["model"], strict=True)
    return m1.to(device), model.to(device).eval(), norm, digests, train_rows


def load_rows(data_root, rehearsal_slice):
    if rehearsal_slice is None:
        shard_numbers, start, stop = (65, 66, 67), TAIL_START, TAIL_END
    else:
        shard_numbers, start, stop = (0,), 0, rehearsal_slice
    paths = [data_root / "store" / "topology" / "train" / f"train_shard_{k:04d}.pt" for k in shard_numbers]
    shards = [load_packed_topology_shard(path) for path in paths]
    limits = [len(shard) for shard in shards] if rehearsal_slice is None else [rehearsal_slice]
    source_idx = torch.cat([shard._data.source_idx.reshape(-1)[:n] for shard, n in zip(shards, limits)])
    if source_idx.dtype != torch.long or not torch.equal(source_idx, torch.arange(start, stop)):
        raise ValueError(f"Topology source_idx must cover [{start}, {stop}) in order")
    truth = torch.cat([shard._data.y.reshape(-1)[:n].double() for shard, n in zip(shards, limits)])
    if truth.shape != source_idx.shape or not torch.isfinite(truth).all():
        raise ValueError("Topology shards must supply one finite label per source_idx")
    return list(zip(shards, limits)), paths, source_idx, truth


def pure2d_batch(graphs, device):
    # Only the three topology tensors cross the model boundary.
    topology = Batch.from_data_list([
        Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr) for graph in graphs
    ])
    topology = prepare_layout(topology).to(device)
    # Match Packed325MStore's model input. PyG Data exposes a pos property even without coordinates.
    batch = SimpleNamespace(num_graphs=len(graphs), **topology.to_dict())
    assert not hasattr(batch, "pos")
    return batch


@torch.inference_mode()
def predict(m1, model, arm, shards, norm, k, batch_size, device, seed):
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    torch.manual_seed(seed)  # M1 dropout uses PyTorch's global RNG.
    generator = torch.Generator(device=device).manual_seed(seed)
    c1 = arm == "stage3_c1"
    m1.train(k > 1)
    model.eval()
    mean, std = norm
    centers = BIN_CENTERS.to(device)
    pred = []
    spread_sum = torch.zeros((), dtype=torch.float64, device=device)
    spread_pairs = 0
    forward_seconds = 0.0
    with torch.autocast(device.type, enabled=False):
        for shard, n in shards:
            for start in range(0, n, batch_size):
                batch = pure2d_batch([shard.get(i) for i in range(start, min(start + batch_size, n))], device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                before = time.perf_counter()
                mask = batch.execution_layout["mask"]
                indices = pair_index(batch, only_valid=False)
                pair_count = len(indices[0])
                quantiles = stratified_quantiles(pair_count, k, generator) if not c1 and k > 1 else None
                votes, samples = [], []
                for draw in range(k):
                    probs = m1_logits(m1, batch, indices).softmax(-1)
                    if c1:
                        delta = model.dist_in(probs, mask, indices)
                    else:
                        if quantiles is None:
                            # centers_to_distance takes indices. Weight its bin centers by P(bin).
                            distance = probs @ centers
                        else:
                            cdf = probs.cumsum(-1)
                            cdf[:, -1] = 1.0
                            bins = torch.searchsorted(cdf, quantiles[:, draw:draw + 1].contiguous(), right=True)
                            distance = centers_to_distance(bins.squeeze(-1).clamp_max(NBINS - 1))
                            if k == 8 and pair_count:
                                samples.append(distance)
                        delta = model.dist_in(symmetric_distances(distance, mask, indices), mask)
                    gap, _ = model(batch, delta=delta)
                    assert probs.dtype == gap.dtype == torch.float32
                    votes.append(gap * std + mean)
                batch_pred = torch.stack(votes).double().mean(0)
                if samples:
                    spread_sum += torch.stack(samples).std(dim=0).sum(dtype=torch.float64)
                    spread_pairs += pair_count
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                forward_seconds += time.perf_counter() - before
                pred.append(batch_pred.cpu())
    pred = torch.cat(pred)
    return pred, forward_seconds * 1000 / len(pred), float(spread_sum) / spread_pairs if spread_pairs else None


def mae(evaluator, pred, truth):
    if pred.shape != truth.shape or not torch.isfinite(pred).all():
        raise ValueError("Expected one finite prediction per target")
    observed = evaluator.eval({"y_pred": pred, "y_true": truth})["mae"]
    exact = np.abs(pred.numpy() - truth.numpy()).mean(dtype=np.float64)
    if not math.isclose(observed, exact, rel_tol=1e-13, abs_tol=1e-15):
        raise ArithmeticError(f"OGB MAE differs from float64 mean absolute error: {observed} vs {exact}")
    return {"mae_ev": observed, "mae_meV": observed * 1000, "mae_float64_ev": float(exact)}


def baseline_predictions(path, source_idx, truth):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    pred, target = (saved[key].reshape(-1).double() for key in ("pred_ev", "truth_ev"))
    if pred.shape != truth.shape or not torch.isfinite(pred).all():
        raise ValueError(f"Invalid baseline predictions: {path}")
    # The canonical K1/GPTrans evaluator saves truth in source order but omits source_idx.
    alignment = "ordered_truth"
    if "source_idx" in saved:
        if not torch.equal(saved["source_idx"].reshape(-1), source_idx):
            raise ValueError(f"Baseline source_idx differs: {path}")
        alignment = "source_idx_and_truth"
    if target.shape != truth.shape or not torch.allclose(target, truth, rtol=0, atol=1e-6):
        raise ValueError(f"Baseline truth differs: {path}")
    return pred, {"path": str(path), "sha256": sha256_file(path), "alignment": alignment}


def blend_metrics(evaluator, pred, baseline, truth, draws, seed):
    ensemble = (pred + baseline) * 0.5
    base_mae = mae(evaluator, baseline, truth)["mae_meV"]
    result = mae(evaluator, ensemble, truth)
    candidate_residual, baseline_residual = (pred - truth).numpy(), (baseline - truth).numpy()
    r = None
    if np.ptp(candidate_residual) > 0 and np.ptp(baseline_residual) > 0:
        r = float(np.corrcoef(candidate_residual, baseline_residual)[0, 1])
    diff = ((ensemble - truth).abs() - (baseline - truth).abs()).numpy() * 1000
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for start in range(0, draws, 16):
        stop = min(start + 16, draws)
        samples = rng.integers(0, len(diff), size=(stop - start, len(diff)), dtype=np.int32)
        means[start:stop] = diff[samples].mean(axis=1)
    return dict(result, weights=[0.5, 0.5], baseline_mae_meV=base_mae, residual_pearson_r=r,
                delta_mae_meV=float(diff.mean()), paired_bootstrap_ci95_meV=np.percentile(means, [2.5, 97.5]).tolist(),
                bootstrap_draws=draws, bootstrap_seed=seed)


def chemistry_slices(raw_dir, source_idx, truth, baselines):
    from rdkit import Chem

    patterns = {
        "cooh": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
        "tertiary_amine": Chem.MolFromSmarts("[NX3;H0;!$(N-C=[O,S,N]);!$(N-a);!$(N-[S,P]=O)]([#6])([#6])[#6]"),
    }
    masks = {key: torch.zeros(len(truth), dtype=torch.bool) for key in (*patterns, "non_aromatic", "ring_ge7")}
    first, last = int(source_idx[0]), int(source_idx[-1])
    raw_csv = raw_dir / "pcqm4m-v2" / "raw" / "data.csv.gz"
    invalid = 0
    with gzip.open(raw_csv, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows) != ["idx", "smiles", "homolumogap"]:
            raise ValueError(f"Unexpected PCQM CSV header: {raw_csv}")
        seen = 0
        for source, smiles, label in rows:
            source = int(source)
            if source < first:
                continue
            i = source - first
            if i != seen or source > last or not math.isclose(float(label), float(truth[i]), rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Raw CSV rows or targets differ at source_idx {source}")
            seen += 1
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                invalid += 1
            else:
                for name, pattern in patterns.items():
                    masks[name][i] = mol.HasSubstructMatch(pattern)
                masks["non_aromatic"][i] = not any(atom.GetIsAromatic() for atom in mol.GetAtoms())
                masks["ring_ge7"][i] = any(len(ring) >= 7 for ring in mol.GetRingInfo().AtomRings())
            if source == last:
                break
        if seen != len(truth):
            raise ValueError(f"Raw CSV ends before source_idx {last}")
    if baselines:
        reference, (baseline, _) = next(iter(baselines.items()))
        hardness = (baseline - truth).abs()
        hard10_basis = {"baseline_absolute_error": reference}
    else:
        hardness = (truth - truth.quantile(0.5)).abs()
        hard10_basis = {"absolute_truth_deviation_from_median": True}
    masks["hard10"] = hardness >= hardness.quantile(0.9)
    return masks, {"raw_csv": str(raw_csv), "hard10_basis": hard10_basis, "invalid_smiles": invalid}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARM_K, required=True)
    for name in ("m1", "checkpoint", "data-root", "out", "save-predictions"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Parent of pcqm4m-v2/raw/data.csv.gz")
    parser.add_argument("--blend-with", action="append", default=[], metavar="NAME=PATH.pt",
                        help="Frozen baseline for equal-weight blending. The first defines hard10.")
    parser.add_argument("--k-list", default="1,8")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--rehearsal-slice", type=int, metavar="N", help="Score 1..512 prefix rows in a rehearsal report")
    args = parser.parse_args(argv)
    allowed = tuple(map(str, ARM_K[args.arm]))
    tokens = [token.strip() for token in args.k_list.split(",")]
    if len(tokens) != len(set(tokens)) or any(token not in allowed for token in tokens):
        parser.error(f"--k-list must use distinct K values from {allowed}")
    ks = [int(token) for token in tokens]
    rehearsal = args.rehearsal_slice is not None
    if rehearsal and not 1 <= args.rehearsal_slice <= 512:
        parser.error("--rehearsal-slice must be in 1..512")
    if min(args.batch_size, args.bootstrap_draws) < 1 or not 0 <= args.seed < 2**63:
        parser.error("Expected positive batch size and bootstrap draws, and a seed in [0, 2**63)")
    baseline_paths = {}
    for spec in args.blend_with:
        name, _, path = spec.partition("=")
        if not name or not path or name in baseline_paths:
            parser.error("--blend-with requires a unique NAME=PATH.pt")
        baseline_paths[name] = Path(path)

    role = "train_prefix_rehearsal" if rehearsal else "tail_holdout_v1"
    prediction_paths = {k: args.save_predictions / f"{args.arm}_{role}_k{k}.pt" for k in ks}
    outputs = (args.out, *prediction_paths.values())
    if len({path.resolve() for path in outputs}) != len(outputs) or any(path.exists() for path in outputs):
        parser.error("Report and prediction paths must be distinct and unused")
    device = torch.device(args.device)
    configure_precision(False)
    torch.use_deterministic_algorithms(True)
    m1, model, norm, digests, train_rows = load_models(args, device)
    m1_before = weight_hash(m1)
    shards, paths, source, truth = load_rows(args.data_root, args.rehearsal_slice)
    baselines = {name: baseline_predictions(path, source, truth) for name, path in baseline_paths.items()}
    masks, chemistry = chemistry_slices(args.raw_dir, source, truth, baselines) if args.raw_dir else ({}, None)
    evaluator = PCQM4Mv2Evaluator()
    results, predictions = {}, {}
    methods = {
        "stage3_m3": ("expected_distance", "m1_dropout_lhs"),
        "stage3_c1": ("expected_rbf", "m1_dropout_expected_rbf"),
    }
    for k in ks:
        pred, latency, spread = predict(m1, model, args.arm, shards, norm, k, args.batch_size, device, args.seed)
        predictions[k] = pred
        metrics = results[f"k{k}"] = dict(
            mae(evaluator, pred, truth), method=methods[args.arm][k > 1],
            latency_ms_per_mol=latency, predictions=str(prediction_paths[k]),
        )
        if k == 8 and args.arm == "stage3_m3":
            metrics["k8_distance_spread_A"] = spread
        if masks:
            metrics["slices"] = {}
            for name, mask in masks.items():
                count = int(mask.sum())
                sliced_mae = mae(evaluator, pred[mask], truth[mask]) if count else {"mae_ev": None, "mae_meV": None}
                metrics["slices"][name] = dict(sliced_mae, rows=count)
        if baselines:
            metrics["blends"] = {
                name: blend_metrics(evaluator, pred, baseline, truth, args.bootstrap_draws, args.seed)
                for name, (baseline, _) in baselines.items()
            }
    m1_unchanged = assert_frozen(m1, m1_before)
    m1_after = weight_hash(m1)
    if sha256_file(args.m1) != digests["m1"] or sha256_file(args.checkpoint) != digests[args.arm]:
        raise ValueError("Checkpoint file changed during evaluation")
    source_hash = hashlib.sha256(json.dumps(source.tolist()).encode()).hexdigest()
    report = dict(
        format=f"{FORMAT}-rehearsal" if rehearsal else FORMAT, role=role, arm=args.arm,
        rows=[int(source[0]), int(source[-1]) + 1], row_count=len(source),
        tail_source_idx_sha256=None if rehearsal else source_hash, source_idx_sha256=source_hash,
        topology_shards=[str(path) for path in paths],
        protected_roles_read=dict(official_validation=False, test_dev=False, test_challenge=False),
        checkpoint_sha256=digests, checkpoint_paths={"m1": str(args.m1), args.arm: str(args.checkpoint)},
        m1_weight_sha256=m1_before, m1_weight_sha256_after=m1_after,
        m1_unchanged=m1_unchanged, train_rows=train_rows, norm=norm, tf32=False, autocast=False,
        pure_2d=True, pos_stripped=True, seed=args.seed, k_list=ks, primary_k=8 if 8 in ks else None,
        batch_size=args.batch_size, latency_scope="pair indexing, inference and draw aggregation",
        environment=dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                         device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None),
        script_sha256=sha256_file(__file__), chemistry=chemistry,
        baselines={name: audit for name, (_, audit) in baselines.items()}, results=results,
    )
    for k, pred in predictions.items():
        atomic_torch_save(prediction_paths[k], dict(pred_ev=pred, truth_ev=truth, source_idx=source))
    atomic_json(args.out, report)
    print(json.dumps({"role": role, "row_count": len(source), "out": str(args.out), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
