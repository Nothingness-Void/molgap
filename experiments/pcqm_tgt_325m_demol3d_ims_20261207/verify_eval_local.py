"""Rehearse the DeMol3D tail evaluator using only the first training shard."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

import eval_tail_holdout_demol3d as evaluator

DATA_ROOT = Path("D:/molgap-data/pcqm_minus_tail_stage/ogb-train-full")
M1 = Path("D:/molgap-artifacts/tgt-m1-full-hreg-ims-20261205/retrieved/final_ema.pt")
SEED = 5060
BATCH_SIZE = 16


def run_case(args, work, checkpoint, source, truth, baseline, ks, name):
    out = work / name / "rehearsal.json"
    allowed = args.data_root / "store/topology/train/train_shard_0000.pt"
    modes = Counter()
    real_load = evaluator.load_packed_topology_shard
    real_m1 = evaluator.TGTNet.forward
    real_demol3d = evaluator.DeMol3D.forward

    def load_prefix(path):
        assert path == allowed and path.resolve().name == "train_shard_0000.pt"
        return real_load(path)

    def check_batch(batch):
        assert not hasattr(batch, "pos") and not hasattr(batch, "dft_coordinates")
        assert batch.x.device.type == torch.device(args.device).type
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert torch.are_deterministic_algorithms_enabled() and torch.is_inference_mode_enabled()
        assert not torch.is_autocast_enabled(batch.x.device.type)

    def m1_forward(model, batch):
        check_batch(batch)
        modes["m1", model.training] += 1
        return real_m1(model, batch)

    def demol3d_forward(model, batch, distance):
        check_batch(batch)
        assert model.use_through_space and not model.training
        assert distance.dtype == torch.float32 and torch.equal(distance, distance.transpose(-1, -2))
        assert all(hasattr(batch, field) for field in evaluator.EXTRA_BATCH_FIELDS)
        modes["demol3d", model.training] += 1
        return real_demol3d(model, batch, distance)

    argv = [
        "--arm", evaluator.ARM, "--m1", str(args.m1), "--checkpoint", str(checkpoint),
        "--data-root", str(args.data_root), "--out", str(out), "--save-predictions", str(out.parent),
        "--cells-cache", str(work / "cells"), "--device", args.device,
        "--rehearsal-slice", str(len(source)), "--k-list", ",".join(map(str, ks)),
        "--batch-size", str(BATCH_SIZE), "--seed", str(SEED), "--bootstrap-draws", "256",
        "--blend-with", f"fixture={work / 'baseline.pt'}",
    ]
    if args.raw_dir:
        argv.extend(("--raw-dir", str(args.raw_dir)))

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with (
        patch.object(evaluator, "load_packed_topology_shard", side_effect=load_prefix) as opened,
        patch.object(evaluator, "build_shard", side_effect=AssertionError("Full-shard extraction in rehearsal")),
        patch.object(evaluator, "extract_cellular_complex", wraps=evaluator.extract_cellular_complex) as extract,
        patch.object(evaluator.TGTNet, "forward", m1_forward),
        patch.object(evaluator.DeMol3D, "forward", demol3d_forward),
        redirect_stdout(io.StringIO()),
    ):
        exit_code = evaluator.main(argv)
    assert exit_code == 0
    opened.assert_called_once_with(allowed)
    assert extract.call_count == (len(source) if name == "first" else 0)
    batches = math.ceil(len(source) / BATCH_SIZE)
    expected_modes = Counter({("m1", True): sum(k for k in ks if k > 1) * batches,
                              ("demol3d", False): sum(ks) * batches})
    if 1 in ks:
        expected_modes["m1", False] = batches
    assert modes == expected_modes

    report = json.loads(out.read_bytes())
    assert report["format"] == evaluator.FORMAT + "-rehearsal"
    assert report["role"] == "train_prefix_rehearsal" and report["rows"] == [0, len(source)]
    assert report["k_list"] == list(ks) and report["tail_source_idx_sha256"] is None
    assert report["topology_shards"] == [str(allowed)]
    assert report["tf32"] is False and report["autocast"] is False
    assert report["m1_unchanged"] is True and report["pos_stripped"] is True and report["pure_2d"] is True
    assert report["m1_weight_sha256"] == report["m1_weight_sha256_after"]
    assert report["baselines"]["fixture"]["alignment"] == "source_idx_and_truth"

    predictions = {}
    for k in ks:
        metrics = report["results"][f"k{k}"]
        saved = torch.load(metrics["predictions"], weights_only=True, map_location="cpu")
        assert set(saved) == {"pred_ev", "truth_ev", "source_idx"}
        assert saved["source_idx"].dtype == torch.long and torch.equal(saved["source_idx"], source)
        assert saved["truth_ev"].dtype == torch.float64 and torch.equal(saved["truth_ev"], truth)
        pred = predictions[k] = saved["pred_ev"]
        assert pred.dtype == torch.float64 and pred.shape == truth.shape and torch.isfinite(pred).all()
        assert math.isclose(metrics["mae_ev"], float((pred - truth).abs().mean()), abs_tol=1e-14)
        assert metrics["latency_ms_per_mol"] > 0
        assert metrics["method"] == ("expected_distance" if k == 1 else "m1_dropout_lhs")
        blend = metrics["blends"]["fixture"]
        expected = float(((pred + baseline) * 0.5 - truth).abs().mean()) * 1000
        assert blend["weights"] == [0.5, 0.5] and math.isclose(blend["mae_meV"], expected, abs_tol=1e-10)
        if args.raw_dir:
            assert set(metrics["slices"]) == {"cooh", "tertiary_amine", "non_aromatic", "ring_ge7", "hard10"}
            assert metrics["slices"]["hard10"]["rows"] == math.ceil(len(source) * 0.1)
    return report, predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--m1", type=Path, default=M1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--rehearsal-slice", type=int, choices=(128, 256), default=128)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    shard_path = args.data_root / "store/topology/train/train_shard_0000.pt"
    assert shard_path.resolve().name == "train_shard_0000.pt"
    shard = evaluator.load_packed_topology_shard(shard_path)
    source = torch.arange(args.rehearsal_slice)
    truth = shard._data.y.reshape(-1)[:len(source)].double()
    assert torch.equal(shard._data.source_idx.reshape(-1)[:len(source)], source)
    del shard
    baseline = truth + torch.linspace(-0.25, 0.5, len(source), dtype=torch.float64)
    baseline[-math.ceil(len(source) * 0.1):] += 0.5

    with TemporaryDirectory(prefix="molgap-demol3d-tail-rehearsal-") as directory:
        work = Path(directory)
        checkpoint = work / "dummy_stage3_ema.pt"
        torch.manual_seed(SEED)
        model = evaluator.DeMol3D(use_through_space=True)
        with torch.no_grad():
            # Give sampled distances a nonzero effect on predictions at initialization.
            model.initial_bond_length.weight.normal_(std=0.1)
            for block in model.blocks:
                block.spatial_out.weight.normal_(std=0.01)
        norm = list(evaluator.MINUS_TAIL_STATS)
        identity = dict(stage="stage3", arm=evaluator.ARM, rehearsal=True, config=dict(rows=len(source), norm=norm),
                        m1_checkpoint_sha256=evaluator.sha256_file(args.m1))
        torch.save(dict(model=model.state_dict(), stage="stage3", arm=evaluator.ARM, weights="ema",
                        norm=norm, passes=0, identity=identity), checkpoint)
        torch.save(dict(pred_ev=baseline, truth_ev=truth, source_idx=source), work / "baseline.pt")
        first, preds = run_case(args, work, checkpoint, source, truth, baseline, (1, 8), "first")
        repeat, repeated_preds = run_case(args, work, checkpoint, source, truth, baseline, (8,), "repeat")
        max_abs_diff = float((preds[8] - repeated_preds[8]).abs().max())
        spread = first["results"]["k8"]["k8_distance_spread_A"]
        assert max_abs_diff == 0.0 and spread > 0 and spread == repeat["results"]["k8"]["k8_distance_spread_A"]
        print(json.dumps(dict(
            status="PASS", rows=len(source), device=first["environment"]["device"],
            tf32=False, m1_unchanged=True, pos_stripped=True, lhs_k8_max_abs_diff_ev=max_abs_diff,
            k8_distance_spread_A=spread, cell_cache_reused=True, blend_verified=True,
        ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
