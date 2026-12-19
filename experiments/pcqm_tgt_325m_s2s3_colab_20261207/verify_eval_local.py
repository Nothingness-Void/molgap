"""Rehearse both tail-evaluator arms on 256 synthetic train-prefix graphs."""

from collections import Counter
from contextlib import redirect_stdout
import csv
import gzip
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tail_holdout_tgt import ExpectedRBFDistanceInput, MINUS_TAIL_STATS, TGTNet, main as evaluate, sha256_file

import torch
from ogb.utils import smiles2graph
from torch_geometric.data import Data, InMemoryDataset

ROWS = 256
BATCH_SIZE = 17  # The last batch is one single-atom graph with no off-diagonal pairs.
SEED = 5060
SMILES = ("C", "CN(C)C", "CC(=O)O", "C1CCCCCC1", "c1ccccc1")


def write_fixture(root):
    graphs = []
    truth = 3.0 + torch.arange(ROWS, dtype=torch.float32) / 128
    source = torch.arange(ROWS)
    templates = {smiles: smiles2graph(smiles) for smiles in SMILES}
    raw = root / "pcqm4m-v2" / "raw" / "data.csv.gz"
    raw.parent.mkdir(parents=True)
    with gzip.open(raw, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["idx", "smiles", "homolumogap"])
        for i in range(ROWS):
            smiles = SMILES[i % len(SMILES)]
            graph = templates[smiles]
            pos = torch.full((graph["num_nodes"], 3), float("nan"))
            graphs.append(Data(
                x=torch.from_numpy(graph["node_feat"]), edge_index=torch.from_numpy(graph["edge_index"]),
                edge_attr=torch.from_numpy(graph["edge_feat"]), pos=pos, dft_coordinates=pos.clone(),
                y=truth[i:i + 1], source_idx=source[i:i + 1],
            ))
            writer.writerow([i, smiles, float(truth[i])])

    shard = root / "store" / "topology" / "train" / "train_shard_0000.pt"
    shard.parent.mkdir(parents=True)
    torch.save(InMemoryDataset.collate(graphs), shard)
    baseline = truth + torch.linspace(-0.25, 0.5, ROWS)
    torch.save(dict(pred_ev=baseline, truth_ev=truth, source_idx=source), root / "baseline.pt")
    torch.save(dict(pred_ev=baseline, truth_ev=truth), root / "legacy.pt")

    torch.manual_seed(SEED)
    m1 = root / "m1.pt"
    torch.save({"model": TGTNet("m1").state_dict()}, m1)
    parent = TGTNet("m2")
    # Give the distance adapter a nonzero effect so different samples can change predictions.
    with torch.no_grad():
        parent.dist_in.mlp[2].weight.normal_(std=0.1)
    for arm in ("stage3_m3", "stage3_c1"):
        if arm == "stage3_c1":
            parent.dist_in = ExpectedRBFDistanceInput.from_pretrained(parent.dist_in)
        torch.save(dict(model=parent.state_dict(), norm=list(MINUS_TAIL_STATS), stage=arm, weights="ema",
                        identity=dict(config=dict(rows=ROWS), m1_checkpoint_sha256=sha256_file(m1))),
                   root / f"{arm}.pt")
    return source, truth.double(), baseline.double()


def run_case(root, name, arm, ks, source, truth, baseline):
    out = root / name / "rehearsal.json"
    real_forward = TGTNet.forward
    modes = Counter()

    def forward(model, batch, delta=None):
        assert not hasattr(batch, "pos") and not hasattr(batch, "dft_coordinates")
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        assert batch.x.is_cuda and not torch.is_grad_enabled()
        modes[model.role, model.training] += 1
        return real_forward(model, batch, delta=delta)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with patch.object(TGTNet, "forward", forward), redirect_stdout(io.StringIO()):
        exit_code = evaluate([
            "--arm", arm, "--k-list", ",".join(map(str, ks)),
            "--data-root", str(root), "--raw-dir", str(root),
            "--m1", str(root / "m1.pt"), "--checkpoint", str(root / f"{arm}.pt"),
            "--out", str(out), "--save-predictions", str(out.parent / "predictions"),
            "--rehearsal-slice", str(ROWS), "--batch-size", str(BATCH_SIZE),
            "--seed", str(SEED), "--bootstrap-draws", "256",
            "--blend-with", f"reference={root / 'baseline.pt'}",
            "--blend-with", f"legacy={root / 'legacy.pt'}",
        ])
    assert exit_code == 0
    batches = math.ceil(ROWS / BATCH_SIZE)
    assert modes == Counter({
        ("m1", False): (1 in ks) * batches, ("m1", True): sum(k for k in ks if k > 1) * batches,
        ("m2", False): sum(ks) * batches,
    })

    report = json.loads(out.read_bytes())
    assert report["role"] == "train_prefix_rehearsal" and report["format"].endswith("-rehearsal")
    assert report["rows"] == [0, ROWS] and report["tail_source_idx_sha256"] is None
    assert [Path(path).name for path in report["topology_shards"]] == ["train_shard_0000.pt"]
    assert report["tf32"] is False and report["m1_unchanged"] and report["pos_stripped"]
    assert report["m1_weight_sha256"] == report["m1_weight_sha256_after"]
    assert report["checkpoint_sha256"]["m1"] == sha256_file(root / "m1.pt")
    assert report["baselines"]["reference"]["alignment"] == "source_idx_and_truth"
    assert report["baselines"]["legacy"]["alignment"] == "ordered_truth"

    predictions = {}
    for k in ks:
        metrics = report["results"][f"k{k}"]
        saved = torch.load(metrics["predictions"], weights_only=True, map_location="cpu")
        assert set(saved) == {"pred_ev", "truth_ev", "source_idx"}
        assert saved["source_idx"].dtype == torch.long and torch.equal(saved["source_idx"], source)
        assert saved["truth_ev"].dtype == torch.float64 and torch.equal(saved["truth_ev"], truth)
        pred = saved["pred_ev"]
        assert pred.shape == truth.shape and pred.dtype == torch.float64 and torch.isfinite(pred).all()
        assert math.isclose(metrics["mae_ev"], float((pred - truth).abs().mean()), abs_tol=1e-14)
        assert metrics["latency_ms_per_mol"] > 0
        assert metrics["slices"]["hard10"]["rows"] == 26
        assert metrics["slices"]["tertiary_amine"]["rows"] == 51
        assert metrics["slices"]["non_aromatic"]["rows"] == 205
        assert metrics["slices"]["cooh"]["rows"] == metrics["slices"]["ring_ge7"]["rows"] == 51
        blend = metrics["blends"]["reference"]
        assert blend == metrics["blends"]["legacy"] and blend["weights"] == [0.5, 0.5]
        blend_mae = float(((pred + baseline) / 2 - truth).abs().mean() * 1000)
        assert math.isclose(blend["mae_meV"], blend_mae, abs_tol=1e-10)
        assert math.isclose(blend["delta_mae_meV"], blend_mae - blend["baseline_mae_meV"], abs_tol=1e-10)
        assert -1 <= blend["residual_pearson_r"] <= 1
        low, high = blend["paired_bootstrap_ci95_meV"]
        assert math.isfinite(low) and math.isfinite(high) and low <= high
        predictions[k] = pred
    return report, predictions


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the local RTX 5060 rehearsal")
    with TemporaryDirectory(prefix="molgap-tgt-tail-rehearsal-") as directory:
        root = Path(directory)
        fixture = write_fixture(root)
        m3, m3_preds = run_case(root, "m3", "stage3_m3", (1, 8, 32), *fixture)
        repeat, repeat_preds = run_case(root, "m3-repeat", "stage3_m3", (8,), *fixture)
        c1, _ = run_case(root, "c1", "stage3_c1", (1, 8), *fixture)
        spread = m3["results"]["k8"]["k8_distance_spread_A"]
        assert spread > 0 and spread == repeat["results"]["k8"]["k8_distance_spread_A"]
        assert torch.equal(m3_preds[8], repeat_preds[8])
        print(json.dumps(dict(
            status="PASS", gpu=torch.cuda.get_device_name(0), rows=ROWS, tf32=False, m1_unchanged=True,
            pos_stripped=True, lhs_k8_max_abs_difference_ev=0.0, k8_distance_spread_A=spread,
            stage3_m3_mae_meV={key: val["mae_meV"] for key, val in m3["results"].items()},
            stage3_c1_mae_meV={key: val["mae_meV"] for key, val in c1["results"].items()},
            prediction_files_verified=6, blend_alignments_verified=2, chemistry_slices_verified=5,
        ), indent=2))


if __name__ == "__main__":
    main()
