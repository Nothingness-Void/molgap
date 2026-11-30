"""Rehearse S1 with the first 128 authorized training rows and the official SDF."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch_geometric.data import Data

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.pcqm_gptrans_p1_full_20261201 import run
from platforms.local import pcqm_dft_geometry_sidecar as builder
from platforms.local.pcqm_tail_holdout_eval import gptrans_scorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("topology", "archive", "init"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = args.device
    run.SHARD_ROWS = builder.SHARD_ROWS = builder.CHUNK = 128
    with TemporaryDirectory() as folder:
        root = Path(folder)
        topology = root / "ogb-train-full"
        shard = topology / "store/topology/train/train_shard_0000.pt"
        shard.parent.mkdir(parents=True)
        source, slices = torch.load(args.topology, weights_only=False, mmap=True)
        counts = {field: int(slices[field][128]) for field in ("x", "edge_index")}
        data = Data(x=source.x[:counts["x"]].clone(),
                    edge_index=source.edge_index[:, :counts["edge_index"]].clone(),
                    edge_attr=source.edge_attr[:counts["edge_index"]].clone(),
                    source_idx=source.source_idx[:128].clone(), y=source.y[:128].clone())
        del source
        torch.save((data, {k: v[:129].clone() for k, v in slices.items()}), shard)
        record = {"role": "train", "file": shard.relative_to(topology).as_posix(),
                  "rows": 128, "source_idx_min": 0, "source_idx_max": 127,
                  "sha256": run.sha256_file(shard)}
        run.atomic_json(topology / "manifest.json", {"assets": {"topology": [record]}})
        sidecar = root / "sidecar"
        assert builder.main(["--archive", str(args.archive), "--expected-archive-sha256", run.SDF_SHA,
                             "--topology-root", str(topology), "--stop", "128",
                             "--workers", "1", "--output-dir", str(sidecar)]) == 0
        store = run.DFTStore(root, sidecar, device, 1)
        resumed = root / "resumed"
        def pause():
            return (resumed / "last_checkpoint.pt").is_file()
        assert not run.train(store, args.init, resumed, batch_size=32, passes=2, stop=pause)
        snap = torch.load(resumed / "last_checkpoint.pt", weights_only=True)
        assert snap["completed_passes"] == 1 and not (resumed / "selected_model.pt").exists()
        assert not list(resumed.glob("*.tmp"))
        assert any(not torch.equal(value, torch.zeros_like(value)) for key, value in snap["model"].items()
                   if key.endswith("dft_input.mlp.2.weight"))
        assert run.train(store, args.init, resumed, batch_size=32, passes=2)
        baseline = root / "uninterrupted"
        assert run.train(store, args.init, baseline, batch_size=32, passes=2)
        def selected(path):
            return torch.load(path / "selected_model.pt", weights_only=True, map_location="cpu")["model"]
        resumed_weights = selected(resumed)
        # CUDA scatter is nondeterministic in the reference fast mode.
        tolerance = 1e-5 if device == "cuda" else 0
        for key, value in selected(baseline).items():
            torch.testing.assert_close(resumed_weights[key], value, rtol=tolerance, atol=tolerance)
        load, predict, recipe = gptrans_scorer(resumed / "readout_recipe.json", args.init, "model")
        model = load(resumed / "selected_model.pt", device)
        source, slices = torch.load(shard, weights_only=False)
        n, e = int(slices["x"][1]), int(slices["edge_index"][1])
        graph = Data(x=source.x[:n], edge_index=source.edge_index[:, :e], edge_attr=source.edge_attr[:e])
        prediction = predict(model, [graph], recipe.target_mean_eV, recipe.target_std_eV, device)
        assert prediction.shape == (1,) and torch.isfinite(prediction).all()
        print(json.dumps({"device": device, "official_train_rows": 128, "finite_backward": True,
                          "pure_2d_scorer": True, "atomic_pause_resume": True}))


if __name__ == "__main__":
    main()
