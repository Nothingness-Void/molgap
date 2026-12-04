"""One offline tail evaluation of the fixed pass-60 SSWL-x primary EMA.

The reference manifest maps gpt_t_s42, gpt_t_s43, gpt_t_s44, gpt_t_s45,
demol_s42 and s1_p1_s42 to {path, sha256} for the six canonical prediction
files. Paths are relative to the manifest or absolute. Files carry pred_ev and
truth_ev in canonical tail row order, as written by the shared evaluator.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from models import SSWL
from train_ims import MODEL_FORMAT, publish, read_tensors, shortest_paths

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "platforms" / "local"))
from pcqm_tail_holdout_eval import ROLE, SHARD_ROWS, TAIL_END, TAIL_START
from pcqm_official_valid_eval import sha256

REFERENCE_NAMES = ("gpt_t_s42", "gpt_t_s43", "gpt_t_s44", "gpt_t_s45", "demol_s42", "s1_p1_s42")


def load_references(manifest):
    entries = json.loads(manifest.read_bytes())
    if set(entries) != set(REFERENCE_NAMES):
        raise ValueError("The reference manifest must pin all six preregistered incumbent members")
    refs, truth = {}, None
    for name in REFERENCE_NAMES:
        entry = entries[name]
        path = manifest.parent / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Reference prediction SHA-256 differs for {name}")
        state = read_tensors(path)
        prediction, target = [state[k].reshape(-1).double().numpy() for k in ("pred_ev", "truth_ev")]
        if (prediction.shape != (TAIL_END - TAIL_START,) or target.shape != prediction.shape
                or not np.isfinite(prediction).all() or not np.isfinite(target).all()):
            raise ValueError(f"Invalid reference vectors for {name}")
        if truth is not None and not np.array_equal(truth, target):
            raise ValueError(f"Reference labels differ for {name}")
        if "source_idx" in state and not np.array_equal(state["source_idx"].reshape(-1), np.arange(TAIL_START, TAIL_END)):
            raise ValueError(f"Reference rows differ for {name}")
        refs[name], truth = prediction, target
    return refs, truth


@torch.inference_mode()
def predict_tail(model, root, device, batch_size, config):
    from molgap.pcqm_topology import load_packed_topology_shard

    manifest = json.loads((root / "manifest.json").read_bytes())
    records = {row["file"]: row for row in manifest["assets"]["topology"]}
    output = np.empty(TAIL_END - TAIL_START, dtype=np.float64)
    truth = np.empty_like(output)
    for shard in range(TAIL_START // SHARD_ROWS, (TAIL_END - 1) // SHARD_ROWS + 1):
        relative = f"store/topology/train/train_shard_{shard:04d}.pt"
        start, stop = shard * SHARD_ROWS, min((shard + 1) * SHARD_ROWS, TAIL_END)
        record = records[relative]
        path = root / relative
        if (record["source_idx_min"], record["source_idx_max"], record["rows"]) != (
            start, stop - 1, stop - start
        ) or sha256(path) != record["sha256"]:
            raise ValueError(f"Tail shard manifest mismatch for {relative}")
        dataset = load_packed_topology_shard(path)
        graph, slices = dataset._data, dataset.slices
        if not torch.equal(graph.source_idx.reshape(-1), torch.arange(start, stop)):
            raise ValueError(f"Tail shard source indices differ for {relative}")
        x, edge_index, edge_attr = graph.x.numpy(), graph.edge_index.numpy(), graph.edge_attr.numpy()
        nodes, edges = slices["x"].numpy(), slices["edge_index"].numpy()
        sizes = np.diff(nodes)
        widths = (sizes + 3) // 4 * 4
        slot = start - TAIL_START
        truth[slot:slot + len(sizes)] = graph.y.reshape(-1).numpy()
        for width in np.unique(widths):
            bucket = np.flatnonzero(widths == width)
            for offset in range(0, len(bucket), batch_size):
                ids = bucket[offset:offset + batch_size]
                valid = np.arange(width)[None, :] < sizes[ids, None]
                owner, node = np.nonzero(valid)
                atom = np.zeros((*valid.shape, 9), dtype=np.uint8)
                atom[owner, node] = x[nodes[ids[owner]] + node]
                counts = edges[ids + 1] - edges[ids]
                owner = np.repeat(np.arange(len(ids)), counts)
                rel = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
                rows = edges[ids[owner]] + rel
                u, v = edge_index[:, rows]
                bond = np.zeros((len(ids), width, width), dtype=np.uint8)
                bond[owner, u, v] = 1 + edge_attr[rows] @ np.array([12, 2, 1])
                bond = torch.as_tensor(bond, device=device)
                pred = model(torch.as_tensor(atom, device=device), bond, shortest_paths(bond),
                             torch.as_tensor(valid, device=device))
                output[slot + ids] = pred.double().cpu().numpy() * config["target_std_eV"] + config["target_mean_eV"]
    if not np.isfinite(output).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite SSWL prediction or tail target")
    return output, truth


def verdict(pred, truth, refs):
    gpt, demol = refs["gpt_t_s42"], refs["demol_s42"]
    six_total = np.sum([refs[name] for name in REFERENCE_NAMES], axis=0)
    six, seven = np.abs(six_total / 6 - truth), np.abs((six_total + pred) / 7 - truth)
    two, three = np.abs((gpt + demol) / 2 - truth), np.abs((gpt + demol + pred) / 3 - truth)
    if abs(six.mean() * 1000 - 82.746) > 0.0005 or abs(two.mean() * 1000 - 83.932) > 0.0005:
        raise ValueError("Pinned ensemble baseline does not reproduce both preregistered MAEs")
    deltas = np.stack((seven - six, three - two), axis=1) * 1000
    rng = np.random.default_rng(42)
    draws = np.empty((2000, 2))
    for draw in draws:
        draw[:] = deltas[rng.integers(0, len(truth), len(truth))].mean(axis=0)
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    single = np.abs(pred - truth).mean() * 1000
    primary_delta, secondary_delta = deltas.mean(axis=0)
    keep = primary_delta <= -0.50 and ci[1, 0] < 0 and single <= 88.50
    return {
        "decision": "KEEP" if keep else "STOP / NULL",
        "standalone_mae_meV": single, "six_member_mae_meV": six.mean() * 1000,
        "seven_member_mae_meV": seven.mean() * 1000, "seven_minus_six_meV": primary_delta,
        "seven_minus_six_ci95_meV": ci[:, 0].tolist(), "two_family_mae_meV": two.mean() * 1000,
        "three_family_mae_meV": three.mean() * 1000, "three_minus_two_meV": secondary_delta,
        "three_minus_two_ci95_meV": ci[:, 1].tolist(),
        "signed_residual_pearson": {"gpt_t_s42": np.corrcoef(pred - truth, gpt - truth)[0, 1],
                                    "demol_s42": np.corrcoef(pred - truth, demol - truth)[0, 1]},
        "bootstrap": {"resamples": 2000, "seed": 42, "method": "paired row percentile"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True, help="SHA-pinned six-member reference manifest")
    parser.add_argument("--data-root", type=Path, required=True, help="Full local topology root with manifest.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="New outcome directory for this once-only score")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.out_dir.exists() or args.batch_size < 1:
        parser.error("Use a new outcome directory and a positive batch size")
    config_path = Path(__file__).with_name("train_config.json")
    config = json.loads(config_path.read_bytes())
    selected = read_tensors(args.checkpoint)
    expected = {
        "format": MODEL_FORMAT, "mode": "sswl_x", "completed_passes": 60, "optimizer_steps": 380820,
        "train_rows": TAIL_START, "ema_decay": 0.996006, "config_sha256": sha256(config_path),
        "target_mean_eV": config["target_mean_eV"], "target_std_eV": config["target_std_eV"],
        "cache_sha256": config["cache_shards_sha256"],
    }
    if any(selected.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the full-scale pass-60 primary EMA under the frozen contract")
    from molgap.v4_runtime import state_dict_sha256

    completion = json.loads(args.checkpoint.with_name("completion_manifest.json").read_bytes())
    if (completion["status"] != "COMPLETE" or completion["source_commit"] != selected["source_commit"]
            or completion["state_dict_sha256"]["selected_model.pt"] != state_dict_sha256(selected["model"])):
        raise ValueError("Checkpoint does not match the completed training manifest")
    refs, reference_truth = load_references(args.references)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = SSWL("dual", "x").eval()
    model.load_state_dict(selected["model"], strict=True)
    model.to(device)
    args.out_dir.mkdir()
    pred, truth = predict_tail(model, args.data_root, device, args.batch_size, config)
    if not np.array_equal(truth, reference_truth):
        raise ValueError("Tail row targets differ from the pinned baseline")
    publish(args.out_dir / "predictions.pt", {
        "pred_ev": torch.from_numpy(pred), "truth_ev": torch.from_numpy(truth),
        "source_idx": torch.arange(TAIL_START, TAIL_END),
    }, tensors=True)
    result = verdict(pred, truth, refs)
    publish(args.out_dir / "tail_eval.json", {
        "role": ROLE, "row_range": [TAIL_START, TAIL_END], "checkpoint_sha256": sha256(args.checkpoint),
        "reference_manifest_sha256": sha256(args.references), "topology_manifest_sha256": sha256(args.data_root / "manifest.json"),
        "predictions_sha256": sha256(args.out_dir / "predictions.pt"), "torch": str(torch.__version__),
        "device": str(device), **result,
    })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
