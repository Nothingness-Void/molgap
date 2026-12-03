"""Verify the retained Kaggle v2 run against the pinned development shard."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from molgap.v4_runtime import read_frozen_state_artifact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import PACKED_GLOBALS


ARMS = ("B0_backbone", "F_endpoint_sq", "S_cross_perm", "J_endpoint_prod")
CHAINS = [["F_endpoint_sq", "S_cross_perm"], ["B0_backbone", "J_endpoint_prod"]]
PAIRS = ((3, 1), (3, 2), (3, 0), (2, 1), (2, 0), (1, 0))
CELLS = ("unsaturated_acyclic", "unsaturated_cyclic", "saturated_acyclic", "saturated_cyclic")
INIT_SHA = "a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b"
DEV_SHA = "1a37dc5d458396b590044d978526822e6d1cb35df223de913a837dc7277d64c1"
KERNEL = "nvoid912/molgap-r1-valpath-t4x2-100k-20261203-s42"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_development(path):
    assert sha256(path) == DEV_SHA
    with torch.serialization.safe_globals(PACKED_GLOBALS):
        graph, slices = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    raw = graph._store._mapping
    rows = raw["source_idx"].numpy().reshape(-1)
    target = raw["y"].numpy().reshape(-1).astype("<f4")
    assert np.array_equal(rows, np.arange(500_000, 550_000)) and np.isfinite(target).all()
    atom_owner = np.repeat(np.arange(len(rows)), np.diff(slices["x"].numpy()))
    edge_owner = np.repeat(np.arange(len(rows)), np.diff(slices["edge_attr"].numpy()))
    aromatic, cyclic, unsaturated = np.zeros((3, len(rows)), dtype=bool)
    np.logical_or.at(aromatic, atom_owner, raw["x"].numpy()[:, 7] != 0)
    np.logical_or.at(cyclic, atom_owner, raw["x"].numpy()[:, 8] != 0)
    np.logical_or.at(unsaturated, edge_owner, raw["edge_attr"].numpy()[:, 0] != 0)
    return rows, target, np.where(aromatic, -1, 2 * (~unsaturated) + cyclic)


def draws(values, rng):
    results = []
    for start in range(0, 10_000, 32):
        ids = rng.integers(len(values), size=(min(32, 10_000 - start), len(values)), dtype=np.int32)
        results.append(values[ids].mean(axis=1))
    return np.concatenate(results)


def timing(log, arm, gpu, summary, trace):
    starts = [event["time"] for event in log
              if event["data"].startswith(f"GPU worker {gpu} {arm} pass ")
              and event["data"].rstrip().endswith("/60 started")]
    train = [json.loads(event["data"].split(" ", 2)[2]) for event in log
             if event["data"].startswith(f"TRAIN_LOG {arm} ")]
    ended, = [event["time"] for event in log
              if event["data"].startswith('{"arm": ') and json.loads(event["data"]) == summary]
    assert len(starts) == 60 and train == trace
    return ended - starts[0]


def verify(root):
    output = root / "output_k3"
    retrieval = read(output / "_kernel_retrieval.json")
    receipt = read(root / "kaggle_v2_push.json")
    assert (retrieval["kernel"], retrieval["version"], retrieval["latest_version"],
            retrieval["scheduler_status"]) == (KERNEL, 2, 2, "COMPLETE")
    assert (receipt["kernel"], receipt["kernel_id"], receipt["version_number"]) == (KERNEL, 149210877, 2)
    hashes = {entry["path"]: entry["sha256"] for entry in retrieval["files"]}
    assert set(hashes) == {path.relative_to(output).as_posix() for path in output.rglob("*")
                           if path.is_file() and path.name != "_kernel_retrieval.json"}
    assert all(sha256(output / path) == digest for path, digest in hashes.items())
    log = read(output / "_kernel_log.json")
    folder = output / "experiment"
    allocation = read(folder / "allocation.json")
    assert allocation["names"] == ["Tesla T4", "Tesla T4"] and allocation["worker_chains"] == CHAINS
    start, = [event["time"] for event in log if event["data"].rstrip() == "GPU allocation: ['Tesla T4', 'Tesla T4']"]
    end, = [event["time"] for event in log if event["data"].startswith('{"pass_index": 60, "weights":')]
    assert any(f"Prepared development [500000, 550000) SHA-256 {DEV_SHA}" in event["data"] for event in log)
    _, initialization = read_frozen_state_artifact(root / "path_assets_pinned_roundtrip/gptrans.pt",
                                                   expected_state_sha256=INIT_SHA)
    assert initialization["file_sha256"] == "27590c1a928cafa8b633998e2291916b8f171d345ed5cb3b0234f0e9a37c3320"
    rows, target, cells = pinned_development(root / "mirror-dev/DownloadDataset")

    arms, errors = {}, []
    for arm in ARMS:
        arm_dir = folder / arm
        summary, trace = (read(arm_dir / name) for name in ("summary.json", "trace.json"))
        assert (summary["arm"], summary["completed_passes"], summary["smoke"], summary["device"],
                summary["train_rows"], summary["development_rows"], summary["backbone_init_sha256"]) == (
                    arm, 60, False, "Tesla T4", 100_000, 50_000, INIT_SHA)
        assert [item["pass_index"] for item in trace] == list(range(1, 61))
        seconds = np.array([item["train_seconds"] for item in trace])
        assert np.isfinite(seconds).all() and (seconds > 0).all()
        assert seconds.tolist() == summary["train_seconds"]
        assert [item["train_mae_eV"] for item in trace] == summary["train_mae_eV"]
        checkpoint = torch.load(arm_dir / "checkpoint.pt", weights_only=True, map_location="cpu")
        assert (checkpoint["arm"], checkpoint["passes"], checkpoint["seed"], checkpoint["init_sha256"],
                checkpoint["trace"]) == (arm, 60, 42, INIT_SHA, trace)
        assert checkpoint["ema"] and all(torch.isfinite(tensor).all() for tensor in checkpoint["ema"].values())
        with np.load(arm_dir / "ema_predictions.npz", allow_pickle=False) as retained:
            prediction = retained["prediction"]
            assert prediction.dtype == np.float32 and prediction.shape == target.shape and np.isfinite(prediction).all()
            assert np.array_equal(retained["rows"], rows) and np.array_equal(retained["cells"], cells)
            assert retained["target"].dtype == target.dtype and retained["target"].tobytes() == target.tobytes()
        error = np.abs(prediction.astype(np.float64) - target)
        np.testing.assert_allclose(np.abs(prediction - target).mean(), summary["dev_mae_eV"],
                                   rtol=2 * np.finfo(np.float32).eps, atol=0)
        errors.append(error)
        gpu = next(i for i, chain in enumerate(CHAINS) if arm in chain)
        arms[arm] = {
            "passes": 60, "gpu": gpu, "device": summary["device"], "initialization_sha256": INIT_SHA,
            "pass60_mae_meV": float(error.mean() * 1000), "evaluated_dev_passes": [60],
            "best_observed_dev_mae_meV": float(error.mean() * 1000), "best_observed_dev_pass": 60,
            "training_seconds_per_pass": float(seconds.mean()), "pass_wall_seconds": float(seconds.sum()),
            "dev_seconds": summary["dev_seconds"], "wall_seconds": timing(log, arm, gpu, summary, trace),
            "checkpoint": {"path": (arm_dir / "checkpoint.pt").relative_to(root.parent).as_posix(),
                           "sha256": hashes[f"experiment/{arm}/checkpoint.pt"], "weights_key": "ema"},
            "prediction_sha256": hashes[f"experiment/{arm}/ema_predictions.npz"],
        }

    values = np.column_stack([errors[i] - errors[j] for i, j in PAIRS]) * 1000
    strata = [values[cells == i] for i in range(4)]
    rng = np.random.default_rng(42)
    overall_ci = np.percentile(draws(values, rng), [2.5, 97.5], axis=0)
    cell_draws = np.stack([draws(cell, rng) for cell in strata])
    cell_means = np.stack([cell.mean(axis=0) for cell in strata])
    macro_ci = np.percentile(cell_draws.mean(axis=0), [2.5, 97.5], axis=0)
    cell_ci = np.percentile(cell_draws, [2.5, 97.5], axis=1)
    remote = read(folder / "decision.json")
    assert remote["cell_rows"] == dict(zip(CELLS, map(len, strata)))
    comparisons = {}
    for k, (candidate, reference) in enumerate(PAIRS):
        result = {
            "overall_delta_mae_meV": float(values[:, k].mean()), "overall_95_CI_meV": overall_ci[:, k].tolist(),
            "macro_delta_mae_meV": float(cell_means[:, k].mean()), "macro_95_CI_meV": macro_ci[:, k].tolist(),
            "per_cell_delta_mae_meV": dict(zip(CELLS, cell_means[:, k].tolist())),
            "per_cell_95_CI_meV": {cell: cell_ci[:, i, k].tolist() for i, cell in enumerate(CELLS)},
        }
        comparisons[f"{ARMS[candidate]}-{ARMS[reference]}"] = result
        if candidate == 3:
            registered = remote["comparisons"][ARMS[reference]]
            for key in ("overall_delta_mae_meV", "overall_95_CI_meV", "macro_delta_mae_meV", "macro_95_CI_meV"):
                np.testing.assert_allclose(result[key], registered[key], rtol=0, atol=1e-10)
            for cell in CELLS:
                np.testing.assert_allclose(result["per_cell_delta_mae_meV"][cell],
                                           registered["per_cell_delta_mae_meV"][cell], rtol=0, atol=1e-10)
    passed = bool((cell_means[:, :2].mean(axis=0) <= -3.0).all() and (macro_ci[1, :2] < 0).all())
    assert passed == remote["gate_passed"]
    return {
        "format": "molgap-verified-matched-development-v1",
        "batch_size": 256, "passes": 60, "precision": "fp32", "platform": "Kaggle 3 dual Tesla T4",
        "verdict": "KEEP" if passed else "STOP", "wall_hours": (end - start) / 3600,
        "walltime_basis": "Kaggle log timestamps from GPU allocation to paired decision",
        "arm_walltime_basis": "Kaggle log timestamps from pass 1 start to arm summary",
        "checkpoint_sha256": arms[ARMS[3]]["checkpoint"]["sha256"], "primary_checkpoint_arm": ARMS[3],
        "seed": 42, "source_commit": "3c821c964d04cd1bcbdf5e7d9322335bc7657ac5",
        "kernel": KERNEL, "kernel_id": 149210877, "kernel_version": 2, "allocation": allocation,
        "development_rows": [500_000, 550_000], "development_shard_sha256": DEV_SHA,
        "development_target_float32_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
        "development_rows_int64_sha256": hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        "initialization_sha256": INIT_SHA, "bootstrap_draws": 10_000, "bootstrap_seed": 42,
        "cell_rows": remote["cell_rows"], "gate_passed": passed, "arms": arms, "comparisons": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = verify(args.artifacts.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
