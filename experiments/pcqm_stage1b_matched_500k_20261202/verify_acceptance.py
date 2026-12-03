import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import paired_report
from contract import (
    ACCOUNTS, ARCHITECTURE, ARMS, BATCH, DEV_START, DEV_STOP, FIXED_SHA, PASSES, ROWS, fixed_files, fixed_ref,
    read, sha, targets_ref,
)
from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.v4_runtime import state_dict_sha256


def verify(root, evidence):
    dev, = [entry for entry in fixed_files(root / "fixed") if entry["role"] == "development"]
    shard = root / "fixed" / dev["file"]
    assert sha(shard) == dev["sha256"]
    dataset = PackedGraphDataset(shard, mmap=True).topology_only()
    rows = np.arange(DEV_START, DEV_STOP, dtype="<i8")
    assert np.array_equal(dataset._data.source_idx.numpy(), rows)
    truth = dataset._data.y.reshape(-1).numpy().astype("<f8")
    assert truth.shape == rows.shape and np.isfinite(truth).all()
    release = read(root / "release.json")
    gate = release["gate"]
    init = torch.load(root / "initialization.pt", weights_only=True, map_location="cpu")
    assert state_dict_sha256(init) == gate["initialization_sha256"]
    init_shapes = {name: (value.shape, value.dtype) for name, value in init.items()}
    errors, arm_records, sessions, arm_dirs, remote_pairs = {}, {}, {}, {}, {}
    for slot, (owner, (_, _, bank, _, _, arms)) in enumerate(ACCOUNTS.items(), start=1):
        out = root / f"output_k{slot}"
        output = out / "stage1b_matched_500k"
        receipt = read(out / "_kernel_retrieval.json")
        pin = read(root / f"{owner}-kernel-verified.json")
        assert receipt["kernel"] == pin["kernel"] and receipt["version"] == receipt["latest_version"] == pin["version"] == 1
        assert receipt["scheduler_status"] == "COMPLETE" and pin["entry_bytes_equal"]
        listed = {item["path"]: item for item in receipt["files"]}
        assert set(listed) == {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {"_kernel_retrieval.json"}
        for name, item in listed.items():
            path = out / name
            assert sha(path) == item["sha256"]
            if "bytes" in item:
                assert path.stat().st_size == item["bytes"]
        summary, provenance = (read(output / f"{name}.json") for name in ("summary", "run_provenance"))
        target_sha = gate["target_manifest_sha256"][bank]
        assert sha(root / bank / "target_manifest.json") == target_sha
        assert provenance["init_sha256"] == gate["initialization_sha256"]
        assert provenance["source_commit"] == release["commit"] and provenance["target_sha256"] == target_sha
        assert provenance["owner"] == owner and provenance["datasets"] == [fixed_ref(owner), targets_ref(owner)]
        assert provenance["gpus"] == ["Tesla T4", "Tesla T4"] and provenance["workers"] == dict(zip(("0", "1"), arms))
        log = read(out / "_kernel_log.json")
        assert any(entry["data"].strip() == "GPU allocation: ['Tesla T4', 'Tesla T4']" for entry in log)
        end = max(entry["time"] for entry in log)
        assert end <= 10 * 3600 and 2 * end <= 20 * 3600
        sessions[owner] = dict(kernel=receipt["kernel"], version=receipt["version"], status=receipt["scheduler_status"],
                               gpus=provenance["gpus"], wall_seconds=end, wall_hours=end / 3600,
                               observed_device_hours=2 * end / 3600, output_files=len(listed)-1,
                               timing_basis="Kaggle session log clock, zero to final log event",
                               source_archive_sha256=provenance["archive_sha256"],
                               submitted_entry_sha256=pin["entry_sha256"], dataset_versions={k: v["version"] for k,v in pin["mounts"].items()})
        remote_pairs[tuple(reversed(arms))] = read(output / "paired_pass60.json")
        for gpu, arm in enumerate(arms):
            folder = output / arm
            arm_dirs[arm] = folder
            s = read(folder / "summary.json")
            assert s == summary[arm] and s["arm"] == arm and s["device"] == "Tesla T4"
            assert (s["initialization_sha256"], s["target_manifest_sha256"]) == (gate["initialization_sha256"], target_sha)
            assert s["peak_reserved_bytes"] < 6_000_000_000
            launch, = [entry["time"] for entry in log if entry["data"].strip() == f"Launching GPU {gpu} Tesla T4 {arm}"]
            logs = [(entry["time"], json.loads(entry["data"].removeprefix("TRAIN_LOG "))) for entry in log
                    if entry["data"].startswith("TRAIN_LOG ") and json.loads(entry["data"].removeprefix("TRAIN_LOG "))["arm"] == arm]
            passes = s["passes"]
            assert [r for _, r in logs] == passes
            assert [r["pass_index"] for r in passes] == list(range(1, PASSES + 1))
            assert all(r["arm"] == arm and r["train_rows"] == ROWS for r in passes)
            assert all(math.isfinite(v) for r in passes for v in r.values() if isinstance(v, float))
            labels = np.load(folder / "dev_labels.npy")
            assert labels.dtype == truth.dtype and labels.tobytes() == truth.tobytes()
            preds = {}
            for name in ("pass60", "best"):
                pred = np.load(folder / f"dev_preds_{name}.npy")
                assert pred.dtype == np.float32 and pred.shape == truth.shape and np.isfinite(pred).all()
                preds[name] = pred
            errors[arm] = np.abs(preds["pass60"].astype(np.float64) - truth)
            best = min(passes, key=lambda r: r["dev_mae_eV"])
            assert best["pass_index"] == s["best_pass"] and best["dev_mae_eV"] == s["best_mae_eV"]
            best_mae = np.abs(preds["best"].astype(np.float64) - truth).mean()
            assert errors[arm].mean() == passes[-1]["dev_mae_eV"] and best_mae == best["dev_mae_eV"]
            state = torch.load(folder / "latest_training.pt", weights_only=True, map_location="cpu")
            resumed = state["logs"][-1].pop("resume_predictions")
            assert state["logs"] == passes and state["arm"] == arm
            assert state["initialization_sha256"] == gate["initialization_sha256"] and state["target_manifest_sha256"] == target_sha
            assert resumed.numpy().tobytes() == preds["pass60"].tobytes()
            assert state["best"]["predictions"].numpy().tobytes() == preds["best"].tobytes()
            checkpoints = {}
            for filename, expected, index in (("final_ema.pt", state["ema"], PASSES),
                                               ("best_model.pt", state["best"]["checkpoint"]["model"], best["pass_index"])):
                checkpoint = torch.load(folder / filename, weights_only=True, map_location="cpu")
                assert checkpoint["architecture"] == ARCHITECTURE and checkpoint["pass_index"] == index
                observed = checkpoint["model"]
                assert {name: (v.shape, v.dtype) for name, v in observed.items()} == init_shapes
                assert all(torch.isfinite(v).all() for v in observed.values())
                assert state_dict_sha256(observed) == state_dict_sha256(expected)
                path = folder / filename
                checkpoints[filename] = dict(sha256=listed[path.relative_to(out).as_posix()]["sha256"],
                                             path=path.relative_to(root.parent).as_posix())
            pass_wall = sum(r["wall_seconds"] for r in passes)
            arm_records[arm] = dict(account=owner, gpu_slot=gpu, passes=len(passes),
                                    pass60_mae_meV=1000*errors[arm].mean(), best_mae_meV=1000*best_mae,
                                    best_pass=best["pass_index"], pass_wall_seconds=pass_wall,
                                    seconds_per_pass=pass_wall/PASSES, train_seconds_per_pass=sum(r["train_seconds"] for r in passes)/PASSES,
                                    launch_to_pass60_seconds=logs[-1][0]-launch,
                                    peak_reserved_bytes=s["peak_reserved_bytes"], target_manifest_sha256=target_sha,
                                    initialization_sha256=s["initialization_sha256"], checkpoints=checkpoints)
        (evidence / f"k{slot}_kernel_retrieval.json").write_bytes((out / "_kernel_retrieval.json").read_bytes())

    scratch, teacher, uniform, sparse = ARMS[2], ARMS[0], ARMS[1], ARMS[3]
    order = (scratch, teacher, uniform, sparse)
    pairs = []
    for reference, candidate in itertools.combinations(order, 2):
        metrics = paired_report(arm_dirs[candidate], arm_dirs[reference], root / f"pass60_{candidate}_minus_{reference}.json")
        if (candidate, reference) in remote_pairs:
            assert metrics == remote_pairs[(candidate, reference)]
        pairs.append(dict(metrics, same_session=(candidate, reference) in remote_pairs))

    masks = {"non_aromatic": [], "acyclic": [], "rotatable>=5": []}
    for graph in dataset:
        x, edges, bonds = graph.x.numpy(), graph.edge_index.numpy(), graph.edge_attr.numpy()
        source, dest = edges
        ring = x[:, 8] > 0
        degrees = np.bincount(source, minlength=len(x))
        rotatable = (source < dest) & (bonds[:, 0] == 0) & (degrees[source] > 1) & (degrees[dest] > 1) & ~(ring[source] & ring[dest])
        masks["non_aromatic"].append(not (x[:, 7] > 0).any())
        masks["acyclic"].append(not ring.any())
        masks["rotatable>=5"].append(rotatable.sum() >= 5)
    masks.update({"gap<4": truth < 4, "gap4-6": (truth >= 4) & (truth < 6), "gap>=6": truth >= 6})
    slices = {key: dict(n=int(np.count_nonzero(mask)), mae_meV={arm: float(1000*errors[arm][mask].mean()) for arm in order},
                        primary_delta_meV={f"{c}_minus_{r}": float(1000*(errors[c][mask]-errors[r][mask]).mean()) for c,r in remote_pairs})
              for key, mask in masks.items()}
    q1 = read(root / "q1" / "target_manifest.json")["q1"]
    both_pass = all(pair["upper_95_eV"] < 0 for pair in pairs if pair["same_session"])
    report = dict(format="molgap-verified-matched-development-v1", batch_size=BATCH, passes=PASSES,
                  precision="fp32", platform="kaggle", hardware="Tesla T4 x2 per session", seed=42,
                  wall_hours=sum(session["wall_hours"] for session in sessions.values()),
                  verdict="KEEP" if both_pass else "STOP",
                  source_commit=release["commit"], initialization_sha256=gate["initialization_sha256"],
                  primary_checkpoint_arm=uniform, checkpoint_sha256=arm_records[uniform]["checkpoints"]["final_ema.pt"]["sha256"],
                  development=dict(rows=[DEV_START, DEV_STOP], fixed_manifest_sha256=FIXED_SHA, shard_sha256=dev["sha256"],
                                   source_idx_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                                   target_sha256=hashlib.sha256(truth.tobytes()).hexdigest(), target_encoding="little-endian float64 eV"),
                  q1_cohort=q1, sessions=sessions, arms=arm_records, pairs=pairs, slices=slices)
    (evidence / "verified_evidence.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.evidence.mkdir(parents=True, exist_ok=True)
    verify(args.root, args.evidence)
