"""Rehearse the packaged DeMol3D pipeline on CUDA with 512 authorized training rows."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import mkdtemp

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch_geometric.data import Batch, Data

from build_cells_325m import CELLS_NAME, build as build_cells
from build_ims_bundle import EXPERIMENT, HERE, build as build_bundle, source_files
from cells import CellShard, attach_batch, build_cache
from demol3d import DeMol3D
from molgap.demol_cin import EXTRA_BATCH_FIELDS
from molgap.gptrans_execution_backend import prepare_layout
from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.training_reproducibility import assert_finite_state_dict, atomic_json, sha256_file
from packed_cells import Packed325MCells, TrainingStore
from packed_store import Packed325MStore, ROWS, training_store_path
from sidecar import clean_distance, pair_index, to_device
from train_325m_demol3d import ARTIFACTS, configure_precision, rng_digests

REHEARSAL_ROWS, BATCH_SIZE = 512, 64
TOPOLOGY = Path("D:/molgap-data/pcqm_minus_tail_stage/ogb-train-full/store/topology/train")
PARENT = Path("D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207")
M1 = Path("D:/molgap-artifacts/tgt-m1-full-hreg-ims-20261205/retrieved/final_ema.pt")


def reference_cells(topology, work):
    source = PackedGraphDataset(topology / "train_shard_0000.pt", mmap=True)
    spans = {name: source.slices[name][:REHEARSAL_ROWS + 1] for name in ("x", "edge_index")}
    edge_stop, node_stop = int(spans["edge_index"][-1]), int(spans["x"][-1])
    graph = Data(x=source._data.x[:node_stop].clone(),
                 edge_index=source._data.edge_index[:, :edge_stop].clone(),
                 edge_attr=source._data.edge_attr[:edge_stop].clone(),
                 source_idx=source._data.source_idx[:REHEARSAL_ROWS].clone())
    fixture = work / "reference_topology.pt"
    torch.save((graph, spans), fixture)
    item = dict(file=fixture.name, sha256=sha256_file(fixture), rows=REHEARSAL_ROWS,
                source_idx_min=0, source_idx_max=REHEARSAL_ROWS - 1)
    cache = work / "reference_cells"
    build_cache(work, cache, [item], workers=1)
    return CellShard(cache, item)


def reference_batch(packed, cells, rows):
    graphs = []
    for row in rows:
        n0, n1 = packed["node_ptr"][row:row + 2].tolist()
        e0, e1 = packed["edge_ptr"][row:row + 2].tolist()
        graphs.append(Data(x=packed["all_x"][n0:n1].long(), pos=packed["all_pos"][n0:n1],
                           edge_index=packed["all_edge_index"][:, e0:e1].long(),
                           edge_attr=packed["all_edge_attr"][e0:e1].long(), y=packed["all_y"][row:row + 1],
                           valid_mol=packed["all_valid"][row:row + 1]))
    batch = prepare_layout(Batch.from_data_list(graphs))
    batch = to_device(attach_batch(batch, [cells[int(row)] for row in rows]))
    batch.ptr = batch.ptr.to(batch.x.device)
    return batch


@torch.no_grad()
def parity(args, work, cells_path):
    configure_precision(False)
    torch.manual_seed(42)
    packed = torch.load(args.store, map_location="cpu", mmap=True, weights_only=True)
    cpu_cells = reference_cells(args.topology, work)
    topology = Packed325MStore(args.store, args.manifest, max_rows=REHEARSAL_ROWS)
    store = TrainingStore(topology, Packed325MCells(cells_path / CELLS_NAME, cells_path / "cells_manifest.json",
                                                   topology, rehearsal=True))
    model = DeMol3D(use_through_space=True).cuda().eval()
    # Exercise the distance paths that are zero-initialized in a fresh model.
    for block in model.blocks:
        block.spatial_out.weight.normal_(std=0.01)
        block.bond_length.weight.normal_(std=0.01)
        block.angle_gate.weight.normal_(std=0.01)
        block.angle_message.weight.normal_(std=0.01)
    arange = torch.arange(BATCH_SIZE, device=store.device)
    largest = int(topology.node_ptr_cpu.diff().argmax())
    cases = [torch.arange(start, start + BATCH_SIZE) for start in range(0, REHEARSAL_ROWS, BATCH_SIZE)]
    cases.append(torch.tensor([largest, 9, 511, 3, 9, 0]))
    edgeless = torch.where(topology.edge_ptr_cpu.diff() == 0)[0][:3]
    if edgeless.numel():
        cases.append(edgeless)
    result = dict(cases=len(cases), spse_max_abs_diff=0.0, gap_max_abs_diff=0.0,
                  atom_max_abs_diff=0.0, full_precision_max_abs_diff=0.0)
    for rows in cases:
        expected = reference_batch(packed, cpu_cells, rows)
        ids = rows.to(store.device)
        debug = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            actual = store.build_batch(rows, ids, arange)
            first = model(actual, clean_distance(actual))
        finally:
            torch.cuda.set_sync_debug_mode(debug)
        for name in ("x", "edge_index", "edge_attr", "batch", "ptr", "pos", "y", "valid_mol", *EXTRA_BATCH_FIELDS):
            lhs, rhs = actual[name], expected[name]
            if name.endswith("_spse") and lhs.numel():
                delta = float((lhs - rhs).abs().max())
                result["spse_max_abs_diff"] = max(result["spse_max_abs_diff"], delta)
                assert delta <= 5e-4, (name, delta)
                actual[name] = rhs
            else:
                assert torch.equal(lhs, rhs), name
        for key in ("mask", "flat_index"):
            assert torch.equal(actual.execution_layout[key], expected.execution_layout[key]), key
        for lhs, rhs in zip(actual.execution_layout["edges"], expected.execution_layout["edges"], strict=True):
            assert torch.equal(lhs, rhs)
        for lhs, rhs in zip(actual.pairs, pair_index(expected, only_valid=False), strict=True):
            assert torch.equal(lhs, rhs)
        restored = model(actual, clean_distance(actual))
        second = model(expected, clean_distance(expected))
        for metric, lhs, rhs, full in zip(("gap", "atom"), first, second, restored, strict=True):
            diff = float((lhs - rhs).abs().max())
            full_diff = float((full - rhs).abs().max())
            assert diff < 2e-3 and full_diff <= 1e-5, (metric, diff, full_diff)
            key = metric + "_max_abs_diff"
            result[key] = max(result[key], diff)
            result["full_precision_max_abs_diff"] = max(result["full_precision_max_abs_diff"], full_diff)
    return result


def check_bundle(work):
    one = build_bundle(work / "code.tar.gz")
    two = build_bundle(work / "code_repeat.tar.gz")
    digest = sha256_file(one)
    assert digest == sha256_file(two), "IMS bundle bytes changed between builds"
    expected = {target.as_posix(): source for source, target in source_files()}
    root = work / "code"
    with tarfile.open(one, "r:gz") as archive:
        entries = archive.getmembers()
        assert len(entries) == len(expected) and {item.name for item in entries} == expected.keys()
        assert all(item.isfile() for item in entries)
        archive.extractall(root, members=entries)
    for name, source in expected.items():
        assert sha256_file(root / name) == sha256_file(source), name
    return root, dict(files=len(expected), sha256=digest, bytes=one.stat().st_size)


def run_trainer(root, output, args, cells_path, stage, m2, *, pause):
    argv = [sys.executable, "-B", str(root / EXPERIMENT / "train_325m_demol3d.py"),
            "--stage", stage, "--store", str(args.store), "--manifest", str(args.manifest),
            "--cells", str(cells_path / CELLS_NAME), "--cells-manifest", str(cells_path / "cells_manifest.json"),
            "--output", str(output), "--rehearsal", "--rows", "512", "--batch-size", "64", "--passes", "2"]
    if pause:
        argv.extend(("--stop-after-pass", "1"))
    if stage == "stage3":
        argv.extend(("--m1", str(args.m1), "--m2", str(m2)))
    output.mkdir(exist_ok=True)
    log = output / ("pause.log" if pause else "resume.log")
    print(f"{stage} {'pause' if pause else 'resume'} -> {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(argv, cwd=root, env=dict(os.environ, PYTHONPATH=str(root / "src")),
                                stdout=stream, stderr=subprocess.STDOUT)
    content = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode != (2 if pause else 0):
        raise RuntimeError(f"{stage} unexpected exit {result.returncode}\n{content[-6000:]}")
    return [json.loads(line) for line in content.splitlines() if line.startswith("{")]


def read_json(path):
    return json.loads(path.read_bytes())


def verify_stage(root, output, args, cells_path, stage, m2):
    paused = run_trainer(root, output, args, cells_path, stage, m2, pause=True)
    assert paused[-1]["status"] == "paused" and paused[-1]["completed_passes"] == 1
    last = output / "last_checkpoint.pt"
    first = torch.load(last, map_location="cpu", weights_only=True)
    expected_rng = rng_digests(first["rng_cpu"], first["rng_cuda"])
    assert expected_rng == paused[-1]["rng_sha256"]
    assert not (output / "completion_manifest.json").exists()
    resumed = run_trainer(root, output, args, cells_path, stage, m2, pause=False)
    assert resumed[0]["status"] == "resumed" and resumed[0]["rng_sha256"] == expected_rng
    assert resumed[-1]["status"] == "complete"
    checkpoint = torch.load(last, map_location="cpu", weights_only=True)
    assert checkpoint["completed_passes"] == 2
    assert checkpoint["pass_records"][0] == first["pass_records"][0]
    assert checkpoint["pass_records"][-1]["optimizer_steps"] == 16
    assert checkpoint["pass_records"][-1]["rng_sha256"] == rng_digests(
        checkpoint["rng_cpu"], checkpoint["rng_cuda"])
    for key in ("model", "ema"):
        assert_finite_state_dict(checkpoint[key], label=key)
    for name in ("final_ema.pt", "selected_model.pt"):
        export = torch.load(output / name, map_location="cpu", weights_only=True)
        for param, value in export["model"].items():
            assert torch.equal(value, checkpoint["ema"][param]), param
    manifest = read_json(output / "completion_manifest.json")
    assert manifest["status"] == "COMPLETE" and manifest["completed_passes"] == 2
    assert manifest["last_checkpoint_sha256"] == sha256_file(last)
    assert manifest["artifacts"] == {name: sha256_file(output / name) for name in ARTIFACTS}
    assert read_json(output / "training_progress.json")["status"] == "complete"
    provenance = read_json(output / "run_provenance.json")
    metrics = read_json(output / "in_sample_sanity.json")
    assert metrics["scored_rows"] <= metrics["rows"] == REHEARSAL_ROWS and metrics["tf32"] is False
    for name in ("clean_dft_mae_meV", "zero_distance_mae_meV", "shuffled_distance_mae_meV", "usage_margin_meV"):
        assert math.isfinite(metrics[name]), name
    if stage == "stage3":
        assert manifest["identity"]["m1_checkpoint_sha256"] == sha256_file(args.m1)
        assert manifest["identity"]["m2_checkpoint_sha256"] == sha256_file(m2)
        assert metrics["m1_unchanged"] and all(row["m1_unchanged"] for row in provenance["training_passes"])
    return dict(status="PASS", pause_exit=2, resume_exit=0, completed_passes=2, optimizer_steps=16,
                resume_rng_sha256=expected_rng, finite_weights=True, device=provenance["device"], **metrics,
                **{k: v for k, v in provenance.items() if k.startswith(("peak_", "resident_"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", type=Path, default=TOPOLOGY)
    parser.add_argument("--store", type=Path, default=PARENT / "pcqm_325m_minustail_store.pt")
    parser.add_argument("--manifest", type=Path, default=PARENT / "kaggle_dataset/bundle_manifest.json")
    parser.add_argument("--m1", type=Path, default=M1)
    args = parser.parse_args()
    for name, path in vars(args).items():
        setattr(args, name, path.resolve(strict=True))
    args.store = training_store_path(args.store)
    torch.set_num_threads(1)
    base = HERE / "rehearsal"
    base.mkdir(exist_ok=True)
    work = Path(mkdtemp(prefix="run-", dir=base))
    root, bundle = check_bundle(work)
    cells_path = work / "cells"
    info = build_cells(args.topology, args.store, args.manifest, cells_path, workers=1, max_shards=1,
                       max_rows=REHEARSAL_ROWS)
    assert info["rows"] == REHEARSAL_ROWS and info["atom_order_sha256"] == info["packed_atom_order_sha256"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for parity and pause/resume rehearsal")
    checks = parity(args, work, cells_path)
    stage2 = verify_stage(root, work / "stage2", args, cells_path, "stage2", None)
    stage3 = verify_stage(root, work / "stage3", args, cells_path, "stage3", work / "stage2/final_ema.pt")
    cell_tensor_bytes = sum(v.nbytes for v in torch.load(cells_path / CELLS_NAME, map_location="cpu",
                                                        mmap=True, weights_only=True)["values"].values())
    full_cells = round(cell_tensor_bytes / REHEARSAL_ROWS * ROWS) + 4 * (ROWS + 1) * 4
    report = dict(status="PASS", work=str(work), bundle=bundle, parity=checks, stage2=stage2, stage3=stage3,
                  mini_cell_bytes=info["cells_bytes"], builder_peak_host_bytes=info["builder_parent_peak_host_bytes"],
                  native_fp16_max_abs_error=info["native_fp16_max_abs_error"],
                  estimated_full_cells_bytes=full_cells,
                  estimated_full_resident_vram_bytes=args.store.stat().st_size + full_cells)
    atomic_json(work / "verification.json", report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
