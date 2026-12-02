"""Extract paired train-only predictions and 3D representations from frozen P1."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

from contract import (ACTIVE, ARRAY_FILES, LAYERS, MAX_3D_ERROR_EV, ROWS, SEED, TARGET_FORMAT,
                      TEACHER_SHA, TRAIN, WIDTH, sha, update_topology_digest)

PROBE = Path("D:/molgap-artifacts/stage1a_p1_frozen_probe_20261202")
SIDECAR = Path("D:/molgap-artifacts/dft_sidecar_500k_v3_20261121")
sys.path.insert(0, str(PROBE))
import extract as probe
from extract import torch, normalize, DataLoader, prepare_layout, prepared_forward, MODEL_FIELDS, EXTRA_FIELDS
from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.distillation import atomic_json_write


def load_graphs(train, replay):
    manifest = probe.read_json(SIDECAR / "manifest.json")
    assert manifest["status"] == "complete" and manifest["source"]["archive_sha256"] == replay["dft_archive_sha256"]
    graphs, labels, alignment = [], [], []
    for i, (relative, expected_hash) in enumerate(TRAIN):
        topology, sidecar = manifest["topology"][i], manifest["shards"][i]
        topology_path, geometry_path = probe.DATA / topology["file"], SIDECAR / sidecar["file"]
        train_path = train / relative
        assert sha(topology_path) == topology["sha256"] and sha(geometry_path) == sidecar["sha256"]
        assert sha(train_path) == expected_hash
        geometry = torch.load(geometry_path, weights_only=True, map_location="cpu")
        assert geometry["format"] == probe.SHARD_FORMAT
        expected = torch.arange(i * 50_000, (i + 1) * 50_000)
        assert torch.equal(geometry["source_idx"], expected) and geometry["valid"].all()
        assert torch.isfinite(geometry["pos"]).all()
        frozen = probe.load_packed_topology_shard(topology_path)
        student = PackedGraphDataset(train_path).topology_only()
        digest = sha256()
        for j, (graph, fixed) in enumerate(zip(frozen, student, strict=True)):
            assert int(graph.source_idx) == int(fixed.source_idx) == int(expected[j]) and "dft_pos" not in graph
            assert all(torch.equal(graph[key], fixed[key]) for key in ("x", "edge_index", "edge_attr")), j
            assert float(graph.y) == float(fixed.y)
            a, b = map(int, geometry["atom_offsets"][j:j + 2])
            assert b - a == graph.num_nodes
            graph.dft_pos = geometry["pos"][a:b]
            graph.dft_valid = geometry["valid"][j:j + 1]
            graphs.append(graph)
            labels.append(float(graph.y))
            update_topology_digest(digest, graph)
        alignment.append(digest.hexdigest())
    assert len(graphs) == ROWS
    return graphs, np.array(labels), manifest, alignment


def main(train, output):
    started = time.monotonic()
    torch.set_num_threads(4)
    probe.configure_fp32_determinism(0)
    checkpoint = probe.RETRIEVED / "selected_model.pt"
    provenance = probe.read_json(probe.RETRIEVED / "run_provenance.json")
    completion = probe.read_json(probe.RETRIEVED / "completion_manifest.json")
    replay = probe.read_json(PROBE / "inference.json")
    assert provenance["source_commit"] == completion["source_commit"] == replay["source_commit"]
    assert sha(probe.RECIPE) == provenance["recipe_sha256"] == replay["recipe_sha256"]
    assert sha(probe.INIT) == provenance["initial_state_sha256"]
    assert sha(checkpoint) == completion["selected_model_sha256"] == replay["checkpoint_sha256"] == TEACHER_SHA
    assert completion["selection"] == "final-ema" and provenance["train_row_range"] == [0, 500_000]
    graphs, labels, geometry, alignment = load_graphs(train, replay)
    ptr = np.r_[0, np.cumsum([graph.num_nodes for graph in graphs])].astype(np.int32)
    bytes_estimate = (ROWS * LAYERS + int(ptr[-1])) * WIDTH * 2
    if bytes_estimate > 1_495_000_000:
        raise ValueError(f"Full-layer target arrays exceed the byte ceiling: {bytes_estimate}")
    output.mkdir(parents=True, exist_ok=False)
    mol_file, atom_file, rows_file = (output / name for name in ARRAY_FILES)
    molecules = np.lib.format.open_memmap(mol_file, mode="w+", dtype=np.float16, shape=(ROWS, LAYERS, WIDTH))
    atoms = np.lib.format.open_memmap(atom_file, mode="w+", dtype=np.float16, shape=(int(ptr[-1]), WIDTH))
    predictions = np.empty((ROWS, 2), dtype=np.float64)
    _, recipe = probe.read_recipe(probe.RECIPE)
    model, _ = probe.load_family_model(recipe, probe.INIT)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    model.cuda().eval().requires_grad_(False)
    assert len(model.blocks) == LAYERS
    graphs.sort(key=lambda graph: graph.num_nodes)
    print(f"Verified {ROWS} ordered student/teacher graphs and {ptr[-1]} atoms; extracting on {torch.cuda.get_device_name()}", flush=True)
    features, final = [], []
    capture_3d = False

    def capture(_, __, result):
        if capture_3d:
            real_atoms = result[0][:, 1:]
            features.append(normalize(torch.bmm(pool, real_atoms).squeeze(1), dim=-1))
            if len(features) == LAYERS:
                final.append(normalize(real_atoms[real], dim=-1))

    hooks = [block.register_forward_hook(capture) for block in model.blocks]
    with torch.inference_mode():
        for step, cpu in enumerate(DataLoader(graphs, batch_size=128, shuffle=False)):
            batch = cpu.clone()
            for field in EXTRA_FIELDS:
                del batch[field]
            batch = prepare_layout(batch).to("cuda", *MODEL_FIELDS)
            real = batch.execution_layout["mask"]
            pool = (real.float() / real.sum(1, keepdim=True)).unsqueeze(1)
            probe.clear_inputs(model)
            capture_3d = False
            p2 = prepared_forward(model, batch)
            capture_3d = True
            for field in EXTRA_FIELDS:
                batch[field] = cpu[field].cuda()
            use3d = batch.dft_valid.reshape(-1)
            probe.set_inputs(model, batch, use3d, torch.zeros_like(use3d))
            try:
                p3 = prepared_forward(model, batch)
            finally:
                probe.clear_inputs(model)
            rows = cpu.source_idx.numpy()
            predictions[rows] = (torch.stack((p2, p3), dim=1).double().cpu().numpy()
                                 * recipe.target_std_eV + recipe.target_mean_eV)
            pooled = torch.stack(features, dim=1).half().cpu().numpy()
            packed = final.pop().half().cpu().numpy()
            if not (np.isfinite(pooled).all() and np.isfinite(packed).all()):
                raise ValueError("Non-finite frozen teacher features")
            molecules[rows] = pooled
            for row, a, b in zip(rows, cpu.ptr[:-1].tolist(), cpu.ptr[1:].tolist(), strict=True):
                atoms[ptr[row]:ptr[row + 1]] = packed[a:b]
            features.clear()
            if step % 100 == 0:
                print(f"Paired FP32 extraction {min((step + 1) * 128, ROWS)}/{ROWS}", flush=True)
    for hook in hooks:
        hook.remove()
    molecules.flush()
    atoms.flush()
    del molecules, atoms
    e2, e3 = np.abs(predictions - labels[:, None]).T
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite teacher predictions")
    gain = e2 - e3
    eligible = np.flatnonzero((gain > 0) & (e3 <= MAX_3D_ERROR_EV))
    if len(eligible) < ACTIVE:
        raise ValueError(f"Only {len(eligible)} rows meet the preregistered Q1 criteria")
    active = eligible[np.argsort(-gain[eligible], kind="stable")[:ACTIVE]]
    q1 = np.zeros(ROWS, dtype=bool)
    random = np.zeros(ROWS, dtype=bool)
    q1[active] = True
    random[np.random.default_rng(SEED).choice(ROWS, size=ACTIVE, replace=False)] = True
    np.savez(rows_file, source_idx=np.arange(ROWS, dtype=np.int32), atom_ptr=ptr, q1_mask=q1,
             random_mask=random, e_2d=e2, e_3d=e3)
    stats = dict(selected_rows=ACTIVE, eligible_rows=len(eligible), max_3d_error_eV=MAX_3D_ERROR_EV,
                 min_selected_gain_eV=float(gain[active[-1]]), mean_e_2d_eV=float(e2[q1].mean()),
                 mean_e_3d_eV=float(e3[q1].mean()),
                 positive_gain_captured_pct=float(100 * gain[q1].sum() / gain[gain > 0].sum()),
                 net_gain_captured_pct=float(100 * gain[q1].sum() / gain.sum()),
                 all_rows_mean_e_2d_eV=float(e2.mean()), all_rows_mean_e_3d_eV=float(e3.mean()),
                 random_seed=SEED, random_rows=int(random.sum()), random_q1_overlap=int((q1 & random).sum()))
    files = {name: dict(sha256=sha(output / name), bytes=(output / name).stat().st_size) for name in ARRAY_FILES}
    result = dict(format=TARGET_FORMAT, rows=[0, ROWS], layers=list(range(1, LAYERS + 1)), atom_layer=LAYERS,
                  width=WIDTH, dtype="float16", atoms=int(ptr[-1]), files=files, q1=stats,
                  teacher_checkpoint_sha256=TEACHER_SHA, teacher_source_commit=provenance["source_commit"],
                  teacher_recipe_sha256=provenance["recipe_sha256"], teacher_train_rows=provenance["train_row_range"],
                  topology=geometry["topology"][:2], geometry=geometry["shards"][:2],
                  fixed_topology_sha256=alignment, peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  seconds=time.monotonic() - started)
    atomic_json_write(result, output / "target_manifest.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.train, args.output)
