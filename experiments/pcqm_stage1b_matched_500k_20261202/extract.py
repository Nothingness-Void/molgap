"""Extract and compact paired representations from the retained frozen P1 source."""

import argparse
from copy import copy
import hashlib
from pathlib import Path
import runpy
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import (ACTIVE, ATOM_WIDTH, DFT_SHA, FORMAT, LAYERS, MAX_3D_ERROR_EV,
                      ROWS, SEED, SHARD_ROWS, TEACHER_SHA, WIDTH, read, sha, topology_digest)

ARTIFACTS = Path("D:/molgap-artifacts")
FROZEN = ARTIFACTS / "stage1a_p1_frozen_probe_20261202"
TEACHER = ARTIFACTS / "retrieved/gptdftp1-chain-20261123/training/p1-500k-s42"
SIDECAR = ARTIFACTS / "dft_sidecar_500k_v3_20261121"
TOPOLOGY = Path("D:/molgap-data/pcqm_full_train_v1")
SOURCE = "cc822c1d0cf3a82377698852a181669634fae213"
HYDROGEN_ROW = 140686

# The retained P1 addon is intentionally imported only in this isolated CLI.
sys.path.insert(0, str(FROZEN / "src"))
import torch
from torch.nn.functional import normalize
from torch_geometric.loader import DataLoader

from molgap.distillation import atomic_json_write
from molgap.family_training_kernel import load_family_model
from molgap.family_training_runner import read_recipe
from molgap.gptrans_dft_distance_aux import EXTRA_FIELDS, SHARD_FORMAT
from molgap.gptrans_dft_input_p1 import clear_inputs, set_inputs
from molgap.gptrans_execution_backend import prepare_layout, prepared_forward
from molgap.gptrans_execution_hotpath import MODEL_FIELDS
from molgap.pcqm_topology import load_packed_topology_shard
from molgap.training_reproducibility import configure_fp32_determinism


def load_teacher():
    provenance = read(TEACHER / "run_provenance.json")
    completion = read(TEACHER / "completion_manifest.json")
    checkpoint = TEACHER / "selected_model.pt"
    recipe_path = FROZEN / "experiments/pcqm_gptrans_dft_input_p1_20261123/p1_s42/recipe.json"
    init = FROZEN / "experiments/pcqm_gptrans_dft_distance_aux_20261121/init/s44.pt"
    if not (provenance["source_commit"] == completion["source_commit"] == SOURCE
            and provenance["train_row_range"] == [0, ROWS]
            and completion["selection"] == "final-ema"
            and sha(checkpoint) == completion["selected_model_sha256"] == TEACHER_SHA
            and sha(recipe_path) == provenance["recipe_sha256"]
            and sha(init) == provenance["initial_state_sha256"]):
        raise ValueError("Frozen P1 training or checkpoint provenance differs")
    _, recipe = read_recipe(recipe_path)
    model, _ = load_family_model(recipe, init)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"], strict=True)
    model.cuda().eval().requires_grad_(False)
    if len(model.blocks) != LAYERS[-1]:
        raise ValueError("Frozen teacher layer count differs")
    return model, recipe, provenance


def geometry_shards(manifest):
    for i, item in enumerate(manifest["shards"]):
        path = SIDECAR / item["file"]
        if sha(path) != item["sha256"]:
            raise ValueError(f"DFT sidecar bytes differ: {path}")
        geometry = torch.load(path, map_location="cpu", weights_only=True)
        start = i * SHARD_ROWS
        if (geometry["format"] != SHARD_FORMAT
                or not torch.equal(geometry["source_idx"], torch.arange(start, start + SHARD_ROWS))
                or geometry["source_idx"][~geometry["valid"]].tolist()
                != ([HYDROGEN_ROW] if start <= HYDROGEN_ROW < start + SHARD_ROWS else [])
                or not torch.isfinite(geometry["pos"]).all()):
            raise ValueError(f"Invalid or missing aligned official DFT coordinates: {path}")
        yield geometry


def recover_hydrogen_fragment(graph):
    """Align the explicit H₂ component removed by the heavy-atom sidecar parser."""
    from rdkit import Chem

    builder = runpy.run_path(str(Path(__file__).resolve().parents[2] / "platforms/local/pcqm_dft_geometry_sidecar.py"))
    archive = ARTIFACTS / "dft_geometry_source_20261121/pcqm4m-v2-train.sdf.tar.gz"
    _, text = next(builder["iter_records"](archive, HYDROGEN_ROW, HYDROGEN_ROW + 1))
    molecule = Chem.MolFromMolBlock(text, sanitize=False, removeHs=False)
    atoms = list(molecule.GetAtoms())
    keep = [i for i, atom in enumerate(atoms)
            if atom.GetAtomicNum() != 1 or all(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())]
    index = {i: j for j, i in enumerate(keep)}
    bonds = [(index[b.GetBeginAtomIdx()], index[b.GetEndAtomIdx()], int(b.GetBondTypeAsDouble()))
             for b in molecule.GetBonds() if b.GetBeginAtomIdx() in index and b.GetEndAtomIdx() in index]
    sdf_z = [atoms[i].GetAtomicNum() for i in keep]
    sdf_h = [sum(n.GetAtomicNum() == 1 and n.GetIdx() not in index for n in atoms[i].GetNeighbors()) for i in keep]
    g_z, g_h, charges = (graph.x[:, 0].numpy() + 1, graph.x[:, 4].numpy(), graph.x[:, 3].numpy() - 5)
    edges = graph.edge_index.numpy().T
    undirected = edges[:, 0] < edges[:, 1]
    g_bonds = np.column_stack((edges[undirected], graph.edge_attr[undirected, 0].numpy()))
    if len(keep) != graph.num_nodes or len(bonds) != len(g_bonds) or np.any(charges):
        raise ValueError("Official H₂ record differs from fixed graph")
    order_by_pair = {tuple(sorted((a, b))): order for a, b, order in bonds}
    skeleton = builder["labelled_skeleton"]
    neutrals = np.zeros(len(keep), dtype=np.int16)
    sdf, fixed = skeleton(sdf_z, sdf_h, neutrals, bonds), skeleton(g_z, g_h, neutrals, g_bonds)
    matching = [match for match in sdf.GetSubstructMatches(fixed, uniquify=False)
                if builder["orders_agree"](order_by_pair, g_bonds, match)]
    mapping = [keep[i] for i in min(matching)]
    xyz = molecule.GetConformer().GetPositions()[mapping].astype(np.float32)
    proof = dict(source_idx=HYDROGEN_ROW, sdf_record_sha256=hashlib.sha256(text.encode("ascii")).hexdigest(),
                 sdf_atom_index=mapping, aligned_isomorphisms=len(matching))
    return torch.from_numpy(xyz), proof


def extract_shard(model, recipe, graphs, projection, ptr, molecules, atoms, errors, shard):
    captured, final = [], []

    def capture(layer):
        def hook(_, __, result):
            real_atoms = result[0][:, 1:]
            captured.append(normalize(torch.bmm(pool, real_atoms).squeeze(1), dim=-1))
            if layer == LAYERS[-1]:
                final.append(normalize(real_atoms[real] @ projection, dim=-1))
        return hook

    hooks = [model.blocks[layer - 1].register_forward_hook(capture(layer)) for layer in LAYERS]
    ordered = sorted(graphs, key=lambda graph: graph.num_nodes)
    try:
        for step, cpu in enumerate(DataLoader(ordered, batch_size=128, shuffle=False)):
            batch = copy(cpu)
            for field in EXTRA_FIELDS:
                del batch[field]
            batch = prepare_layout(batch).to("cuda", *MODEL_FIELDS)
            real = batch.execution_layout["mask"]
            pool = (real.float() / real.sum(1, keepdim=True)).unsqueeze(1)
            rows = cpu.source_idx.numpy()
            for modality, with_geometry in enumerate((False, True)):
                if with_geometry:
                    for field in EXTRA_FIELDS:
                        batch[field] = cpu[field].cuda()
                    valid = batch.dft_valid.view(-1)
                    set_inputs(model, batch, valid, torch.zeros_like(valid))
                try:
                    prediction = prepared_forward(model, batch)
                finally:
                    clear_inputs(model)
                predictions = prediction.double().cpu().numpy() * recipe.target_std_eV + recipe.target_mean_eV
                errors[rows, modality] = np.abs(predictions - cpu.y.numpy().reshape(-1))
                pooled = torch.stack(captured, dim=1).half().cpu().numpy()
                packed = final.pop().half().cpu().numpy()
                captured.clear()
                if not np.isfinite(pooled).all() or not np.isfinite(packed).all():
                    raise ValueError(f"Non-finite teacher embeddings in shard {shard}")
                molecules[modality][rows] = pooled
                destinations = np.repeat(ptr[rows] - cpu.ptr[:-1].numpy(), cpu.ptr.diff().numpy())
                atoms[modality][destinations + np.arange(len(packed))] = packed
            if step % 100 == 0:
                print(f"Paired teacher shard {shard + 1}/10 batch {step + 1}/{(SHARD_ROWS + 127) // 128}", flush=True)
    finally:
        for hook in hooks:
            hook.remove()


def describe(directory, names, **manifest):
    files = {name: dict(bytes=(directory / name).stat().st_size, sha256=sha(directory / name)) for name in names}
    atomic_json_write(dict(**manifest, files=files), directory / "target_manifest.json")


def main(output):
    started = time.monotonic()
    torch.set_num_threads(4)
    configure_fp32_determinism(0)
    model, recipe, provenance = load_teacher()
    manifest = read(SIDECAR / "manifest.json")
    if (manifest["status"], manifest["rows"]["source_idx_stop"], manifest["source"]["archive_sha256"]) != (
            "complete", ROWS, DFT_SHA):
        raise ValueError("Official DFT sidecar provenance differs")
    sizes = np.concatenate([shard["atom_offsets"].diff().numpy() for shard in geometry_shards(manifest)])
    ptr = np.r_[0, sizes.cumsum()]
    if len(sizes) != ROWS or (sizes <= 0).any():
        raise ValueError("Official DFT sidecar row/atom coverage differs")
    full, q1 = output / "full", output / "q1"
    full.mkdir(parents=True, exist_ok=True)
    q1.mkdir(exist_ok=True)
    journal = output / "extraction_progress.json"
    mode = "r+" if journal.exists() else "w+"
    if mode == "r+":
        matrix = np.load(full / "projection.npy")
    else:
        matrix = np.linalg.qr(np.random.default_rng(SEED).standard_normal((WIDTH, ATOM_WIDTH)))[0].astype(np.float32)
        np.save(full / "projection.npy", matrix)
    np.save(q1 / "projection.npy", matrix)
    projection = torch.from_numpy(matrix).cuda()
    molecules = [np.lib.format.open_memmap(full / f"molecules_{m}.npy", mode=mode, dtype=np.float16,
                 shape=(ROWS, len(LAYERS), WIDTH)) for m in ("2d", "3d")]
    atoms = [np.lib.format.open_memmap(full / f"atoms_{m}.npy", mode=mode, dtype=np.float16,
             shape=(ptr[-1], ATOM_WIDTH)) for m in ("2d", "3d")]
    errors = np.lib.format.open_memmap(output / "teacher_errors.npy", mode=mode, dtype=np.float64, shape=(ROWS, 2))
    alignment = read(journal) if mode == "r+" else []
    recovery_path = output / "official_dft_alignment.json"
    with torch.inference_mode():
        for i, geometry in enumerate(geometry_shards(manifest)):
            if i < len(alignment):
                continue
            entry = manifest["topology"][i]
            source = TOPOLOGY / entry["file"]
            if sha(source) != entry["sha256"]:
                raise ValueError(f"Frozen topology bytes differ: {source}")
            graphs = list(load_packed_topology_shard(source))
            offsets = geometry["atom_offsets"].tolist()
            if len(graphs) != SHARD_ROWS:
                raise ValueError(f"Unexpected topology shard length: {source}")
            for j, graph in enumerate(graphs):
                a, b = offsets[j:j + 2]
                if int(graph.source_idx) != i * SHARD_ROWS + j or b - a != graph.num_nodes:
                    raise ValueError(f"DFT and topology alignment differs: shard {i}, row {j}")
                graph.dft_pos = geometry["pos"][a:b]
                graph.dft_valid = geometry["valid"][j:j + 1]
                if int(graph.source_idx) == HYDROGEN_ROW:
                    graph.dft_pos, proof = recover_hydrogen_fragment(graph)
                    graph.dft_valid = torch.ones_like(graph.dft_valid)
                    atomic_json_write(proof, recovery_path)
                    print(f"Aligned official DFT H2 fragment for row {HYDROGEN_ROW}", flush=True)
            digest = topology_digest(graphs)
            extract_shard(model, recipe, graphs, projection, ptr, molecules, atoms, errors, i)
            for array in (*molecules, *atoms, errors):
                array.flush()
            alignment.append(digest)
            atomic_json_write(alignment, journal)
            del graphs
    e2, e3 = errors.T
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite paired prediction errors")
    gain = e2 - e3
    eligible = np.flatnonzero((gain > 0) & (e3 <= MAX_3D_ERROR_EV))
    if len(eligible) < ACTIVE:
        raise ValueError(f"Only {len(eligible)} training rows meet Q1 selection")
    ranked = eligible[np.argsort(-gain[eligible], kind="stable")[:ACTIVE]]
    selected = np.sort(ranked).astype(np.int32)
    sparse_ptr = np.r_[0, sizes[selected].cumsum()]
    np.savez(full / "rows.npz", atom_ptr=ptr, q1_source_idx=selected, e_2d=e2, e_3d=e3)
    np.savez(q1 / "rows.npz", source_idx=selected, atom_ptr=sparse_ptr)
    np.save(q1 / "molecules_q1.npy", molecules[1][selected])
    compact_atoms = np.lib.format.open_memmap(q1 / "atoms_q1.npy", mode="w+", dtype=np.float16,
                                             shape=(sparse_ptr[-1], ATOM_WIDTH))
    for row, start, stop in zip(selected, sparse_ptr[:-1], sparse_ptr[1:], strict=True):
        compact_atoms[start:stop] = atoms[1][ptr[row]:ptr[row + 1]]
    compact_atoms.flush()
    stats = dict(selected_rows=ACTIVE, eligible_rows=len(eligible), threshold_eV=float(gain[ranked[-1]]),
                 mean_e_2d_eV=float(e2[selected].mean()), mean_e_3d_eV=float(e3[selected].mean()),
                 net_gain_captured_pct=float(100 * gain[selected].sum() / gain.sum()),
                 positive_gain_captured_pct=float(100 * gain[selected].sum() / gain[gain > 0].sum()),
                 cohort_mean_e_2d_eV=float(e2.mean()), cohort_mean_e_3d_eV=float(e3.mean()))
    common = dict(format=FORMAT, teacher_checkpoint_sha256=TEACHER_SHA, teacher_source_commit=SOURCE,
                  teacher_recipe_sha256=provenance["recipe_sha256"], train_rows=[0, ROWS],
                  layers=LAYERS, atom_layer=LAYERS[-1], width=WIDTH, atom_width=ATOM_WIDTH, dtype="float16",
                  dft_archive_sha256=DFT_SHA, official_dft_rows=ROWS, dft_alignment_recovery=read(recovery_path),
                  fixed_topology_sha256=alignment, q1=stats)
    describe(full, ("rows.npz", "projection.npy", "molecules_2d.npy", "atoms_2d.npy",
                    "molecules_3d.npy", "atoms_3d.npy"), bank="full", target_rows=ROWS, **common)
    describe(q1, ("rows.npz", "projection.npy", "molecules_q1.npy", "atoms_q1.npy"),
             bank="q1", target_rows=ACTIVE, full_manifest_sha256=sha(full / "target_manifest.json"), **common)
    atomic_json_write(dict(**stats, seconds=time.monotonic() - started,
                           peak_reserved_bytes=torch.cuda.max_memory_reserved()), output / "extraction.json")
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
