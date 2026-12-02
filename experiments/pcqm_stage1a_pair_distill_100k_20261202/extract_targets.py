"""Extract train-only targets with the retained frozen P1 probe runtime."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROBE = Path("D:/molgap-artifacts/stage1a_p1_frozen_probe_20261202")
sys.path.insert(0, str(PROBE))
import extract as probe
from extract import (torch, normalize, DataLoader, prepare_layout, prepared_forward, MODEL_FIELDS,
                     EXTRA_FIELDS, clear_inputs, set_inputs, sha, read_json)

from molgap.distillation import atomic_json_write

STOP = 100_000
SIDECAR = Path("D:/molgap-artifacts/dft_sidecar_500k_v3_20261121")


def load_graphs():
    manifest = read_json(SIDECAR / "manifest.json")
    replay = read_json(PROBE / "inference.json")
    assert manifest["status"] == "complete"
    assert manifest["source"]["archive_sha256"] == replay["dft_archive_sha256"]
    graphs, pairs = [], []
    for i in range(2):
        topology, record = manifest["topology"][i], manifest["shards"][i]
        topology_file, sidecar = probe.DATA / topology["file"], SIDECAR / record["file"]
        assert sha(topology_file) == topology["sha256"] and sha(sidecar) == record["sha256"]
        geometry = torch.load(sidecar, weights_only=True, map_location="cpu")
        assert geometry["format"] == probe.SHARD_FORMAT
        expected = torch.arange(i * 50_000, (i + 1) * 50_000)
        assert torch.equal(geometry["source_idx"], expected) and geometry["valid"].all()
        assert torch.isfinite(geometry["pos"]).all()
        for j, graph in enumerate(probe.load_packed_topology_shard(topology_file)):
            assert int(graph.source_idx) == int(expected[j]) and "dft_pos" not in graph
            a, b = map(int, geometry["atom_offsets"][j:j + 2])
            assert b - a == graph.num_nodes
            graph.dft_pos = geometry["pos"][a:b]
            graph.dft_valid = geometry["valid"][j:j + 1]
            adj = np.zeros((graph.num_nodes, graph.num_nodes), dtype=bool)
            adj[tuple(graph.edge_index.numpy())] = True
            assert np.array_equal(adj, adj.T) and not adj.diagonal().any()
            hops = [np.argwhere(np.triu(mask, 1)) for mask in (adj, (adj @ adj) & ~adj)]
            assert graph.num_nodes <= 256
            pairs.append(hops)
            graphs.append(graph)
    assert len(graphs) == STOP
    return graphs, pairs, manifest


def main(output):
    started = time.monotonic()
    probe.configure_fp32_determinism(0)
    torch.set_num_threads(4)
    ckpt = probe.RETRIEVED / "selected_model.pt"
    provenance = read_json(probe.RETRIEVED / "run_provenance.json")
    completion = read_json(probe.RETRIEVED / "completion_manifest.json")
    replay = read_json(PROBE / "inference.json")
    assert provenance["source_commit"] == completion["source_commit"] == replay["source_commit"]
    assert sha(probe.RECIPE) == provenance["recipe_sha256"] == replay["recipe_sha256"]
    assert sha(probe.INIT) == provenance["initial_state_sha256"]
    assert sha(ckpt) == completion["selected_model_sha256"] == replay["checkpoint_sha256"]
    assert completion["selection"] == "final-ema" and provenance["train_row_range"] == [0, 500_000]
    _, recipe = probe.read_recipe(probe.RECIPE)
    model, _ = probe.load_family_model(recipe, probe.INIT)
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu")["model"], strict=True)
    model.cuda().eval().requires_grad_(False)
    graphs, pairs, manifest = load_graphs()
    counts = np.asarray([[len(a), len(b)] for a, b in pairs], dtype=np.int32)
    ptr = np.r_[np.int32(0), counts.sum(1, dtype=np.int32).cumsum(dtype=np.int32)]
    endpoints = np.concatenate([p for hops in pairs for p in hops]).astype(np.uint8)
    cos = np.empty((int(ptr[-1]), 2), dtype=np.float16)
    graphs.sort(key=lambda graph: graph.num_nodes)
    captured = []
    hook = model.blocks[-1].register_forward_hook(lambda _, args, out: captured.append(out[0]))
    ids = []
    with torch.inference_mode():
        for step, cpu in enumerate(DataLoader(graphs, batch_size=128, shuffle=False)):
            batch = cpu.clone()
            for field in EXTRA_FIELDS:
                del batch[field]
            batch = prepare_layout(batch).to("cuda", *MODEL_FIELDS)
            real = batch.execution_layout["mask"]
            prepared_forward(model, batch)
            final2 = normalize(captured.pop()[:, 1:][real], dim=-1)
            for field in EXTRA_FIELDS:
                batch[field] = cpu[field].cuda()
            use3d = batch.dft_valid.reshape(-1)
            set_inputs(model, batch, use3d, torch.zeros_like(use3d))
            try:
                prepared_forward(model, batch)
            finally:
                clear_inputs(model)
            final3 = normalize(captured.pop()[:, 1:][real], dim=-1)
            packed = torch.stack([final2, final3]).cpu().numpy()
            for j, (row, begin, end) in enumerate(zip(cpu.source_idx.tolist(), cpu.ptr[:-1], cpu.ptr[1:])):
                ids.append(row)
                a, b = endpoints[ptr[row]:ptr[row + 1]].T
                h = packed[:, int(begin):int(end)]
                cos[ptr[row]:ptr[row + 1]] = np.einsum("dij,dij->id", h[:, a], h[:, b])
            if step % 100 == 0:
                print(f"{len(ids)}/{STOP} rows in {time.monotonic()-started:.1f}s", flush=True)
    hook.remove()
    assert np.array_equal(np.sort(ids), np.arange(STOP)) and np.isfinite(cos).all()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "pairs.npz"
    np.savez(archive, source_idx=np.arange(STOP, dtype=np.int32), ptr=ptr, hop1=counts[:, 0],
             endpoints=endpoints, cos_2d=cos[:, 0], cos_3d=cos[:, 1])
    result = dict(format="molgap-stage1a-paircos-v1", sha256=sha(archive), bytes=archive.stat().st_size,
                  rows=[0, STOP], pair_counts=counts.sum(0).tolist(), teacher_checkpoint_sha256=sha(ckpt),
                  teacher_source_commit=provenance["source_commit"], teacher_recipe_sha256=sha(probe.RECIPE),
                  teacher_train_rows=provenance["train_row_range"], layer=len(model.blocks),
                  topology=manifest["topology"][:2], geometry=manifest["shards"][:2],
                  gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-started)
    atomic_json_write(result, output / "pair_manifest.json")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
