"""Build and pack the fixed cellular-complex training prefix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
from itertools import islice
from multiprocessing import get_context
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cells import graph_at
from molgap import demol_cin
from molgap.demol_cin import extract_cellular_complex
from molgap.packed_graph_dataset import PackedGraphDataset
from molgap.training_reproducibility import atomic_json, atomic_torch_save, sha256_file
from packed_cells import FORMAT, GROUPS, INDEX_BASES, SHARD_ROWS, SHARDS, SPSE_SCALE, compact_spse
from packed_store import FORMAT as TOPOLOGY_FORMAT, ROWS, training_store_path
from run_support import BOUNDARY, ims_path, lock_output, peak_host_bytes

SOURCE = BOUNDARY / "molgap-gptrans-p1-full-20261201/data/ogb-train-full/store/topology/train"
CELLS_NAME = "pcqm_325m_minustail_cells.pt"


def digest_rows(digest, nodes, atoms):
    # Include row boundaries, so identical concatenated bytes cannot mask a
    # different subdivision into molecules.
    digest.update(nodes.numpy().astype("<i4", copy=False).tobytes())
    digest.update(atoms.to(torch.uint8).contiguous().numpy().tobytes())


def open_fields(stack, root):
    return {name: stack.enter_context((root / f"{name}.bin").open("wb"))
            for fields in GROUPS.values() for name in fields}


def mapped_fields(root, counts):
    return {name: (torch.from_file(str(root / f"{name}.bin"), size=counts[group] * (width or 1),
                                   dtype=torch.int16) if counts[group] else torch.empty(0, dtype=torch.int16)
                   ).reshape((counts[group], width) if width else (counts[group],))
            for group, fields in GROUPS.items() for name, width in fields.items()}


def build_shard(job):
    source, path, shard, take, extractor_sha = job
    start = shard * SHARD_ROWS
    if source.resolve(strict=True) != source:
        raise ValueError(f"Topology shard resolves to a different path: {source}")
    source_sha = sha256_file(source)
    identity = dict(format=FORMAT, shard=shard, rows=take, source_sha256=source_sha, extractor_sha256=extractor_sha)
    if path.is_file():
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if saved["identity"] == identity:
            return dict(path=str(path), cache_sha256=sha256_file(path), **identity)
        del saved

    pack = PackedGraphDataset(source, mmap=True)
    data = pack._data
    expected = torch.arange(start, start + SHARD_ROWS)
    if not torch.equal(data.source_idx.reshape(-1).long(), expected) or len(pack) != SHARD_ROWS:
        raise ValueError(f"Source coverage differs from [{start}, {start + SHARD_ROWS}): {source}")
    spans = {name: pack.slices[name][:take + 1].tolist() for name in ("x", "edge_index")}
    atom_bytes = data.x[:spans["x"][-1]]
    if not torch.equal(atom_bytes.to(torch.uint8).to(atom_bytes.dtype), atom_bytes):
        raise ValueError(f"Atom categories exceed uint8: {source}")
    atom_hash = hashlib.sha256()
    digest_rows(atom_hash, torch.diff(pack.slices["x"][:take + 1]), atom_bytes)

    pointers = {group: [0] for group in GROUPS}
    error = half_error = 0.0
    graphs = (extract_cellular_complex(graph_at(data, spans, row)) for row in range(take))
    with TemporaryDirectory(prefix=f".raw-{shard:04d}-", dir=path.parent) as tmp:
        raw = Path(tmp)
        with ExitStack() as stack:
            streams = open_fields(stack, raw)
            for block_start in range(0, take, 256):
                block = list(islice(graphs, min(256, take - block_start)))
                for group, fields in GROUPS.items():
                    first = next(iter(fields))
                    dim = 1 if len(INDEX_BASES.get(first, ())) == 2 else 0
                    pointers[group].extend(np.cumsum([g[first].size(dim) for g in block])
                                           + pointers[group][-1])
                    for name in fields:
                        if len(INDEX_BASES.get(name, ())) == 2:
                            value = torch.cat([g[name].T for g in block])
                        else:
                            value = torch.cat([g[name] for g in block])
                        if name.endswith("_spse"):
                            compact, diff, half_diff = compact_spse(value)
                            error, half_error = max(error, diff), max(half_error, half_diff)
                        else:
                            compact = value.short()
                            if not torch.equal(compact.long(), value):
                                raise ValueError(f"Lossy int16 index or feature in {source}: {name}")
                        streams[name].write(compact.contiguous().numpy().tobytes())
        del graphs, data, pack, atom_bytes
        offsets = {group: torch.tensor(ptr, dtype=torch.int32) for group, ptr in pointers.items()}
        counts = {group: ptr[-1] for group, ptr in pointers.items()}
        atomic_torch_save(path, dict(identity=identity, atom_order_sha256=atom_hash.hexdigest(),
                                    offsets=offsets, values=mapped_fields(raw, counts),
                                    spse_max_abs_error=error, native_fp16_max_abs_error=half_error))
    return dict(path=str(path), cache_sha256=sha256_file(path), **identity)


def pack_shards(records, store, store_sha, output, rows):
    cell_atom_hash, topology_atom_hash = hashlib.sha256(), hashlib.sha256()
    offsets = {group: torch.empty(rows + 1, dtype=torch.int32) for group in GROUPS if group != "atom"}
    for ptr in offsets.values():
        ptr[0] = 0
    counts = dict.fromkeys(GROUPS, 0)
    error = half_error = 0.0
    start = 0
    with TemporaryDirectory(prefix=".pack-", dir=output) as tmp:
        raw = Path(tmp)
        with ExitStack() as stack:
            streams = open_fields(stack, raw)
            for record in records:
                path = Path(record["path"])
                shard = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                stop = start + record["rows"]
                nodes = store["node_ptr"][start:stop + 1]
                atom_start, atom_stop = int(nodes[0]), int(nodes[-1])
                ptr = shard["offsets"]["atom"]
                if ptr.shape != nodes.shape or not torch.equal(ptr.long(), nodes - atom_start):
                    raise ValueError(f"Cell atom row boundaries differ from the packed topology in {path.name}")
                topology_hash = hashlib.sha256()
                digest_rows(topology_hash, nodes.diff(), store["all_x"][atom_start:atom_stop])
                cell_atom_hash.update(bytes.fromhex(shard["atom_order_sha256"]))
                topology_atom_hash.update(topology_hash.digest())
                if shard["atom_order_sha256"] != topology_hash.hexdigest():
                    raise ValueError(f"Cell atom order differs from the packed topology in {path.name}")
                for group, fields in GROUPS.items():
                    local = shard["offsets"][group]
                    size = int(local[-1])
                    if group != "atom":
                        if counts[group] + size > torch.iinfo(torch.int32).max:
                            raise ValueError(f"{group} offsets exceed int32")
                        offsets[group][start + 1:stop + 1] = local[1:] + counts[group]
                    for name in fields:
                        streams[name].write(memoryview(shard["values"][name].numpy()).cast("B")
                                            if shard["values"][name].numel() else b"")
                    counts[group] += size
                error = max(error, shard["spse_max_abs_error"])
                half_error = max(half_error, shard["native_fp16_max_abs_error"])
                start = stop
                del shard
        if start != rows or cell_atom_hash.digest() != topology_atom_hash.digest() or error > 5e-4:
            raise ValueError("Packed cell coverage, atom order, or SPSE precision check failed")
        path = ims_path(output / CELLS_NAME, output=True)
        atomic_torch_save(path, dict(format=FORMAT, rows=rows, spse_scale=SPSE_SCALE, offsets=offsets,
                                    values=mapped_fields(raw, counts)))
    return dict(format=FORMAT, rows=rows, source_idx_start=0, source_idx_stop=rows,
                tail_holdout_excluded=True, atom_order_sha256=cell_atom_hash.hexdigest(),
                packed_atom_order_sha256=topology_atom_hash.hexdigest(), store_pt_sha256=store_sha,
                cells_sha256=sha256_file(path), cells_bytes=path.stat().st_size, counts=counts,
                spse_scale=SPSE_SCALE, spse_max_abs_error=error, native_fp16_max_abs_error=half_error,
                shards=[{k: v for k, v in record.items() if k != "path"} for record in records],
                builder_parent_peak_host_bytes=peak_host_bytes())


def build(topology_dir, store_path, store_manifest, output, workers, max_shards=SHARDS, max_rows=None):
    if not 1 <= max_shards <= SHARDS or not 1 <= workers <= 64 or (sys.platform == "win32" and workers != 1):
        raise ValueError("Use 1–65 training shards and 1–64 workers (one on Windows)")
    rows = max_shards * SHARD_ROWS if max_rows is None else max_rows
    if not 1 <= rows <= max_shards * SHARD_ROWS:
        raise ValueError("Requested coverage is outside the authorized training prefix")
    topology_dir, store_path, store_manifest = map(ims_path, (topology_dir, store_path, store_manifest))
    topology_dir = topology_dir.resolve(strict=True)
    if topology_dir.parts[-3:] != ("store", "topology", "train"):
        raise ValueError(f"Expected the topology training directory: {topology_dir}")
    store_path = training_store_path(store_path)
    info = json.loads(store_manifest.read_bytes())
    if (info["format"] != TOPOLOGY_FORMAT or info["rows"] != ROWS or info["source_idx_start"] != 0
            or info["source_idx_stop"] != ROWS or info["shards"] != SHARDS
            or info["tail_holdout_excluded"] is not True):
        raise ValueError("Manifest does not describe the authorized packed training prefix")
    store_sha = sha256_file(store_path)
    if store_sha != info["store_pt_sha256"]:
        raise ValueError("Packed topology SHA-256 mismatch")
    torch.set_num_threads(1)
    # Include the encoder in the cache identity, so old quantization cannot be reused.
    extractor_sha = hashlib.sha256(
        (sha256_file(Path(demol_cin.__file__)) + sha256_file(Path(__file__))
         + sha256_file(Path(__file__).with_name("packed_cells.py"))).encode("ascii")).hexdigest()
    with lock_output(output):
        manifest = ims_path(output / "cells_manifest.json", output=True)
        cache = ims_path(output / "shards", output=True)
        cache.mkdir(exist_ok=True)
        jobs = [
            (ims_path(topology_dir / f"train_shard_{shard:04d}.pt"),
             ims_path(cache / f"cells_{shard:04d}_{take:05d}.pt", output=True), shard, take, extractor_sha)
            for shard, start in enumerate(range(0, rows, SHARD_ROWS))
            for take in (min(SHARD_ROWS, rows - start),)
        ]
        if workers == 1:
            records = list(map(build_shard, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                                     initializer=torch.set_num_threads, initargs=(1,)) as pool:
                records = list(pool.map(build_shard, jobs))
        if manifest.is_file():
            old = json.loads(manifest.read_bytes())
            if (old["store_pt_sha256"] != store_sha or
                    old["shards"] != [{k: v for k, v in record.items() if k != "path"} for record in records] or
                    old["cells_sha256"] != sha256_file(ims_path(output / CELLS_NAME, output=True))):
                raise ValueError("Existing packed output has a different identity or digest")
            return old
        store = torch.load(store_path, map_location="cpu", mmap=True, weights_only=True)
        result = pack_shards(records, store, store_sha, output, rows)
        atomic_json(manifest, result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", type=Path, default=SOURCE)
    for name in ("store", "manifest", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-shards", type=int, default=SHARDS)
    parser.add_argument("--max-rows", type=int, help="Build a shorter training-prefix fixture")
    args = parser.parse_args()
    result = build(args.topology, args.store, args.manifest, args.output, args.workers, args.max_shards, args.max_rows)
    print(json.dumps({k: v for k, v in result.items() if k != "shards"}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
