"""Re-extract precisely 100K official SDF rows with the original P1 aligner."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
import torch

from molgap.distillation import atomic_json_write

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohorts import COORD_FILES, DFT_ARCHIVE_SHA, FORMAT, TRAIN, TRAIN_ROWS, fixed_shard, sha256_file
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "platforms" / "local"))
from pcqm_dft_geometry_sidecar import (CHUNK, CLASS_NAMES, MEMBER, SHARD_FORMAT, SHARD_ROWS,
                                       align_chunk, iter_records, row_tasks)


def extract(train, archive, prior, output, workers):
    torch.set_num_threads(2)
    old = json.loads((prior / "manifest.json").read_bytes())
    if old["source"]["archive_sha256"] != DFT_ARCHIVE_SHA or old["mapping"] != "chem-labelled-v2":
        raise ValueError("Expected previously verified official SDF and P1 aligner")
    records = iter_records(archive, 0, TRAIN_ROWS)
    counts = Counter()
    positions, elements, sizes, p1_shards = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, file in enumerate(TRAIN):
            fixed = fixed_shard(train, file)
            data, slices = fixed._data, fixed.slices
            start = k * SHARD_ROWS
            expected = torch.arange(start, start + SHARD_ROWS)
            prior_record = old["shards"][k]
            old_path = prior / prior_record["file"]
            if sha256_file(old_path) != prior_record["sha256"]:
                raise ValueError("Retained P1 shard hash differs")
            old_shard = torch.load(old_path, weights_only=True, map_location="cpu")
            offsets = slices["x"].numpy()
            if (old_shard["format"] != SHARD_FORMAT or not old_shard["valid"].all()
                    or not torch.equal(data.source_idx.reshape(-1), expected)
                    or not torch.equal(old_shard["source_idx"].reshape(-1), expected)
                    or not np.array_equal(old_shard["atom_offsets"].numpy(), offsets)):
                raise ValueError("Retained P1 rows or atom counts differ from the fixed graphs")
            fresh = np.empty((offsets[-1], 3), dtype=np.float32)
            for begin in range(start, start + SHARD_ROWS, workers * CHUNK):
                pending = []
                for base in range(begin, min(begin + workers * CHUNK, start + SHARD_ROWS), CHUNK):
                    chunk = list(islice(records, CHUNK))
                    if [r for r, _ in chunk] != list(range(base, base + CHUNK)):
                        raise ValueError("Official SDF row order differs")
                    tasks = row_tasks(data, slices, base, base + CHUNK, [t for _, t in chunk])
                    pending.append((base - start, pool.submit(align_chunk, tasks)))
                for first, future in pending:
                    for i, (code, pos, (flags, _)) in enumerate(future.result(), first):
                        a, b = offsets[i:i + 2]
                        if pos is None or pos.shape != (b - a, 3) or not np.isfinite(pos).all():
                            raise ValueError(f"SDF alignment failed at row {start + i}: {CLASS_NAMES[code]}")
                        fresh[a:b] = pos
                        counts[CLASS_NAMES[code]] += 1
                        counts.update(flags)
            if not np.array_equal(fresh, old_shard["pos"].numpy()):
                raise ValueError("Exact coordinates differ from the verified P1 sidecar")
            positions.append(fresh)
            elements.append((data.x[:, 0].numpy() + 1).astype(np.uint8))
            sizes.append(np.diff(offsets))
            p1_shards.append(prior_record["sha256"])
            print(f"Aligned and matched P1 coordinates for [{start}, {start + SHARD_ROWS})", flush=True)
    records.close()
    offsets = np.r_[0, np.concatenate(sizes).cumsum()]
    output.mkdir(parents=True, exist_ok=True)
    payload = output / COORD_FILES[1]
    np.savez_compressed(payload, source_idx=np.arange(TRAIN_ROWS, dtype=np.int32), ptr=offsets,
                        elements=np.concatenate(elements), pos=np.concatenate(positions))
    result = dict(format=FORMAT, source=dict(archive_name=archive.name, archive_sha256=DFT_ARCHIVE_SHA,
                  archive_sha_provenance="previously verified P1 archive", member=MEMBER),
                  rows=[0, TRAIN_ROWS], atoms=int(offsets[-1]), alignment=dict(counts),
                  atom_count_mismatches=0, element_order_mismatches=0, p1_coordinates_exact=True,
                  p1_shard_sha256=p1_shards, fixed_train=TRAIN,
                  sha256=sha256_file(payload), bytes=payload.stat().st_size)
    atomic_json_write(result, output / COORD_FILES[0])
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "archive", "prior", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    extract(**vars(parser.parse_args()))
