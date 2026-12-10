"""Build resumable hydrogen geometry shards from the bounded PCQM4Mv2 train prefix."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from contextlib import contextmanager
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tarfile
import time
from typing import NamedTuple

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from rdkit import Chem
import torch

from molgap.training_reproducibility import atomic_json, atomic_torch_save, sha256_file
from platforms.local.pcqm_dft_geometry_sidecar import MAX_ROWS, MEMBER, SHARD_FORMAT, SHARD_ROWS, SIDECAR_FORMAT

SDF_SHA = "8690db7b573405e3dbd617482fe10092e18be2b86e4d8500c3892d301dd5817c"
FORMAT = "molgap-pcqm-dft-h-sidecar-v1"
COORD_TOLERANCE_A = 1e-3
PLANE_NORMAL_MIN = 1e-4
MEMORY_LIMIT = 7_500_000_000


# V2000 matching and H ordering from the validated 100K hydrogen sidecar builder.
class Molblock(NamedTuple):
    z: np.ndarray
    h_count: np.ndarray
    heavy_atoms: list[int]
    pos: np.ndarray
    bonds: list[tuple[int, int, int]]
    neighbors: list[list[int]]
    attachments: list[tuple[int, int]]


def parse_molblock(lines):
    """Retain raw SDF geometry plus the reference matcher's heavy-atom features."""
    # Adapted from platforms/local/pcqm_dft_geometry_sidecar.py.
    if len(lines) < 4 or not lines[3].rstrip().endswith(b"V2000"):
        raise ValueError("expected a V2000 counts line")
    n_atoms, n_bonds = int(lines[3][0:3]), int(lines[3][3:6])
    bond_start = 4 + n_atoms
    if len(lines) < bond_start + n_bonds:
        raise ValueError("truncated V2000 atom or bond block")

    symbols, positions = [], []
    for line in lines[4:bond_start]:
        x, y, z, symbol, *_ = line.split()
        symbols.append(symbol)
        positions.append((float(x), float(y), float(z)))
    heavy_atoms = [i for i, symbol in enumerate(symbols) if symbol != b"H"]
    heavy_index = {atom: i for i, atom in enumerate(heavy_atoms)}
    table = Chem.GetPeriodicTable()
    z = np.array([table.GetAtomicNumber(symbols[i].decode("ascii")) for i in heavy_atoms], dtype=np.int16)
    h_count = np.zeros(len(heavy_atoms), dtype=np.int16)
    neighbors = [[] for _ in symbols]
    bonds, attachments = [], []
    for line in lines[bond_start:bond_start + n_bonds]:
        a, b, order = int(line[0:3]) - 1, int(line[3:6]) - 1, int(line[6:9])
        if not (0 <= a < n_atoms and 0 <= b < n_atoms):
            raise ValueError(f"invalid V2000 bond endpoints {a + 1}, {b + 1}")
        neighbors[a].append(b)
        neighbors[b].append(a)
        if a in heavy_index and b in heavy_index:
            ia, ib = heavy_index[a], heavy_index[b]
            bonds.append((min(ia, ib), max(ia, ib), order))
        else:
            for h, parent in ((a, b), (b, a)):
                if parent in heavy_index and symbols[h] == b"H":
                    local_parent = heavy_index[parent]
                    h_count[local_parent] += 1
                    attachments.append((h, local_parent))
    pos = np.array(positions, dtype=np.float32).reshape(-1, 3)
    return Molblock(z, h_count, heavy_atoms, pos, sorted(bonds), neighbors, attachments)


def labelled_skeleton(z, h_count, bonds):
    """Encode the reference matcher's neutralized atom labels as RDKit isotopes."""
    molecule = Chem.RWMol()
    for zi, h in zip(z, h_count):
        atom = Chem.Atom(int(zi))
        atom.SetIsotope(int(zi) * 1000 + int(h) * 20 + 10)
        molecule.AddAtom(atom)
    for a, b, _ in bonds:
        molecule.AddBond(int(a), int(b), Chem.BondType.SINGLE)
    return molecule


def orders_agree(order_by_pair, graph_bonds, match):
    return all(t == 3 or order_by_pair[tuple(sorted((match[a], match[b])))] == t + 1
               for a, b, t in graph_bonds)


def match_heavy_atoms(sdf, gz, gh, gq, gb):
    """Apply the reference identity/isomorphism matcher and return fixed-to-SDF indices."""
    n = len(gz)
    if len(sdf.z) != n or sorted(sdf.z.tolist()) != sorted(gz.tolist()):
        return None
    # The reference neutralizes both atom labels and allows any order on bonds
    # touching a charged topology atom to accommodate OpenBabel's valence forms.
    wild = gq != 0
    graph_bonds = sorted((a, b, 3 if wild[a] or wild[b] else t) for a, b, t in gb.tolist())
    if len(sdf.bonds) != len(graph_bonds):
        return None
    order_by_pair = {(a, b): order for a, b, order in sdf.bonds}
    if (np.array_equal(sdf.z, gz) and np.array_equal(sdf.h_count, gh)
            and [bond[:2] for bond in sdf.bonds] == [bond[:2] for bond in graph_bonds]
            and orders_agree(order_by_pair, graph_bonds, range(n))):
        return np.arange(n, dtype=np.intp)

    target = labelled_skeleton(sdf.z, sdf.h_count, sdf.bonds)
    params = Chem.SubstructMatchParameters()
    params.maxMatches = 1
    params.setExtraFinalCheck(lambda mol, match: orders_agree(order_by_pair, graph_bonds, match))
    match = target.GetSubstructMatch(labelled_skeleton(gz, gh, graph_bonds), params)
    return np.array(match, dtype=np.intp) if len(match) == n else None


def fill_pyramidalization(sdf, fixed_atoms, distances, valid):
    centers = [i for i, atom in enumerate(fixed_atoms) if len(sdf.neighbors[atom]) == 3]
    if not centers:
        return
    neighbor_pos = sdf.pos[[sdf.neighbors[fixed_atoms[i]] for i in centers]]
    origin = neighbor_pos[:, 0]
    normal = np.cross(neighbor_pos[:, 1] - origin, neighbor_pos[:, 2] - origin)
    norm = np.linalg.norm(normal, axis=1)
    centers = np.asarray(centers, dtype=np.intp)
    defined = norm > 0
    center_idx = centers[defined]
    displacement = sdf.pos[fixed_atoms[center_idx]] - origin[defined]
    distances[center_idx] = np.abs(np.sum(displacement * normal[defined], axis=1)) / norm[defined]
    valid[centers[norm > PLANE_NORMAL_MIN]] = True



def read_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def output_writer(directory):
    """One writer per output directory, including when a paused run is restarted."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def memory_sample():
    if sys.platform == "win32":
        import psutil

        return "rss_bytes", psutil.Process().memory_info().rss
    import resource

    return "ru_maxrss_bytes", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


_worker_memory = None
_worker_slot = None


def init_worker(memory):
    global _worker_memory, _worker_slot
    _worker_memory = memory
    with memory.get_lock():
        _worker_slot = next(i for i in range(1, len(memory)) if memory[i] == 0)
        memory[_worker_slot] = memory_sample()[1]


def guard_memory(workers=None):
    name, rss = memory_sample()
    if _worker_memory is not None:
        workers, slot = _worker_memory, _worker_slot
    else:
        slot = 0
    total = rss
    if workers is not None:
        with workers.get_lock():
            workers[slot] = max(rss, workers[slot])
            total = sum(workers)
    if sys.platform.startswith("linux") and total > MEMORY_LIMIT:
        raise MemoryError(f"Hydrogen build RSS bound {total:,} exceeds {MEMORY_LIMIT:,} bytes")
    return {name: rss, "parent_plus_worker_memory_bytes": total}


def shard_paths(topology, sidecar, stop):
    count = (stop + SHARD_ROWS - 1) // SHARD_ROWS
    heavy = read_json(sidecar / "manifest.json")
    records = read_json(topology / "manifest.json")["assets"]["topology"][:count]
    if (heavy["format"] != SIDECAR_FORMAT or heavy["status"] != "complete"
            or heavy["source"]["archive_sha256"] != SDF_SHA or heavy["rows"]["source_idx_start"] != 0
            or not stop <= heavy["rows"]["source_idx_stop"] <= MAX_ROWS or len(records) != count
            or len(heavy["shards"]) < count or len(heavy["topology"]) < count):
        raise ValueError("Heavy sidecar does not cover the authorized SDF train prefix")
    for k, graph in enumerate(records):
        start, end = k * SHARD_ROWS, (k + 1) * SHARD_ROWS
        graph_file = f"store/topology/train/train_shard_{k:04d}.pt"
        heavy_file = f"shard_{k:04d}.pt"
        ref, shard = heavy["topology"][k], heavy["shards"][k]
        if ((graph["role"], graph["file"], graph["source_idx_min"], graph["source_idx_max"], graph["rows"])
                != ("train", graph_file, start, end - 1, SHARD_ROWS)
                or (ref["file"], ref["sha256"]) != (graph_file, graph["sha256"])
                or (shard["file"], shard["source_idx_start"], shard["source_idx_stop"])
                != (heavy_file, start, end)):
            raise ValueError(f"Invalid topology or heavy sidecar coverage at shard {k}")
        yield (topology / graph_file, graph["sha256"], sidecar / heavy_file, shard["sha256"])


def read_shard(stream, start, stop, keep, workers):
    # Stop on the last authorized delimiter; the caller never requests the next record.
    raw = io.BytesIO() if keep else None
    peak = 0
    for row in range(start, stop):
        for line in stream:
            if raw is not None:
                raw.write(line)
            if line.startswith(b"$$$$"):
                break
        else:
            raise ValueError(f"SDF ended before the delimiter for row {row}")
        if row % 2000 == 0:
            peak = max(peak, guard_memory(workers)["parent_plus_worker_memory_bytes"])
    return raw, peak


def build_shard(raw, start, stop, inputs, path, identity):
    topology_path, topology_sha, dft_path, dft_sha = inputs
    for file, digest in ((topology_path, topology_sha), (dft_path, dft_sha)):
        if sha256_file(file) != digest:
            raise ValueError(f"Input shard digest differs at {file}")
    data, slices = torch.load(topology_path, map_location="cpu", weights_only=False, mmap=True)
    dft = torch.load(dft_path, map_location="cpu", weights_only=True, mmap=True)
    count = stop - start
    source_idx = np.arange(start, stop, dtype=np.int64)
    xs = slices["x"][:count + 1].numpy()
    ref_pos, ref_valid = dft["pos"][:xs[-1]].numpy(), dft["valid"][:count].numpy()
    if (dft["format"] != SHARD_FORMAT
            or not np.array_equal(source_idx, data.source_idx.view(-1)[:count].numpy())
            or not np.array_equal(source_idx, dft["source_idx"].view(-1)[:count].numpy())
            or xs.shape != (count + 1,) or xs[0] != 0 or np.any(np.diff(xs) <= 0)
            or not np.array_equal(xs, dft["atom_offsets"][:count + 1].numpy())
            or ref_pos.shape != (xs[-1], 3) or ref_valid.shape != (count,)
            or ref_valid.dtype != np.bool_ or not np.isfinite(ref_pos).all()):
        raise ValueError(f"Unaligned topology and heavy coordinates at source row {start}")

    x, es = data.x.numpy(), slices["edge_index"].numpy()
    edge_index, bond_type = data.edge_index.numpy(), data.edge_attr[:, 0].numpy()
    valid = np.zeros(count, dtype=bool)
    h_offsets = np.zeros(count + 1, dtype=np.int64)
    pyr_dist, pyr_valid = np.zeros(xs[-1], dtype=np.float16), np.zeros(xs[-1], dtype=bool)
    h_pos_parts = [np.empty((0, 3), dtype=np.float16)]
    h_parent_parts = [np.empty(0, dtype=np.int16)]
    h_polar_parts = [np.empty(0, dtype=bool)]
    max_diff = 0.0
    raw.seek(0)
    peak = 0
    for r in range(count):
        if r % 2000 == 0:
            peak = max(peak, memory_sample()[1])
            guard_memory()
        lines = []
        for line in raw:
            if line.startswith(b"$$$$"):
                break
            if ref_valid[r]:
                lines.append(line)
        h_offsets[r + 1] = h_offsets[r]
        if not ref_valid[r]:
            continue
        sdf = parse_molblock(lines)
        atoms = slice(xs[r], xs[r + 1])
        edges = slice(es[r], es[r + 1])
        features = x[atoms]
        gz = (features[:, 0] + 1).astype(np.int16)
        ei = edge_index[:, edges]
        if ei.size and ei.max() >= len(gz):
            ei = ei - xs[r]
        keep = ei[0] < ei[1]
        gb = np.column_stack((ei.T[keep], bond_type[edges][keep]))
        match = match_heavy_atoms(sdf, gz, features[:, 4], features[:, 3].astype(np.int16) - 5, gb)
        if match is None:
            continue
        fixed_atoms = np.asarray(sdf.heavy_atoms, dtype=np.intp)[match]
        diff = float(np.max(np.abs(sdf.pos[fixed_atoms] - ref_pos[atoms])))
        if not np.isfinite(diff) or diff > COORD_TOLERANCE_A:
            raise ValueError(f"Heavy-coordinate discrepancy {diff} A at source row {start + r}")
        max_diff = max(max_diff, diff)

        if sdf.attachments:
            h_atoms, sdf_parents = np.asarray(sdf.attachments, dtype=np.intp).T
            h_pos = sdf.pos[h_atoms]
            if len(set(h_atoms.tolist())) != len(h_atoms) or not np.isfinite(h_pos).all():
                continue
            sdf_to_fixed = np.empty_like(match)
            sdf_to_fixed[match] = np.arange(len(match), dtype=np.intp)
            parents = sdf_to_fixed[sdf_parents]
            h_pos_parts.append(h_pos.astype(np.float16))
            h_parent_parts.append(parents.astype(np.int16))
            h_polar_parts.append((gz[parents] == 7) | (gz[parents] == 8) | (gz[parents] == 16))
            h_offsets[r + 1] += len(parents)
        valid[r] = True
        fill_pyramidalization(sdf, fixed_atoms, pyr_dist[atoms], pyr_valid[atoms])

    drop = int((ref_valid & ~valid).sum())
    if np.any(valid & ~ref_valid) or drop * 1000 > count:
        raise ValueError(f"H validity exceeds the allowed drop at source row {start}: {drop}/{count}")
    payload = {
        "source_idx": source_idx, "valid": valid, "heavy_offsets": xs, "h_offsets": h_offsets,
        "h_pos": np.concatenate(h_pos_parts), "h_parent": np.concatenate(h_parent_parts),
        "h_polar": np.concatenate(h_polar_parts), "pyr_dist": pyr_dist, "pyr_valid": pyr_valid,
    }
    name, rss = memory_sample()
    peak = max(peak, rss)
    guard_memory()
    atomic_torch_save(path, {"format": FORMAT, **{key: torch.from_numpy(value) for key, value in payload.items()}})
    record = dict(file=path.name, sha256=sha256_file(path), source_idx_start=start, source_idx_stop=stop,
                  rows=count, valid_rows=int(valid.sum()), heavy_valid_rows=int(ref_valid.sum()),
                  hydrogen_count=int(h_offsets[-1]), max_diff=max_diff, identity=identity, **{name: peak})
    atomic_json(path.with_suffix(".json"), record)
    return record


def run_stream(sdf, inputs, stop, output, identity, pool=None, memory=None):
    records, pending = {}, deque()
    peak = 0

    def finish():
        nonlocal peak
        k, future = pending.popleft()
        while True:
            sample = guard_memory(memory)
            peak = max(peak, sample["parent_plus_worker_memory_bytes"])
            try:
                record = future.result(timeout=1)
                break
            except TimeoutError:
                continue
        records[k] = record
        print(json.dumps({"shard": k, "status": "built", **sample, **record}), flush=True)

    for k, refs in enumerate(inputs):
        if pool is not None and len(pending) == len(memory) - 1:
            finish()
        start, end = k * SHARD_ROWS, min(stop, (k + 1) * SHARD_ROWS)
        path = output / f"h_shard_{k:04d}.pt"
        meta = path.with_suffix(".json")
        saved = read_json(meta) if path.is_file() and meta.is_file() else None
        skip = (saved is not None and saved["identity"] == identity
                and (saved["file"], saved["source_idx_start"], saved["source_idx_stop"], saved["rows"])
                == (path.name, start, end, end - start) and saved["max_diff"] <= COORD_TOLERANCE_A
                and 0 <= (saved["heavy_valid_rows"] - saved["valid_rows"]) * 1000 <= end - start
                and sha256_file(path) == saved["sha256"])
        if not skip:
            # A manifest from an earlier invocation cannot vouch for a shard being repaired.
            (output / "h_manifest.json").unlink(missing_ok=True)
        raw, sample = read_shard(sdf, start, end, not skip, memory)
        peak = max(peak, sample)
        if skip:
            records[k] = saved
            print(json.dumps({"shard": k, "status": "skipped", **saved}), flush=True)
        elif pool is None:
            record = build_shard(raw, start, end, refs, path, identity)
            records[k] = record
            peak = max(peak, record[memory_sample()[0]])
            print(json.dumps({"shard": k, "status": "built", **record}), flush=True)
        else:
            pending.append((k, pool.submit(build_shard, raw, start, end, refs, path, identity)))
        del raw
    while pending:
        finish()
    peak = max(peak, guard_memory(memory)["parent_plus_worker_memory_bytes"])
    return [records[k] for k in range(len(inputs))], peak


def build(args):
    started = time.perf_counter()
    archive_stat = args.archive.stat()
    # Authenticate the compressed file as bytes; decode only the requested SDF prefix.
    if not args.skip_archive_sha and sha256_file(args.archive) != SDF_SHA:
        raise ValueError("Official train SDF archive digest differs")
    identity = dict(archive_sha256=SDF_SHA, archive_sha256_verified=not args.skip_archive_sha,
                    heavy_sidecar_manifest_sha256=sha256_file(args.sidecar / "manifest.json"),
                    topology_manifest_sha256=sha256_file(args.topology / "manifest.json"),
                    builder_sha256=sha256_file(Path(__file__)))
    if args.skip_archive_sha:
        identity["archive_stat_rehearsal"] = [archive_stat.st_size, archive_stat.st_mtime_ns]
    inputs = list(shard_paths(args.topology, args.sidecar, args.stop))
    manifest_path = args.output / "h_manifest.json"
    if manifest_path.is_file():
        previous = read_json(manifest_path)
        if previous["identity"] != identity or previous["rows"] != args.stop:
            raise ValueError("Use a new output directory for a different build identity")
    with tarfile.open(args.archive, "r|gz") as tar:
        for member in tar:
            if member.name != MEMBER:
                continue
            with tar.extractfile(member) as sdf:
                if args.workers == 1:
                    records, peak = run_stream(sdf, inputs, args.stop, args.output, identity)
                else:
                    ctx = mp.get_context("spawn" if sys.platform == "win32" else "fork")
                    memory = ctx.Array("q", args.workers + 1)
                    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                                             initargs=(memory,)) as pool:
                        pool.submit(os.getpid).result()  # Start Linux workers before allocating any shard data.
                        records, peak = run_stream(sdf, inputs, args.stop, args.output, identity, pool, memory)
            break
        else:
            raise ValueError(f"{MEMBER} is missing from {args.archive}")

    if len(records) != len(inputs) or records[-1]["source_idx_stop"] != args.stop:
        raise ValueError("Incomplete hydrogen shard coverage")
    manifest = dict(format=FORMAT, status="complete", rows=args.stop, source_idx_start=0,
                    source_idx_stop=args.stop, identity=identity, **identity, shards=records,
                    valid_rows=sum(r["valid_rows"] for r in records),
                    hydrogen_count=sum(r["hydrogen_count"] for r in records),
                    max_heavy_coord_discrepancy_A=max(r["max_diff"] for r in records))
    if not manifest_path.is_file() or manifest != previous:
        atomic_json(manifest_path, manifest)
    print(json.dumps({"status": "complete", "rows": args.stop, "shards": len(records),
                      "elapsed_seconds": time.perf_counter() - started, "sampled_memory_bytes": peak}), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "topology", "sidecar", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--stop", type=int, default=MAX_ROWS)
    parser.add_argument("--workers", type=int, default=1 if sys.platform == "win32" else 6)
    parser.add_argument("--skip-archive-sha", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.stop <= MAX_ROWS or args.workers < 1:
        parser.error(f"require 0 < --stop <= {MAX_ROWS} and at least one worker")
    if args.skip_archive_sha and args.stop == MAX_ROWS:
        parser.error("--skip-archive-sha is for bounded rehearsal only")
    torch.set_num_threads(1)
    with output_writer(args.output):
        return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
