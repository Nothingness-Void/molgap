"""Polar-H (N-H, O-H, S-H) overlay for the authorized training rows [0, 3,250,000), format molgap-polar-h-overlay-v1.

Same matching code as the 500K-era builder (polar-h-proof-20261215/build_polar_h_550k.py): each polar H of the official
DFT SDF is attached to the heavy atom at its parent's coordinates. Heavy positions come from the packed 3.25M store
(it holds only those rows) instead of the 550K sidecars. Rows from 3,250,000 on are the tail holdout: the SDF stream
stops before the first of them and no block of them is parsed. The run also checks every valid row's H count against
the graph's H counts, compares the first 550,000 rows with the existing 550K table and writes the full-scale batch
shape table (size-sorted, seed 42, batch 1024, nodes with polar H). CPU only, one thread, streaming.
"""
import argparse
import json
import os
import tarfile
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

ROWS = 3_250_000  # rows >= ROWS are tail_holdout_v1: never opened
CHUNK = 50_000
BATCH = 1024
SHAPE_SEED = 42
POLAR_Z = {"N": 7, "O": 8, "S": 16}
STORE = "D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207/pcqm_325m_minustail_store.pt"
MANIFEST = "D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207/kaggle_dataset/bundle_manifest.json"
SDF_TAR = "D:/molgap-artifacts/dft_geometry_source_20261121/pcqm4m-v2-train.sdf.tar.gz"
MEMBER = "pcqm4m-v2-train.sdf"
REFERENCE = "D:/molgap-artifacts/polar-h-proof-20261215/polar_h_550k.pt"


class Table:
    def __init__(self, store, rows):
        self.rows = rows
        self.x, self.pos = store["all_x"].numpy(), store["all_pos"].numpy()
        self.valid = store["all_valid"].numpy()
        self.xptr = store["node_ptr"].numpy()
        self.ptr = np.zeros(rows + 1, dtype=np.int64)
        self.parts, self.total = [], 0
        self.parent, self.position = [], []  # current chunk
        self.first = 0
        self.stats = dict(rows=0, valid_rows=0, total_polar_h=0, coord_mismatch=0, elem_mismatch=0,
                          bond_len_outliers=0, nh_count_mismatch_atoms=0, max_parent_dist_A=0.0)

    def block(self, lines, r):
        assert r < ROWS, "tail holdout row reached the parser"
        stats = self.stats
        stats["rows"] += 1
        if not self.valid[r]:
            self.ptr[r + 1] = self.total
            return
        stats["valid_rows"] += 1
        hdr = lines[3]
        na = int(hdr[0:3])
        nb = int(hdr[3:6])
        syms = [None] * na
        xyz = np.empty((na, 3), dtype=np.float32)
        for k in range(na):
            p = lines[4 + k].split()
            xyz[k, 0] = float(p[0])
            xyz[k, 1] = float(p[1])
            xyz[k, 2] = float(p[2])
            syms[k] = p[3]
        pairs = []
        for k in range(nb):
            ln = lines[4 + na + k]
            u = int(ln[0:3]) - 1
            v = int(ln[3:6]) - 1
            su, sv = syms[u], syms[v]
            if su == "H" and sv in POLAR_Z:
                pairs.append((v, u))
            elif sv == "H" and su in POLAR_Z:
                pairs.append((u, v))
        if not pairs:
            self.ptr[r + 1] = self.total
            return
        c0, c1 = int(self.xptr[r]), int(self.xptr[r + 1])
        hpos = self.pos[c0:c1]
        hz = self.x[c0:c1, 0].astype(np.int64) + 1
        for p_sdf, h_sdf in pairs:
            p_xyz, h_xyz = xyz[p_sdf], xyz[h_sdf]
            d_vec = hpos - p_xyz[None, :]
            d2 = (d_vec * d_vec).sum(axis=1)
            j = int(np.argmin(d2))
            dj = float(np.sqrt(d2[j]))
            if dj > stats["max_parent_dist_A"]:
                stats["max_parent_dist_A"] = dj
            if dj > 1e-2:
                stats["coord_mismatch"] += 1
                continue
            if int(hz[j]) != POLAR_Z[syms[p_sdf]]:
                stats["elem_mismatch"] += 1
                continue
            if not (0.6 <= float(np.linalg.norm(h_xyz - p_xyz)) <= 1.8):
                stats["bond_len_outliers"] += 1
                continue
            self.parent.append(j)
            self.position.append(h_xyz)
            self.total += 1
        self.ptr[r + 1] = self.total

    def flush(self, stop):
        """Close rows [first, stop): pack the chunk and check every valid atom's H count against the graph."""
        first, self.first = self.first, stop
        parent = np.asarray(self.parent, dtype=np.int16)
        position = np.asarray(self.position, dtype=np.float32).reshape(-1, 3)
        self.parts.append((parent, position))
        self.parent, self.position = [], []
        a0, a1 = int(self.xptr[first]), int(self.xptr[stop])
        x = self.x[a0:a1]
        polar_atom = np.isin(x[:, 0], [z - 1 for z in POLAR_Z.values()])
        sizes = np.diff(self.xptr[first:stop + 1])
        atom_valid = np.repeat(self.valid[first:stop], sizes)
        expected = np.where(polar_atom & atom_valid, x[:, 4], 0).astype(np.int64)
        row_start = np.repeat(self.xptr[first:stop] - a0, np.diff(self.ptr[first:stop + 1]))
        found = np.bincount(row_start + parent.astype(np.int64), minlength=a1 - a0)
        self.stats["nh_count_mismatch_atoms"] += int((found != expected).sum())


def shape_table(sizes, batch=BATCH, seed=SHAPE_SEED):
    """(rows, width) of every batch of the full trainer's size-sorted order."""
    order = np.random.default_rng(seed).permutation(len(sizes))
    ordered = sizes[order][np.argsort(sizes[order], kind="stable")]
    shapes = [(len(part), int(part.max())) for part in
              (ordered[o:o + batch] for o in range(0, len(ordered), batch))]
    histogram = {}
    for shape in shapes:
        histogram[shape] = histogram.get(shape, 0) + 1
    return [dict(rows=b, width=w, batches=n) for (b, w), n in sorted(histogram.items(), key=lambda kv: kv[0][::-1])]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=ROWS, help="smoke: fewer rows (never more than 3,250,000)")
    args = parser.parse_args(argv)
    if not 1 <= args.rows <= ROWS:
        parser.error(f"--rows must be in [1, {ROWS}]; rows from {ROWS} on are the tail holdout")
    import psutil
    process, started = psutil.Process(), time.monotonic()
    manifest = json.loads(Path(MANIFEST).read_bytes())
    assert manifest["rows"] == ROWS and manifest["source_idx_stop"] == ROWS and manifest["tail_holdout_excluded"]
    store = torch.load(STORE, map_location="cpu", weights_only=True, mmap=True)
    assert len(store["node_ptr"]) == ROWS + 1 and len(store["all_valid"]) == ROWS
    table = Table(store, args.rows)
    args.out.mkdir(parents=True, exist_ok=True)

    row, buf, peak = 0, [], 0
    with tarfile.open(SDF_TAR, "r|gz") as tar:
        for member in tar:
            if member.name != MEMBER:
                continue
            for raw in tar.extractfile(member):
                if not raw.startswith(b"$$$$"):
                    buf.append(raw.decode("ascii", "ignore"))
                    continue
                table.block(buf, row)
                row += 1
                buf.clear()
                if row % CHUNK == 0 or row == args.rows:
                    table.flush(row)
                    peak = max(peak, process.memory_info().rss)
                    if peak > 2.5e9:
                        raise MemoryError(f"RSS {peak / 1e9:.2f} GB above the 2.5 GB limit")
                    if row % 250_000 == 0:
                        print(f"row {row}/{args.rows} polar_h={table.total} rss_peak={peak / 1e9:.2f}GB "
                              f"{time.monotonic() - started:.0f}s", flush=True)
                if row >= args.rows:  # stop before the next row is read
                    break
            break
    assert row == args.rows, f"Expected {args.rows} rows, got {row}"

    parent = np.concatenate([p for p, _ in table.parts])
    position = np.concatenate([q for _, q in table.parts])
    stats = table.stats
    stats["total_polar_h"] = len(parent)
    stats["mean_polar_h"] = round(len(parent) / max(1, stats["valid_rows"]), 4)

    reference = torch.load(REFERENCE, map_location="cpu", weights_only=False)
    n = min(args.rows, reference["rows"])
    m = int(reference["polar_ptr"][n])
    check = dict(rows=n, ptr_equal=bool(np.array_equal(table.ptr[:n + 1], reference["polar_ptr"][:n + 1].numpy())),
                 parent_equal=bool(np.array_equal(parent[:m], reference["polar_parent"][:m].numpy())),
                 pos_equal=bool(np.array_equal(position[:m], reference["polar_pos"][:m].numpy())))
    print("REFERENCE " + json.dumps(check), flush=True)

    sizes = np.diff(table.xptr[:args.rows + 1])
    total = sizes + np.diff(table.ptr)
    edges = np.diff(store["edge_ptr"].numpy()[:args.rows + 1]) + 2 * np.diff(table.ptr)
    shapes = dict(batch_size=BATCH, seed=SHAPE_SEED, rows=args.rows,
                  heavy_nodes=int(sizes.sum()), polar_nodes=int(len(parent)), directed_edges=int(edges.sum()),
                  max_width=int(total.max()), max_width_heavy=int(sizes.max()),
                  width_counts={int(w): int(c) for w, c in zip(*np.unique(total, return_counts=True))},
                  polar=shape_table(total), heavy=shape_table(sizes))
    (args.out / "batch_shapes.json").write_text(json.dumps(shapes, indent=1), encoding="utf-8")

    out_pt = args.out / ("polar_h_3250k.pt" if args.rows == ROWS else f"polar_h_{args.rows}.pt")
    torch.save({"format": "molgap-polar-h-overlay-v1", "rows": args.rows,
                "polar_parent": torch.from_numpy(parent), "polar_pos": torch.from_numpy(position),
                "polar_ptr": torch.from_numpy(table.ptr), "stats": dict(stats)}, out_pt)
    import hashlib
    digest = hashlib.sha256()
    with out_pt.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    record = dict(stats, rows_built=args.rows, reference_550k=check, overlay=out_pt.name,
                  overlay_sha256=digest.hexdigest(), overlay_bytes=out_pt.stat().st_size,
                  peak_rss_gb=round(max(peak, process.memory_info().rss) / 1e9, 2),
                  elapsed_s=round(time.monotonic() - started, 1))
    (args.out / "polar_h_stats.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("DONE " + json.dumps(record), flush=True)
    return 0 if check["ptr_equal"] and check["parent_equal"] and check["pos_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
