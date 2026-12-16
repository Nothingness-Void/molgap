"""D3: torsion lookup fitted on DFT geometry of rows [0, 500000), scored on dev [500000, 550000). CPU only.

Key = interior bond class + OGB bond type + (element, hybridization, in-ring) of the four atoms i-a-b-j,
direction-canonical. Distance histograms use M1's 64 bins; torsion histograms are |phi| in 10 degree bins.
Sparse keys shrink to coarser parents: p = (counts + ALPHA * parent) / (n + ALPHA).
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

from common import CLASSES, GROUPS, RANK, Mol, np, rt, save, torch, watchdog

from sidecar import BIN_CENTERS, DELTA, NBINS, PackedGraphDataset, SHARD_FORMAT, SHARD_ROWS, sha256_file

ALPHA, TBINS = 2.0, 18
LEVELS = 4  # 0 full key, 1 (cls, type, a, b, element i, element j), 2 (cls, type, element a, element b), 3 (cls, type)


def code(atom):
    z, hyb, ring = atom
    return z << 4 | hyb << 1 | ring


def encode(cls, btype, atoms):
    i, a, b, j = atoms
    return min((i, a, b, j), (j, b, a, i)), (cls, btype)


def parents(key):
    """Pack the four backoff keys of one torsion into ints."""
    (i, a, b, j), (cls, btype) = key
    head = cls << 3 | btype
    full = head << 44 | i << 33 | a << 22 | b << 11 | j
    zi, zj = i >> 4, j >> 4
    ma, mb, ei, ej = min((a, b, zi, zj), (b, a, zj, zi))
    level1 = head << 44 | ma << 25 | mb << 14 | ei << 7 | ej
    lo, hi = sorted((a >> 4, b >> 4))
    return full, level1, head << 44 | lo << 7 | hi, head << 44


def torsions(mol):
    """Yield (i, j, a, b, class, bond type) for every length-3 shortest path with i < j."""
    near = [set(x) for x in mol.adj]
    for a in range(mol.n):
        for b in mol.adj[a]:
            for i in mol.adj[a]:
                if i == b:
                    continue
                for j in mol.adj[b]:
                    # i < j keeps one orientation; SPD(i, j) == 3 means no bond and no common neighbour
                    if j <= i or j == a or j in near[i] or near[i] & near[j]:
                        continue
                    yield i, j, a, b, mol.bond_class(a, b), mol.btype[a, b]


def shard(fixed_root, shards, manifest_items, k, limit):
    """Paths of one shard: indices (global atoms), packed backoff keys, class, row."""
    item = manifest_items[k]
    path = fixed_root / item["file"]
    assert sha256_file(path) == item["sha256"]
    packed = PackedGraphDataset(path, mmap=True).topology_only()
    data, spans = packed._data, packed.slices
    start = k * SHARD_ROWS
    assert np.array_equal(data.source_idx.numpy(), np.arange(start, start + SHARD_ROWS))
    side_path, record = shards[k]
    assert sha256_file(side_path) == record["sha256"]
    side = torch.load(side_path, map_location="cpu", weights_only=True, mmap=True)
    assert side["format"] == SHARD_FORMAT
    xp, ep = spans["x"].numpy(), spans["edge_index"].numpy()
    assert np.array_equal(np.diff(side["atom_offsets"].numpy()), np.diff(xp))
    x, edge, bond = data.x.numpy(), data.edge_index.numpy(), data.edge_attr.numpy()
    pos = side["pos"].numpy().astype(np.float64)
    valid = side["valid"].numpy()
    atoms, keys, classes, rows = [], [], [], []
    for r in range(min(limit, SHARD_ROWS)):
        if not valid[r]:
            continue
        lo, hi = xp[r], xp[r + 1]
        mol = Mol(x[lo:hi], edge[:, ep[r]:ep[r + 1]], bond[ep[r]:ep[r + 1]])
        features = [code((mol.z[t], mol.hyb[t], mol.inring[t])) for t in range(mol.n)]
        for i, j, a, b, cls, btype in torsions(mol):
            atoms.append((lo + i, lo + a, lo + b, lo + j))
            keys.append(parents(encode(cls, btype, (features[i], features[a], features[b], features[j]))))
            classes.append(cls)
            rows.append(r)
    atoms = np.array(atoms, dtype=np.int64)
    p0, p1, p2, p3 = (pos[atoms[:, k]] for k in range(4))
    u, v, w = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(u, v), np.cross(v, w)
    phi = np.degrees(np.arctan2((np.cross(n1, n2) * v).sum(1) / np.maximum(np.linalg.norm(v, axis=1), 1e-9),
                                (n1 * n2).sum(1)))
    distance = np.linalg.norm(p3 - p0, axis=1)
    return dict(atoms=atoms, keys=np.array(keys, dtype=np.int64), cls=np.array(classes, dtype=np.int8),
                row=np.array(rows, dtype=np.int64) + start, distance=distance,
                dbin=np.clip((distance / DELTA).astype(np.int64), 0, NBINS - 1),
                tbin=np.clip((np.abs(phi) / (180 / TBINS)).astype(np.int64), 0, TBINS - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-per-shard", type=int, default=SHARD_ROWS)
    parser.add_argument("--train-shards", type=int, default=10)
    args = parser.parse_args()
    watchdog()
    started = time.perf_counter()
    local = {k: Path(v) for k, v in rt.engine.LOCAL.items()}
    shards = rt.sidecar_shards(local["sidecar_dir"], local["train_manifest"], local["dev_manifest"], local["dev_dir"])
    manifest = rt.read_json(local["fixed"] / "manifest.json")["geometry_shards"]
    train_items = [i for i in manifest if i["role"] == "train"]
    dev_items = [i for i in manifest if i["role"] == "development"]
    items = {**{k: train_items[k] for k in range(10)}, 10: dev_items[0]}

    tables = [defaultdict(lambda: np.zeros(NBINS + TBINS)) for _ in range(LEVELS)]
    total = np.zeros(NBINS + TBINS)
    train_paths = 0
    for k in range(args.train_shards):
        data = shard(local["fixed"], shards, items, k, args.rows_per_shard)
        for level in range(LEVELS):
            unique, inverse = np.unique(data["keys"][:, level], return_inverse=True)
            counts = np.zeros((len(unique), NBINS + TBINS))
            np.add.at(counts, (inverse, data["dbin"]), 1)
            np.add.at(counts, (inverse, NBINS + data["tbin"]), 1)
            for key, row in zip(unique.tolist(), counts):
                tables[level][key] += row
        total += np.concatenate([np.bincount(data["dbin"], minlength=NBINS),
                                 np.bincount(data["tbin"], minlength=TBINS)])
        train_paths += len(data["dbin"])
        print(f"train shard {k}: paths={train_paths} keys={len(tables[0])} {time.perf_counter() - started:.0f}s",
              flush=True)

    # dev: one torsion per pair = most rigid shortest path, then smallest key
    dev = shard(local["fixed"], shards, items, 10, args.rows_per_shard)
    rank = np.array([RANK[c] for c in range(len(CLASSES))])[dev["cls"]]
    pair = np.stack([dev["atoms"][:, 0], dev["atoms"][:, 3]], 1)
    order = np.lexsort((dev["keys"][:, 0], rank, pair[:, 1], pair[:, 0]))
    first = np.r_[True, (np.diff(pair[order], axis=0) != 0).any(1)]
    chosen = order[first]
    multi = np.diff(np.r_[np.flatnonzero(first), len(order)]) > 1

    def smooth(counts, parent):
        n = counts.sum()
        return (counts + ALPHA * parent) / (n + ALPHA)

    gd = (total[:NBINS] + 0.5) / (total[:NBINS] + 0.5).sum()
    gt = (total[NBINS:] + 0.5) / (total[NBINS:] + 0.5).sum()
    cache = {}
    centers = BIN_CENTERS.numpy().astype(np.float64)
    m = len(chosen)
    mae_mode, mae_median, nll, entropy = (np.empty(m) for _ in range(4))
    seen_full = np.empty(m)
    for out, index in enumerate(chosen):
        keys = tuple(dev["keys"][index].tolist())
        got = cache.get(keys)
        if got is None:
            pd, pt = gd, gt
            for level in range(LEVELS - 1, -1, -1):
                row = tables[level].get(keys[level])
                if row is not None:
                    pd, pt = smooth(row[:NBINS], pd), smooth(row[NBINS:], pt)
            full = tables[0].get(keys[0])
            got = cache[keys] = (centers[pd.argmax()], centers[min(int((pd.cumsum() < 0.5).sum()), NBINS - 1)],
                                 np.log(pd), float(-(pt * np.log2(pt)).sum()),
                                 0.0 if full is None else float(full[:NBINS].sum()))
        d = dev["distance"][index]
        mae_mode[out], mae_median[out] = abs(got[0] - d), abs(got[1] - d)
        nll[out] = -got[2][dev["dbin"][index]]
        entropy[out], seen_full[out] = got[3], got[4]
    cls = dev["cls"][chosen]
    tbin = dev["tbin"][chosen]
    cells = {}
    labels = [(c, [k]) for k, c in enumerate(CLASSES)] + [(n, list(g)) for n, g in GROUPS.items()]
    for label, members in labels + [("all", list(range(7)))]:
        for uniq, mask in (("any", np.ones(m, bool)), ("unique", ~multi), ("multi", multi)):
            sel = np.isin(cls, members) & mask
            if not sel.any():
                cells[f"{label}|{uniq}"] = dict(pairs=0)
                continue
            marginal = np.bincount(tbin[sel], minlength=TBINS) / sel.sum()
            nz = marginal[marginal > 0]
            cells[f"{label}|{uniq}"] = dict(
                pairs=int(sel.sum()), mae_mode=float(mae_mode[sel].mean()), mae_median=float(mae_median[sel].mean()),
                nll=float(nll[sel].mean()), torsion_entropy_given_key_bits=float(entropy[sel].mean()),
                torsion_entropy_pooled_bits=float(-(nz * np.log2(nz)).sum()),
                median_full_key_support=float(np.median(seen_full[sel])))
    save("d3.json", dict(train_paths=train_paths, full_keys=len(tables[0]), dev_pairs=m, max_entropy_bits=float(
        np.log2(TBINS)), alpha=ALPHA, cells=cells, seconds=time.perf_counter() - started))
    for key, value in cells.items():
        if key.endswith("|any"):
            print(key, value)


if __name__ == "__main__":
    main()
