"""Shared bits of the rotatable-pair attribution diagnostics. Only rows [0, 550000) are ever read."""
import gzip
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("d1common", HERE.with_name("pcqm_stage1_diag_d1d5_20261211") / "common.py")
d1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d1)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sidecar import (BIN_CENTERS, DELTA, NBINS, SHARD_FORMAT, SHARD_ROWS, Cohort,  # noqa: E402
                     PackedGraphDataset, read_json, sha256_file)

rt, Mol, RANK, watchdog = d1.rt, d1.Mol, d1.RANK, d1.watchdog
SP3SP3, SP2SP3 = d1.SP3SP3, d1.SP2SP3
ROT, RIGID = (SP3SP3, SP2SP3), d1.GROUPS["rigid"]
CENTERS = BIN_CENTERS.numpy().astype(np.float64)
CACHE = HERE / "cache"
MAX_ROW = 550_000
CIS, GAUCHE, TRANS = 0, 1, 2


def assert_rows(rows):
    rows = np.asarray(rows)
    if rows.size and (rows.min() < 0 or rows.max() >= MAX_ROW):
        raise SystemExit(f"forbidden source rows requested: [{rows.min()}, {rows.max()}]")


def local():
    return {k: Path(v) for k, v in rt.engine.LOCAL.items()}


def load_shard(k):
    """One 50K shard (k = 0..9 train, 10 dev) as a Cohort object with local row numbers; `start` is the offset."""
    assert 0 <= k <= 10
    paths = local()
    items = rt.read_json(paths["fixed"] / "manifest.json")["geometry_shards"]
    train = [i for i in items if i["role"] == "train"]
    item = train[k] if k < 10 else [i for i in items if i["role"] == "development"][0]
    shards = rt.sidecar_shards(paths["sidecar_dir"], paths["train_manifest"], paths["dev_manifest"], paths["dev_dir"])
    path = paths["fixed"] / item["file"]
    assert sha256_file(path) == item["sha256"]
    packed = PackedGraphDataset(path, mmap=True).topology_only()
    data, spans = packed._data, packed.slices
    start = k * SHARD_ROWS
    source = data.source_idx.view(-1).numpy()
    assert_rows(source)
    assert np.array_equal(source, np.arange(start, start + SHARD_ROWS))
    side_path, record = shards[k]
    assert sha256_file(side_path) == record["sha256"]
    side = torch.load(side_path, map_location="cpu", weights_only=True, mmap=True)
    assert side["format"] == SHARD_FORMAT
    out = object.__new__(Cohort)
    out.xptr, out.eptr = spans["x"].numpy(), spans["edge_index"].numpy()
    assert np.array_equal(np.diff(side["atom_offsets"].numpy()), np.diff(out.xptr))
    out.x = data.x.numpy().astype(np.int32)
    out.edge = data.edge_index.numpy().astype(np.int32)
    out.bond = data.edge_attr.numpy().astype(np.int32)
    out.labels = data.y.reshape(-1).float().numpy().copy()
    pos = side["pos"].numpy()
    bad = ~np.isfinite(pos).all(axis=1)
    out.valid = side["valid"].numpy() & ~(np.add.reduceat(bad.astype(np.int64), out.xptr[:-1]) > 0)
    out.pos = np.where(bad[:, None], 0.0, pos).astype(np.float32)
    out.num_rows, out.start = SHARD_ROWS, start
    return out


def mol_of(cohort, r):
    a, b = cohort.xptr[r], cohort.xptr[r + 1]
    c, d = cohort.eptr[r], cohort.eptr[r + 1]
    return Mol(cohort.x[a:b], cohort.edge[:, c:d], cohort.bond[c:d])


def coords(cohort, r):
    return cohort.pos[cohort.xptr[r]:cohort.xptr[r + 1]].astype(np.float64)


def smiles_table(first, stop):
    """SMILES of source rows [first, stop) from the local OGB archive; nothing past row 550000 is parsed."""
    import pandas as pd
    assert_rows([first, stop - 1])
    with zipfile.ZipFile(ROOT / "data" / "raw" / "pcqm4m-v2.zip") as archive:
        with archive.open("pcqm4m-v2/raw/data.csv.gz") as raw:
            table = pd.read_csv(gzip.GzipFile(fileobj=raw), nrows=stop, usecols=["idx", "smiles"])
    table = table.iloc[first:]
    assert_rows(table["idx"].to_numpy())
    assert np.array_equal(table["idx"].to_numpy(), np.arange(first, stop))
    return table["smiles"].tolist()


def rdkit_mol(smiles, cohort, r):
    """RDKit molecule in the OGB atom order, checked against the fixed topology."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    want = cohort.x[cohort.xptr[r]:cohort.xptr[r + 1], 0] + 1
    assert mol is not None and [a.GetAtomicNum() for a in mol.GetAtoms()] == want.tolist(), (cohort.start + r, smiles)
    c, d = cohort.eptr[r], cohort.eptr[r + 1]
    assert mol.GetNumBonds() * 2 == d - c
    for a, b in cohort.edge[:, c:d].T.tolist():
        assert mol.GetBondBetweenAtoms(a, b) is not None, (cohort.start + r, smiles)
    return mol


def pairs34(mol):
    """[(i, j, spd, class, path)] with i < j; the path is the most rigid shortest path (as in D1)."""
    out = []
    for i in range(mol.n):
        dist = mol.distances_from(i)
        for j in range(i + 1, mol.n):
            if dist[j] not in (3, 4):
                continue
            paths = [[j]]
            for step in range(dist[j] - 1, -1, -1):
                paths = [p + [a] for p in paths for a in mol.adj[p[-1]] if dist[a] == step]
            best = None
            for p in paths:
                p = p[::-1]
                inner = p[1:-1]
                cls = max((mol.bond_class(a, b) for a, b in zip(inner, inner[1:])), key=RANK.get)
                if best is None or RANK[cls] < RANK[best[0]]:
                    best = (cls, p)
            out.append((i, j, dist[j], best[0], best[1]))
    return out


def rot_bond(mol, path):
    """The most flexible interior bond of a path, first on a tie."""
    inner = path[1:-1]
    return max(zip(inner, inner[1:]), key=lambda e: RANK[mol.bond_class(*e)])


def torsion_geometry(pos, quad):
    """|phi| in degrees and the 1-4 distances d30, d120 for rows of (i, a, b, j)."""
    p = pos[np.asarray(quad)]
    u, v, w = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    norm = lambda x: np.maximum(np.linalg.norm(x, axis=1), 1e-9)  # noqa: E731
    n1, n2 = np.cross(u, v), np.cross(v, w)
    phi = np.abs(np.degrees(np.arctan2((np.cross(n1, n2) * v).sum(1) / norm(v), (n1 * n2).sum(1))))
    l1, l2, l3 = norm(u), norm(v), norm(w)
    c1 = np.clip(-(u * v).sum(1) / (l1 * l2), -1, 1)  # cos of angle i-a-b
    c2 = np.clip(-(v * w).sum(1) / (l2 * l3), -1, 1)  # cos of angle a-b-j
    s1, s2 = np.sqrt(1 - c1 ** 2), np.sqrt(1 - c2 ** 2)

    def distance(angle):
        t = np.radians(angle)
        x = l2 - l3 * c2 - l1 * c1
        y = l3 * s2 * np.cos(t) - l1 * s1
        z = l3 * s2 * np.sin(t)
        return np.sqrt(x * x + y * y + z * z)

    return phi, distance(30.0), distance(120.0)


def valley_of(phi):
    return np.where(phi < 30, CIS, np.where(phi < 120, GAUCHE, TRANS))


def valley_probs(probs, d30, d120):
    """(P, 3) valley mass from (P, 64) bin probabilities."""
    below30 = CENTERS[None, :] < d30[:, None]
    below120 = CENTERS[None, :] < d120[:, None]
    cis = (probs * below30).sum(1)
    gauche = (probs * (below120 & ~below30)).sum(1)
    return np.stack([cis, gauche, probs.sum(1) - cis - gauche], 1)


def choice_valley(bins, d30, d120):
    d = CENTERS[bins]
    return np.where(d < d30, CIS, np.where(d < d120, GAUCHE, TRANS))


def boot_ratio(num, den, draws=10_000, seed=0):
    """Molecule bootstrap of sum(num)/sum(den): returns (point, draws array)."""
    table = np.stack([num, den], 1).astype(np.float64)
    table = table[table[:, 1] > 0]
    point = table[:, 0].sum() / table[:, 1].sum()
    rng = np.random.default_rng(seed)
    kinds, counts = np.unique(table, axis=0, return_counts=True)
    if len(kinds) <= 20_000:  # exact bootstrap over repeated (num, den) rows
        sample = rng.multinomial(len(table), counts / len(table), size=draws).astype(np.float64)
        return point, (sample @ kinds[:, 0]) / (sample @ kinds[:, 1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.from_numpy(table).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for start in range(0, draws, 100):
        pick = torch.randint(0, len(t), (min(100, draws - start), len(t)), generator=gen, device=device)
        out.append((t[:, 0][pick].sum(1) / t[:, 1][pick].sum(1)).cpu())
    return point, torch.cat(out).numpy()


def ci(draws):
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def rate(rows, hit):
    """Per-molecule bootstrap of a pair-level rate."""
    _, inverse = np.unique(rows, return_inverse=True)
    num = np.bincount(inverse, weights=np.asarray(hit, dtype=np.float64))
    point, draws = boot_ratio(num, np.bincount(inverse))
    return dict(value=float(point), ci95=ci(draws), pairs=int(len(rows)), molecules=int(len(num))), draws


def mae_delta(pred, base, truth):
    """Paired bootstrap of MAE(pred) - MAE(base) in meV."""
    diff = (np.abs(pred - truth) - np.abs(base - truth)) * 1000.0
    point, draws = boot_ratio(diff, np.ones(len(diff)))
    return dict(delta_meV=float(point), ci95=ci(draws))


def save(name, record):
    (HERE / name).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", name, flush=True)


def load(name):
    return read_json(HERE / name)
