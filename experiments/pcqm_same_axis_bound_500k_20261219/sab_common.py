"""Shared pieces for the same-axis bound: label-free topology cohorts and eligible-pair candidates. See protocol.md."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"))

import runtime as rt  # noqa: E402  # sets the 500K parent and worktree src import paths
import numpy as np  # noqa: E402
from sidecar import DEV_START, FIXED_SHA, SHARD_ROWS, Cohort, PackedGraphDataset, read_json, sha256_file  # noqa: E402

ROT_SMARTS = "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]"
RAW_CSV = "D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz"
CACHE = Path("D:/molgap-artifacts/same-axis-bound-20261219")
SETS = {"TRAIN_A": (400_000, 420_000), "TRAIN_B": (460_000, 480_000), "DEV_FULL": (500_000, 550_000)}  # DEV = DEV_FULL rows >= 501000
EDGES = (("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5-7", 5, 7), (">=8", 8, 99))
MAX_SOURCE_ROW = 550_000


def topology_cohort(shard):
    """One 50K shard (0..9 train, 10 dev) as a Cohort with ZERO labels, zero positions, valid = True. Nothing past the shard is read."""
    fixed = Path(rt.engine.LOCAL["fixed"])
    manifest = fixed / "manifest.json"
    assert sha256_file(manifest) == FIXED_SHA
    items = read_json(manifest)["geometry_shards"]
    item = [i for i in items if i["role"] == "train"][shard] if shard < 10 else [i for i in items if i["role"] == "development"][0]
    path = fixed / item["file"]
    assert sha256_file(path) == item["sha256"]
    packed = PackedGraphDataset(path, mmap=True).topology_only()
    data, spans = packed._data, packed.slices
    start = shard * SHARD_ROWS
    assert np.array_equal(data.source_idx.view(-1).numpy(), np.arange(start, start + SHARD_ROWS))
    out = object.__new__(Cohort)
    out.xptr, out.eptr = spans["x"].numpy(), spans["edge_index"].numpy()
    out.x = data.x.numpy().astype(np.int32)
    out.edge = data.edge_index.numpy().astype(np.int32)
    out.bond = data.edge_attr.numpy().astype(np.int32)
    out.labels = np.zeros(SHARD_ROWS, np.float32)  # no Gap label is ever held in memory by this experiment
    out.pos = np.zeros((int(out.xptr[-1]), 3), np.float32)
    out.valid = np.ones(SHARD_ROWS, bool)
    out.num_rows, out.start, out.role = SHARD_ROWS, start, "train" if shard < 10 else "development"
    return out


def shard_of(lo, hi):
    shard = lo // SHARD_ROWS
    assert (hi - 1) // SHARD_ROWS == shard, "each evaluation set must sit inside one shard"
    return shard


def smiles_rows(lo, hi):
    import pandas as pd
    assert 0 <= lo < hi <= MAX_SOURCE_ROW
    table = pd.read_csv(RAW_CSV, usecols=["smiles"], nrows=hi)  # only the smiles column; no Gap column is loaded
    return table["smiles"].iloc[lo:].tolist()


def unique_path_candidates(n, edges, rot_set):
    """All eligible pairs (protocol.md). Returns int16 array (m, 6): [u, v, a, b, hops, n_rotatable_on_path], u < v, a on the u side."""
    adjacency = np.zeros((n, n), np.int32)
    for s, t in edges:
        adjacency[s, t] = adjacency[t, s] = 1
    inf = 10 ** 6
    dist = np.full((n, n), inf, np.int32)
    np.fill_diagonal(dist, 0)
    count = np.eye(n, dtype=np.int64)
    previous = count.copy()
    for step in range(1, 7):
        reach = adjacency @ previous
        new = (reach > 0) & (dist == inf)
        if not new.any():
            break
        dist[new] = step
        count[new] = reach[new]
        previous = np.where(dist == step, count, 0)
    neighbors = [np.flatnonzero(adjacency[i]) for i in range(n)]
    out = []
    ii, jj = np.nonzero(np.triu((dist >= 3) & (dist <= 6) & (count == 1), 1))
    for i, j in zip(ii.tolist(), jj.tolist()):
        path = [i]
        while path[-1] != j:
            cur = path[-1]
            nxt = [k for k in neighbors[cur] if dist[k, j] == dist[cur, j] - 1]
            assert len(nxt) == 1
            path.append(int(nxt[0]))
        h = len(path) - 1
        rot = [t for t in range(h) if (min(path[t], path[t + 1]), max(path[t], path[t + 1])) in rot_set]
        if h == 3:
            if 1 not in rot:
                continue
            t = 1
        else:
            if len(rot) != 1 or not (1 <= rot[0] <= h - 2):
                continue
            t = rot[0]
        u, v = sorted((path[t], path[t + 1]))
        a, b = (path[0], path[-1]) if path[t] == u else (path[-1], path[0])
        out.append((u, v, a, b, h, len(rot)))
    return np.array(out, np.int16).reshape(-1, 6)


def molecule_table(cohort, lo, hi):
    """Per molecule in [lo, hi): atoms, rotatable-bond count, RDKit-consistent flag, canonical ranks, candidates. CPU only."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    pattern = Chem.MolFromSmarts(ROT_SMARTS)
    smiles = smiles_rows(lo, hi)
    rows = []
    for k in range(hi - lo):
        r = lo - cohort.start + k
        a, b = cohort.xptr[r], cohort.xptr[r + 1]
        c, d = cohort.eptr[r], cohort.eptr[r + 1]
        n = int(b - a)
        entry = dict(n=n, rot=0, ok=False, ranks=np.zeros(n, np.int16), cands=np.zeros((0, 6), np.int16))
        mol = Chem.MolFromSmiles(smiles[k])
        edges = {(min(s, t), max(s, t)) for s, t in cohort.edge[:, c:d].T.tolist()}
        if mol is not None and mol.GetNumAtoms() == n and [x.GetAtomicNum() for x in mol.GetAtoms()] == (cohort.x[a:b, 0] + 1).tolist() \
                and {(bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()) if bd.GetBeginAtomIdx() < bd.GetEndAtomIdx() else (bd.GetEndAtomIdx(), bd.GetBeginAtomIdx())
                     for bd in mol.GetBonds()} == edges:
            rot_set = {(min(m), max(m)) for m in mol.GetSubstructMatches(pattern)}
            entry.update(ok=True, rot=len(rot_set), ranks=np.array(list(Chem.CanonicalRankAtoms(mol, breakTies=False)), np.int16),
                         cands=unique_path_candidates(n, sorted(edges), rot_set))
        rows.append(entry)
    return rows
