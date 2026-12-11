"""Permutation-equivariant topology prep for SpectralPath-GramNet (vectorized numpy, one call per batch).

Per batch it returns compact index tensors (no dense 32-channel features; those are expanded on the GPU for free):
  spd      int8  (B, W, W)   exact shortest-path length, 127 = unreachable / padding
  rev      int64 (E,)        index of the reverse directed bond
  atom_feat float32 (n, 8)   ring3..6 membership, degree/4, bridge-incident/4, ring-bond-incident/4, ring-kinds/4
  bond_feat float32 (E, 8)   ring3..6, bridge, overflow flag for path lengths 2, 3, 4 (graph-level)
  paths{l}  int16 (P_l, l+2) ordered simple paths of l bonds: [graph, atom_0 .. atom_l] (batch-local atom ids)
  overflow  bool  (B, 3)     per graph and length l in (2, 3, 4)

EQUIVARIANCE RULE: a graph whose ordered simple-path count of length l exceeds CAPS[l] loses the WHOLE length-l slot
(and every longer slot) and sets its overflow flag. Nothing is ever truncated in traversal order, so every output is
a function of the labelled-graph isomorphism class only (relabelling atoms/bonds permutes outputs consistently).
"""
import numpy as np
import torch

CAPS = {2: 384, 3: 1024, 4: 3072}  # ordered simple paths per molecule
LENGTHS = (2, 3, 4)
NO_PATH = 127


def _expand(atoms, bonds, deg, out_ptr, by_src, dst):
    last = atoms[:, -1]
    count = deg[last]
    rep = np.repeat(np.arange(len(atoms)), count)
    offset = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    bond = by_src[out_ptr[last][rep] + offset]
    new = dst[bond]
    ok = ~(atoms[rep] == new[:, None]).any(1)
    rep, bond, new = rep[ok], bond[ok], new[ok]
    return np.concatenate([atoms[rep], new[:, None]], 1), np.concatenate([bonds[rep], bond[:, None]], 1)


def _bfs_spd(adj, width):
    count = adj.shape[0]
    dist = np.full((count, width, width), NO_PATH, dtype=np.int8)
    eye = np.broadcast_to(np.eye(width, dtype=bool), adj.shape)
    dist[eye] = 0
    visited, frontier = eye.copy(), eye.astype(np.float32)
    for step in range(1, width):
        nxt = (np.matmul(frontier, adj) > 0) & ~visited
        if not nxt.any():
            break
        dist[nxt] = step
        visited |= nxt
        frontier = nxt.astype(np.float32)
    return dist


def _bridges(adj, graph, lsrc, ldst, und):
    """True where the undirected bond is a bridge: u cannot reach v once the bond is removed (batched BFS)."""
    count, width = len(und), adj.shape[1]
    local = adj[graph[und]].copy()
    row = np.arange(count)
    local[row, lsrc[und], ldst[und]] = 0
    local[row, ldst[und], lsrc[und]] = 0
    reach = np.zeros((count, 1, width), dtype=np.float32)
    reach[row, 0, lsrc[und]] = 1
    for _ in range(width - 1):
        nxt = np.minimum(reach + np.matmul(reach, local), 1)
        if np.array_equal(nxt, reach):
            break
        reach = nxt
    return reach[row, 0, ldst[und]] == 0


def prep_batch(ptr, edge_index, edge_attr=None):
    """ptr (B+1,) int, edge_index (2, E) global atom ids (both directions present). Returns dict of numpy arrays."""
    ptr = np.asarray(ptr, dtype=np.int64)
    src, dst = np.asarray(edge_index[0], dtype=np.int64), np.asarray(edge_index[1], dtype=np.int64)
    size, n, edges = len(ptr) - 1, int(ptr[-1]), len(src)
    counts = np.diff(ptr)
    width = int(counts.max())
    graph_of = np.repeat(np.arange(size), counts)
    local = np.arange(n) - ptr[graph_of]
    deg = np.bincount(src, minlength=n)
    by_src = np.argsort(src, kind="stable")
    out_ptr = np.r_[0, np.cumsum(deg)]
    key = src * n + dst
    order = np.argsort(key, kind="stable")
    rev = order[np.searchsorted(key[order], dst * n + src)]
    if not np.array_equal(src[rev], dst) or not np.array_equal(dst[rev], src):
        raise ValueError("Directed bond list is not symmetric")
    gs, ls, ld = graph_of[src], local[src], local[dst]
    eid = np.full((size, width, width), -1, dtype=np.int32)
    eid[gs, ls, ld] = np.arange(edges)
    adj = (eid >= 0).astype(np.float32)
    spd = _bfs_spd(adj, width)

    # ---- bounded simple paths with whole-slot overflow rule
    atoms = np.stack([src, dst], 1)
    bonds = np.arange(edges)[:, None]
    over = np.zeros(size, dtype=bool)
    paths, flags = {}, np.zeros((size, 3), dtype=bool)
    kept_atoms, kept_bonds = {}, {}
    for length in LENGTHS:
        atoms, bonds = _expand(atoms, bonds, deg, out_ptr, by_src, dst)
        g = graph_of[atoms[:, 0]] if len(atoms) else np.zeros(0, dtype=np.int64)
        over = over | (np.bincount(g, minlength=size) > CAPS[length])
        flags[:, length - 2] = over
        keep = ~over[g]
        atoms, bonds, g = atoms[keep], bonds[keep], g[keep]
        kept_atoms[length], kept_bonds[length] = atoms, bonds
        paths[length] = np.concatenate([g[:, None], local[atoms]], 1).astype(np.int16)

    # ---- chordless cycles of length 3..6 from closed paths of 2..5 bonds
    ring_atom = np.zeros((n, 4), dtype=bool)
    ring_bond = np.zeros((edges, 4), dtype=bool)
    sources = {k: (kept_atoms[k], kept_bonds[k]) for k in LENGTHS}
    a4, b4 = kept_atoms[4], kept_bonds[4]
    if len(a4):  # 5-bond paths only where the last atom closes onto the start (pruned expansion)
        a5, b5 = _expand(a4, b4, deg, out_ptr, by_src, dst)
        closed = eid[graph_of[a5[:, 0]], local[a5[:, 0]], local[a5[:, -1]]] >= 0
        sources[5] = (a5[closed], b5[closed])
    for length, (pa, pb) in sources.items():
        if not len(pa):
            continue
        cyc = length + 1  # cycle size
        g = graph_of[pa[:, 0]]
        close = eid[g, local[pa[:, 0]], local[pa[:, -1]]]
        ok = close >= 0
        for p in range(cyc):
            for q in range(p + 2, cyc):
                if (p, q) != (0, cyc - 1):
                    ok &= eid[g, local[pa[:, p]], local[pa[:, q]]] < 0
        if ok.any():
            sel_a, sel_b, sel_c = pa[ok], pb[ok], close[ok]
            ring_atom[sel_a.ravel(), cyc - 3] = True
            for chunk in (sel_b.ravel(), sel_c):
                ring_bond[chunk, cyc - 3] = True
                ring_bond[rev[chunk], cyc - 3] = True

    und = np.flatnonzero(np.arange(edges) < rev)
    bridge = np.zeros(edges, dtype=bool)
    if len(und):
        flag = _bridges(adj, gs, ls, ld, und)
        bridge[und], bridge[rev[und]] = flag, flag

    ring_any_bond = ring_bond.any(1)
    atom_feat = np.zeros((n, 8), dtype=np.float32)
    atom_feat[:, :4] = ring_atom
    atom_feat[:, 4] = deg / 4.0
    atom_feat[:, 5] = np.bincount(src, weights=bridge, minlength=n) / 4.0
    atom_feat[:, 6] = np.bincount(src, weights=ring_any_bond, minlength=n) / 4.0
    atom_feat[:, 7] = ring_atom.sum(1) / 4.0
    bond_feat = np.zeros((edges, 8), dtype=np.float32)
    bond_feat[:, :4] = ring_bond
    bond_feat[:, 4] = bridge
    bond_feat[:, 5:] = flags[gs]
    return dict(spd=spd, rev=rev, atom_feat=atom_feat, bond_feat=bond_feat, overflow=flags,
                **{f"paths{k}": v for k, v in paths.items()}, width=width, bridge=bridge)


def attach(batch):
    """Compute the prep tensors on CPU and store them under batch.execution_layout['topo'] (moved to the GPU with it)."""
    out = prep_batch(batch.ptr.numpy(), batch.edge_index.numpy())
    t = torch.from_numpy
    topo = dict(spd=t(out["spd"]), rev=t(out["rev"]), atom_feat=t(out["atom_feat"]), bond_feat=t(out["bond_feat"]),
                overflow=t(out["overflow"]), **{f"paths{k}": t(out[f"paths{k}"]) for k in LENGTHS})
    batch.execution_layout["topo"] = topo
    return batch
