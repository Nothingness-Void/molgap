"""Permutation-equivariant topology prep for SpectralPath-GramNet v2 / Cure Alpha (vectorized numpy, one call per batch).
v2 adds: edge-labelled WL colours, exact `discrete`/n_aut automorphism class, exact automorphism subgroup + twin groups (loss alignment), graph-hash lift matrix R (mode-indexed).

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


# ------------------------------------------------------------------------------------------------- v2: WL colours, twins, lift matrix
CHIRALITY_MAP = np.array([0, 1, 1, 2, 3])  # CW/CCW merged (traversal relative), identical to the model
R_ROWS = 64  # rows of the per-graph Gaussian lift matrix R (indexed by MODE number, never by atom index)
U64 = np.uint64


def _mix(a):
    """splitmix64 finalizer on uint64 arrays (deterministic across processes; never Python hash())."""
    with np.errstate(over="ignore"):
        a = a + U64(0x9E3779B97F4A7C15)
        a = (a ^ (a >> U64(30))) * U64(0xBF58476D1CE4E5B9)
        a = (a ^ (a >> U64(27))) * U64(0x94D049BB133111EB)
        return a ^ (a >> U64(31))


def _fold(cols):
    acc = np.zeros(cols.shape[0], dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(cols.shape[1]):
            acc = _mix(acc * U64(1099511628211) + cols[:, k].astype(np.uint64) + U64(1))
    return acc


SEED_ROUNDS = 6  # fixed WL depth of the graph-hash seed: batch-independent (a converge-when-the-batch-converges depth would change R with batch mates)


def wl_colors(x, edge_attr, src, dst, graph_of, size, counts, width):
    """Edge-labelled 1-WL colours (uint64, invariant to atom/edge order). Chirality CW/CCW merged.
    Returns color0 (atom features only), seed_color (exactly SEED_ROUNDS rounds, a pure function of the labelled graph) and `discrete`
    (every atom has a unique colour at the stable partition => trivial automorphism group, exact; non-discrete graphs go to the exact VF2 search)."""
    x = np.asarray(x, dtype=np.int64).copy()
    x[:, 1] = CHIRALITY_MAP[x[:, 1]]
    color0 = _fold(x)
    eh = _mix(_fold(np.asarray(edge_attr, dtype=np.int64)))
    n = len(color0)
    gk = _mix(graph_of.astype(np.uint64) + U64(7))
    color, seed_color, seen = color0, color0, -1
    with np.errstate(over="ignore"):
        for r in range(max(width, SEED_ROUNDS)):
            agg = np.zeros(n, dtype=np.uint64)
            np.add.at(agg, src, _mix(color[dst] * U64(0x2545F4914F6CDD1D) + eh))
            color = _mix(color * U64(0x9E3779B1) + agg)
            if r + 1 == SEED_ROUNDS:
                seed_color = color
            distinct = len(np.unique(_mix(color ^ gk)))
            if r + 1 >= SEED_ROUNDS and distinct == seen:
                break
            seen = distinct
        _, first = np.unique(_mix(color ^ gk), return_index=True)
    discrete = np.bincount(graph_of[first], minlength=size) == counts
    return color0, seed_color, discrete


def lift_matrix(color, graph_of, size, counts, rows=R_ROWS):
    """(size, rows, 3) float32 i.i.d. N(0, 1/3) entries keyed by (order-independent graph hash, mode m, column c): Box-Muller from a counter hash."""
    with np.errstate(over="ignore"):
        seed = np.zeros(size, dtype=np.uint64)
        np.add.at(seed, graph_of, _mix(color))
        seed = _mix(seed + counts.astype(np.uint64))
        cell = _mix(np.arange(rows * 3, dtype=np.uint64) + U64(1))
        h1 = _mix(seed[:, None] ^ cell[None])
        h2 = _mix(h1 + U64(0x632BE59BD9B4E019))
    u1 = ((h1 >> U64(11)).astype(np.float64) + 0.5) / 2.0 ** 53
    u2 = (h2 >> U64(11)).astype(np.float64) / 2.0 ** 53
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2 * np.pi * u2) / np.sqrt(3.0)
    return z.reshape(size, rows, 3).astype(np.float32)


def twin_groups(color0, src, dst, edge_attr, graph_of, local):
    """Groups of >= 2 atoms with identical atom features AND identical labelled neighbour sets (leaf siblings: -CH3 pairs of isopropyl,
    -CF3, -C(CH3)3, -SO2-, -N(CH3)2, gem-dimethyl; non-adjacent false twins). Swapping the members is an exact graph automorphism.
    Groups larger than 4 are split into chunks of 4 (loss-only). Returns (graph (G,), atoms (G, 4) local ids, -1 padded)."""
    n = len(color0)
    eh = _mix(_fold(np.asarray(edge_attr, dtype=np.int64)))
    with np.errstate(over="ignore"):
        nh = np.zeros(n, dtype=np.uint64)
        np.add.at(nh, src, _mix(dst.astype(np.uint64) * U64(0x9E3779B97F4A7C15) + eh))
        key = _mix(color0 ^ _mix(nh))
    has_nb = np.bincount(src, minlength=n) > 0
    order = np.lexsort((np.arange(n), key))
    k_sorted = key[order]
    new = np.r_[True, k_sorted[1:] != k_sorted[:-1]]
    gid = np.cumsum(new) - 1
    size_of = np.bincount(gid)[gid]
    rank = np.arange(n) - np.flatnonzero(new)[gid]
    keep = (size_of >= 2) & has_nb[order]
    order, gid, rank = order[keep], gid[keep], rank[keep]
    chunk = gid * (n + 1) + rank // 4
    _, inv, cnt = np.unique(chunk, return_inverse=True, return_counts=True)
    ok = cnt[inv] >= 2
    order, inv, slot = order[ok], inv[ok], (rank % 4)[ok]
    _, inv = np.unique(inv, return_inverse=True)
    atoms = np.full((int(inv.max()) + 1 if len(inv) else 0, 4), -1, dtype=np.int16)
    graph = np.zeros(len(atoms), dtype=np.int64)
    if len(inv):
        atoms[inv, slot] = local[order]
        graph[inv] = graph_of[order]
    return graph, atoms


def prep_batch(ptr, edge_index, x, edge_attr):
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
    color0, color, discrete = wl_colors(x, edge_attr, src, dst, graph_of, size, counts, width)
    tw_graph, tw_atoms = twin_groups(color0, src, dst, edge_attr, graph_of, local)
    lift = lift_matrix(color, graph_of, size, counts)[:, :max(width, 3)]
    aut, n_aut = aut_perms(x, edge_attr, src, dst, ptr, graph_of, discrete, width)
    return dict(spd=spd, rev=rev, atom_feat=atom_feat, bond_feat=bond_feat, overflow=flags,
                **{f"paths{k}": v for k, v in paths.items()}, width=width, bridge=bridge,
                lift=lift, discrete=discrete, twin_graph=tw_graph, twin_atoms=tw_atoms, aut=aut, n_aut=n_aut)


def attach(batch):
    """Compute the prep tensors on CPU and store them under batch.execution_layout['topo'] (moved to the GPU with it)."""
    out = prep_batch(batch.ptr.numpy(), batch.edge_index.numpy(), batch.x.numpy(), batch.edge_attr.numpy())
    t = torch.from_numpy
    topo = dict(spd=t(out["spd"]), rev=t(out["rev"]), atom_feat=t(out["atom_feat"]), bond_feat=t(out["bond_feat"]),
                overflow=t(out["overflow"]), lift=t(out["lift"]), discrete=t(out["discrete"]), twin_graph=t(out["twin_graph"]),
                twin_atoms=t(out["twin_atoms"]), aut=t(out["aut"]), n_aut=t(out["n_aut"]), **{f"paths{k}": t(out[f"paths{k}"]) for k in LENGTHS})
    batch.execution_layout["topo"] = topo
    return batch


# ------------------------------------------------------------------------------------------------- exact automorphism class (eval / audit only)
AUT_SLOTS = 16  # identity + up to 15 further exact automorphisms per molecule (|G| <= 16 for 99.4% of dev molecules)


def aut_perms(x, edge_attr, src, dst, ptr, graph_of, discrete, width):
    """(size, AUT_SLOTS, width) int16 automorphism permutations (slot 0 = identity, unused slots = identity) and n_aut = group size found
    (capped at AUT_SLOTS). Only graphs whose WL colouring is not discrete are searched (exact VF2); discrete => trivial group."""
    size = len(ptr) - 1
    perms = np.broadcast_to(np.arange(width, dtype=np.int16), (size, AUT_SLOTS, width)).copy()
    n_aut = np.ones(size, dtype=np.int16)
    edge_graph = graph_of[src]
    for m in np.flatnonzero(~discrete):
        lo, hi = ptr[m], ptr[m + 1]
        sel = np.flatnonzero(edge_graph == m)
        found = [p for p in automorphisms(x[lo:hi], np.stack([src[sel] - lo, dst[sel] - lo]), edge_attr[sel], cap=AUT_SLOTS)
                 if (p != np.arange(hi - lo)).any()]
        n_aut[m] = 1 + len(found)
        for k, p in enumerate(found[:AUT_SLOTS - 1]):
            perms[m, k + 1, :hi - lo] = p
    return perms, n_aut



def _nx_graph(x, edge_index, edge_attr):
    import networkx as nx
    x = np.asarray(x, dtype=np.int64).copy()
    x[:, 1] = CHIRALITY_MAP[x[:, 1]]
    g = nx.Graph()
    for i, row in enumerate(x):
        g.add_node(i, c=tuple(int(v) for v in row))
    for (a, b), attr in zip(np.asarray(edge_index).T, np.asarray(edge_attr)):
        g.add_edge(int(a), int(b), a=tuple(int(v) for v in attr))
    return g


def automorphisms(x, edge_index, edge_attr, cap=256):
    """Up to `cap` automorphisms of one molecule as permutation arrays p (atom i -> p[i]). Exact (networkx VF2)."""
    from networkx.algorithms.isomorphism import GraphMatcher
    g = _nx_graph(x, edge_index, edge_attr)
    out = []
    for iso in GraphMatcher(g, g, node_match=lambda u, v: u["c"] == v["c"], edge_match=lambda u, v: u["a"] == v["a"]).isomorphisms_iter():
        out.append(np.array([iso[i] for i in range(len(g))]))
        if len(out) >= cap:
            break
    return out


def automorphic_flags(batch):
    """(B,) bool: molecule has a non-trivial graph automorphism (EXACT). The single detector used by Step 0, Step A, eval_v2 and training:
    WL-discrete => trivial group; otherwise an exact VF2 search (topo_prep.aut_perms) found a second automorphism."""
    return batch.execution_layout["topo"]["n_aut"].numpy() > 1
