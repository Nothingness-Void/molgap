"""Bridge-forest structure diagnostic (local CPU, pre-registered). See protocol.md.
Subcommands: stats | invariance | analyze.  Run: .venv\\Scripts\\python.exe -I bridge_forest_diag.py <cmd> [--smoke]
Never reads tail, official valid or test: the CSV reader stops after idx 549999."""
import csv, gzip, json, os, sys, time
from collections import deque
import numpy as np

R = 'D:/molgap-artifacts/'
ART = R + 'bridge_forest_diag_20261129/'
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'
CSV = 'D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz'
N_ROWS, SHARD = 550000, 50000
DEV = (500000, 550000)
WORKERS = 6
N_INV = int(os.environ.get("N_INV", 4000))
L_K1 = 9
FIELDS = ['n_atoms', 'n_bonds', 'n_frag', 'n_bridge', 'n_ringbond', 'mismatch', 'n_linker', 'n_pendant', 'n_acyc',
          'n_fcomp', 'fcomp_max', 'fdiam', 'fdepth', 'fatoms', 'bt_diam', 'graph_diam', 'ring_atoms', 'fail']
CAP_SIZE, CAP_DIAM = 60, 40


def read_rows(limit=N_ROWS):
    smi, y = [], []
    with gzip.open(CSV, 'rt') as f:
        r = csv.reader(f); assert next(r) == ['idx', 'smiles', 'homolumogap']
        for i, row in enumerate(r):
            if i >= min(limit, N_ROWS): break          # never parse beyond idx 549999
            assert int(row[0]) == i
            smi.append(row[1]); y.append(float(row[2]))
    return smi, np.array(y)


def tarjan_bridges(n, edges):
    """edges: list of (u, v). Returns set of edge ids that are bridges. Iterative; handles disconnected graphs."""
    adj = [[] for _ in range(n)]
    for k, (u, v) in enumerate(edges):
        adj[u].append((v, k)); adj[v].append((u, k))
    disc = [-1] * n; low = [0] * n; out = set(); t = 0
    for s in range(n):
        if disc[s] != -1: continue
        disc[s] = low[s] = t; t += 1
        stack = [(s, -1, iter(adj[s]))]
        while stack:
            u, pe, it = stack[-1]
            adv = False
            for v, k in it:
                if k == pe: continue
                if disc[v] == -1:
                    disc[v] = low[v] = t; t += 1
                    stack.append((v, k, iter(adj[v]))); adv = True; break
                low[u] = min(low[u], disc[v])
            if not adv:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]: out.add(pe)
    return out, adj


def bfs_far(adj_f, s):
    """adj_f: dict node -> list of nodes. Returns (dist dict, farthest node)."""
    d = {s: 0}; q = deque([s]); last = s
    while q:
        u = q.popleft(); last = u
        for v in adj_f[u]:
            if v not in d: d[v] = d[u] + 1; q.append(v)
    return d, last


def forest_components(n, edges, bridge_ids, rank):
    """Nontrivial components of the bridge forest with canonical root. Returns list of dict(nodes, diam, root, depth, parent, order)."""
    adj_f = {}
    for k in bridge_ids:
        u, v = edges[k]
        adj_f.setdefault(u, []).append(v); adj_f.setdefault(v, []).append(u)
    seen = set(); comps = []
    for s in sorted(adj_f):
        if s in seen: continue
        d0, a = bfs_far(adj_f, s)
        da, b = bfs_far(adj_f, a)
        nodes = list(d0)
        seen.update(nodes)
        diam = da[b]
        # path a..b, centers = middle node(s)
        par = {a: None}; q = deque([a])
        while q:
            u = q.popleft()
            for v in adj_f[u]:
                if v not in par: par[v] = u; q.append(v)
        path = [b]
        while par[path[-1]] is not None: path.append(par[path[-1]])
        mid = len(path) // 2
        centers = [path[mid]] if len(path) % 2 == 1 else [path[mid - 1], path[mid]]
        root = min(centers, key=lambda x: (rank[x], x))
        comps.append(dict(nodes=nodes, diam=diam, root=root, adj=adj_f))
    return comps, adj_f


def root_tree(adj_f, root):
    """BFS order, parent, depth from root."""
    parent = {root: None}; depth = {root: 0}; order = [root]; q = deque([root])
    while q:
        u = q.popleft()
        for v in adj_f[u]:
            if v not in parent:
                parent[v] = u; depth[v] = depth[u] + 1; order.append(v); q.append(v)
    return order, parent, depth


def analyze_graph(n, edges, rank, ring_flags):
    """Core structure stats for one molecule graph. ring_flags: per-edge RDKit IsInRing."""
    br, adj = tarjan_bridges(n, edges)
    mism = int(any((k in br) == bool(ring_flags[k]) for k in range(len(edges))))
    comps, adj_f = forest_components(n, edges, br, rank)
    # 2ECC ids: components after removing bridges
    cid = [-1] * n; nc = 0; csize = []
    for s in range(n):
        if cid[s] != -1: continue
        cid[s] = nc; q = [s]; sz = 0
        while q:
            u = q.pop(); sz += 1
            for v, k in adj[u]:
                if k not in br and cid[v] == -1: cid[v] = nc; q.append(v)
        csize.append(sz); nc += 1
    # bridge tree over 2ECC nodes
    badj = [[] for _ in range(nc)]
    for k in br:
        u, v = edges[k]; badj[cid[u]].append((cid[v], k)); badj[cid[v]].append((cid[u], k))
    has_ring = [s >= 3 for s in csize]
    n_link = n_pend = n_acyc = 0; bt_diam = 0; seen = [False] * nc
    for s in range(nc):
        if seen[s]: continue
        order = []; par = {s: (None, None)}; q = deque([s]); seen[s] = True
        while q:
            u = q.popleft(); order.append(u)
            for v, k in badj[u]:
                if v not in par: par[v] = (u, k); seen[v] = True; q.append(v)
        sub = {u: (1 if has_ring[u] else 0) for u in order}
        for u in reversed(order):
            p = par[u][0]
            if p is not None: sub[p] += sub[u]
        tot = sub[s]
        for u in order:
            if par[u][0] is None: continue
            cs = sub[u] > 0; ps = (tot - sub[u]) > 0
            if cs and ps: n_link += 1
            elif cs or ps: n_pend += 1
            else: n_acyc += 1
        # bridge-tree diameter in node hops
        if len(order) > 1:
            adjn = {u: [v for v, _ in badj[u]] for u in order}
            _, a = bfs_far(adjn, s); da, b = bfs_far(adjn, a); bt_diam = max(bt_diam, da[b])
    return br, comps, adj_f, dict(n_bridge=len(br), mismatch=mism, n_linker=n_link, n_pendant=n_pend, n_acyc=n_acyc,
                                  bt_diam=bt_diam, ring_atoms=sum(s for s in csize if s >= 3))


def mol_graph(m):
    from rdkit import Chem
    n = m.GetNumAtoms()
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    ring = [b.IsInRing() for b in m.GetBonds()]
    rank = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    return n, edges, ring, rank


def one_mol(smi, hist_size, hist_diam):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    rec = dict.fromkeys(FIELDS, 0)
    if m is None or m.GetNumAtoms() == 0:
        rec['fail'] = 1; return rec
    n, edges, ring, rank = mol_graph(m)
    br, comps, adj_f, st = analyze_graph(n, edges, rank, ring)
    rec.update(st)
    rec['n_atoms'] = n; rec['n_bonds'] = len(edges); rec['n_ringbond'] = int(sum(ring))
    rec['n_frag'] = len(Chem.GetMolFrags(m))
    rec['n_fcomp'] = len(comps)
    mx = md = fa = 0
    for c in comps:
        _, _, depth = root_tree(adj_f, c['root'])
        d = max(depth.values()); sz = len(c['nodes'])
        mx = max(mx, sz); md = max(md, c['diam']); fa += sz
        rec['fdepth'] = max(rec['fdepth'], d)
        hist_size[min(sz, CAP_SIZE)] += 1; hist_diam[min(c['diam'], CAP_DIAM)] += 1
    rec['fcomp_max'] = mx; rec['fdiam'] = md; rec['fatoms'] = fa
    dm = Chem.GetDistanceMatrix(m)
    rec['graph_diam'] = int(dm[dm < 1e7].max())      # RDKit marks disconnected pairs 1e8; max over fragments
    return rec


def shard_worker(args):
    lo, hi, smiles, art = args
    path = art + f'shards/s_{lo:07d}.npz'
    if os.path.exists(path): return lo, 0.0
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t0 = time.time(); hs = np.zeros(CAP_SIZE + 1, np.int64); hd = np.zeros(CAP_DIAM + 1, np.int64)
    cols = {k: np.zeros(len(smiles), np.int32) for k in FIELDS}
    for i, s in enumerate(smiles):
        rec = one_mol(s, hs, hd)
        for k in FIELDS: cols[k][i] = rec[k]
    np.savez_compressed(path + '.tmp.npz', hist_size=hs, hist_diam=hd, **cols)
    os.replace(path + '.tmp.npz', path)
    return lo, time.time() - t0


def stats(smoke=False):
    import multiprocessing as mp
    smi, _ = read_rows(2000 if smoke else N_ROWS)
    art = ART + ('smoke/' if smoke else '')
    os.makedirs(art + 'shards', exist_ok=True)
    chunk = 500 if smoke else 12500                         # 12.5K-row work units; streamed to disk, resumable
    jobs = [(lo, min(lo + chunk, len(smi)), smi[lo:min(lo + chunk, len(smi))], art) for lo in range(0, len(smi), chunk)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(min(WORKERS, 6)) as p:
        for lo, dt in p.imap_unordered(shard_worker, jobs):
            print(f'unit {lo} done {dt:.1f}s elapsed {time.time() - t0:.0f}s', flush=True)
    print('stats wall', time.time() - t0)


def load_cols(lo, hi, art=None):
    art = art or ART
    chunk = 12500; cols = {k: [] for k in FIELDS}; hs = 0; hd = 0
    for a in range(0, N_ROWS, chunk):
        if a + chunk <= lo or a >= hi: continue
        z = np.load(art + f'shards/s_{a:07d}.npz')
        for k in FIELDS: cols[k].append(z[k])
        hs = hs + z['hist_size']; hd = hd + z['hist_diam']
    return {k: np.concatenate(v) for k, v in cols.items()}, hs, hd


def _pct(a):
    return dict(mean=float(a.mean()), median=float(np.median(a)), p90=float(np.percentile(a, 90)),
                p99=float(np.percentile(a, 99)), max=int(a.max()))


def summarize(c, hs, hd):
    ok = c['fail'] == 0
    n = int(ok.sum()); g = {k: v[ok] for k, v in c.items()}
    rf = (g['n_bridge'] == g['n_bonds']) & (g['n_bonds'] > 0)
    ringc = g['n_ringbond'] > 0
    nobr = ringc & (g['n_bridge'] == 0)
    link = ringc & (g['n_linker'] > 0)
    pend = ringc & (g['n_bridge'] > 0) & ~link
    o = dict(n_total=int(len(ok)), n_parse_fail=int((~ok).sum()), n=n,
             multi_fragment=int((g['n_frag'] > 1).sum()),
             bridge_count=_pct(g['n_bridge']),
             bridge_count_hist=np.bincount(np.minimum(g['n_bridge'], 30)).tolist(),
             share_ge1_bridge=float((g['n_bridge'] > 0).mean()),
             class_share=dict(ring_free=float(rf.mean()), ring_no_bridge=float(nobr.mean()),
                              ring_with_linker_bridge=float(link.mean()), ring_pendant_bridges_only=float(pend.mean())),
             class_count=dict(ring_free=int(rf.sum()), ring_no_bridge=int(nobr.sum()),
                              ring_with_linker_bridge=int(link.sum()), ring_pendant_bridges_only=int(pend.sum())),
             bond_share_bridge_all=float(g['n_bridge'].sum() / g['n_bonds'].sum()),
             bond_share_bridge_ring_mols=float(g['n_bridge'][ringc].sum() / g['n_bonds'][ringc].sum()),
             bridge_types_total=dict(linker=int(g['n_linker'].sum()), pendant=int(g['n_pendant'].sum()), acyclic=int(g['n_acyc'].sum())),
             mismatch_with_rdkit_isinring=int(g['mismatch'].sum()),
             forest_comps_per_mol=_pct(g['n_fcomp']), share_ge2_forest_comps=float((g['n_fcomp'] >= 2).mean()),
             share_atoms_in_forest=float(g['fatoms'].sum() / g['n_atoms'].sum()),
             comp_size_hist=hs.tolist(), comp_diam_hist=hd.tolist(),
             comp_size_total=int(hs.sum()),
             forest_diam=_pct(g['fdiam']), forest_depth=_pct(g['fdepth']), bt_diam=_pct(g['bt_diam']), graph_diam=_pct(g['graph_diam']),
             n_atoms=_pct(g['n_atoms']))
    for L in (2, 4, 9):
        o[f'share_forest_diam_gt_{L}'] = float((g['fdiam'] > L).mean())
        o[f'share_bt_diam_gt_{L}'] = float((g['bt_diam'] > L).mean())
        o[f'share_graph_diam_gt_{L}'] = float((g['graph_diam'] > L).mean())
    o['share_forest_diam_ge7'] = float((g['fdiam'] >= 7).mean())
    return o


# ---------------- invariance ----------------
def signature(n, edges, rank, ring):
    br, comps, adj_f, _ = analyze_graph(n, edges, rank, ring)
    brs = sorted(tuple(sorted((rank[edges[k][0]], rank[edges[k][1]]))) for k in br)
    cs = sorted(tuple(sorted(rank[x] for x in c['nodes'])) for c in comps)
    rd = []
    for c in comps:
        _, _, depth = root_tree(adj_f, c['root'])
        rd += [(rank[x], d) for x, d in depth.items()]
    return (len(br), brs, cs, sorted(rd))


class Toy:
    def __init__(self, dim=8, seed=123):
        r = np.random.default_rng(seed)
        self.A, self.B, self.C, self.D = (r.normal(0, 0.7, (dim, dim)) for _ in range(4))
        self.tab = r.normal(0, 1, (4096, dim)); self.dim = dim


def toy_outputs(tp, n, edges, rank, ring, roots=None):
    """Returns pooled outputs dict for F1 (directed-edge), F1_brute (recursion), F2 (node-state)."""
    br, comps, adj_f, _ = analyze_graph(n, edges, rank, ring)
    x = [tp.tab[rank[i]] for i in range(n)]
    A, B, C, D = tp.A, tp.B, tp.C, tp.D
    phi = lambda xv, s: np.tanh(A @ xv + B @ s)
    out1 = [np.tanh(C @ x[i]) for i in range(n)]; out1b = list(out1); out2 = [np.tanh(A @ x[i]) for i in range(n)]
    zero = np.zeros(tp.dim)
    for ci, c in enumerate(comps):
        root = c['root'] if roots is None else roots[ci](c)
        order, parent, depth = root_tree(adj_f, root)
        children = {u: [v for v in adj_f[u] if parent.get(v) == u] for u in order}
        up = {}; dn = {}
        for u in reversed(order):                       # up sweep: message u -> parent
            if parent[u] is None: continue
            up[u] = phi(x[u], sum((up[ch] for ch in children[u]), zero))
        for u in order:                                 # down sweep: message parent -> child
            for ch in children[u]:
                s = sum((up[o] for o in children[u] if o != ch), zero) + (dn[u] if parent[u] is not None else zero)
                dn[ch] = phi(x[u], s)
        for u in order:
            s = sum((up[ch] for ch in children[u]), zero) + (dn[u] if parent[u] is not None else zero)
            out1[u] = np.tanh(C @ x[u] + D @ s)
        # brute-force recursion on the undirected forest
        memo = {}
        def msg(u, v):
            if (u, v) in memo: return memo[(u, v)]
            s = sum((msg(w, u) for w in adj_f[u] if w != v), zero)
            memo[(u, v)] = phi(x[u], s); return memo[(u, v)]
        for u in order:
            out1b[u] = np.tanh(C @ x[u] + D @ sum((msg(w, u) for w in adj_f[u]), zero))
        # F2: node-state updates in place
        h = {u: x[u] for u in order}
        for u in reversed(order):
            h[u] = np.tanh(A @ x[u] + B @ sum((h[ch] for ch in children[u]), zero))
        for u in order:
            if parent[u] is not None: h[u] = np.tanh(C @ h[u] + D @ h[parent[u]])
        for u in order: out2[u] = h[u]
    pool = lambda o: np.mean(o, axis=0)
    return pool(out1), pool(out1b), pool(out2)


def invariance():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    smi, _ = read_rows(500000)
    rng = np.random.default_rng(7)
    idx = rng.choice(500000, N_INV, replace=False)
    tp = Toy(); pr = np.random.default_rng(11)
    res = dict(n=0, with_forest=0, struct_mismatch=0, f1_vs_brute_max=0.0, f1_root_max=0.0, f1_perm_max=0.0,
               f2_perm_max=0.0, f2_root_max=0.0, f2_root_diff_count=0, f2_perm_diff_count=0, f1_root_diff_count=0,
               f1_perm_diff_count=0, cases_nontrivial_root_choice=0, struct_examples=[])
    TOL = 1e-9
    for i in idx:
        m = Chem.MolFromSmiles(smi[i])
        if m is None: continue
        res['n'] += 1
        n, edges, ring, rank = mol_graph(m)
        sig0 = signature(n, edges, rank, ring)
        _, comps, _, _ = analyze_graph(n, edges, rank, ring)
        if not comps: continue
        res['with_forest'] += 1
        base1, base1b, base2 = toy_outputs(tp, n, edges, rank, ring)
        res['f1_vs_brute_max'] = max(res['f1_vs_brute_max'], float(np.abs(base1 - base1b).max()))
        # alternative non-canonical root per component (random node of the component)
        alt = [(lambda c, r=pr.integers(1 << 30): c['nodes'][r % len(c['nodes'])]) for _ in comps]
        a1, _, a2 = toy_outputs(tp, n, edges, rank, ring, roots=alt)
        d1 = float(np.abs(base1 - a1).max()); d2 = float(np.abs(base2 - a2).max())
        res['f1_root_max'] = max(res['f1_root_max'], d1); res['f2_root_max'] = max(res['f2_root_max'], d2)
        res['f1_root_diff_count'] += d1 > TOL; res['f2_root_diff_count'] += d2 > TOL
        for _ in range(3):
            perm = [int(v) for v in pr.permutation(n)]
            m2 = Chem.RenumberAtoms(m, perm)
            n2, e2, r2, k2 = mol_graph(m2)
            if signature(n2, e2, k2, r2) != sig0:
                res['struct_mismatch'] += 1
                if len(res['struct_examples']) < 5: res['struct_examples'].append(smi[i])
            p1, _, p2 = toy_outputs(tp, n2, e2, k2, r2)
            q1 = float(np.abs(base1 - p1).max()); q2 = float(np.abs(base2 - p2).max())
            res['f1_perm_max'] = max(res['f1_perm_max'], q1); res['f2_perm_max'] = max(res['f2_perm_max'], q2)
            res['f1_perm_diff_count'] += q1 > TOL; res['f2_perm_diff_count'] += q2 > TOL
    res['perm_trials'] = res['with_forest'] * 3
    json.dump(res, open(HERE + 'results/invariance.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


# ---------------- analyze ----------------
E4 = {
    'demol_droppath010_best': 'retrieved/pcqm-demol-droppath-fast-500k-20261127-s42/v1/version3/droppath010/development_predictions.pt',
    'demol_no_droppath_best': 'retrieved/pcqm-demol-droppath-fast-500k-20261127-s42/v1/version3/no_droppath/development_predictions.pt',
    'k1_muon_wd1e5_s42': 'retrieved/pcqm-k1-muon-wd-500k-20261111-s42/v1/version2/muon_wd1e5/development_predictions.pt',
    'totalbudget_b_16x256': 'retrieved/pcqm-single-model-total-budget-500k-s42/v1/version3/b_16x256/development_predictions.pt',
}


def analyze():
    import torch
    train, hs_t, hd_t = load_cols(0, 500000)
    dev, hs_d, hd_d = load_cols(*DEV)
    assert len(train['fail']) == 500000 and len(dev['fail']) == 50000, (len(train['fail']), len(dev['fail']))
    res = dict(train_0_499999=summarize(train, hs_t, hd_t), dev_500000_549999=summarize(dev, hs_d, hd_d))
    smi, y = read_rows()
    ydev = y[DEV[0]:DEV[1]]
    P = []
    for name, p in E4.items():
        d = torch.load(R + p, map_location='cpu', weights_only=False)
        si = np.asarray(d['source_idx']); assert (si == np.arange(*DEV)).all(), name
        assert np.abs(np.asarray(d['target_eV'], dtype=np.float64) - ydev).max() < 1e-5, name
        P.append(np.asarray(d['prediction_eV'], dtype=np.float64))
    P = np.stack(P); fus = P.mean(0); err = np.abs(fus - ydev) * 1000.0
    res['e4_single_mae_meV'] = {k: float(np.abs(P[i] - ydev).mean() * 1000) for i, k in enumerate(E4)}
    res['e4_fusion_mae_meV'] = float(err.mean())
    ok = dev['fail'] == 0; N = len(err)
    rf = (dev['n_bridge'] == dev['n_bonds']) & (dev['n_bonds'] > 0) & ok
    ringc = (dev['n_ringbond'] > 0) & ok
    link = ringc & (dev['n_linker'] > 0)
    subs = {'ring_free': rf, 'ge1_bridge': (dev['n_bridge'] > 0) & ok, 'ring_no_bridge': ringc & (dev['n_bridge'] == 0),
            'ring_with_linker_bridge': link, 'ring_pendant_only': ringc & (dev['n_bridge'] > 0) & ~link,
            'forest_diam_gt_2': dev['fdiam'] > 2, 'forest_diam_gt_4': dev['fdiam'] > 4, 'forest_diam_gt_9': dev['fdiam'] > 9,
            'forest_diam_ge_7': dev['fdiam'] >= 7, 'all': np.ones(N, bool)}
    hr = {}
    for k, m in subs.items():
        cnt = int(m.sum())
        if cnt == 0: hr[k] = dict(n=0); continue
        sh = cnt / N; mae = float(err[m].mean()); ceil = sh * mae
        hr[k] = dict(n=cnt, share=sh, fusion_mae_meV=mae, ceiling_global_gain_meV=ceil,
                     required_rel_drop_for_1meV=1.0 / ceil, required_rel_drop_for_3meV=3.0 / ceil,
                     subset_drop_meV_for_1meV_global=1.0 / sh, mean_abs_member_change_needed_meV=4.0 / sh)
    res['headroom'] = hr
    # deficiency
    bins = [(0, 0), (1, 2), (3, 4), (5, 6), (7, 9), (10, 99)]
    res['err_by_forest_diam'] = {f'{a}-{b}': dict(n=int(((dev['fdiam'] >= a) & (dev['fdiam'] <= b)).sum()),
                                                 mean_abs_err_meV=float(err[(dev['fdiam'] >= a) & (dev['fdiam'] <= b)].mean())
                                                 if ((dev['fdiam'] >= a) & (dev['fdiam'] <= b)).any() else None) for a, b in bins}
    na = dev['n_atoms']; qs = np.percentile(na, [25, 50, 75]); stratum = np.digitize(na, qs)
    hi = dev['fdiam'] >= 7; lo = dev['fdiam'] <= 4; num = den = 0.0; dropped = 0; strata = []
    for s in range(4):
        a = hi & (stratum == s); b = lo & (stratum == s)
        if a.sum() < 30 or b.sum() < 30: dropped += 1; strata.append(dict(stratum=s, n_hi=int(a.sum()), n_lo=int(b.sum()), dropped=True)); continue
        diff = float(err[a].mean() - err[b].mean()); num += diff * a.sum(); den += a.sum()
        strata.append(dict(stratum=s, n_hi=int(a.sum()), n_lo=int(b.sum()), mae_hi=float(err[a].mean()), mae_lo=float(err[b].mean()), diff=diff))
    res['deficiency'] = dict(stratified_excess_meV=(num / den if den else None), strata_dropped=dropped, strata=strata,
                             n_atoms_quartile_cuts=qs.tolist(), share_dev_forest_diam_ge7=float(hi.mean()))
    # arithmetic of pasted numbers
    n_rf = int(rf.sum())
    res['pasted_numbers_check'] = dict(ring_free_dev_count=n_rf, expected_1165=n_rf == 1165,
                                       subset_drop_for_1meV=(N / n_rf if n_rf else None),
                                       times4=(4 * N / n_rf if n_rf else None))
    # frozen rule evaluation
    h9 = hr['forest_diam_gt_9']
    R9 = h9.get('share', 0.0); r9 = h9.get('required_rel_drop_for_3meV')
    reach = bool(R9 >= 0.10 and r9 is not None and r9 <= 0.10)
    dE = res['deficiency']['stratified_excess_meV']
    defi = bool(dE is not None and dE >= 10.0 and res['deficiency']['share_dev_forest_diam_ge7'] >= 0.05)
    res['rule'] = dict(R9=R9, r9=r9, reach_path_pass=reach, stratified_excess_meV=dE, deficiency_path_pass=defi,
                       verdict='WORTH_TRAINING_SCREEN' if (reach or defi) else 'KILL_NO_TRAIN')
    os.makedirs(HERE + 'results', exist_ok=True)
    json.dump(res, open(HERE + 'results/analysis.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


def posthoc():
    """POST-HOC, non-promotional: same stratified-excess statistic with placebo structural splits (not frozen)."""
    import torch
    dev, _, _ = load_cols(*DEV)
    _, y = read_rows(); ydev = y[DEV[0]:DEV[1]]
    P = np.stack([np.asarray(torch.load(R + p, map_location='cpu', weights_only=False)['prediction_eV'], dtype=np.float64) for p in E4.values()])
    err = np.abs(P.mean(0) - ydev) * 1000.0
    qs = np.percentile(dev['n_atoms'], [25, 50, 75]); stratum = np.digitize(dev['n_atoms'], qs)
    def excess(hi, lo):
        num = den = 0.0
        for s_ in range(4):
            a = hi & (stratum == s_); b = lo & (stratum == s_)
            if a.sum() < 30 or b.sum() < 30: continue
            num += (err[a].mean() - err[b].mean()) * a.sum(); den += a.sum()
        return dict(excess_meV=num / den if den else None, share_hi=float(hi.mean()), share_lo=float(lo.mean()))
    out = dict(
        frozen_forest_diam_ge7_vs_le4=excess(dev['fdiam'] >= 7, dev['fdiam'] <= 4),
        placebo_graph_diam_ge11_vs_le8=excess(dev['graph_diam'] >= 11, dev['graph_diam'] <= 8),
        placebo_bt_diam_ge8_vs_le4=excess(dev['bt_diam'] >= 8, dev['bt_diam'] <= 4),
        placebo_n_ring_atoms_le6_vs_ge12=excess(dev['ring_atoms'] <= 6, dev['ring_atoms'] >= 12),
        placebo_n_bridge_ge9_vs_le5=excess(dev['n_bridge'] >= 9, dev['n_bridge'] <= 5),
        placebo_forest_atoms_ge11_vs_le6=excess(dev['fatoms'] >= 11, dev['fatoms'] <= 6),
        ring_free_vs_rest=excess(((dev['n_bridge'] == dev['n_bonds']) & (dev['n_bonds'] > 0)), ((dev['n_bridge'] < dev['n_bonds']))),
        spearman_abs_err_vs=dict(),
    )
    from scipy.stats import spearmanr
    for k in ('fdiam', 'graph_diam', 'bt_diam', 'n_bridge', 'fatoms', 'n_atoms', 'ring_atoms'):
        out['spearman_abs_err_vs'][k] = float(spearmanr(err, dev[k])[0])
    json.dump(out, open(HERE + 'results/posthoc.json', 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1]; smoke = '--smoke' in sys.argv
    if cmd == 'stats': stats(smoke)
    elif cmd == 'invariance': os.makedirs(HERE + 'results', exist_ok=True); invariance()
    elif cmd == 'analyze': analyze()
    elif cmd == 'posthoc': posthoc()
