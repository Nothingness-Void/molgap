"""Acyclic-scaffold interleave collision count (local CPU, one pre-registered run). See protocol.md.
Subcommands: keys | count.  Run: .venv\\Scripts\\python.exe -I interleave_diag.py <cmd>
Reads SMILES only for idx 0..499999. No label, tail, valid or test row is parsed."""
import csv, gzip, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), '/') + '/'
ROOT = os.path.abspath(os.path.join(HERE, '..', '..')).replace(chr(92), '/') + '/'
ART = 'D:/molgap-artifacts/scaffold_interleave_diag_20261129/'
CSV = 'D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz'
N, WORKERS = 500000, 6
SEEDS, PASSES, BATCHES = (42, 43, 44), (0, 1, 2), (128, 1024, 256)
VARIANTS = [('P_g20', 'P', 20), ('P_g2', 'P', 2), ('P_g200', 'P', 200), ('X1_all_acyclic', 'X1', 2), ('X2_g20', 'X2', 20)]


def read_smiles():
    out = []
    with gzip.open(CSV, 'rt') as f:
        r = csv.reader(f); assert next(r) == ['idx', 'smiles', 'homolumogap']
        for i, row in enumerate(r):
            if i >= N: break                      # never parse beyond idx 499999
            assert int(row[0]) == i
            out.append(row[1])                    # SMILES only; the label column is not used
    assert len(out) == N
    return out


def _keys(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    res = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            res.append(('bad', '', '')); continue
        if m.GetRingInfo().NumRings() == 0:
            rw = Chem.RWMol()
            for _ in m.GetAtoms(): rw.AddAtom(Chem.Atom(6))
            for b in m.GetBonds(): rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
            rw.UpdatePropertyCache(strict=False); Chem.FastFindRings(rw)
            res.append(('acyc', Chem.MolToSmiles(rw), ''))
        else:
            g = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
            res.append(('ring', '', Chem.MolToSmiles(g)))
    return res


def cmd_keys():
    from multiprocessing import Pool
    os.makedirs(ART, exist_ok=True)
    t0 = time.time(); smi = read_smiles(); print('read', len(smi), round(time.time() - t0, 1), 's', flush=True)
    chunks = [smi[i:i + 5000] for i in range(0, N, 5000)]
    kinds, p_keys, x2_keys = [], [], []
    with Pool(WORKERS) as pool:
        for j, part in enumerate(pool.imap(_keys, chunks)):
            for k, p, x in part: kinds.append(k); p_keys.append(p); x2_keys.append(x)
            if (j + 1) % 10 == 0: print('chunks', j + 1, '/', len(chunks), round(time.time() - t0, 1), 's', flush=True)
    kinds = np.array(kinds)
    out = dict(n=N, bad=int((kinds == 'bad').sum()), acyclic=int((kinds == 'acyc').sum()), ring=int((kinds == 'ring').sum()))
    pu, pi = np.unique(np.array(p_keys, dtype=object), return_inverse=True)
    xu, xi = np.unique(np.array(x2_keys, dtype=object), return_inverse=True)
    pid = np.where(kinds == 'acyc', pi, -1).astype(np.int32)
    xid = np.where(kinds == 'ring', xi, -1).astype(np.int32)
    np.savez(ART + 'keys.npz', kind=(kinds == 'acyc').astype(np.int8) + 2 * (kinds == 'ring').astype(np.int8), p=pid, x2=xid)
    out['p_distinct'] = int(len(set(p_keys) - {''})); out['x2_distinct'] = int(len(set(x2_keys) - {''}))
    out['wall_s'] = round(time.time() - t0, 1)
    print(json.dumps(out), flush=True)
    json.dump(out, open(ART + 'keys_summary.json', 'w'))


def measure(order_kept, key, B):
    """key: int array over rows (-1 = none). Returns same-batch same-key pairs, rows with a mate, keyed rows."""
    k = key[order_kept]; pos = np.arange(order_kept.size) // B
    sel = k >= 0
    if not sel.any(): return 0.0, 0.0, 0
    code = pos[sel].astype(np.int64) * (int(key.max()) + 2) + k[sel]
    _, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    return float((cnt * (cnt - 1) // 2).sum()), float((cnt[inv] >= 2).sum()), int(sel.sum())


def floor_pairs(kept_key, nb):
    kk = kept_key[kept_key >= 0]
    if kk.size == 0: return 0.0
    n = np.bincount(kk); n = n[n > 0]; q, r = n // nb, n % nb
    return float((r * (q + 1) * q // 2 + (nb - r) * q * (q - 1) // 2).sum())


def interleave(order_kept, key, nb, B):
    """Deal keyed kept rows round-robin (group by group) to batches; fill the rest in original order."""
    k = key[order_kept]
    keyed = order_kept[k >= 0]; keyed = keyed[np.argsort(key[keyed], kind='stable')]
    bidx = np.arange(keyed.size) % nb
    other = order_kept[k < 0]
    kb = np.bincount(bidx, minlength=nb); assert kb.max() <= B, 'batch capacity exceeded'
    starts = np.concatenate(([0], np.cumsum(B - kb))); assert starts[-1] == other.size
    ks = keyed[np.argsort(bidx, kind='stable')]; kstart = np.concatenate(([0], np.cumsum(kb)))
    out = np.empty(nb * B, dtype=order_kept.dtype)
    for b in range(nb):
        out[b * B:(b + 1) * B] = np.concatenate((ks[kstart[b]:kstart[b + 1]], other[starts[b]:starts[b + 1]]))
    return out


def cmd_count():
    import torch
    assert torch.__version__.startswith('2.7.1'), torch.__version__
    sys.path.insert(0, ROOT + 'src')
    from molgap.family_training_data import PassBatchSampler
    import molgap
    src_ok = os.path.abspath(molgap.__file__).replace(chr(92), '/').startswith(ROOT)
    z = np.load(ART + 'keys.npz'); kind, P, X2 = z['kind'], z['p'], z['x2']
    res = dict(torch=torch.__version__, molgap_from_worktree=bool(src_ok), keys=json.load(open(ART + 'keys_summary.json')), variants={})
    base = {}
    for (name, fam, g) in VARIANTS:
        key = P.copy() if fam == 'P' else X2.copy() if fam == 'X2' else np.where(kind == 1, 0, -1).astype(np.int32)
        if fam != 'X1':
            cnt = np.bincount(key[key >= 0], minlength=int(key.max()) + 1)
            key = np.where((key >= 0) & (cnt[np.maximum(key, 0)] >= g), key, -1)
        _, inv = np.unique(key[key >= 0], return_inverse=True); kk = np.full(N, -1, np.int64); kk[key >= 0] = inv
        n_k = np.bincount(kk[kk >= 0]).astype(np.float64)
        v = dict(g_min=g, keyed_rows=int((kk >= 0).sum()), n_groups=int(n_k.size), largest=sorted(n_k.astype(int).tolist())[-5:], by_B={})
        for B in BATCHES:
            nb = N // B; keptn = nb * B
            Z1 = float((n_k * (n_k - 1) / 2).sum()) * keptn * (B - 1) / (N * (N - 1))
            rows = []
            for S in SEEDS:
                for Pp in PASSES:
                    if (S, Pp, B) not in base:
                        order = torch.randperm(N, generator=torch.Generator().manual_seed(S + Pp)).numpy()
                        sm = PassBatchSampler(N, B, S, algorithm='torch-pass-randperm', pass_index=Pp, drop_last=True)
                        got = np.array([i for b in sm for i in b])
                        assert len(sm) == nb and np.array_equal(got, order[:keptn])   # repo sampler == explicit randperm
                        base[(S, Pp, B)] = (order[:keptn].copy(), order[keptn:].copy())
                    kept, drop = base[(S, Pp, B)]
                    O, Ex, nk = measure(kept, kk, B); F = floor_pairs(kk[kept], nb)
                    new = interleave(kept, kk, nb, B)
                    assert new.size == keptn and np.array_equal(np.sort(new), np.sort(kept))       # same kept set
                    assert np.array_equal(np.setdiff1d(np.arange(N), new), np.sort(drop))           # same dropped set
                    Oi, Exi, _ = measure(new, kk, B); assert Oi >= F - 1e-9
                    rows.append(dict(seed=S, pass_=Pp, O=O, R=O / Z1 if Z1 else None, E_keyed=Ex / nk if nk else None,
                                     E_all=Ex / keptn, F=F, O_interleaved=Oi, E_keyed_interleaved=Exi / nk if nk else None, keyed_kept=nk))
            Os = np.array([r['O'] for r in rows]); Rs = np.array([r['R'] for r in rows], dtype=float)
            v['by_B'][str(B)] = dict(nb=nb, kept=keptn, dropped=N - keptn, Z_per_perm=Z1, O_pooled=float(Os.sum()),
                R_pooled=float(Os.sum() / (Z1 * len(rows))) if Z1 else None,
                R_min=float(np.nanmin(Rs)), R_max=float(np.nanmax(Rs)), R_sd=float(np.nanstd(Rs, ddof=1)),
                E_keyed_mean=float(np.mean([r['E_keyed'] for r in rows])), E_all_mean=float(np.mean([r['E_all'] for r in rows])),
                F_mean=float(np.mean([r['F'] for r in rows])), O_interleaved_mean=float(np.mean([r['O_interleaved'] for r in rows])),
                sets_identical_all_perms=True, perms=rows)
            print(name, B, 'R_pooled', v['by_B'][str(B)]['R_pooled'], flush=True)
        res['variants'][name] = v
    p = res['variants']['P_g20']['by_B']['128']['R_pooled']
    res['rule'] = dict(K1_primary_B128_pooled_R_lt_1p25=bool(p < 1.25), K2_set_changed=False,
                       verdict='KILL' if p < 1.25 else 'WORTH_TRAINING_SCREEN_REQUEST')
    os.makedirs(HERE + 'results', exist_ok=True)
    json.dump(res, open(HERE + 'results/summary.json', 'w'), indent=1)
    print('verdict', res['rule'], flush=True)


if __name__ == '__main__':
    {'keys': cmd_keys, 'count': cmd_count}[sys.argv[1]]()
