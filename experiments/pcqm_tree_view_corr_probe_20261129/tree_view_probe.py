"""Tree-view residual-correlation probe (local CPU, one pre-registered run). See protocol.md.
Subcommands: features | train | analyze.  Run: .venv\Scripts\python.exe -I tree_view_probe.py <cmd>
Never reads tail, official valid or test: the CSV reader stops after idx 549999."""
import csv, gzip, hashlib, itertools, json, os, sys, time
import numpy as np

R = 'D:/molgap-artifacts/'
ART = R + 'tree_view_probe_20261129/'
CSV = 'D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz'
N_ROWS, SHARD = 550000, 50000          # rows 0..549999 only
FIT, ES, DEV = (0, 450000), (450000, 500000), (500000, 550000)
WORKERS = 6
SEED = 42
PARAMS = dict(objective='regression_l1', metric='l1', learning_rate=0.05, num_leaves=255, min_data_in_leaf=50,
              feature_fraction=0.5, max_bin=255, num_threads=WORKERS, deterministic=True, force_row_wise=True,
              seed=SEED, verbosity=-1)
ROUNDS, ES_ROUNDS = 2000, 100
MORGAN_BITS = 2048


def _gen():
    from rdkit.Chem import rdFingerprintGenerator
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS)


def _featurize(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    gen = _gen(); out_d, out_f = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out_d.append(np.full(len(Descriptors._descList), np.nan)); out_f.append(np.zeros(MORGAN_BITS, np.uint8)); continue
        d = Descriptors.CalcMolDescriptors(m, missingVal=np.nan)
        out_d.append(np.array([d[n] for n, _ in Descriptors._descList], dtype=np.float64))
        out_f.append(np.minimum(gen.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8))
    D = np.stack(out_d); D[~np.isfinite(D)] = np.nan
    D = np.clip(D, -3.0e38, 3.0e38)   # float64 clip before float32 cast (Ipc overflows float32)
    return D.astype(np.float32), np.stack(out_f)


def read_rows():
    ids, smi, y = [], [], []
    with gzip.open(CSV, 'rt') as f:
        r = csv.reader(f); assert next(r) == ['idx', 'smiles', 'homolumogap']
        for i, row in enumerate(r):
            if i >= N_ROWS: break          # never parse beyond idx 549999
            assert int(row[0]) == i
            ids.append(i); smi.append(row[1]); y.append(float(row[2]))
    return np.array(ids), smi, np.array(y, dtype=np.float64)


def features():
    import multiprocessing as mp
    from rdkit.Chem import Descriptors
    os.makedirs(ART + 'shards', exist_ok=True)
    ids, smi, y = read_rows()
    assert len(ids) == N_ROWS and ids[-1] == N_ROWS - 1
    json.dump([n for n, _ in Descriptors._descList], open(ART + 'descriptor_names.json', 'w'))
    t0 = time.time()
    with mp.get_context('spawn').Pool(WORKERS) as pool:
        for a in range(0, N_ROWS, SHARD):
            fn = ART + f'shards/feat_{a:07d}.npz'
            if os.path.exists(fn): continue
            chunks = [smi[b:b + 500] for b in range(a, a + SHARD, 500)]
            res = pool.map(_featurize, chunks)
            D = np.concatenate([r[0] for r in res]); F = np.concatenate([r[1] for r in res])
            np.savez(fn + '.tmp.npz', D=D, F=F, y=y[a:a + SHARD], idx=ids[a:a + SHARD])
            os.replace(fn + '.tmp.npz', fn)
            print(f'shard {a} done {time.time() - t0:.0f}s', flush=True)
    print('features wall_s', time.time() - t0)


def load(lo, hi):
    X, Y, I = [], [], []
    for a in range(lo // SHARD * SHARD, hi, SHARD):
        z = np.load(ART + f'shards/feat_{a:07d}.npz')
        X.append(np.hstack([z['D'], z['F'].astype(np.float32)])); Y.append(z['y']); I.append(z['idx'])
    X, Y, I = np.vstack(X), np.concatenate(Y), np.concatenate(I)
    assert I[0] == lo and I[-1] == hi - 1 and len(I) == hi - lo
    return X, Y, I


def train():
    import lightgbm as lgb, torch
    t0 = time.time()
    Xf, yf, _ = load(*FIT); Xe, ye, _ = load(*ES)
    dtr = lgb.Dataset(Xf, yf, free_raw_data=True); dva = lgb.Dataset(Xe, ye, reference=dtr)
    ev = {}
    bst = lgb.train(PARAMS, dtr, ROUNDS, valid_sets=[dva], valid_names=['es_train_450000_499999'],
                    callbacks=[lgb.early_stopping(ES_ROUNDS, verbose=True), lgb.log_evaluation(50), lgb.record_evaluation(ev)])
    bst.save_model(ART + 'lgbm_model.txt')
    es_mae = float(np.abs(bst.predict(Xe, num_iteration=bst.best_iteration) - ye).mean() * 1000)
    del Xf, Xe
    Xd, yd, Id = load(*DEV)
    pr = bst.predict(Xd, num_iteration=bst.best_iteration)
    mae = float(np.abs(pr - yd).mean() * 1000)
    torch.save(dict(source_idx=torch.from_numpy(Id), target_eV=torch.from_numpy(yd.astype(np.float32)),
                    prediction_eV=torch.from_numpy(pr.astype(np.float32))), ART + 'development_predictions.pt')
    json.dump(dict(best_iteration=bst.best_iteration, es_slice_mae_mev=es_mae, dev_mae_mev=mae, n_features=Xd.shape[1],
                   train_wall_s=time.time() - t0, params=PARAMS, rounds=ROUNDS, es_rounds=ES_ROUNDS),
              open(ART + 'train_result.json', 'w'), indent=1)
    print('dev MAE meV', mae, 'ES slice MAE meV', es_mae, 'best_iter', bst.best_iteration)

# ---- loading code copied verbatim from expert_corr_dev.py (lines 8-72), wrapped in a function ----
T = lambda p: __import__('torch').load(R + p, map_location='cpu', weights_only=False)


def load_experts():

    # name -> (family, path, kind) ; kind 'ret' has source_idx, 'te' = tail_eval file (truth only; json pins dev hash)
    C = {}
    def ret(name, fam, p): C[name] = (fam, p, 'ret')
    def te(name, fam, p): C[name] = (fam, p, 'te')
    # GPT-T family
    for s in (43, 44): ret(f'gptt_init_s{s}', 'GPT-T', f'retrieved/pcqm-gptrans-pairnorm-init-noise-500k-s43/v1/version1/init_s{s}/development_predictions.pt')
    for s in (45, 46): ret(f'gptt_init_s{s}', 'GPT-T', f'retrieved/pcqm-gptrans-pairnorm-init-noise-500k-s45/v1/version1/init_s{s}/development_predictions.pt')
    for s in (43, 44):
        for w in ('high', 'low'): ret(f'gptt_wd_{w}_s{s}', 'GPT-T', f'retrieved/pcqm-gptrans-pairnorm-wd-500k-s{s}-20261103/v1/version1/wd_{w}/development_predictions.pt')
        ret(f'gptt_split_s{s}', 'GPT-T', f'retrieved/pcqm-gptrans-split-ensemble-500k-20261112-s42/v1/version1/split_s{s}/development_predictions.pt')
    ret('gptt_pairnorm_s42', 'GPT-T', 'retrieved/pcqm-gptrans-real-tri-pair-500k-20261118-s42/v1/version2/pair_update_norm/development_predictions.pt')
    ret('gptt_realtri_pair_s42', 'GPT-T', 'retrieved/pcqm-gptrans-real-tri-pair-500k-20261118-s42/v1/version2/real_tri_pair/development_predictions.pt')
    for a in ('a_12x384', 'b_16x256'): ret(f'totalbudget_{a}', 'GPT-T', f'retrieved/pcqm-single-model-total-budget-500k-s42/v1/version3/{a}/development_predictions.pt')
    for s in (47, 48):
        te(f'gptt_e2_ref_s{s}', 'GPT-T', f'tail_holdout_predictions/e2_ref_s{s}_development.pt')
        te(f'gptt_e2_multihop_s{s}', 'GPT-T', f'tail_holdout_predictions/e2_mh_s{s}_development.pt')
    te('gptt_J5_pairnorm_s44', 'GPT-T', 'tail_eval_demol_ims_20261125/preds_j5/j5_development.pt')
    # DeMol-CIN family
    te('demol_J3', 'DeMol', 'tail_eval_demol_ims_20261125/preds_j3/j3_development.pt')
    te('demol_J4', 'DeMol', 'tail_eval_demol_ims_20261125/preds_j4/j4_development.pt')
    ret('demol_droppath010_best', 'DeMol', 'retrieved/pcqm-demol-droppath-fast-500k-20261127-s42/v1/version3/droppath010/development_predictions.pt')
    ret('demol_no_droppath_best', 'DeMol', 'retrieved/pcqm-demol-droppath-fast-500k-20261127-s42/v1/version3/no_droppath/development_predictions.pt')
    ret('demol_no_droppath_500k_20261126', 'DeMol', 'retrieved/pcqm-demol-droppath-500k-20261126-s42/v1/version2/no_droppath/development_predictions.pt')
    # Cutlass / GRIT
    te('cutlass_gt', 'Cutlass/GRIT', 'tail_eval_cutlass_grit_500k_20261121/preds/500k_pcqm-cutlass-gt-500k-20261118-r2-s42_cutlass_gt_development.pt')
    te('grit_spse', 'Cutlass/GRIT', 'tail_eval_cutlass_grit_500k_20261121/preds/500k_pcqm-grit-spse-500k-20261118-r2-s42_grit_spse_development.pt')
    # K1 family (latest version dir per arm)
    ret('k1_muon_s42', 'K1', 'retrieved/pcqm-k1-muon-500k-20261106-s42/v1/version3/muon/development_predictions.pt')
    ret('k1_adamw_s42', 'K1', 'retrieved/pcqm-k1-muon-500k-20261106-s42/v1/version3/adamw/development_predictions.pt')
    for s in (42, 43):
        for a in ('muon_wd1e5', 'muon_wd5e2'): ret(f'k1_{a}_s{s}', 'K1', f'retrieved/pcqm-k1-muon-wd-500k-20261111-s{s}/v1/version2/{a}/development_predictions.pt')
    ret('k1_readbatched_muon', 'K1', 'retrieved/pcqm-k1-read-batched-muon-500k-20261107-s42/v1/version2/muon/development_predictions.pt')
    ret('k1_current_read', 'K1', 'retrieved/pcqm-k1-read-batched-muon-500k-20261107-s42/v1/version2/current_read/development_predictions.pt')
    ret('k1_graph_rms', 'K1', 'retrieved/pcqm-k1-graph-rms-muon-500k-20261117-s42/v1/version2/muon_graph_rms/development_predictions.pt')
    ret('k1_muon_bn_graphrms_ctrl', 'K1', 'retrieved/pcqm-k1-graph-rms-muon-500k-20261117-s42/v1/version2/muon_bn/development_predictions.pt')
    ret('k1_line_graph', 'K1', 'retrieved/pcqm-k1-line-graph-bond-500k-20261118-s42/v1/version1/muon_line_graph/development_predictions.pt')
    ret('k1_line_graph_ctrl', 'K1', 'retrieved/pcqm-k1-line-graph-bond-500k-20261118-s42/v1/version1/muon_bn/development_predictions.pt')
    ret('k1_nb_topa', 'K1', 'retrieved/pcqm-k1-nb-topa-500k-20261118-s42/v1/version1/muon_nb_topa/development_predictions.pt')
    ret('k1_rrwp_mixer', 'K1', 'retrieved/pcqm-k1-rrwp-mixer-500k-20261118-s42/v1/version1/muon_rrwp_mixer/development_predictions.pt')
    for a in ('wd1e2', 'wd1e3'): ret(f'k1_tailreg_{a}', 'K1', f'retrieved/pcqm-k1-tail-regularization-500k-s42/v1/experiment/tail_{a}/development_predictions.pt')
    for m in ('single', 'mean2'):
        for a in ('pretrained', 'scratch'): ret(f'k1_initfwd_{m}_{a}', 'K1', f'retrieved/pcqm-k1-init-forward-500k/{m}/v2/experiment/{a}/development_predictions.pt')

    ref_idx = None; ref_truth = None
    P = {}; info = {}; dup = {}; problems = []
    # source_idx sha of retrieved vs tail_eval pinned hash
    for name, (fam, p, kind) in C.items():
        if not os.path.exists(R + p): problems.append((name, 'missing file')); continue
        d = T(p)
        if kind == 'ret':
            si = d['source_idx'].numpy().astype(np.int64); t = d['target_eV'].numpy().astype(np.float64); pr = d['prediction_eV'].numpy().astype(np.float64)
            if ref_idx is None: ref_idx = si
            if not np.array_equal(si, ref_idx) or si.min() != 500000 or si.max() != 549999:
                problems.append((name, 'source_idx mismatch')); continue
        else:
            t = d['truth_ev'].numpy().astype(np.float64); pr = d['pred_ev'].numpy().astype(np.float64)
        if ref_truth is None: ref_truth = t
        if t.shape != (50000,) or not np.array_equal(t.astype(np.float32), ref_truth.astype(np.float32)):
            problems.append((name, 'truth/row mismatch')); continue
        h = hashlib.sha1(pr.astype(np.float32).tobytes()).hexdigest()
        if h in dup: dup[h].append(name); continue
        dup[h] = [name]; P[name] = pr
        info[name] = dict(family=fam, path=R + p, id_check='source_idx==500000..549999 (50,000 rows)' if kind == 'ret' else 'truth_ev identical to ref; json dev_source_idx_sha256 c4658e..., dev_range 500000-550000', dev_mae_mev=float(np.abs(pr - ref_truth).mean() * 1000))
    # pinned-hash cross-check
    return P, info, ref_idx, ref_truth, dup, problems


def analyze():
    import torch
    P, info, ref_idx, ref_truth, dup, problems = load_experts()
    assert not problems, problems
    # tree predictions must match the experts' rows and labels
    d = torch.load(ART + 'development_predictions.pt', weights_only=False)
    assert np.array_equal(d['source_idx'].numpy().astype(np.int64), ref_idx)
    assert np.array_equal(d['target_eV'].numpy(), ref_truth.astype(np.float32))
    # independent check against the CSV labels
    _, _, ycsv = read_rows()
    assert np.abs(ycsv[500000:550000] - ref_truth).max() < 1e-5, 'CSV label mismatch'
    tree = d['prediction_eV'].numpy().astype(np.float64)
    names = sorted(P, key=lambda n: info[n]['dev_mae_mev'])
    ens4 = ['demol_droppath010_best', 'demol_no_droppath_best', 'k1_muon_wd1e5_s42', 'totalbudget_b_16x256']
    for n in ens4: assert n in P, n
    res = dict(n_experts=len(names), tree_dev_mae_mev=float(np.abs(tree - ref_truth).mean() * 1000))
    rt = (tree - ref_truth) * 1000
    Rm = {n: (P[n] - ref_truth) * 1000 for n in names}
    corr = {n: float(np.corrcoef(rt, Rm[n])[0, 1]) for n in names}
    v = np.array(list(corr.values()))
    res['corr_vs_experts'] = dict(mean=float(v.mean()), min=float(v.min()), median=float(np.median(v)), max=float(v.max()))
    fams = sorted({info[n]['family'] for n in names})
    res['corr_by_family'] = {f: dict(mean=float(np.mean([corr[n] for n in names if info[n]['family'] == f])),
                                     min=float(min(corr[n] for n in names if info[n]['family'] == f)),
                                     n=sum(info[n]['family'] == f for n in names)) for f in fams}
    res['corr_per_model'] = {n: dict(corr=corr[n], family=info[n]['family'], dev_mae_mev=info[n]['dev_mae_mev']) for n in names}
    res['corr_vs_ens4'] = {n: corr[n] for n in ens4}
    res['rule_mean_corr_lt_0.80'] = bool(v.mean() < 0.80)
    # reference: mean pairwise corr among the 4 experts
    res['ens4_pairwise_corr_mean'] = float(np.mean([np.corrcoef(Rm[a], Rm[b])[0, 1] for a, b in itertools.combinations(ens4, 2)]))
    pool = {**{n: P[n] for n in ens4}, 'tree': tree}
    mae = lambda ms: float(np.abs(np.mean([pool[m] for m in ms], 0) - ref_truth).mean() * 1000)
    res['single_dev_mae_mev'] = {m: mae([m]) for m in pool}
    for k in (2, 3, 4):
        base = sorted((mae(c), list(c)) for c in itertools.combinations(ens4, k))
        withT = sorted((mae(c), list(c)) for c in itertools.combinations(list(pool), k) if 'tree' in c)
        res[f'k{k}'] = dict(best_4experts_only=dict(mae=base[0][0], members=base[0][1]),
                            best_with_tree=dict(mae=withT[0][0], members=withT[0][1]),
                            all_with_tree=[dict(mae=m, members=c) for m, c in withT])
    res['equal5_with_tree_mae'] = mae(list(pool)); res['equal4_experts_mae'] = mae(ens4)
    # supplementary (declared exploratory): best 2/3-sets containing tree over all 44 experts
    allp = {**P, 'tree': tree}
    mae_all = lambda ms: float(np.abs(np.mean([allp[m] for m in ms], 0) - ref_truth).mean() * 1000)
    for k in (2, 3):
        best = min((mae_all(('tree',) + c), c) for c in itertools.combinations(names, k - 1))
        res[f'supp_all44_best_k{k}_with_tree'] = dict(mae=best[0], experts=list(best[1]))
    json.dump(res, open(HERE + 'results/analysis.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('corr_per_model',)}, indent=1))


HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), '/') + '/'
if __name__ == '__main__':
    {'features': features, 'train': train, 'analyze': analyze}[sys.argv[1]]()
