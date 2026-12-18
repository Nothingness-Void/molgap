"""T1 symmetry-equivalent torsions (train+dev) and T2 environment-radius majority-valley curve. CPU only."""
import time

from common import (CACHE, CIS, ROT, SP3SP3, boot_ratio, choice_valley, ci, coords, load, load_shard, mol_of, np,
                    rate, rdkit_mol, save, smiles_table, torsion_geometry, valley_of, valley_probs, watchdog)

from rdkit import Chem

RADII = 4
NEED = 20


def wl_hashes(cohort, r, mol):
    atoms = cohort.x[cohort.xptr[r]:cohort.xptr[r + 1]].tolist()
    s = slice(cohort.eptr[r], cohort.eptr[r + 1])
    bonds = {(a, b): tuple(f) for (a, b), f in zip(cohort.edge[:, s].T.tolist(), cohort.bond[s].tolist())}
    levels = [[hash(tuple(a)) for a in atoms]]
    for _ in range(RADII):
        old = levels[-1]
        levels.append([hash((old[v], tuple(sorted((hash(bonds[v, u]), old[u]) for u in mol.adj[v]))))
                       for v in range(mol.n)])
    return levels, bonds


def rotatable_torsions(mol):
    out = []
    for a in range(mol.n):
        for b in mol.adj[a]:
            if a < b and mol.bond_class(a, b) in ROT:
                out += [(i, a, b, j) for i in mol.adj[a] if i != b for j in mol.adj[b] if j != a]
    return out


def main():
    watchdog()
    started = time.perf_counter()
    keys_train, valley_train = [], []
    t1_rows = []  # per molecule with equivalent torsions: far_dis, far_n, near_dis, near_n for sp3-sp3 then sp2-sp3
    t1_far_groups = np.zeros(2, dtype=int)
    t1_all_groups = 0
    dev_cols = dict(row=[], i=[], j=[], keys=[], valley=[])
    dev_equiv = []  # (row, torsion A, torsion B, far, class)
    for k in range(11):
        cohort = load_shard(k)
        smiles = smiles_table(cohort.start, cohort.start + cohort.num_rows)
        shard_keys, shard_valley = [], []
        for r in range(cohort.num_rows):
            if not cohort.valid[r]:
                continue
            mol = mol_of(cohort, r)
            quads = rotatable_torsions(mol)
            if not quads:
                continue
            phi = torsion_geometry(coords(cohort, r), quads)[0]
            valley = valley_of(phi)
            levels, bonds = wl_hashes(cohort, r, mol)
            keys = []
            for i, a, b, j in quads:
                head = bonds[a, b]
                keys.append([hash((head, min((levels[h - 1][i], levels[h][a], levels[h][b], levels[h - 1][j]),
                                             (levels[h - 1][j], levels[h][b], levels[h][a], levels[h - 1][i]))))
                             for h in range(1, RADII + 1)])
            if k < 10:
                shard_keys += keys
                shard_valley += valley.tolist()
            else:
                for (i, a, b, j), key, v in zip(quads, keys, valley.tolist()):
                    i2, j2 = min(i, j), max(i, j)
                    for name, value in (("row", r), ("i", i2), ("j", j2), ("keys", key), ("valley", v)):
                        dev_cols[name].append(value)
            # T1
            ranks = list(Chem.CanonicalRankAtoms(rdkit_mol(smiles[r], cohort, r), breakTies=False))
            groups = {}
            for t, (i, a, b, j) in enumerate(quads):
                sig = (ranks[i], ranks[a], ranks[b], ranks[j])
                groups.setdefault(min(sig, sig[::-1]), []).append(t)
            groups = [g for g in groups.values() if len(g) > 1]
            if not groups:
                continue
            tally = np.zeros(8)
            dist = {}
            for group in groups:
                t1_all_groups += 1
                has_far = False
                cls = mol.bond_class(quads[group[0]][1], quads[group[0]][2])
                c = 0 if cls == SP3SP3 else 1
                for x, one in enumerate(group):
                    _, a1, b1, _ = quads[one]
                    for u in (a1, b1):
                        if u not in dist:
                            dist[u] = mol.distances_from(u)
                    for two in group[x + 1:]:
                        _, a2, b2, _ = quads[two]
                        gap = min(dist[u][w] for u in (a1, b1) for w in (a2, b2))
                        far = gap >= 3 or gap < 0
                        has_far |= far
                        off = 4 * c + (0 if far else 2)
                        tally[off] += valley[one] != valley[two]
                        tally[off + 1] += 1
                        if k == 10:
                            e = lambda q: (min(q[0], q[3]), max(q[0], q[3]))  # noqa: E731
                            dev_equiv.append((r, *e(quads[one]), *e(quads[two]), int(far), c))
                t1_far_groups[c] += has_far
            t1_rows.append(tally)
        if k < 10:
            keys_train.append(np.array(shard_keys, dtype=np.int64))
            valley_train.append(np.array(shard_valley, dtype=np.int8))
        print(f"shard {k} {time.perf_counter() - started:.0f}s", flush=True)

    # M1 per dev rotatable SPD3 pair, matched to the torsions by (row, i, j)
    table = dict(np.load(CACHE / "dev.npz"))
    pick = (table["spd"] == 3) & np.isin(table["cls"], ROT)
    m = {name: value[pick] for name, value in table.items()}
    code = lambda row, i, j: (np.asarray(row, np.int64) << 16) | (np.asarray(i, np.int64) << 8) | np.asarray(j)  # noqa: E731
    mcode = code(m["row"], m["i"], m["j"])
    order = np.argsort(mcode)
    lookup = lambda c: order[np.searchsorted(mcode[order], c)]  # noqa: E731
    dcode = code(dev_cols["row"], dev_cols["i"], dev_cols["j"])
    assert len(dcode) == len(mcode) and np.array_equal(np.sort(dcode), mcode[order])
    at = lookup(dcode)
    rows = m["row"][at]
    cls = m["cls"][at]
    truth = np.array(dev_cols["valley"])
    assert np.array_equal(truth, valley_of(m["phi"][at]))
    chosen = choice_valley(m["probs"][at].argmax(1), m["d30"][at], m["d120"][at])
    wrong = chosen != truth
    edge = (np.abs(m["phi"][at] - 30) <= 5) | (np.abs(m["phi"][at] - 120) <= 5)

    e_m1, e_draws = rate(rows, wrong)
    e_class = {}
    for name, c in (("sp3_sp3", ROT[0]), ("sp2_sp3", ROT[1])):
        sel = cls == c
        e_class[name] = dict(e_M1=rate(rows[sel], wrong[sel])[0], share_within_5deg_of_boundary=float(edge[sel].mean()),
                             valley_share=np.bincount(truth[sel], minlength=3).tolist())

    # T1 summary
    tally = np.array(t1_rows)

    def f_of(q):
        return (1 - np.sqrt(1 - 2 * q)) / 2 if q <= 0.5 else float("nan")

    def f_stats(columns):
        num = sum(tally[:, 4 * c + off] for c, off in columns)
        den = sum(tally[:, 4 * c + off + 1] for c, off in columns)
        q, draws = boot_ratio(num, den)
        with np.errstate(invalid="ignore"):
            f_draws = np.where(draws <= 0.5, (1 - np.sqrt(np.clip(1 - 2 * draws, 0, None))) / 2, np.nan)
        return dict(q=float(q), q_ci95=ci(draws), f=float(f_of(q)),
                    f_ci95=[float(v) for v in np.nanpercentile(f_draws, [2.5, 97.5])],
                    nan_share_of_draws=float(np.isnan(f_draws).mean()), pairs=int(den.sum()),
                    molecules=int((den > 0).sum())), f_draws

    far, far_draws = f_stats([(0, 0), (1, 0)])
    near, _ = f_stats([(0, 2), (1, 2)])
    by_class = {name: dict(far=f_stats([(c, 0)])[0], near=f_stats([(c, 2)])[0])
                for c, name in enumerate(("sp3_sp3", "sp2_sp3"))}

    eq = np.array(dev_equiv)
    p = m["probs"][lookup(code(eq[:, 0], eq[:, 1], eq[:, 2]))].astype(np.float64)
    s = m["probs"][lookup(code(eq[:, 0], eq[:, 3], eq[:, 4]))].astype(np.float64)
    mid = (p + s) / 2
    kl = lambda x: (x * np.log(np.maximum(x, 1e-30) / np.maximum(mid, 1e-30))).sum(1)  # noqa: E731
    js = (kl(p) + kl(s)) / 2
    far_mask = eq[:, 5] == 1
    partner = np.unique(np.r_[code(eq[far_mask, 0], eq[far_mask, 1], eq[far_mask, 2]),
                              code(eq[far_mask, 0], eq[far_mask, 3], eq[far_mask, 4])])
    has = np.isin(code(rows, m["i"][at], m["j"][at]), partner)

    L_draws = e_draws - far_draws
    L = dict(value=e_m1["value"] - far["f"], ci95=[float(v) for v in np.nanpercentile(L_draws, [2.5, 97.5])])
    L_class = {name: e_class[name]["e_M1"]["value"] - by_class[name]["far"]["f"] for name in e_class}
    save("t1_result.json", dict(
        groups_all=t1_all_groups, groups_with_far_pair=int(t1_far_groups.sum()),
        sample_insufficient=bool(t1_far_groups.sum() < load("rotdiag_prereg.json")["t1"]["min_far_groups"]),
        far=far, near=near, by_class=by_class,
        m1_js_nats=dict(far_mean=float(js[far_mask].mean()), near_mean=float(js[~far_mask].mean()),
                        far_pairs=int(far_mask.sum()), near_pairs=int((~far_mask).sum())),
        e_M1_all_dev=e_m1, e_M1_on_dev_torsions_with_far_partner=rate(rows[has], wrong[has])[0],
        e_M1_by_class=e_class, L=L, L_by_class=L_class))

    # T2
    keys_train = np.concatenate(keys_train)
    valley_train = np.concatenate(valley_train)
    dev_keys = np.array(dev_cols["keys"], dtype=np.int64)
    pred = np.full(len(truth), -1)
    curve, freq4, count4 = {}, None, None
    for h in range(RADII):
        unique, inverse = np.unique(keys_train[:, h], return_inverse=True)
        counts = np.bincount(inverse * 3 + valley_train, minlength=3 * len(unique)).reshape(-1, 3)
        pos = np.searchsorted(unique, dev_keys[:, h]).clip(max=len(unique) - 1)
        total = np.where(unique[pos] == dev_keys[:, h], counts[pos].sum(1), 0)
        enough = total >= NEED
        pred = np.where(enough, counts[pos].argmax(1), pred)  # larger radius overrides, else keep the smaller one
        covered = pred >= 0
        e_r, r_draws = rate(rows[covered], pred[covered] != truth[covered])
        e_same, same_draws = rate(rows[covered], wrong[covered])
        diff = same_draws - r_draws  # same molecules, same seed: paired
        curve[f"r{h + 1}"] = dict(
            e_r=e_r, e_M1_same_pairs=e_same, e_M1_minus_e_r=dict(value=e_same["value"] - e_r["value"], ci95=ci(diff)),
            coverage_with_backoff=float(covered.mean()), coverage_exact_radius=float(enough.mean()),
            on_exact_only=dict(e_r=float((pred[enough] != truth[enough]).mean()),
                               e_M1=float(wrong[enough].mean())),
            train_keys=int(len(unique)))
        if h == RADII - 1:
            freq4, count4 = counts[pos] / np.maximum(counts[pos].sum(1, keepdims=True), 1), total
    save("t2_result.json", dict(train_torsions=int(len(valley_train)), dev_pairs=int(len(truth)),
                                min_train_count=NEED, curve=curve))
    sel = count4 >= NEED
    vp = valley_probs(m["probs"][at][sel], m["d30"][at][sel], m["d120"][at][sel])
    np.save(CACHE / "t2_r4_corr.npy", np.array([np.corrcoef(vp.ravel(), freq4[sel].ravel())[0, 1], sel.sum()]))
    print("done", f"{time.perf_counter() - started:.0f}s", "cis share dev", float((truth == CIS).mean()))


if __name__ == "__main__":
    main()
