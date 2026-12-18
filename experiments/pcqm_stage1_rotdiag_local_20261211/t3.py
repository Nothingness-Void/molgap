"""T3: regenerate conformers (ETKDGv3 + MMFF94) for 300 dev molecules with rotatable sp3-sp3 SPD3 pairs. CPU."""
import time

from common import (CACHE, SP3SP3, choice_valley, coords, load_shard, np, rate, boot_ratio, ci, rdkit_mol, save,
                    smiles_table, torsion_geometry, valley_of, valley_probs, watchdog)

from rdkit import Chem
from rdkit.Chem import AllChem

N_MOL, N_CONF, KT, EPS = 300, 30, 0.5925, 0.001


def main():
    watchdog()
    started = time.perf_counter()
    dev = load_shard(10)
    smiles = smiles_table(dev.start, dev.start + dev.num_rows)
    table = dict(np.load(CACHE / "dev.npz"))
    pick = (table["spd"] == 3) & (table["cls"] == SP3SP3)
    m = {name: value[pick] for name, value in table.items()}
    candidates = np.random.default_rng(0).permutation(np.unique(m["row"]))
    used, skipped = [], 0
    cols = dict(row=[], truth=[], mmff_min=[], m1=[], boltz=[], m1p=[])
    for r in candidates.tolist():
        if len(used) == N_MOL:
            break
        mol = Chem.AddHs(rdkit_mol(smiles[r], dev, r))
        params = AllChem.ETKDGv3()
        params.randomSeed = 0
        params.numThreads = 8
        ids = list(AllChem.EmbedMultipleConfs(mol, N_CONF, params))
        if not ids or not AllChem.MMFFHasAllMoleculeParams(mol):
            skipped += 1
            continue
        energy = np.array([e for _, e in AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=8, maxIters=1000)])
        sel = np.flatnonzero(m["row"] == r)
        # reconstruct the path of each pair: i - a - b - j with (a, b) the cached central bond
        quads = []
        for k in sel:
            i, j, a, b = int(m["i"][k]), int(m["j"][k]), int(m["a"][k]), int(m["b"][k])
            if mol.GetBondBetweenAtoms(i, a) is None or mol.GetBondBetweenAtoms(j, b) is None:
                a, b = b, a
            assert mol.GetBondBetweenAtoms(i, a) is not None and mol.GetBondBetweenAtoms(j, b) is not None
            quads.append((i, a, b, j))
        truth = valley_of(torsion_geometry(coords(dev, r), quads)[0])
        heavy = dev.xptr[r + 1] - dev.xptr[r]
        conf_valley = np.stack([valley_of(torsion_geometry(mol.GetConformer(c).GetPositions()[:heavy], quads)[0])
                                for c in ids])
        weight = np.exp(-(energy - energy.min()) / KT)
        weight /= weight.sum()
        boltz = np.stack([(weight[:, None] * (conf_valley == v)).sum(0) for v in range(3)], 1)
        vp = valley_probs(m["probs"][sel], m["d30"][sel], m["d120"][sel])
        smooth = lambda p: (p + EPS) / (1 + 3 * EPS)  # noqa: E731
        index = np.arange(len(sel))
        cols["row"].append(np.full(len(sel), r))
        cols["truth"].append(truth)
        cols["mmff_min"].append(conf_valley[int(energy.argmin())])
        cols["m1"].append(choice_valley(m["probs"][sel].argmax(1), m["d30"][sel], m["d120"][sel]))
        cols["boltz"].append(np.log(smooth(boltz)[index, truth]))
        cols["m1p"].append(np.log(smooth(vp)[index, truth]))
        used.append(r)
        if len(used) % 50 == 0:
            print(len(used), f"{time.perf_counter() - started:.0f}s", flush=True)
    c = {k: np.concatenate(v) for k, v in cols.items()}
    np.save(CACHE / "t3_rows.npy", np.array(used))
    a_min, a_draws = rate(c["row"], c["mmff_min"] == c["truth"])
    m1_hit, m_draws = rate(c["row"], c["m1"] == c["truth"])

    def loglik(values):
        _, inverse = np.unique(c["row"], return_inverse=True)
        point, draws = boot_ratio(np.bincount(inverse, weights=values), np.bincount(inverse))
        return dict(value=float(point), ci95=ci(draws)), draws

    boltz, b_draws = loglik(c["boltz"])
    m1p, p_draws = loglik(c["m1p"])
    save("t3_result.json", dict(
        molecules=len(used), skipped=skipped, pairs=int(len(c["row"])), conformers=N_CONF,
        a_min=a_min, m1_valley_hit=m1_hit,
        a_min_minus_m1=dict(value=a_min["value"] - m1_hit["value"], ci95=ci(a_draws - m_draws)),
        mean_loglik_boltzmann=boltz, mean_loglik_m1=m1p,
        boltzmann_minus_m1=dict(value=boltz["value"] - m1p["value"], ci95=ci(b_draws - p_draws)),
        f_seed="skipped: openbabel not installed", seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
