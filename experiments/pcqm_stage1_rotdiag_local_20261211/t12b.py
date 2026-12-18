"""T12b: C1 response when one rotatable bond is rigidly flipped to another valley (no xTB)."""
import time

from common import (CACHE, GAUCHE, ROT, TRANS, boot_ratio, ci, coords, load_shard, mol_of, np, pairs34, rdkit_mol,
                    save, smiles_table, torsion_geometry, valley_of, watchdog, torch)
from gpu import batch_inputs, c1_gap, load_c1, load_m1, truth_features

from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from rdkit.Geometry import Point3D


@torch.no_grad()
def main():
    watchdog()
    started = time.perf_counter()
    dev = load_shard(10)
    smiles = smiles_table(dev.start, dev.start + dev.num_rows)
    rng = np.random.default_rng(0)
    m1 = load_m1()
    c1, norm = load_c1()
    delta, skipped, angles, rows_used = [], 0, dict(from_trans=0, from_gauche=0), []
    check = []
    for r in np.load(CACHE / "t3_rows.npy").tolist():
        mol = mol_of(dev, r)
        rd = rdkit_mol(smiles[r], dev, r)
        Chem.FastFindRings(rd)
        pos = coords(dev, r)
        bonds = [(a, b) for a in range(mol.n) for b in mol.adj[a] if a < b and mol.bond_class(a, b) in ROT and len(mol.adj[a]) > 1 and len(mol.adj[b]) > 1]
        chosen = None
        for k in rng.permutation(len(bonds)):
            a, b = bonds[k]
            i = min(x for x in mol.adj[a] if x != b)
            j = min(x for x in mol.adj[b] if x != a)
            state = int(valley_of(torsion_geometry(pos, [(i, a, b, j)])[0])[0])
            if state in (GAUCHE, TRANS):
                chosen = (i, a, b, j, state)
                break
        if chosen is None:
            skipped += 1
            continue
        i, a, b, j, state = chosen
        target = 180.0 if state == GAUCHE else float(rng.choice([-60.0, 60.0]))
        angles["from_trans" if state == TRANS else "from_gauche"] += 1
        conf = Chem.Conformer(rd.GetNumAtoms())
        for k, p in enumerate(pos):
            conf.SetAtomPosition(k, Point3D(*p.tolist()))
        rd.AddConformer(conf, assignId=True)
        rdMolTransforms.SetDihedralDeg(rd.GetConformer(), i, a, b, j, target)
        flipped = rd.GetConformer().GetPositions()
        check.append(abs(abs(rdMolTransforms.GetDihedralDeg(rd.GetConformer(), i, a, b, j)) - abs(target)))

        listed = pairs34(mol)
        cpu = dev.make_batch(np.array([r]))
        batch, indices, true_d = batch_inputs(cpu)
        g, u, v = (t.cpu().numpy() for t in indices)
        at = {(x, y): n for n, (x, y) in enumerate(zip(u.tolist(), v.tolist()))}
        rot = torch.zeros(len(u), dtype=torch.bool, device="cuda")
        flip_d = true_d.clone()
        for x, y, _, cls, path in listed:
            if cls not in ROT:
                continue
            rot[at[x, y]] = True
            inner = path[1:-1]
            if any({p, q} == {a, b} for p, q in zip(inner, inner[1:])):
                flip_d[at[x, y]] = float(np.linalg.norm(flipped[x] - flipped[y]))
        _, pair = m1(batch)
        features = c1.dist_in.features(m1.logits(pair, *indices).softmax(-1))
        before = c1_gap(c1, norm, batch, indices, truth_features(c1, features, rot, true_d))[0]
        after = c1_gap(c1, norm, batch, indices, truth_features(c1, features, rot, flip_d))[0]
        delta.append((after - before) * 1000.0)
        rows_used.append(r)
    delta = np.array(delta)
    gen = np.random.default_rng(0)
    medians = np.median(np.abs(delta)[gen.integers(0, len(delta), (10_000, len(delta)))], axis=1)
    mean, mean_draws = boot_ratio(np.abs(delta), np.ones(len(delta)))
    save("t12_result.json", dict(
        variant="T12b (tblite missing)", molecules=len(delta), skipped_all_cis=skipped, flips=angles,
        max_dihedral_set_error_deg=float(max(check)),
        median_abs_delta_pred_meV=dict(value=float(np.median(np.abs(delta))), ci95=ci(medians)),
        mean_abs_delta_pred_meV=dict(value=float(mean), ci95=ci(mean_draws)),
        rho="not available without T10", seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
