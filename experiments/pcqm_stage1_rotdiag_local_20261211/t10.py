"""T10: GFN2-xTB gap change when one rotatable bond is flipped to another valley (restrained relaxation). CPU."""
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import (CACHE, GAUCHE, ROT, TRANS, boot_ratio, ci, coords, load, load_shard, mol_of, np, rdkit_mol, save,
                    smiles_table, torsion_geometry, valley_of)

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from rdkit.Geometry import Point3D

XTB = r"D:\molgap-artifacts\xtb_env_rotdiag\Library\bin\xtb.exe"


def xyz(symbols, pos):
    return f"{len(symbols)}\n\n" + "".join(f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(symbols, pos))


def run(symbols, pos, charge, uhf, control=None, opt=False):
    """Returns (gap eV, positions after optimization)."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_STACKSIZE="1G")
    with tempfile.TemporaryDirectory(prefix="rotdiag_xtb_") as work:
        work = Path(work)
        (work / "in.xyz").write_text(xyz(symbols, pos))
        args = [XTB, "in.xyz", "--gfn", "2", "--chrg", str(charge), "--uhf", str(uhf), "--opt" if opt else "--sp"]
        if control:
            (work / "c.inp").write_text(control)
            args += ["--input", "c.inp"]
        p = subprocess.run(args, cwd=work, env=env, capture_output=True, timeout=900)
        out = p.stdout.decode("utf-8", "replace")
        if p.returncode or (work / ".sccnotconverged").exists():
            raise RuntimeError("xtb error")
        if opt:
            if "GEOMETRY OPTIMIZATION CONVERGED" not in out or not (work / "xtbopt.xyz").exists():
                raise RuntimeError("no convergence")
            lines = (work / "xtbopt.xyz").read_text().splitlines()[2:2 + len(symbols)]
            return None, np.array([[float(v) for v in line.split()[1:4]] for line in lines])
        return float(re.findall(r"HOMO-LUMO GAP\s+(-?\d+\.\d+)\s+eV", out)[-1]), pos


def one(job):
    r, quad, target, mol, heavy_pos, bonds = job
    try:
        i, a, b, j = quad
        n = len(heavy_pos)
        symbols = [x.GetSymbol() for x in mol.GetAtoms()]
        charge = sum(x.GetFormalCharge() for x in mol.GetAtoms())
        uhf = sum(x.GetNumRadicalElectrons() for x in mol.GetAtoms())
        pos = mol.GetConformer().GetPositions()
        if len(symbols) > n:
            _, pos = run(symbols, pos, charge, uhf, f"$fix\n atoms: 1-{n}\n$end\n", opt=True)
            assert np.abs(pos[:n] - heavy_pos).max() < 0.02, "fixed heavy atoms moved"
        g0, _ = run(symbols, pos, charge, uhf)
        restraint = f"$constrain\n force constant=1.0\n dihedral: {i + 1},{a + 1},{b + 1},{j + 1},auto\n$end\n"
        conf = mol.GetConformer()
        for k, p in enumerate(pos):
            conf.SetAtomPosition(k, Point3D(*p.tolist()))
        rdMolTransforms.SetDihedralDeg(conf, i, a, b, j, target)
        gaps, geoms = [], []
        for start in (conf.GetPositions(), pos):  # flipped, then the unflipped control
            _, relaxed = run(symbols, start, charge, uhf, restraint, opt=True)
            heavy = relaxed[:n]
            dist = np.linalg.norm(heavy[:, None] - heavy[None], axis=2)
            near = np.eye(n, dtype=bool)
            for u, v in bonds:
                near[u, v] = near[v, u] = True
                if dist[u, v] > 1.3 * np.linalg.norm(heavy_pos[u] - heavy_pos[v]):
                    raise RuntimeError("bond broken")
            if (dist[~near] < 1.7).any() and not _ring_contact(dist, near, bonds):
                raise RuntimeError("new contact")
            gaps.append(run(symbols, relaxed, charge, uhf)[0])
            geoms.append(heavy)
        return r, quad, target, g0, gaps[0], gaps[1], geoms[0], geoms[1], None
    except Exception as error:  # noqa: BLE001
        return (r, quad, target) + (None,) * 5 + (f"{type(error).__name__}: {error}",)


def _ring_contact(dist, near, bonds):
    """True if every heavy pair under 1.7 A is a 1-3 pair (small rings), which is not a new contact."""
    n = len(dist)
    adj = [set() for _ in range(n)]
    for u, v in bonds:
        adj[u].add(v)
        adj[v].add(u)
    return all(adj[u] & adj[v] for u, v in zip(*np.nonzero((dist < 1.7) & ~near)))


def main():
    started = time.perf_counter()
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    dev = load_shard(10)
    smiles = smiles_table(dev.start, dev.start + dev.num_rows)
    rng = np.random.default_rng(0)
    jobs, skipped = [], 0
    for r in np.load(CACHE / "t3_rows.npy").tolist():
        mol = mol_of(dev, r)
        rd = rdkit_mol(smiles[r], dev, r)
        Chem.FastFindRings(rd)
        pos = coords(dev, r)
        bonds = [(a, b) for a in range(mol.n) for b in mol.adj[a]
                 if a < b and mol.bond_class(a, b) in ROT and len(mol.adj[a]) > 1 and len(mol.adj[b]) > 1]
        chosen = None
        for k in rng.permutation(len(bonds)):  # same draws as t12b.py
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
        *quad, state = chosen
        target = 180.0 if state == GAUCHE else float(rng.choice([-60.0, 60.0]))
        all_bonds = [(x.GetBeginAtomIdx(), x.GetEndAtomIdx()) for x in rd.GetBonds()]
        conf = Chem.Conformer(rd.GetNumAtoms())
        for k, p in enumerate(pos):
            conf.SetAtomPosition(k, Point3D(*p.tolist()))
        rd.AddConformer(conf, assignId=True)
        full = Chem.AddHs(rd, addCoords=True)
        Chem.FastFindRings(full)
        jobs.append((r, tuple(quad), target, full, pos, all_bonds))
    jobs = jobs[:limit]
    results = []
    with ThreadPoolExecutor(6) as pool:
        for k, item in enumerate(pool.map(one, jobs), 1):
            results.append(item)
            if k % 50 == 0 or limit:
                print(k, item[0], item[-1] or f"g0 {item[3]:.3f} g1 {item[4]:.3f} g0r {item[5]:.3f}",
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    good = [x for x in results if x[-1] is None]
    failures = {}
    for x in results:
        if x[-1]:
            failures[x[-1]] = failures.get(x[-1], 0) + 1
    if limit:
        print(failures)
        return
    rows = np.array([x[0] for x in good])
    quads = np.array([x[1] for x in good])
    g0, g1, g0r = (np.array([x[k] for x in good]) for k in (3, 4, 5))
    label = dev.labels[rows].astype(np.float64)
    b = np.polyfit(label, g0, 1)[0]
    s = np.polyfit(g0, label, 1)[0]
    offsets = np.cumsum([0] + [len(x[6]) for x in good])
    np.savez(CACHE / "t10.npz", rows=rows, quads=quads, g0=g0, g1=g1, g0r=g0r, scale_b=b, offsets=offsets,
             flipped=np.concatenate([x[6] for x in good]), control=np.concatenate([x[7] for x in good]))
    f = load("t1_result.json")["far"]["f"]

    def summary(delta_mev):
        gen = np.random.default_rng(0)
        absolute = np.abs(delta_mev)
        medians = np.median(absolute[gen.integers(0, len(absolute), (10_000, len(absolute)))], axis=1)
        mean, draws = boot_ratio(absolute, np.ones(len(absolute)))
        return dict(median_abs_meV=dict(value=float(np.median(absolute)), ci95=ci(medians)),
                    mean_abs_meV=dict(value=float(mean), ci95=ci(draws)))

    primary = summary((g1 - g0) / b * 1000)
    sensitivity = summary(s * (g1 - g0) * 1000)
    control = summary((g1 - g0r) / b * 1000)
    target = np.array([x[2] for x in good])
    final = np.array([torsion_geometry(x[6], [x[1]])[0][0] for x in good])
    save("t10_result.json", dict(
        status="done", tool="xtb 6.8.0 GFN2 (conda-forge)", molecules=len(good), skipped_all_cis=skipped,
        failed=len(results) - len(good), failures=failures,
        dihedral_off_target_over_15deg=int((np.abs(final - np.abs(target)) > 15).sum()),
        regression=dict(g0_on_label_slope_b=float(b), label_on_g0_slope_s=float(s),
                        pearson_r=float(np.corrcoef(g0, label)[0, 1])),
        S_label=primary, S_label_slope_on_g0=sensitivity, S_label_control_both_relaxed=control,
        raw_median_abs_xtb_meV=float(np.median(np.abs(g1 - g0)) * 1000),
        median_relaxation_only_xtb_meV=float(np.median(np.abs(g0r - g0)) * 1000),
        f_T1=f, random_floor_meV=f * primary["mean_abs_meV"]["value"],
        random_floor_meV_control=f * control["mean_abs_meV"]["value"], seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
