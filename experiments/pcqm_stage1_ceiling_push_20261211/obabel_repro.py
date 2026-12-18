"""Can the PubChemQC start-geometry rule be reproduced? Open Babel --gen3d per generator arm vs the DFT torsion
valley, on dev molecules only, next to M1 500K on the same pairs and the same distance rule. Training-side study:
nothing here is used at inference.

  obabel_repro.py --arms smi inchi inchi3d [--xtb] --random 1500
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
PRIMARY = Path("D:/文档/molgap")
DIAG = PRIMARY / "experiments" / "pcqm_stage1_rotdiag_local_20261211"
OUT = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/obabel")
XTB = Path("D:/molgap-artifacts/xtb_env_rotdiag/Library/bin/xtb.exe")
ART = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211")
# name -> (directory of obabel.exe and plugins, data directory). 3.1.1 conda-forge; 2.4.1 / 2.3.2 official releases.
VERSIONS = {"3.1.1": (ART / "ob311" / "Library" / "bin", ART / "ob311" / "share" / "openbabel"),
            "2.4.1": (ART / "ob241o", ART / "ob241o" / "$Var5" / "data"),
            "2.3.2": (ART / "ob232o", ART / "ob232o" / "$Var5" / "data")}
CENTERS = np.r_[(np.arange(63) + 0.5) * 8.0 / 63, 8.2]
RDLogger.DisableLog("rdApp.*")


def smiles_table(stop=550_000):
    with zipfile.ZipFile(PRIMARY / "data" / "raw" / "pcqm4m-v2.zip") as archive:
        with archive.open("pcqm4m-v2/raw/data.csv.gz") as raw:
            table = pd.read_csv(gzip.GzipFile(fileobj=raw), nrows=stop, usecols=["idx", "smiles"])
    assert np.array_equal(table["idx"].to_numpy(), np.arange(stop))
    return table["smiles"].to_numpy()


def dev_positions():
    """Local row -> (atomic numbers, DFT heavy-atom positions) for dev rows [500000, 550000)."""
    sys.path.insert(0, str(HERE))
    from score import dev_cohort
    dev = dev_cohort()
    return dev


def skeleton(mol):
    """Heavy-atom element + connectivity only (bond orders and charges differ between toolkits)."""
    out = Chem.RWMol()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            a = Chem.Atom(atom.GetAtomicNum())
            a.SetNoImplicit(True)
            out.AddAtom(a)
    index = {atom.GetIdx(): k for k, atom in enumerate(a for a in mol.GetAtoms() if a.GetAtomicNum() > 1)}
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in index and b in index:
            out.AddBond(index[a], index[b], Chem.BondType.SINGLE)
    out = out.GetMol()
    out.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(out)
    return out, index


def inchi_with_3d_stereo(smiles, pos):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for k, p in enumerate(pos):
        conf.SetAtomPosition(k, p.tolist())
    mol.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
    return Chem.MolToInchi(mol)


def run_obabel(text, fmt, env):
    try:
        p = subprocess.run([env["OBABEL"], f"-i{fmt}", "-osdf", "--gen3d", "-h"], env=env,
                           input=(text + "\n").encode(), capture_output=True, timeout=45)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode or b"Cannot open" in p.stderr:
        return None
    text = p.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    # 2.3.2 writes optimiser warnings to stdout, ahead of the molecule block
    return "".join(line for line in text.splitlines(True) if not line.startswith("WARNING"))


def run_pm3(mol):
    """MOPAC PM3 local optimisation (first optimiser of the original chain); updates the conformer in place."""
    charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    conf = mol.GetConformer()
    lines = [f"PM3 XYZ CHARGE={charge} GNORM=0.1 T=120", "g", ""]
    for atom in mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {p.x:.5f} 1 {p.y:.5f} 1 {p.z:.5f} 1")
    with tempfile.TemporaryDirectory(prefix="pm3_") as tmp:
        Path(tmp, "in.mop").write_text("\n".join(lines) + "\n")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PATH=f"{ART / 'mopac' / 'Library' / 'bin'};" + os.environ["PATH"])
        try:
            subprocess.run([str(ART / "mopac" / "Library" / "bin" / "mopac.exe"), "in.mop"], cwd=tmp, env=env,
                           capture_output=True, timeout=180)
        except subprocess.TimeoutExpired:
            return None
        arc = Path(tmp, "in.arc")
        if not arc.is_file():
            return None
        text = arc.read_text(errors="replace")
        body = text[text.rfind("FINAL GEOMETRY OBTAINED"):].splitlines()
    out = []
    for line in body:
        t = line.split()
        if len(t) >= 7 and t[0].isalpha() and len(t[0]) <= 2:
            try:
                out.append([float(t[1]), float(t[3]), float(t[5])])
            except ValueError:
                pass
    if len(out) != mol.GetNumAtoms():
        return None
    for k, p in enumerate(out):
        conf.SetAtomPosition(k, p)
    return np.array(out)


def run_xtb(mol):
    """GFN2 local optimisation of the generated structure, all atoms free."""
    charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
    with tempfile.TemporaryDirectory(prefix="xtbr_") as tmp:
        Chem.MolToXYZFile(mol, os.path.join(tmp, "in.xyz"))
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_STACKSIZE="1G")
        try:
            subprocess.run([str(XTB), "in.xyz", "--gfn", "2", "--opt", "normal", "--chrg", str(charge)],
                           cwd=tmp, env=env, capture_output=True, timeout=600)
        except subprocess.TimeoutExpired:
            return None
        out = Path(tmp) / "xtbopt.xyz"
        if not out.is_file():
            return None
        lines = out.read_text().splitlines()[2:]
        return np.array([[float(v) for v in line.split()[1:4]] for line in lines])


def generate(smiles, pos, arm, env, xtb, pm3=False):
    """Heavy-atom coordinates in PCQM atom order: one mapping per graph automorphism (first is the reported one)."""
    ref = Chem.MolFromSmiles(smiles)
    if arm == "smi":
        text, fmt = smiles, "smi"
    elif arm == "inchi":
        text, fmt = Chem.MolToInchi(ref), "inchi"
    else:
        text, fmt = inchi_with_3d_stereo(smiles, pos), "inchi"
    if not text:
        return "no input string"
    block = run_obabel(text, fmt, env)
    if not block:
        return "obabel failed"
    mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
    if mol is None:
        return "unreadable output"
    xyz = mol.GetConformer().GetPositions()
    if np.abs(xyz).max() == 0:
        return "zero coordinates"
    if pm3:
        xyz = run_pm3(mol)
        if xyz is None:
            return "pm3 failed"
    if xtb:
        xyz = run_xtb(mol)
        if xyz is None:
            return "xtb failed"
    query, _ = skeleton(ref)
    target, index = skeleton(mol)
    heavy = np.array(sorted(index, key=index.get))
    if query.GetNumAtoms() != target.GetNumAtoms() or query.GetNumBonds() != target.GetNumBonds():
        return "graph differs"
    matches = target.GetSubstructMatches(query, uniquify=False, maxMatches=64)
    if not matches:
        return "no atom mapping"
    return np.stack([xyz[heavy[list(m)]] for m in matches]).astype(np.float64)


def dihedral(pos, quad):
    p = pos[quad]
    u, v, w = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    n1, n2 = np.cross(u, v), np.cross(v, w)
    norm = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
    return np.abs(np.degrees(np.arctan2((np.cross(n1, n2) * v).sum(1) / norm, (n1 * n2).sum(1))))


def by_distance(d, d30, d120):
    return np.where(d < d30, 0, np.where(d < d120, 1, 2))


def boot(num, den, draws=10_000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(num)
    out = np.empty(draws)
    for start in range(0, draws, 500):
        pick = rng.integers(0, n, (min(500, draws - start), n))
        out[start:start + len(pick)] = num[pick].sum(1) / den[pick].sum(1)
    return float(num.sum() / den.sum()), [float(v) for v in np.percentile(out, [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=["smi", "inchi", "inchi3d"], choices=["smi", "inchi", "inchi3d"])
    parser.add_argument("--xtb", action="store_true")
    parser.add_argument("--pm3", action="store_true")
    parser.add_argument("--random", type=int, default=1500, help="extra random dev molecules beside the 300 T3 ones")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--ob", choices=list(VERSIONS), default="3.1.1")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    binary, data = VERSIONS[args.ob]
    env = dict(os.environ, BABEL_DATADIR=str(data), BABEL_LIBDIR=str(binary), OBABEL=str(binary / "obabel.exe"),
               PATH=f"{binary};{ART / 'ob311'};" + os.environ["PATH"] if args.ob == "3.1.1" else f"{binary};" + os.environ["PATH"])
    dev = dev_positions()
    smiles = smiles_table()[500_000:]
    z = np.load(DIAG / "cache" / "dev.npz")
    pick = (z["spd"] == 3) & np.isin(z["cls"], (3, 4))
    t = {k: z[k][pick] for k in ("row", "i", "j", "a", "b", "cls", "phi", "d30", "d120", "dist")}
    t["m1"] = CENTERS[z["probs"][pick].argmax(1)]
    t3 = np.load(DIAG / "cache" / "t3_rows.npy")
    have = np.unique(t["row"])
    rng = np.random.default_rng(0)
    extra = rng.choice(np.setdiff1d(have, t3), args.random, replace=False) if args.random else np.array([], int)
    rows = np.r_[t3, np.sort(extra)].astype(int)
    first = np.searchsorted(t["row"], np.arange(dev.num_rows + 1))
    positions = {r: dev.pos[dev.xptr[r]:dev.xptr[r + 1]].astype(np.float64) for r in rows}
    report = dict(molecules=len(rows), t3_molecules=len(t3), xtb=args.xtb, pm3=args.pm3, openbabel=args.ob,
                  smiles_with_stereo_mark=float(np.mean([("@" in smiles[r]) or ("/" in smiles[r]) for r in rows])))
    for arm in args.arms:
        name = arm + ("_pm3" if args.pm3 else "") + ("_xtb" if args.xtb else "")
        with ThreadPoolExecutor(8) as pool:
            made = list(pool.map(lambda r: generate(smiles[r], positions[r], arm, env, args.xtb, args.pm3), rows.tolist()))
        failures = {}
        recs = []  # per molecule: row, in_t3, pairs and per-pair hits
        for r, out in zip(rows.tolist(), made):
            if isinstance(out, str):
                failures[out] = failures.get(out, 0) + 1
                continue
            sel = np.arange(first[r], first[r + 1])
            quads = []
            from_edges = {(int(u), int(v)) for u, v in dev.edge[:, dev.eptr[r]:dev.eptr[r + 1]].T}
            for k in sel:
                i, j, a, b = (int(t[c][k]) for c in ("i", "j", "a", "b"))
                if (i, a) not in from_edges:
                    a, b = b, a
                assert (i, a) in from_edges and (j, b) in from_edges
                quads.append((i, a, b, j))
            quads = np.array(quads)
            truth = np.where(t["phi"][sel] < 30, 0, np.where(t["phi"][sel] < 120, 1, 2))
            hits = []
            for pos in out:
                d = np.linalg.norm(pos[quads[:, 0]] - pos[quads[:, 3]], axis=1)
                hits.append((by_distance(d, t["d30"][sel], t["d120"][sel]) == truth, d))
            best = max(range(len(hits)), key=lambda k: hits[k][0].sum())
            ob, ob_d = hits[0]
            m1 = by_distance(t["m1"][sel], t["d30"][sel], t["d120"][sel]) == truth
            phi = dihedral(out[0], quads)
            own = np.where(phi < 30, 0, np.where(phi < 120, 1, 2)) == truth
            dft = positions[r]
            iu = np.triu_indices(len(dft), 1)
            full = np.abs(np.linalg.norm(out[0][iu[0]] - out[0][iu[1]], axis=1)
                          - np.linalg.norm(dft[iu[0]] - dft[iu[1]], axis=1))
            recs.append(dict(row=r, t3=r in set(t3.tolist()), cls=t["cls"][sel], ob=ob, ob_best=hits[best][0], own=own,
                             m1=m1, ob_err=np.abs(ob_d - t["dist"][sel]), m1_err=np.abs(t["m1"][sel] - t["dist"][sel]),
                             all_abs=float(full.sum()), all_n=len(full)))
        arm_report = dict(failures=failures, molecules_ok=len(recs))
        for label, subset, classes in (("t3_sp3sp3", True, (3,)), ("random_rot", False, (3, 4)),
                                       ("random_sp3sp3", False, (3,)), ("random_sp2sp3", False, (4,))):
            use = [x for x in recs if x["t3"] == subset and np.isin(x["cls"], classes).any()]
            if not use:
                continue
            den = np.array([np.isin(x["cls"], classes).sum() for x in use], float)
            sums = {key: np.array([x[key][np.isin(x["cls"], classes)].sum() for x in use], float)
                    for key in ("ob", "ob_best", "own", "m1")}
            row = dict(molecules=len(use), pairs=int(den.sum()))
            for key, value in sums.items():
                row[f"{key}_hit"], row[f"{key}_ci95"] = boot(value, den)
            row["ob_minus_m1"], row["ob_minus_m1_ci95"] = boot(sums["ob"] - sums["m1"], den)
            either = np.array([(x["ob"] | x["m1"])[np.isin(x["cls"], classes)].sum() for x in use], float)
            row["either_hit_oracle"] = float(either.sum() / den.sum())
            arm_report[label] = row
        if not recs:
            report[name] = arm_report
            print(name, arm_report, flush=True)
            continue
        arm_report["all_pair_mae_ob_first_mapping"] = float(sum(x["all_abs"] for x in recs) / sum(x["all_n"] for x in recs))
        report[name] = arm_report
        coords = {f"r{x}": m[0].astype(np.float32) for x, m in zip(rows.tolist(), made) if not isinstance(m, str)}
        np.savez_compressed(OUT / f"{args.tag}_{name}.npz", **coords)
        print(name, json.dumps(arm_report, indent=1), flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"obabel_repro_{args.tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("smiles_with_stereo_mark", report["smiles_with_stereo_mark"])


if __name__ == "__main__":
    main()
