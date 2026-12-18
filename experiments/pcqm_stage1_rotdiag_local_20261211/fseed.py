"""f_seed: valley disagreement between 5 `obabel --gen3d` runs on the T3 molecules. CPU."""
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import (CACHE, SP3SP3, boot_ratio, ci, load_shard, np, rdkit_mol, save, smiles_table, torsion_geometry,
                    valley_of)

from rdkit import Chem

ROUNDS = 5
BIN = Path(sys.prefix) / "Lib" / "site-packages" / "openbabel" / "bin"


def main():
    started = time.perf_counter()
    # obabel cannot open its data files under a non-ASCII path
    datadir = Path(tempfile.gettempdir()) / "rotdiag_obdata"
    assert str(datadir).isascii()
    shutil.copytree(BIN / "data", datadir, dirs_exist_ok=True)
    # the wheel ships CRLF data files while the fragment index holds LF byte offsets; fix the temporary copy only
    for name in ("rigid-fragments.txt", "rigid-fragments-index.txt", "ring-fragments.txt"):
        data = (datadir / name).read_bytes().replace(b"\r\n", b"\n")
        (datadir / name).write_bytes(data)
    lf = (datadir / "rigid-fragments.txt").read_bytes()
    offsets = [int(x.split()[-1]) for x in (datadir / "rigid-fragments-index.txt").read_text().splitlines() if x.strip()]
    assert all(o == 0 or lf[o - 1:o] == b"\n" for o in offsets), "fragment offsets do not hit line starts"
    env = dict(os.environ, BABEL_DATADIR=str(datadir))
    dev = load_shard(10)
    smiles = smiles_table(dev.start, dev.start + dev.num_rows)
    table = dict(np.load(CACHE / "dev.npz"))
    pick = (table["spd"] == 3) & (table["cls"] == SP3SP3)
    m = {name: value[pick] for name, value in table.items()}
    rows = np.load(CACHE / "t3_rows.npy").tolist()
    mols = {r: rdkit_mol(smiles[r], dev, r) for r in rows}
    quads = {}
    for r in rows:
        mol, quads[r] = mols[r], []
        for k in np.flatnonzero(m["row"] == r):
            i, j, a, b = (int(m[name][k]) for name in ("i", "j", "a", "b"))
            if mol.GetBondBetweenAtoms(i, a) is None or mol.GetBondBetweenAtoms(j, b) is None:
                a, b = b, a
            assert mol.GetBondBetweenAtoms(i, a) is not None and mol.GetBondBetweenAtoms(j, b) is not None
            quads[r].append((i, a, b, j))
    runs = {r: [] for r in rows}
    reasons = {}
    for round_ in range(ROUNDS):
        for r in rows:
            p = subprocess.run([str(BIN / "obabel.exe"), "-ismi", "-osdf", "--gen3d"], env=env,
                               input=(smiles[r] + "\n").encode(), capture_output=True, timeout=300)
            text = p.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
            out = Chem.MolFromMolBlock(text, sanitize=False, removeHs=False) if text else None
            n = mols[r].GetNumAtoms()
            if (p.returncode or out is None or out.GetNumAtoms() < n or b"Cannot open" in p.stderr
                    or [a.GetAtomicNum() for a in out.GetAtoms()][:n] != [a.GetAtomicNum() for a in mols[r].GetAtoms()]):
                reasons.setdefault(r, "error or atom mismatch")
                continue
            pos = out.GetConformer().GetPositions()[:n]
            if np.abs(pos).max() == 0:
                reasons.setdefault(r, "zero coordinates")
                continue
            runs[r].append(pos)
        print("round", round_ + 1, f"{time.perf_counter() - started:.0f}s", flush=True)
    used = [r for r in rows if len(runs[r]) == ROUNDS]
    identical = [r for r in used if all(np.array_equal(runs[r][0], x) for x in runs[r][1:])]
    record = dict(molecules=len(used), failed=len(rows) - len(used), runs_per_molecule=ROUNDS,
                  molecules_with_identical_coordinates=len(identical), random=len(identical) < len(used))
    if record["random"]:
        num, den = [], []
        for r in used:
            v = np.stack([valley_of(torsion_geometry(pos, quads[r])[0]) for pos in runs[r]])
            bad = [v[a] != v[b] for a, b in itertools.combinations(range(ROUNDS), 2)]
            num.append(np.mean(bad, axis=0).sum())
            den.append(v.shape[1])
        q, draws = boot_ratio(np.array(num), np.array(den))
        f = lambda x: (1 - np.sqrt(1 - 2 * x)) / 2  # noqa: E731
        with np.errstate(invalid="ignore"):
            record.update(pairs=int(sum(den)), q=dict(value=float(q), ci95=ci(draws)),
                          f_seed=dict(value=float(f(q)), ci95=ci(f(draws)),
                                      share_of_draws_above_q_half=float(np.mean(draws > 0.5))))
    record["seconds"] = time.perf_counter() - started
    save("fseed_result.json", record)
    print(record)


if __name__ == "__main__":
    main()
