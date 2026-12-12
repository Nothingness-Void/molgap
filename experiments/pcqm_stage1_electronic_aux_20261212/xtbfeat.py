"""GFN2-xTB electronic labels on the official DFT geometries (training-time labels only).

Per molecule (SDF order = heavy atoms first, then H; same heavy order as the OGB graph):
  q_heavy[n]   GFN2 partial charge of each heavy atom, with its H atoms folded in (group charge)
  q_atom[n]    GFN2 partial charge of the heavy atom alone
  homo_w[n], lumo_w[n]   share of the HOMO / LUMO coefficient^2 on each heavy atom (H folded in), sums to 1
  bond[b,3]    (heavy i, heavy j, Wiberg bond order) for every SDF heavy-heavy bond
  scal[8]      HOMO-1, HOMO, LUMO, LUMO+1 (eV), gap (eV), dipole (Debye), total energy / n_atoms (Eh), n_ao
xyz[n,3]  SDF heavy-atom coordinates, used only to map SDF order onto the graph order (align.py)
Failures give ok=False and NaN-free zeros so shards stay rectangular-by-offsets.
"""
import os
import re
import subprocess
import tempfile

import numpy as np

XTB = "D:/molgap-artifacts/xtb_env_rotdiag/Library/bin/xtb.exe"
XTBHOME = "D:/molgap-artifacts/xtb_env_rotdiag/Library/share/xtb"
HA = 27.211386245988
SHELL_AO = {"s": 1, "p": 3, "d": 6, "f": 10}  # molden writes Cartesian d (6) in the coefficient vectors
DIPOLE = re.compile(r"full:\s+\S+\s+\S+\s+\S+\s+(\S+)")
ENERGY = re.compile(r"TOTAL ENERGY\s+(\S+) Eh")


def parse_block(block):
    lines = block.split("\n")
    n_atom, n_bond = int(lines[3][:3]), int(lines[3][3:6])
    elements = [lines[4 + i].split()[3] for i in range(n_atom)]
    bonds = [(int(lines[4 + n_atom + k][:3]) - 1, int(lines[4 + n_atom + k][3:6]) - 1) for k in range(n_bond)]
    return n_atom, elements, bonds


def parse_molden(path):
    lines = open(path).read().split("\n")
    ao_per_atom, energy, occ, coef = [], [], [], []
    mode, cur = None, None
    for ln in lines:
        s = ln.strip()
        if s.startswith("["):
            mode = s.lower()
            continue
        if mode == "[gto]":
            parts = s.split()
            if not parts:
                cur = None
            elif cur is None and len(parts) == 2:
                ao_per_atom.append(0)
                cur = len(ao_per_atom) - 1
            elif parts[0].lower() in SHELL_AO and len(parts) == 3:
                ao_per_atom[cur] += SHELL_AO[parts[0].lower()]
        elif mode == "[mo]":
            if s.startswith("Ene="):
                energy.append(float(s.split("=")[1]))
                coef.append([])
            elif s.startswith("Occup="):
                occ.append(float(s.split("=")[1]))
            elif s and s[0].isdigit():
                coef[-1].append(float(s.split()[1]))
    return np.array(ao_per_atom), np.array(energy), np.array(occ), np.array(coef)


def run_molecule(block, workdir):
    n_atom, elements, bonds = parse_block(block)
    xyz = np.array([[float(v) for v in block.split(chr(10))[4 + i].split()[:3]] for i in range(n_atom)], np.float32)
    n_heavy = sum(e != "H" for e in elements)
    assert all(e != "H" for e in elements[:n_heavy]) and all(e == "H" for e in elements[n_heavy:])
    path = os.path.join(workdir, "m.sdf")
    open(path, "w", newline="\n").write(block)
    for stale in ("charges", "wbo", "molden.input", "xtbrestart"):
        if os.path.exists(os.path.join(workdir, stale)):
            os.remove(os.path.join(workdir, stale))
    env = dict(os.environ, OMP_NUM_THREADS="1", XTBHOME=XTBHOME, MKL_NUM_THREADS="1")
    res = subprocess.run([XTB, "m.sdf", "--gfn", "2", "--sp", "--chrg", "0", "--pop", "--molden"], cwd=workdir,
                         env=env, capture_output=True, text=True, timeout=120)
    out = res.stdout
    if res.returncode != 0 or "normal termination" not in res.stderr + out:
        raise RuntimeError("xtb failed")
    q = np.loadtxt(os.path.join(workdir, "charges"), ndmin=1)
    wbo = {}
    for ln in open(os.path.join(workdir, "wbo")):
        p = ln.split()
        if len(p) == 3 and p[0].isdigit():
            wbo[(int(p[0]) - 1, int(p[1]) - 1)] = float(p[2])
            wbo[(int(p[1]) - 1, int(p[0]) - 1)] = float(p[2])
    ao, ene, occ, coef = parse_molden(os.path.join(workdir, "molden.input"))
    assert coef.shape[1] == ao.sum(), (coef.shape, ao.sum())
    homo = int(np.sum(occ > 1.0)) - 1
    atom_of_ao = np.repeat(np.arange(len(ao)), ao)
    parent = np.arange(n_atom)
    for i, j in bonds:  # fold each H into the heavy atom it is bonded to
        if i >= n_heavy > j:
            parent[i] = j
        elif j >= n_heavy > i:
            parent[j] = i

    def weights(m):
        w = np.bincount(atom_of_ao, weights=coef[m] ** 2, minlength=n_atom)
        w = np.bincount(parent, weights=w, minlength=n_atom)[:n_heavy]
        return (w / w.sum()).astype(np.float32)

    q_group = np.bincount(parent, weights=q, minlength=n_atom)[:n_heavy]
    heavy_bonds = [(i, j, wbo.get((i, j), 0.0)) for i, j in bonds if i < n_heavy and j < n_heavy]
    e = ene * HA
    dip = DIPOLE.findall(out)
    energy = ENERGY.findall(out)
    scal = [e[homo - 1] if homo >= 1 else e[homo], e[homo], e[homo + 1], e[homo + 2] if homo + 2 < len(e) else e[homo + 1],
            e[homo + 1] - e[homo], float(dip[-1]) if dip else 0.0, float(energy[-1]) / n_atom, float(coef.shape[1])]
    return dict(q_group=q_group.astype(np.float32), q_atom=q[:n_heavy].astype(np.float32), homo_w=weights(homo),
                lumo_w=weights(homo + 1), xyz=xyz[:n_heavy], bond=np.array(heavy_bonds, dtype=np.float32).reshape(-1, 3),
                scal=np.array(scal, dtype=np.float32))
