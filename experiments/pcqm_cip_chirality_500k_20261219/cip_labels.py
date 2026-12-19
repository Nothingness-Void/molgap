"""Atom-order-independent chirality labels (CIP R/S) for the OGB atom feature column 1, rows [0, 550000).

  cip_labels.py build  [--out DIR]       parse the OGB SMILES, write cip_labels_550k.npz + stats.json (outside git)
  cip_labels.py perm   [--out DIR]       permutation test on random-SMILES rewrites (labels must not change)

OGB feature column 1 is the RDKit chiral tag: 0 unspecified, 1 CW, 2 CCW, 3 OTHER (4 misc). The tag depends on the
order in which neighbours appear in the SMILES. The CIP label does not. Slot map used by the experiment:
R or r -> 1 (the CW slot), S or s -> 2 (the CCW slot), no CIP label -> 0. Slot 3 and 4 are never produced.
Only the molecule's own SMILES is read (no coordinates, no tail row: rows >= 550000 are never opened).
"""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CSV = Path("D:/molgap-data/ogb_pcqm4mv2_raw/extracted/pcqm4m-v2/raw/data.csv.gz")
OUT = Path("D:/molgap-artifacts/cip-chirality-20261219")
ROWS = 550_000
TAG_INDEX = {"CHI_UNSPECIFIED": 0, "CHI_TETRAHEDRAL_CW": 1, "CHI_TETRAHEDRAL_CCW": 2, "CHI_OTHER": 3}
CIP_SLOT = {"R": 1, "r": 1, "S": 2, "s": 2}


def smiles_rows(rows=ROWS):
    with gzip.open(CSV, "rt") as stream:
        header = next(stream).strip().split(",")
        assert header[:2] == ["idx", "smiles"], header
        for k, line in enumerate(stream):
            if k >= rows:
                return
            idx, smiles = line.split(",")[:2]
            assert int(idx) == k
            yield smiles


def labels(mol):
    """(tag, cip) uint8 arrays per atom. The CIP labeller runs only on molecules that carry a tag."""
    from rdkit.Chem import rdCIPLabeler

    tag = np.fromiter((TAG_INDEX.get(str(a.GetChiralTag()), 4) for a in mol.GetAtoms()), np.uint8, mol.GetNumAtoms())
    cip = np.zeros(len(tag), np.uint8)
    if tag.any():
        rdCIPLabeler.AssignCIPLabels(mol)
        for k, atom in enumerate(mol.GetAtoms()):
            code = atom.GetPropsAsDict().get("_CIPCode")
            cip[k] = CIP_SLOT.get(code, 0)
    return tag, cip


def build(out):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    started = time.time()
    tags, cips, sizes, raw, unsanitized = [], [], [], [], []
    for k, smiles in enumerate(smiles_rows()):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:  # a few OGB rows no longer sanitize in this RDKit: keep the parser's tags, label nothing
            mol = Chem.MolFromSmiles(smiles, sanitize=False)
            if mol is None:
                raise ValueError(f"row {k} does not parse even unsanitized: {smiles}")
            unsanitized.append(k)
            tag = np.fromiter((TAG_INDEX.get(str(a.GetChiralTag()), 4) for a in mol.GetAtoms()), np.uint8, mol.GetNumAtoms())
            cip = np.zeros(len(tag), np.uint8)
            tags.append(tag), cips.append(cip), sizes.append(len(tag)), raw.append(0)
            continue
        tag, cip = labels(mol)
        pseudo = sum(a.GetPropsAsDict().get("_CIPCode") in ("r", "s") for a in mol.GetAtoms()) if tag.any() else 0
        tags.append(tag), cips.append(cip), sizes.append(len(tag)), raw.append(pseudo)
        if k % 100_000 == 0:
            print(f"row {k} {time.time() - started:.0f}s", flush=True)
    tag, cip, size = np.concatenate(tags), np.concatenate(cips), np.asarray(sizes, np.int32)
    ptr = np.r_[0, size.cumsum()]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cip_labels_550k.npz", tag=tag, cip=cip, ptr=ptr)
    marked = np.add.reduceat((tag > 0).astype(np.int64), ptr[:-1]) > 0
    cip_marked = np.add.reduceat((cip > 0).astype(np.int64), ptr[:-1]) > 0
    stats = dict(
        rows=ROWS, atoms=int(len(tag)), unsanitized_rows=unsanitized, seconds=round(time.time() - started),
        tag_counts={str(v): int((tag == v).sum()) for v in range(5)}, cip_slot_counts={str(v): int((cip == v).sum()) for v in range(3)},
        molecules_with_tag=int(marked.sum()), molecules_with_cip_label=int(cip_marked.sum()),
        molecules_tag_without_cip=int((marked & ~cip_marked).sum()), molecules_cip_without_tag=int((~marked & cip_marked).sum()),
        atoms_tagged_cip_none=int(((tag > 0) & (cip == 0)).sum()), atoms_cip_without_tag=int(((tag == 0) & (cip > 0)).sum()),
        atoms_tag_cw_cip_R=int(((tag == 1) & (cip == 1)).sum()), atoms_tag_cw_cip_S=int(((tag == 1) & (cip == 2)).sum()),
        atoms_tag_ccw_cip_R=int(((tag == 2) & (cip == 1)).sum()), atoms_tag_ccw_cip_S=int(((tag == 2) & (cip == 2)).sum()),
        pseudo_asymmetric_atoms_rs_lowercase=int(sum(raw)),
        marked_fraction=float(marked.mean()), sha256_npz=hashlib.sha256((out / "cip_labels_550k.npz").read_bytes()).hexdigest())
    (out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))


def load(rows=ROWS):
    """(cip, tag, ptr) from the cached file; the caller checks `ptr` against the shard atom counts."""
    z = np.load(OUT / "cip_labels_550k.npz")
    return z["cip"], z["tag"], z["ptr"]


def perm(out, n=2000, seed=0):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(ROWS, n, replace=False))
    wanted, smiles = set(pick.tolist()), {}
    for k, s in enumerate(smiles_rows()):
        if k in wanted:
            smiles[k] = s
    cip_same = tag_changed = tag_same = mol_tag_changed = mol_marked = mismatch_atoms = atoms_checked = 0
    cip_identical_mol = marked_total = 0
    for k, s in smiles.items():
        mol = Chem.MolFromSmiles(s)
        tag, cip = labels(mol)
        text = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
        order = list(mol.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
        other = Chem.MolFromSmiles(text)
        tag2, cip2 = labels(other)
        if other.GetNumAtoms() != len(order):
            raise ValueError("atom count differs after rewrite")
        tag2_back = np.zeros_like(tag2)
        cip2_back = np.zeros_like(cip2)
        tag2_back[order], cip2_back[order] = tag2, cip2  # new atom j is old atom order[j]
        atoms_checked += len(tag)
        mismatch_atoms += int((cip != cip2_back).sum())
        cip_identical_mol += int(np.array_equal(cip, cip2_back))
        if tag.any():
            marked_total += 1
            tag_changed += int(((tag != tag2_back) & (tag > 0)).sum())
            tag_same += int(((tag == tag2_back) & (tag > 0)).sum())
            mol_tag_changed += int(not np.array_equal(tag, tag2_back))
    report = dict(molecules=len(smiles), molecules_with_tag=marked_total, atoms_checked=atoms_checked,
                  molecules_cip_identical=cip_identical_mol, atoms_cip_mismatch=mismatch_atoms,
                  tagged_atoms_tag_changed=tag_changed, tagged_atoms_tag_same=tag_same,
                  tagged_atom_change_rate=round(tag_changed / max(tag_changed + tag_same, 1), 4),
                  molecules_with_any_tag_change=mol_tag_changed, seed=seed, rdkit=__import__("rdkit").__version__)
    out.mkdir(parents=True, exist_ok=True)
    (out / "perm_test.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0 if mismatch_atoms == 0 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "perm"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    return build(args.out) if args.command == "build" else perm(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
