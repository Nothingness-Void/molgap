"""Step 0 ligand encoding and matched-family reconstruction (RDKit 2025.03.5)."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import combinations, islice
import json
from pathlib import Path
import sys

import numpy as np
from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector
from rdkit import Chem, rdBase

from molgap.training_reproducibility import atomic_json, sha256_file
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEV_START, SHARD_ROWS, control_counts, dev_distinction, local_shards, pack_shard, shard_paths
from model import ROOT_TYPES, TYPE_IDS

EZ = {Chem.BondStereo.STEREOZ: 1, Chem.BondStereo.STEREOE: -1}
SAME = {**EZ, Chem.BondStereo.STEREOCIS: 1, Chem.BondStereo.STEREOTRANS: -1}
CANON = dict(canonical=True, isomericSmiles=True)


def rx_key(bond):
    return tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))


def sites(mol, root, other, reference, kind):
    atom = mol.GetAtomWithIdx(root)
    neighbors = [a.GetIdx() for a in atom.GetNeighbors() if a.GetIdx() != other]
    assert reference in neighbors and len(neighbors) <= 2, (root, other, reference, neighbors)
    output = [(a, 1 if a == reference else -1, "atom") for a in neighbors]
    if len(neighbors) == 1:
        if atom.GetTotalNumHs() == 1:
            output.append((root, -1, "H"))
        elif (kind == (6, 7) and atom.GetAtomicNum() == 7 and atom.GetFormalCharge() == 0
              and atom.GetTotalValence() == 3 and atom.GetNumRadicalElectrons() == 0):
            output.append((root, -1, "imine_lp"))
    return output


def encoding(mol, declared, stats):
    for bond in declared:
        ref_a, ref_b = bond.GetStereoAtoms()
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        kind = tuple(sorted(a.GetAtomicNum() for a in (bond.GetBeginAtom(), bond.GetEndAtom())))
        left, right = sites(mol, u, v, ref_a, kind), sites(mol, v, u, ref_b, kind)
        real = SAME[bond.GetStereo()]
        stats["roots"] += 1
        stats["neutral_imine_lone_pair_roots"] += any(site[2] == "imine_lp" for site in left + right)
        stats["implicit_H_roots"] += any(site[2] == "H" for site in left + right)
        stats["roots_missing_a_complement"] += len(left) != 2 or len(right) != 2
        yield kind, (u, v), [(a, b, real * sa * sb, ta == tb == "atom")
                             for a, sa, ta in left for b, sb, tb in right]


def strip_ez(mol):
    result = Chem.Mol(mol)
    for bond in result.GetBonds():
        if bond.GetStereo() in SAME:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        if bond.GetBondDir() in (Chem.BondDir.ENDDOWNRIGHT, Chem.BondDir.ENDUPRIGHT):
            bond.SetBondDir(Chem.BondDir.NONE)
    Chem.AssignStereochemistry(result, cleanIt=False, force=True)
    return result


def signature(mol):
    return {rx_key(b): (tuple(b.GetStereoAtoms()), SAME[b.GetStereo()], b.GetBeginAtomIdx())
            for b in mol.GetBonds() if b.GetStereo() in SAME}


def matched(a, b):
    sa, sb = signature(a), signature(b)
    if len(sa) != len(sb):
        return False
    query_a, query_b = strip_ez(a), strip_ez(b)
    for mapping in query_b.GetSubstructMatches(query_a, useChirality=True, uniquify=False, maxMatches=0):
        mapped_keys = {tuple(sorted((mapping[u], mapping[v]))) for u, v in sa}
        if mapped_keys != sb.keys():
            continue
        flips = 0
        for (u, v), (refs_a, sign_a, begin_a) in sa.items():
            refs_b, sign_b, begin_b = sb[tuple(sorted((mapping[u], mapping[v])))]
            if mapping[begin_a] != begin_b:
                refs_b = refs_b[::-1]
            for ra, rb in zip(refs_a, refs_b):
                if mapping[ra] != rb:
                    sign_b = -sign_b
            flips += sign_a != sign_b
        if flips:
            return True
    return False


def distribution(values):
    if not len(values):
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    labels = ("min", "p05", "p25", "median", "p75", "p90", "p95", "max")
    return {"n": len(a), "mean": float(a.mean()), "std_population": float(a.std()),
            **dict(zip(labels, map(float, np.quantile(a, [0, .05, .25, .5, .75, .9, .95, 1]))))}


def family_report(groups):
    pairs = []
    for variants in groups.values():
        if len(variants) < 2:
            continue
        for (sa, a), (sb, b) in combinations(sorted(variants.items()), 2):
            if not matched(Chem.MolFromSmiles(sa), Chem.MolFromSmiles(sb)):
                continue
            achiral = Chem.MolFromSmiles(sa)
            Chem.RemoveStereochemistry(achiral)
            family = Chem.MolToSmiles(achiral, **CANON)
            pairs.append({"family": family, "smiles": [sa, sb], "members": [a, b],
                          "variant_median_abs_gap_difference_meV": abs(
                              np.median([r[1] for r in a]) - np.median([r[1] for r in b])) * 1000,
                          "all_row_pair_abs_gap_differences_meV": [
                              abs(ra[1] - rb[1]) * 1000 for ra in a for rb in b]})
    per_family = defaultdict(list)
    for pair in pairs:
        per_family[pair["family"]].append(pair["variant_median_abs_gap_difference_meV"])
    return {"independent_families": len(per_family), "unique_stereoisomer_pairs": len(pairs),
            "row_pairs": distribution([d for p in pairs for d in p["all_row_pair_abs_gap_differences_meV"]]),
            "variant_pairs": distribution([p["variant_median_abs_gap_difference_meV"] for p in pairs]),
            "one_median_per_family": distribution([np.median(d) for d in per_family.values()]), "pairs": pairs}


TRAIN_ROWS = 100_000
CSV_LABEL_DEV_SHA = "5a8ef02a608f73dad257269d253d5c507b4e3aa480ce4c452b79e4384095b9a2"


def fixed_rows(raw):
    with gzip.open(raw / "raw/data.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        assert next(reader) == ["idx", "smiles", "homolumogap"]
        for row, (index, smiles, gap) in enumerate(islice(reader, TRAIN_ROWS)):
            assert row == int(index)
            yield row, smiles, float(gap)
        # Stream through the gzip gap without parsing its rows.
        for _ in islice(stream, DEV_START - TRAIN_ROWS):
            pass
        for row, (index, smiles, gap) in enumerate(islice(reader, SHARD_ROWS), DEV_START):
            assert row == int(index)
            yield row, smiles, float(gap)


def stereo_bonds(mol):
    return [bond for bond in mol.GetBonds() if bond.GetStereo() in SAME]


def read_source(raw):
    groups = defaultdict(lambda: defaultdict(list))
    role_counts = [Counter(), Counter()]
    roots = [[], []]
    labels = {}
    graphs = {}
    for row, smiles, gap in fixed_rows(raw):
        labels[row] = gap
        if "/" not in smiles and "\\" not in smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        declared = stereo_bonds(mol)
        if not declared:
            continue
        role = int(row >= DEV_START)
        counts = role_counts[role]
        counts["stereo_rows"] += 1
        roots[role].extend((row, kind, bond, pairs, SAME[b.GetStereo()])
                           for b, (kind, bond, pairs) in zip(declared, encoding(mol, declared, counts)))
        x = np.array([atom_to_feature_vector(a) for a in mol.GetAtoms()], dtype=np.uint8)
        bonds = np.zeros((len(x), len(x)), dtype=np.uint8)
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bt, stereo, conj = bond_to_feature_vector(b)
            bonds[u, v] = bonds[v, u] = 1 + 12 * bt + 2 * stereo + conj
        graphs[row] = x, bonds
        if role:
            groups[Chem.MolToSmiles(strip_ez(mol), **CANON)][Chem.MolToSmiles(mol, **CANON)].append([row, gap])
    return roots, role_counts, labels, graphs, family_report(groups)


def sparse_rows(roots, prior_roots):
    root_terms, ligand_terms, root_details, stats = [], [], [], {}
    rademacher = np.random.default_rng(42)
    rademacher_d = np.random.default_rng(44)
    for role, records in zip(("train", "development"), roots):
        if role == "development":
            # Step 0 drew one root sign over the full original train prefix before dev.
            rademacher = np.random.default_rng(42)
            rademacher.integers(0, 2, size=prior_roots)
        signs_b = rademacher.integers(0, 2, size=len(records)) * 2 - 1
        flips_d = rademacher_d.integers(0, 2, size=len(records)) * 2 - 1
        signs = np.array([record[-1] for record in records])
        replacements = signs * flips_d
        kinds = Counter(str(record[1]) for record in records)
        moved = Counter(str(record[1]) for record, flip in zip(records, flips_d) if flip == -1)
        stats[role] = dict(root_types=dict(kinds), D_flipped_by_kind={k: moved[k] for k in kinds},
                           **control_counts(role, signs, signs_b, flips_d == -1))
        for (row, kind, (u, v), pairs, reference), placebo, replacement in zip(records, signs_b, replacements):
            channel = TYPE_IDS.get(kind, len(ROOT_TYPES))
            root_terms.extend((row, a, b, channel, placebo) for a, b in ((u, v), (v, u)))
            root_details.append((reference, 2 * len(pairs)))
            for a, b, physical, _ in pairs:
                shuffle_sign = physical * reference * replacement
                ligand_terms.extend((row, x, y, channel, physical, shuffle_sign) for x, y in ((a, b), (b, a)))

    root = np.asarray(root_terms, dtype=np.int32)
    ligand = np.asarray(ligand_terms, dtype=np.int32)
    # In these pinned rows each directed cell receives at most one ligand contribution.
    # Consequently root flips preserve the exact nonzero support after accumulation.
    if len(np.unique(ligand[:, :3], axis=0)) != len(ligand):
        raise ValueError("Ligand collision changes the support verification contract")
    return root, ligand, np.asarray(root_details, dtype=np.int32), stats


def build_assets(args):
    step0 = json.loads(args.step0.read_text(encoding="utf-8"))
    if rdBase.rdkitVersion != step0["rdkit"]:
        raise ValueError("RDKit version differs from Step 0")
    roots, counts, labels, graphs, families = read_source(args.raw)
    dev = step0["results"]["development"]
    def by_family(report):
        return {(pair["family"], tuple(pair["smiles"])): pair for pair in report["pairs"]}

    observed_pairs, expected_pairs = by_family(families), by_family(dev["matched"])
    if observed_pairs != expected_pairs or (families["independent_families"], counts[1]["stereo_rows"]) != (31, 4062):
        missing = expected_pairs.keys() - observed_pairs.keys()
        extra = observed_pairs.keys() - expected_pairs.keys()
        mismatched = [p for p in expected_pairs.keys() & observed_pairs.keys() if expected_pairs[p] != observed_pairs[p]]
        raise ValueError(f"Step 0 mismatch: missing={missing}, extra={extra}, values={mismatched}, {counts[1]}")
    families = dev["matched"]
    development_labels = np.array([labels[i] for i in range(DEV_START, DEV_START + SHARD_ROWS)], dtype="<f4")
    if hashlib.sha256(development_labels.tobytes()).hexdigest() != CSV_LABEL_DEV_SHA:
        raise ValueError("Dev labels differ from Step 0")
    for start, _, path in shard_paths(*local_shards(args.data_root, args.dev_shard)):
        for _, bucket in pack_shard(path, start):
            expected = np.array([labels[row] for row in bucket["rows"]], dtype=np.float32)
            if not np.array_equal(bucket["y"], expected):
                raise ValueError(f"Raw and fixed labels disagree at {start}")
            for i, row in enumerate(bucket["rows"]):
                if row in graphs:
                    x, bonds = graphs[row]
                    n = len(x)
                    if not (int(bucket["valid"][i].sum()) == n
                            and np.array_equal(x, bucket["atom"][i, :n])
                            and np.array_equal(bonds, bucket["bond"][i, :n, :n])):
                        raise ValueError(f"Stereo graph atom or bond mapping differs at row {row}")
    root, ligand, root_details, controls = sparse_rows(roots, step0["results"]["train"]["counts"]["roots"])
    distinction = dev_distinction(ligand, families["pairs"])
    np.savez_compressed(args.assets / "ez_cache.npz", root=root, ligand=ligand, root_details=root_details,
                        dev_rows=np.unique(ligand[ligand[:, 0] >= DEV_START, 0]))
    atomic_json(args.assets / "families.json", families["pairs"])
    atomic_json(args.assets.parent / "encoding_proof.json", dict(
        step0_sha256=sha256_file(args.step0), rdkit=rdBase.rdkitVersion,
        verified_label_rows=len(labels), verified_stereo_atom_and_bond_mappings=len(graphs),
        train=counts[0], development=counts[1], controls=controls,
        root_directed_cells=len(root), ligand_directed_cells=len(ligand),
        matched_families=families["independent_families"],
        cache_sha256=sha256_file(args.assets / "ez_cache.npz"),
        families_sha256=sha256_file(args.assets / "families.json"), **distinction))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--step0", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dev-shard", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    build_assets(parser.parse_args())
