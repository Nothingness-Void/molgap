"""Replicate-molecule bound on the front-half ceiling (protocol_addendum_4). Stages: keys, measure."""
import csv
import gzip
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from hashlib import blake2b
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

HERE = Path(__file__).resolve().parent
PRIMARY = Path("D:/文档/molgap")
ZIP = PRIMARY / "data" / "raw" / "pcqm4m-v2.zip"
STORE = "D:/molgap-artifacts/tgt-325m-s2s3-colab-20261207/pcqm_325m_minustail_store.pt"
CACHE = Path("D:/molgap-artifacts/stage1-ceiling-push-20261211/ceiling")
STOP = 3_250_000
M1_500K = ("D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage1_v2/tgt_m1_500k/"
           "M1_molmean/final_ema.pt")
sys.dont_write_bytecode = True
RDLogger.DisableLog("rdApp.*")


def smiles_rows():
    with zipfile.ZipFile(ZIP) as archive, archive.open("pcqm4m-v2/raw/data.csv.gz") as raw:
        reader = csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="utf-8"))
        assert next(reader)[:2] == ["idx", "smiles"]
        for row, line in zip(range(STOP), reader):
            assert int(line[0]) == row
            yield row, line[1]


def keys():
    """Group rows by stereo- and isotope-free canonical SMILES; keep groups of two or more."""
    CACHE.mkdir(parents=True, exist_ok=True)
    first, groups, smiles_of, failed, t0 = {}, defaultdict(list), {}, 0, time.time()
    for row, smiles in smiles_rows():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            failed += 1
            continue
        key = blake2b(Chem.MolToSmiles(mol, isomericSmiles=False).encode(), digest_size=10).digest()
        if key in first:
            groups[key].append(row)
        else:
            first[key] = row
        if row % 250_000 == 0:
            print(f"row {row} groups {len(groups)} {time.time() - t0:.0f}s", flush=True)
    members = [[first[k]] + v for k, v in groups.items()]
    wanted = {r for g in members for r in g}
    for row, smiles in smiles_rows():
        if row in wanted:
            smiles_of[row] = smiles
    (CACHE / "groups.json").write_text(json.dumps(dict(groups=members, smiles=smiles_of, failed=failed)))
    print(f"groups {len(members)} rows {len(wanted)} failed {failed}")


def clean_rows(z, limit):
    """Replicate members whose whole skeleton group lies at rows >= 550,000 (no training-set partner of M1 500K)."""
    lowest = {}
    for group in json.loads((CACHE / "groups.json").read_text())["groups"]:
        low = min(group)
        for r in group:
            lowest[r] = low
    rows = sorted({int(r) for k, a, b in zip(z["kind"], z["a"], z["b"]) if k != "other_stereo"
                   for r in (a, b) if r >= 550_000 and lowest[int(r)] >= 550_000})
    return np.array(rows)[:limit]


def relation(a, b):
    """Kind of the pair of RDKit molecules that share a stereo-free skeleton."""
    iso_a, iso_b = Chem.MolToSmiles(a), Chem.MolToSmiles(b)
    if iso_a == iso_b:
        return "duplicate"
    mirror = Chem.Mol(a)
    for atom in mirror.GetAtoms():
        atom.InvertChirality()
    if Chem.MolToSmiles(mirror) == iso_b:
        return "enantiomer"
    plain = []
    for mol in (a, b):
        copy = Chem.Mol(mol)
        for atom in copy.GetAtoms():
            atom.SetIsotope(0)
        plain.append(Chem.MolToSmiles(copy))
    if plain[0] == plain[1]:
        return "isotope"
    return "other_stereo"


def measure():
    """Replicate differences (distances, rotatable valleys, gap labels) and the 500K M1 / C1 on unseen members."""
    import torch

    import c1_eval  # sets up the repo import paths and the frozen C1 pieces
    import score as S
    from sidecar import Cohort, packed_indices

    sys.path.insert(0, str(PRIMARY / "experiments" / "pcqm_stage1_rotdiag_local_20261211"))
    import common as rot

    store = torch.load(STORE, mmap=True, map_location="cpu", weights_only=False)
    xptr, eptr = store["node_ptr"].numpy(), store["edge_ptr"].numpy()
    pos_all, valid, y = store["all_pos"].numpy(), store["all_valid"].numpy(), store["all_y"].numpy()
    cache = json.loads((CACHE / "groups.json").read_text())
    smiles = {int(k): v for k, v in cache["smiles"].items()}

    def graph(row):
        a, b, c, d = xptr[row], xptr[row + 1], eptr[row], eptr[row + 1]
        return rot.Mol(store["all_x"][a:b].numpy().astype(np.int32), store["all_edge_index"][:, c:d].numpy().astype(np.int32),
                       store["all_edge_attr"][c:d].numpy().astype(np.int32))

    def parse(row):
        mol = Chem.MolFromSmiles(smiles[row])
        want = (store["all_x"][xptr[row]:xptr[row + 1], 0].numpy().astype(int) + 1).tolist()
        return mol if [a.GetAtomicNum() for a in mol.GetAtoms()] == want else None

    def skeleton(mol):
        copy = Chem.Mol(mol)
        Chem.RemoveStereochemistry(copy)
        for atom in copy.GetAtoms():
            atom.SetIsotope(0)
        return copy

    pairs, skipped = [], defaultdict(int)
    for group in cache["groups"]:
        mols = {r: parse(r) for r in group[:6]}
        rows = [r for r in mols if mols[r] is not None and valid[r]]
        # disjoint pairs: each molecule is used once, so large groups do not dominate
        for a, b in zip(rows[::2], rows[1::2]):
            pairs.append((a, b, relation(mols[a], mols[b]), mols[a], mols[b]))
    print("pairs", len(pairs), {k: sum(p[2] == k for p in pairs) for k in
                               ("duplicate", "enantiomer", "isotope", "other_stereo")}, flush=True)

    rng = np.random.default_rng(0)
    other = [p for p in pairs if p[2] == "other_stereo"]
    chosen = [p for p in pairs if p[2] != "other_stereo"]
    if len(chosen) > 40_000:
        chosen = [chosen[k] for k in rng.choice(len(chosen), 40_000, replace=False)]
    chosen += [other[k] for k in rng.choice(len(other), min(len(other), 10_000), replace=False)] if other else []

    names = ("lt8", "spd1", "spd2", "spd3", "ge4_lt8")
    rows_out = defaultdict(list)
    for a, b, kind, ma, mb in chosen:
        matches = skeleton(mb).GetSubstructMatches(skeleton(ma), uniquify=False, useChirality=False, maxMatches=48)
        if not matches or ma.GetNumAtoms() != mb.GetNumAtoms():
            skipped["unmatched"] += 1
            continue
        pa = pos_all[xptr[a]:xptr[a + 1]].astype(np.float64)
        pb = pos_all[xptr[b]:xptr[b + 1]].astype(np.float64)
        n = len(pa)
        spd = Chem.GetDistanceMatrix(ma)
        iu = np.triu_indices(n, 1)
        da = np.linalg.norm(pa[:, None] - pa[None], axis=-1)[iu]
        mol = graph(a)
        quads = []
        for i, j, hops, cls, path in rot.pairs34(mol):
            if hops == 3 and cls in rot.ROT:
                quads.append(path)
        quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
        results = []
        for match in (matches[rng.integers(len(matches))], None):
            for m in ([match] if match is not None else matches):
                m = np.asarray(m)
                q = pb[m]
                db = np.linalg.norm(q[:, None] - q[None], axis=-1)[iu]
                diff = np.abs(da - db)
                mean = (da + db) / 2
                h = spd[iu]
                masks = (mean < 8, h == 1, h == 2, h == 3, (h >= 4) & (mean < 8))
                same = 0
                if len(quads):
                    va = rot.valley_of(rot.torsion_geometry(pa, quads)[0])
                    vb = rot.valley_of(rot.torsion_geometry(q, quads)[0])
                    same = int((va == vb).sum())
                results.append((match is None, [diff[k].sum() for k in masks], [int(k.sum()) for k in masks], same))
        first = results[0]
        best = min(results[1:], key=lambda r: r[1][0])
        rows_out["kind"].append(kind)
        rows_out["a"].append(a)
        rows_out["b"].append(b)
        rows_out["sum_random"].append(first[1])
        rows_out["sum_best"].append(best[1])
        rows_out["count"].append(first[2])
        rows_out["rot"].append(len(quads))
        rows_out["same_random"].append(first[3])
        rows_out["same_best"].append(best[3])
        rows_out["gap_diff"].append(abs(float(y[a]) - float(y[b])))
    z = {k: np.asarray(v) for k, v in rows_out.items()}
    np.savez_compressed(CACHE / "pairs.npz", **z)

    report = dict(found={k: sum(p[2] == k for p in pairs) for k in set(p[2] for p in pairs)}, skipped=dict(skipped))
    for label, kinds in (("replicate", ("duplicate", "enantiomer", "isotope")), ("enantiomer", ("enantiomer",)),
                         ("duplicate", ("duplicate",)), ("isotope", ("isotope",)), ("other_stereo", ("other_stereo",))):
        pick = np.isin(z["kind"], kinds)
        if not pick.any():
            continue
        entry = dict(pairs=int(pick.sum()), rot_pairs=int(z["rot"][pick].sum()),
                     gap_abs_diff_meV=float(z["gap_diff"][pick].mean() * 1000),
                     gap_abs_diff_median_meV=float(np.median(z["gap_diff"][pick]) * 1000))
        for mode in ("random", "best"):
            total = z[f"sum_{mode}"][pick].sum(0) / z["count"][pick].sum(0)
            entry[f"distance_diff_{mode}"] = dict(zip(names, total.round(5).tolist()))
            agree = z[f"same_{mode}"][pick].sum() / max(z["rot"][pick].sum(), 1)
            entry[f"valley_agree_{mode}"] = float(agree)
            entry[f"valley_hit_upper_{mode}"] = float((1 + np.sqrt(max(6 * agree - 2, 0))) / 3)
        report[label] = entry

    # the accepted 500K front (and frozen C1) on replicate members it never saw
    unseen = np.array(sorted({int(r) for k, a, b in zip(z["kind"], z["a"], z["b"]) if k != "other_stereo"
                              for r in (a, b) if r >= 550_000}))[:60_000]
    xi, ptr = packed_indices(xptr, unseen)
    ei, edge_ptr = packed_indices(eptr, unseen)
    cohort = object.__new__(Cohort)
    cohort.x = store["all_x"].numpy()[xi].astype(np.int32)
    cohort.edge = store["all_edge_index"].numpy()[:, ei].astype(np.int32)
    cohort.bond = store["all_edge_attr"].numpy()[ei].astype(np.int32)
    cohort.xptr, cohort.eptr = ptr, edge_ptr
    cohort.labels, cohort.valid = y[unseen].copy(), valid[unseen].copy()
    cohort.pos = pos_all[xi].astype(np.float32)
    cohort.num_rows, cohort.start = len(unseen), 0
    report["m1_500k_on_unseen_replicates"] = score_front(cohort)
    (HERE / "results" / "ceiling.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def score_front(cohort):
    import torch

    import c1_eval as E
    import score as S

    front = E.arms.load_predictor("base", M1_500K)
    saved = torch.load(E.C1, map_location="cpu", weights_only=False)
    c1 = E.TGTNet("m2").cuda()
    c1.dist_in = E.ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    c1.eval()
    mean, std = saved["identity"]["task"]["norm"]
    total, gap_error = 0, 0.0
    with torch.no_grad():
        for cpu, rows in cohort.batches(256):
            batch = S.to_device(cpu)
            g, i, j = S.pair_index(batch)
            distance, _ = S.true_bins(batch, g, i, j)
            spd = S.shortest_paths(batch)[g, i, j]
            median = S.readouts(front(batch, g, i, j)["probs"])["median"]
            error = (median - distance).abs().double()
            masks = (distance < 8, spd == 1, spd == 2, spd == 3, (spd >= 4) & (distance < 8))
            total = total + torch.stack([torch.stack([error[k].sum(), k.sum().double()]) for k in masks])
            pure = E.to_device_pure2d(cpu)
            indices = E.pair_index(pure, only_valid=False)
            gap, _ = c1(pure, delta=c1.dist_in(front(pure, *indices)["probs"], pure.execution_layout["mask"], indices))
            gap_error += float(np.abs(gap.float().cpu().numpy() * std + mean - cohort.labels[rows]).sum())
    mae = (total[:, 0] / total[:, 1]).tolist()
    return dict(molecules=cohort.num_rows, distance_mae=dict(zip(("lt8", "spd1", "spd2", "spd3", "ge4_lt8"), mae)),
                gap_mae_meV=gap_error / cohort.num_rows * 1000)


if __name__ == "__main__":
    measure() if sys.argv[1:] == ["measure"] else keys()
