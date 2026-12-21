"""CPU checks for the CIP-chirality chain (no GPU, no training). Writes evidence/check_cip.json.

  python check_cip.py [--skip-cohorts]

1. Init identity: the full M1 (backbone + head, torch seed 42) built through the polar seeded builder (what the chain uses) equals,
   tensor for tensor, the one built through the family constructor with recipe seed 42 (the control's construction before U6);
   parameter count, keys and shapes equal the control front checkpoint (front-short35 M1_molmean/final_ema.pt).
2. Feature swap test: 200 chiral-tagged molecules, OGB smiles2graph on the SMILES and on a random-order rewrite, atoms mapped back.
   Raw tags: count molecules whose 9 feature columns differ. CIP swap (column 1 := the cached CIP slot of each SMILES): must be 0.
3. Cohort alignment: with the swap installed, build the train and development cohorts (rows [0, 550000)); install_cip itself stops on any
   atom whose shard tag differs from the SMILES tag or whose per-molecule atom count differs. Reports atoms changed, rows read.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cip_chain  # noqa: E402
import cip_labels  # noqa: E402

CONTROL_FRONT = cip_chain.ARTIFACTS / "front-short35-20261215/M1_molmean/final_ema.pt"


def init_identity(chain):
    import torch

    import models

    chain.INIT_SEED = 42
    chain.patch(None)
    seeded = models.bare_backbone

    def stock():
        from molgap.gptrans_bond_pair_norm import construct_family_model
        from molgap.gptrans_execution_backend import bind_model_layout

        return bind_model_layout(construct_family_model(SimpleNamespace(seed=42), None))

    states = {}
    for name, builder in (("seeded_builder", seeded), ("family_constructor_seed42", stock)):
        models.bare_backbone = builder
        torch.manual_seed(42)
        states[name] = models.TGTNet("m1").state_dict()
    a, b = states["seeded_builder"], states["family_constructor_seed42"]
    same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    control = torch.load(CONTROL_FRONT, map_location="cpu", weights_only=False)["model"]
    shapes = control.keys() == a.keys() and all(control[k].shape == a[k].shape for k in a)
    models.bare_backbone = seeded
    return dict(init_bit_identical=bool(same), parameters=sum(v.numel() for v in a.values() if v.is_floating_point()),
                control_parameters=sum(v.numel() for v in control.values() if v.is_floating_point()), keys_and_shapes_equal_control=bool(shapes))


def swap_test(n=200, seed=1):
    import numpy as np
    from ogb.utils import smiles2graph
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    cip, tag, ptr = cip_labels.load()
    rng = np.random.default_rng(seed)
    marked = np.flatnonzero(np.add.reduceat((tag > 0).astype(np.int64), ptr[:-1]) > 0)
    pick = set(rng.choice(marked, n, replace=False).tolist())
    smiles = {k: s for k, s in enumerate(cip_labels.smiles_rows()) if k in pick}
    raw_differ = cip_differ = other_columns_differ = tag_cache_mismatch = cip_cache_mismatch = 0
    for k, s in smiles.items():
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        x0 = smiles2graph(s)["node_feat"]
        text = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
        order = list(mol.GetPropsAsDict(includePrivate=True, includeComputed=True)["_smilesAtomOutputOrder"])
        x1 = smiles2graph(text)["node_feat"]
        back = x1.copy()
        back[order] = x1  # new atom j is old atom order[j]
        # CIP slots of each string, computed from that string itself (not from the cache)
        _, c0 = cip_labels.labels(Chem.MolFromSmiles(s))
        _, c1 = cip_labels.labels(Chem.MolFromSmiles(text))
        c1_back = c1.copy()
        c1_back[order] = c1
        a, b = x0.copy(), back.copy()
        raw_differ += int(not (a == b).all())
        other_columns_differ += int(not (a[:, [0, 2, 3, 4, 5, 6, 7, 8]] == b[:, [0, 2, 3, 4, 5, 6, 7, 8]]).all())
        a[:, 1], b[:, 1] = c0, c1_back
        cip_differ += int(not (a == b).all())
        tag_cache_mismatch += int((x0[:, 1] != tag[ptr[k]:ptr[k + 1]]).any())
        cip_cache_mismatch += int((c0 != cip[ptr[k]:ptr[k + 1]]).any())
    return dict(molecules=len(smiles), raw_tag_molecules_with_any_feature_difference=raw_differ,
                molecules_differing_in_other_8_columns=other_columns_differ, cip_swapped_molecules_with_any_feature_difference=cip_differ,
                smiles2graph_tag_vs_cache_mismatch=tag_cache_mismatch, cip_vs_cache_mismatch=cip_cache_mismatch)


def cohort_alignment():
    import engine
    import sidecar

    report = []
    cip_chain.install_cip(report)
    local = engine.LOCAL
    shards = sidecar.sidecar_shards(local["sidecar_dir"], local["train_manifest"], local["dev_manifest"], local["dev_dir"])
    for role in ("train", "development"):
        cohort = sidecar.Cohort(local["fixed"], shards, role)
        del cohort
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-cohorts", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "evidence" / "check_cip.json")
    args = parser.parse_args()
    chain = cip_chain.owner(cip_chain.POLAR, "polar_chain")
    result = dict(swap_test=swap_test(), init=init_identity(chain))
    if not args.skip_cohorts:
        result["cohort_alignment"] = cohort_alignment()
    ok = (result["init"]["init_bit_identical"] and result["init"]["keys_and_shapes_equal_control"]
          and result["init"]["parameters"] == result["init"]["control_parameters"]
          and result["swap_test"]["cip_swapped_molecules_with_any_feature_difference"] == 0
          and result["swap_test"]["molecules_differing_in_other_8_columns"] == 0)
    result["ok"] = bool(ok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
