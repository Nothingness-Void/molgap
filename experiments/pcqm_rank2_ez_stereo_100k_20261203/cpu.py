"""CPU checks against the pinned initialization, data and GPTrans implementation."""
from copy import deepcopy
import json

import numpy as np
import torch

from data import batch_of, build_bucket, control_counts, DEV_START, dev_distinction, row_slots, tensors
from model import ADDON_PARAMS, ARMS, BASE_PARAMS, ExperimentModel
from molgap.gptrans_bond_local import BondLocalGPTrans
from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.training_reproducibility import atomic_json, sha256_file


def relabel(bucket, i, rng):
    n = int(bucket["valid"][i].sum())
    order = np.r_[rng.permutation(n), np.arange(n, bucket["atom"].shape[1])]
    inverse = np.argsort(order)
    original = {k: v[i:i + 1] for k, v in bucket.items()}
    permuted = build_bucket(original["atom"][:, order],
                            original["bond"][:, order][:, :, order],
                            original["valid"], original["y"], original["rows"])
    for key in ("root", "ligand"):
        permuted[key] = original[key].copy()
        permuted[key][:, :, :2] = inverse[original[key][:, :, :2]]
    return permuted


def packed_baseline(model, batch):
    mask = batch.layout[0]
    count = mask.sum(1)
    owner = torch.arange(len(mask)).repeat_interleave(count)
    offsets = torch.cat((count.new_zeros(1), count.cumsum(0)[:-1]))
    g, u, v = batch.edges
    edges = torch.stack((offsets[g] + u, offsets[g] + v))
    return BondLocalGPTrans.forward(model, batch.atom[mask], edges, batch.edge_attr, owner).view(-1)


def separation(asset, families, store):
    with np.load(asset / "ez_cache.npz") as cache:
        root, ligand, details = cache["root"], cache["ligand"], cache["root_details"]
    summary = {}
    for role, dev in (("train", False), ("development", True)):
        r, c = root[(root[:, 0] >= DEV_START) == dev], ligand[(ligand[:, 0] >= DEV_START) == dev]
        reference, cells = details[(root[::2, 0] >= DEV_START) == dev].T
        flipped = c[:, 4] != c[:, 5]
        root_flipped = flipped[np.r_[0, cells.cumsum()[:-1]]]
        if not (np.all(cells > 0) and np.array_equal(r[::2], r[1::2, [0, 2, 1, 3, 4]])
                and np.array_equal(c[::2], c[1::2, [0, 2, 1, 3, 4, 5]])
                and np.array_equal(np.repeat(r[::2, [0, 3]], cells, axis=0), c[:, [0, 3]])
                and np.array_equal(np.repeat(root_flipped, cells), flipped)):
            raise ValueError(f"Root-wise C/D flips or undirected symmetry differ on {role}")
        controls = control_counts(role, reference, r[::2, 4], root_flipped)
        for bucket in store[role]:
            if not (np.array_equal(bucket["root"], row_slots(bucket["rows"], root))
                    and np.array_equal(bucket["ligand"], row_slots(bucket["rows"], ligand))):
                raise ValueError(f"Packed sparse terms differ from the {role} E/Z assets")
        left = {tuple(k[:3]): k[3:] for k in r}
        gram = np.zeros((6, 6), dtype=np.int64)
        for row, u, v, ct, cs, _ in c:
            if (key := (row, u, v)) in left:
                bt, bs = left[key]
                gram[bt, ct] += bs * cs
        if len(left) != len(r) or not np.all(np.abs(c[:, 4:]) == 1):
            raise ValueError(f"Root uniqueness or C/D support differs on {role}")
        b_energy = np.bincount(r[:, 3], minlength=6)
        c_energy = np.bincount(c[:, 3], minlength=6)
        active_b = b_energy > 0
        residual = c_energy - ((gram[active_b] ** 2) / b_energy[active_b, None]).sum(axis=0)
        if not np.all(residual[c_energy > 0] > 0):
            raise ValueError(f"C has a populated column in B's span on {role}")
        summary[role] = dict(B_transpose_C=gram.tolist(), C_D_identical_support=True,
                             orthogonal_energy_fraction=float(residual.sum() / c_energy.sum()),
                             active_C_columns=int(np.count_nonzero(c_energy)), signed_cells=len(c),
                             shuffled_sign_changes=int(np.count_nonzero(flipped)), controls=controls)

    return summary, dev_distinction(ligand, families)


@torch.inference_mode()
def score_cpu(cache, asset, output, initial_state, init_info):
    families = json.loads((asset / "families.json").read_text(encoding="utf-8"))
    with np.load(asset / "ez_cache.npz") as payload:
        stereo_rows = payload["dev_rows"]
    pairs = [[np.asarray(variant)[:, 0].astype(int).tolist() for variant in f["members"]] for f in families]
    exact_members = {row for pair in pairs for variant in pair for row in variant}
    store = tensors(cache)
    design, distinction = separation(asset, families, store)
    dev = store["development"]
    rng = np.random.default_rng(42)
    no_stereo = np.setdiff1d(np.arange(DEV_START, DEV_START + 50_000), stereo_rows)
    samples = exact_members | set(rng.choice(stereo_rows, 48, replace=False)) | set(rng.choice(no_stereo, 16, replace=False))
    models = {arm: ExperimentModel(arm, initial_state).eval() for arm in ARMS}
    true_baseline = construct_family_model(None, None).eval()
    true_baseline.load_state_dict(initial_state, strict=True)
    zeros = {arm: deepcopy(model) for arm, model in models.items() if arm != ARMS[0]}
    counts = {arm: sum(p.numel() for p in m.parameters() if p.requires_grad) for arm, m in models.items()}
    assert counts == dict(zip(ARMS, [BASE_PARAMS] + [BASE_PARAMS + ADDON_PARAMS] * 3))
    probe = torch.linspace(-0.06, 0.06, ADDON_PARAMS).reshape(6, 32)
    for arm in ARMS[1:]:
        models[arm].backbone.ez_weight.copy_(probe)

    perm_diff = dict.fromkeys(ARMS, 0.)
    zero_diff = dict.fromkeys(ARMS[1:], 0.)
    outputs = {arm: {} for arm in ARMS}
    max_retained_diff = 0.
    for bucket in dev:
        for i in np.flatnonzero(np.isin(bucket["rows"], list(samples))):
            row = int(bucket["rows"][i])
            ids = np.array([i])
            permuted = relabel(bucket, i, rng)
            baseline_batch = batch_of(bucket, ids, "cpu", ARMS[0])
            base = models[ARMS[0]](baseline_batch)
            max_retained_diff = max(max_retained_diff, float((base - packed_baseline(true_baseline, baseline_batch)).abs()))
            for arm, model in models.items():
                batch = batch_of(bucket, ids, "cpu", arm)
                prediction = model(batch)
                outputs[arm][row] = float(prediction)
                permuted_prediction = model(batch_of(permuted, [0], "cpu", arm))
                perm_diff[arm] = max(perm_diff[arm], float((prediction - permuted_prediction).abs()))
                if arm in zeros:
                    zero_diff[arm] = max(zero_diff[arm], float((base - zeros[arm](batch)).abs()))
                    args = (batch.atom, batch.edges, batch.edge_attr)
                    _, pair, _ = model.backbone._dense_inputs(*args, batch.layout)
                    _, base_pair, _ = models[ARMS[0]].backbone._dense_inputs(*args, baseline_batch.layout)
                    actual = (pair[:, :, 1:, 1:] != base_pair[:, :, 1:, 1:]).any(1).flatten()
                    expected = torch.zeros_like(actual)
                    expected[batch.layout[-1][0]] = True
                    if not torch.equal(actual, expected):
                        raise ValueError(f"FP32 pair edits differ from sparse support for {arm} row {row}")

    contrasts = {arm: np.array([np.median([pred[row] for row in a]) - np.median([pred[row] for row in b])
                                for a, b in pairs]) for arm, pred in outputs.items()}
    deltas = {arm: np.abs(contrasts["C_real_ez"] - contrasts[arm]) for arm in (ARMS[1], ARMS[3])}
    discrimination = {arm: dict(families_with_different_contrast=int(np.sum(delta > 1e-6)),
                                max_abs_contrast_diff=float(delta.max()))
                      for arm, delta in deltas.items()}
    passed = (len(families) == 31 and len(stereo_rows) == 4062 and len(outputs[ARMS[0]]) == len(samples)
              and max(*zero_diff.values(), *perm_diff.values(), max_retained_diff) < 1e-6
              and all(d["families_with_different_contrast"] for d in discrimination.values()))
    report = dict(passed=passed, trainable_parameters=counts,
                  parameter_deltas={a: n - BASE_PARAMS for a, n in counts.items()},
                  initialization=init_info, max_abs_permutation=perm_diff, max_abs_zero_init=zero_diff,
                  max_abs_cached_vs_retained_baseline=max_retained_diff, permuted_graphs=len(samples),
                  matched_families=len(families), matched_member_rows=len(exact_members),
                  dev_ez_rows=len(stereo_rows), matched_contrast_probe=discrimination,
                  design=design, topology_sha256=sha256_file(cache),
                  stereo_cache_sha256=sha256_file(asset / "ez_cache.npz"), **distinction)
    atomic_json(output / "cpu_prechecks.json", report)
    print(json.dumps(report), flush=True)
    if not passed:
        raise ValueError("CPU gate failed")
