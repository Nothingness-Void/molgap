"""Real-data checks of the coherent noise on TRAIN rows only (rows < 500000). Local; never reads dev, tail, valid or test rows.

  check_noise.py geometry   torsion keeps bonds and 1-3 distances; rotatable-bond counts against RDKit
  check_noise.py audit      audit table, sigma(nu=3) and tau from the +-5% rule on >=4-hop MAE
  check_noise.py timing     ms per call of smooth and torsion noise at batch 256 (GPU)
Results go to --out (JSON). Add --device cpu to run without the GPU.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (ROOT / "src", HERE.with_name("pcqm_tgt_neural_dist_500k_20261204")):
    sys.path.insert(0, str(path))

import engine  # noqa: E402,F401  # sets CUBLAS_WORKSPACE_CONFIG before torch
import numpy as np  # noqa: E402
import torch  # noqa: E402

import coherent_noise as cn  # noqa: E402  (HERE is sys.path[0] when run as a script)
from engine import LOCAL  # noqa: E402
from sidecar import Cohort, dense_positions, pair_index, shortest_paths, sidecar_shards, to_device  # noqa: E402

MEMBER = dict(nu=1.0, sigma=0.15)
NU_GRID, TAU_GRID = (2.0, 3.0, 4.0, 6.0), (10.0, 20.0, 30.0, 45.0, 60.0)
CHOSEN = dict(sigma_nu3=0.218, tau_deg=23.0)  # rounded from the secant search; checked against the +-5% rule below


def train_cohort():
    shards = sidecar_shards(LOCAL["sidecar_dir"], LOCAL["train_manifest"], LOCAL["dev_manifest"], LOCAL["dev_dir"])
    return Cohort(LOCAL["fixed"], shards, "train")  # shard_0000..shard_0009 only: rows [0, 500000)


def natural_rows(cohort, count, seed):
    pool = np.flatnonzero(cohort.valid[:500_000])
    return np.sort(np.random.default_rng(seed).choice(pool, count, replace=False)).astype(np.int64)


def geometry(cohort, args):
    rows = natural_rows(cohort, args.molecules, 3)
    worst = dict(bond=0.0, spd2=0.0, spd3_moved=0.0, nonfinite=0)
    counts = []
    for start in range(0, len(rows), 256):
        batch = to_device(cohort.make_batch(rows[start:start + 256]), args.device)
        dense, mask = dense_positions(batch), batch.execution_layout["mask"]
        generator = torch.Generator(device=args.device).manual_seed(5)
        noisy = cn.torsion_positions(dense, batch, args.tau * np.pi / 180.0, generator)
        worst["nonfinite"] += int((~torch.isfinite(noisy)).sum())
        g, i, j = pair_index(batch)
        spd = shortest_paths(batch)[g, i, j]
        change = ((noisy[g, i] - noisy[g, j]).norm(dim=-1) - (dense[g, i] - dense[g, j]).norm(dim=-1)).abs()
        worst["bond"] = max(worst["bond"], float(change[spd == 1].max()))
        worst["spd2"] = max(worst["spd2"], float(change[spd == 2].max()))
        worst["spd3_moved"] = max(worst["spd3_moved"], float(change[spd == 3].max()))
        counts.append(torch.bincount(cn.rotatable_bonds(batch)[0], minlength=batch.num_graphs).cpu().numpy())
    counts = np.concatenate(counts)
    # RDKit reference on a train subsample (the first `molecules` rows of the sample, atom order verified)
    from rdkit import Chem
    from eval_gates import read_smiles
    smiles = read_smiles(500_000)
    pattern = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
    agree, bad, skipped = 0, [], 0
    for row, mine in zip(rows, counts):
        mol = Chem.MolFromSmiles(smiles[row])
        atoms = cohort.x[cohort.xptr[row]:cohort.xptr[row + 1], 0] + 1
        if mol is None or [a.GetAtomicNum() for a in mol.GetAtoms()] != atoms.tolist():
            skipped += 1
            continue
        reference = len(mol.GetSubstructMatches(pattern))
        if reference == mine:
            agree += 1
        elif len(bad) < 12:
            bad.append(dict(row=int(row), smiles=smiles[row], mine=int(mine), rdkit=reference))
    return dict(molecules=len(rows), tau_deg=args.tau, max_abs_change_A=worst, rdkit=dict(
        compared=len(rows) - skipped, agree=agree, skipped_atom_order=skipped,
        disagree_examples=bad), rotatable_histogram=np.bincount(counts).tolist())


def audit_table(cohort, args):
    from noise import audit_rows
    rows_table = audit_rows(cohort, total=args.table_rows, large_quota=args.table_rows * 3 // 10)
    rows_pool = natural_rows(cohort, args.pool_rows, 4)
    table, pool = (cn.prepare(cohort, r, args.device) for r in (rows_table, rows_pool))
    member = cn.smooth_spec(MEMBER["sigma"], MEMBER["nu"])
    target = cn.audit(pool, {"m": member}, device=args.device)["m"]["all"]["mae_ge4"]
    out = dict(pool_rows=len(rows_pool), table_rows=len(rows_table), member_pooled_mae_ge4_A=target, calibrated={}, trace={})
    specs = {"member_nu1_sigma0.15": member}
    for nu in NU_GRID:
        specs[f"nu{nu:g}_sigma0.15"] = cn.smooth_spec(0.15, nu)
    for tau in TAU_GRID:
        specs[f"tors_tau{tau:g}"] = cn.torsion_spec(tau)
    sigma3 = None
    for nu in NU_GRID:
        sigma, trace = cn.calibrate(pool, lambda s, nu=nu: cn.smooth_spec(s, nu), target, 0.15, args.device)
        out["calibrated"][f"nu{nu:g}"] = sigma
        out["trace"][f"nu{nu:g}"] = trace
        specs[f"nu{nu:g}_calibrated"] = cn.smooth_spec(sigma, nu)
    tau, trace = cn.calibrate(pool, cn.torsion_spec, target, 30.0, args.device)
    out["calibrated"]["tors_tau_deg"], out["trace"]["tors"] = tau, trace
    specs["tors_calibrated"] = cn.torsion_spec(tau)
    specs["nu3_chosen"], specs["tors_chosen"] = cn.smooth_spec(CHOSEN["sigma_nu3"], 3.0), cn.torsion_spec(CHOSEN["tau_deg"])
    out["table_strata"] = cn.audit(table, specs, device=args.device)
    out["pool_natural"] = cn.audit(pool, {k: specs[k] for k in specs if k.endswith("calibrated") or k.endswith("chosen") or k.startswith("member")},
                                   device=args.device)
    out["chosen"] = CHOSEN
    out["chosen_mae_ge4_ratio_to_member"] = {
        sample: {name: {stratum: v[stratum]["mae_ge4"] / data["member_nu1_sigma0.15"][stratum]["mae_ge4"] for stratum in v}
                 for name, v in data.items() if name.endswith("chosen")}
        for sample, data in (("table_strata", out["table_strata"]), ("pool_natural", out["pool_natural"]))}
    return out


def timing(cohort, args):
    rows = natural_rows(cohort, 256 * 8, 6)
    batches = [to_device(cohort.make_batch(rows[k * 256:(k + 1) * 256]), args.device) for k in range(8)]
    generator = torch.Generator(device=args.device).manual_seed(1)
    tau = args.tau * np.pi / 180.0
    config = dict(noise_sigma=0.15, noise_nu=1.0, noise_normalize=True)
    result = {}
    for name, cfg in (("smooth_nu1", config), ("smooth_nu3", {**config, "noise_nu": 3.0, "noise_sigma": 0.5}),
                      ("torsion", dict(config, noise_type="torsion", noise_tau_deg=args.tau))):
        for repeat in range(2):  # the first pass warms up
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for batch in batches * 10:
                dense, mask = dense_positions(batch), batch.execution_layout["mask"]
                cn.noisy_distances_for(cfg, batch, dense, mask, generator)
            if args.device == "cuda":
                torch.cuda.synchronize()
        result[name] = (time.perf_counter() - start) / (len(batches) * 10) * 1e3
    result["unit"] = "ms per batch of 256 (dense positions + noise + cdist)"
    result["step_budget_ms"] = 170.0 * 0.05
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("geometry", "audit", "timing"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--molecules", type=int, default=2560, help="geometry: train molecules")
    parser.add_argument("--tau", type=float, default=40.0, help="geometry and timing: torsion std in degrees")
    parser.add_argument("--table-rows", type=int, default=2000)
    parser.add_argument("--pool-rows", type=int, default=6000)
    args = parser.parse_args(argv)
    started = time.time()
    cohort = train_cohort()
    result = dict(geometry=geometry, audit=audit_table, timing=timing)[args.check](cohort, args)
    result["seconds"] = time.time() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
