"""Step 0: old Gate 2A `CoordGen x5` (final_ema.pt, strict FP32, TF32 off) on the fixed 5,000-row dev cohort, stratified by exact automorphism class.

Writes step0_gate2a_stratified.json: per-stratum SPD MAE / O(3) RMSD / clash / overlap / zero-shot M2_sigma015, plus the 4-permutation M2 gap spread
(max-min and std, p50/p90/p99) on a seeded stratified subset. Dev rows [500000, 550000) only; the old worktree is not touched
(coordgen.py is copied unmodified as old_coordgen.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit  # noqa: E402
import data  # noqa: E402
import geometry as geo  # noqa: E402
import old_coordgen as cg  # noqa: E402
import topo_prep  # noqa: E402
from sidecar import sha256_file, to_device  # noqa: E402

OLD_CKPT = Path("D:/molgap-artifacts/beyond-tgt-coord3d-500k-20261210/retrieved_gate2a_20261210/gate2a/final_ema.pt")
OLD_SHA_PREFIX = "7788f129"
PERM_PER_STRATUM, PERM_SEED = 400, 20261211


def main():
    cg.strict_fp32()
    dev = data.load("development")
    rows = audit.cohort_5k_rows()
    sha = sha256_file(OLD_CKPT)
    assert sha.startswith(OLD_SHA_PREFIX), sha
    saved = torch.load(OLD_CKPT, map_location="cpu", weights_only=False)
    model = cg.CoordGen(**saved["identity"]["model_cfg"]).cuda()
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    m2_pack = audit.load_m2()
    m2, mean, std, m2_sha = m2_pack
    t0 = time.perf_counter()
    accs, abs_err, aut_all, order = [], [], [], []
    with torch.no_grad():
        for cpu, r in audit.cohort_batches(dev, rows):
            flags = topo_prep.automorphic_flags(cpu)
            batch = to_device(cpu)
            x, _, mask = model(batch)
            d = torch.cdist(x, x)
            accs.append(geo.accumulate(d, x, batch, torch.from_numpy(flags).cuda()))
            gap = audit.m2_gap(m2, (mean, std), batch, d)
            abs_err.append(np.abs(gap - batch.y.cpu().numpy()) * 1000)
            aut_all.append(flags)
            order.append(r)
    order = np.concatenate(order)
    aut = np.concatenate(aut_all)
    metrics = geo.merge(accs)
    m2s = geo.m2_by_stratum(np.concatenate(abs_err), aut)
    flag_of_row = np.zeros(dev.num_rows, dtype=bool)
    flag_of_row[order] = aut
    pick = audit.perm_pick(order, aut, PERM_PER_STRATUM, PERM_SEED)

    def dist_fn(batch):
        x, _, _ = model(batch)
        return torch.cdist(x, x)

    with torch.no_grad():
        spread = audit.permutation_spread(dist_fn, dev, pick, flag_of_row, m2_pack, perms=4, seed=PERM_SEED)
    result = dict(
        format="molgap-step0-gate2a-stratified-v1", model="old Gate 2A CoordGen x5 (4,448,979 params), z=0, strict FP32, TF32 off",
        checkpoint=str(OLD_CKPT), checkpoint_sha256=sha, m2_sha256=m2_sha,
        cohort=dict(file=str(audit.COHORT_FILE.name), rule="stride-10 over dev rows [500000, 550000)", rows=int(len(rows)),
                    rows_sha256=json.loads(audit.COHORT_FILE.read_text())["rows_sha256"],
                    automorphic=int(aut.sum()), non_automorphic=int((~aut).sum()), automorphic_pct=float(100 * aut.mean()),
                    detector="topo_prep.automorphic_flags: edge-labelled WL discrete => trivial; else exact VF2 second automorphism"),
        geometry=metrics, zero_shot_m2_meV=m2s, four_permutation_m2_spread=dict(
            subset=dict(rows=int(len(pick)), per_stratum=PERM_PER_STRATUM, seed=PERM_SEED), permutations_per_molecule=4, **spread),
        seconds=time.perf_counter() - t0)
    (HERE / "step0_gate2a_stratified.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(dict(geometry={k: {m: v[m] for m in ("mae_spd1", "mae_spd2", "mae_spd3", "mae_spd4", "mae_spd5plus", "rmsd_o3_mean",
                                                              "clash_lt1.0_rate", "clash_lt1.2_rate", "overlap_lt0.3_mol_rate")} for k, v in metrics.items()},
                          m2=m2s, spread=spread), indent=1))


if __name__ == "__main__":
    main()
