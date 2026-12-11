"""Twin-group coverage on the fixed 5,000 dev molecules, measured against the v1 SpectralPath checkpoint's overlapping atom pairs
(served distance < 0.3 A). The v1 worktree is only READ (its modules are loaded in-process; nothing is written there).

Reports: share of automorphic molecules explained by twin groups; share of overlap pairs that are (a) inside one twin group,
(b) in the same exact automorphism orbit, (c) identical atom features, plus the SPD of the uncovered pairs.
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
import topo_prep  # noqa: E402
from sidecar import to_device  # noqa: E402

V1_DIR = Path("D:/molgap-worktrees/spectralpath-gramnet-500k-20261211/experiments/pcqm_spectralpath_gramnet_500k_20261211")
V1_CKPT = V1_DIR / "gate2a_v2" / "final_ema.pt"


def load_v1():
    sys.dont_write_bytecode = True
    names = ("spectral", "spectralpath")
    mine = {k: sys.modules.pop(k) for k in names if k in sys.modules}  # v2 modules share these names: swap them out while v1 loads
    before = list(sys.path)
    sys.path.insert(0, str(V1_DIR))
    try:
        import spectralpath as v1  # noqa: E402  (v1 module, read-only)
    finally:
        sys.path[:] = before
        for k in names:
            sys.modules.pop(k, None)
        sys.modules.update(mine)
    saved = torch.load(V1_CKPT, map_location="cpu", weights_only=False)
    model = v1.SpectralPathGramNet(**saved["identity"]["model_cfg"]).cuda()
    model.load_state_dict(saved["model"], strict=True)
    v1.strict_fp32()
    return model.eval()


@torch.no_grad()
def run(limit=None):
    dev = data.load("development")
    rows = audit.cohort_5k_rows()[:limit]
    model = load_v1()
    pairs = dict(total=0, in_twin_group=0, in_subgroup_or_twin=0, same_orbit=0, same_feature=0, spd=np.zeros(8, dtype=np.int64), uncovered_spd=np.zeros(8, dtype=np.int64))
    mols = dict(automorphic=0, with_twin=0, overlapping=0, overlapping_automorphic=0, overlapping_all_pairs_twin=0)
    t0 = time.perf_counter()
    for cpu, r in audit.cohort_batches(dev, rows):
        flags = topo_prep.automorphic_flags(cpu)
        topo = cpu.execution_layout["topo"]
        out = model(to_device(cpu))
        d = out["d2"].clamp_min(0).sqrt().cpu().numpy()
        spd = topo["spd"].long().numpy()
        mask = cpu.execution_layout["mask"].numpy()
        tg, ta = topo["twin_graph"].numpy(), topo["twin_atoms"].numpy()
        has_twin = np.zeros(len(r), dtype=bool)
        has_twin[tg] = True
        mols["automorphic"] += int(flags.sum())
        mols["with_twin"] += int((flags & has_twin).sum())
        ptr, ei = cpu.ptr.numpy(), cpu.edge_index.numpy()
        for m in range(len(r)):
            n = mask[m].sum()
            iu = np.triu_indices(n, 1)
            close = d[m][:n, :n][iu] < 0.3
            if not close.any():
                continue
            mols["overlapping"] += 1
            mols["overlapping_automorphic"] += int(flags[m])
            ii, jj = iu[0][close], iu[1][close]
            groups = [set(int(a) for a in row if a >= 0) for row in ta[tg == m]]
            lo, hi = ptr[m], ptr[m + 1]
            sel = np.flatnonzero((ei[0] >= lo) & (ei[0] < hi))
            orbit = sub = None
            if flags[m]:
                auts = topo_prep.automorphisms(cpu.x[lo:hi].numpy(), ei[:, sel] - lo, cpu.edge_attr[sel].numpy(), cap=512)
                orbit = {(i, int(p[i])) for p in auts for i in range(n)}
                sub = {(i, int(p[i])) for p in topo["aut"].numpy()[m][:, :n] for i in range(n)}
            covered_all = True
            for i, j in zip(ii, jj):
                pairs["total"] += 1
                s = min(int(spd[m, i, j]), 7)
                pairs["spd"][s] += 1
                twin = any(i in g and j in g for g in groups)
                pairs["in_twin_group"] += twin
                pairs["in_subgroup_or_twin"] += bool(twin or (sub and (int(i), int(j)) in sub))
                pairs["same_orbit"] += bool(orbit and (int(i), int(j)) in orbit)
                same_feat = bool((cpu.x[ptr[m] + i] == cpu.x[ptr[m] + j]).all())
                pairs["same_feature"] += same_feat
                if not twin:
                    pairs["uncovered_spd"][s] += 1
                    covered_all = False
            mols["overlapping_all_pairs_twin"] += int(covered_all)
    tot = max(pairs["total"], 1)
    return dict(molecules_checked=int(len(rows)), seconds=time.perf_counter() - t0, molecules=mols,
                overlap_pairs=dict(total=int(pairs["total"]), pct_in_twin_group=100 * pairs["in_twin_group"] / tot,
                                   pct_in_exact_subgroup16_or_twin=100 * pairs["in_subgroup_or_twin"] / tot,
                                   pct_same_exact_orbit=100 * pairs["same_orbit"] / tot, pct_identical_atom_features=100 * pairs["same_feature"] / tot,
                                   spd_histogram_1_to_7plus=pairs["spd"][1:].tolist(), uncovered_spd_histogram_1_to_7plus=pairs["uncovered_spd"][1:].tolist()),
                pct_automorphic_molecules_with_twin_group=100 * mols["with_twin"] / max(mols["automorphic"], 1),
                pct_overlapping_molecules_fully_covered=100 * mols["overlapping_all_pairs_twin"] / max(mols["overlapping"], 1),
                reference="v1 SpectralPath Step B final_ema.pt on the fixed 5,000-row dev cohort (read-only)")


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=1))
