"""Calibration of the ceiling bracket: M1's own predictive distributions on the unseen replicate molecules.
If its implied mean |X-Y| for two independent draws equals the measured replicate difference D, its implied
median risk is a point estimate of the Bayes MAE (R = r * D, r from the model's shapes)."""
import json
import sys

import numpy as np
import torch

import ceiling as C
torch.cuda.set_per_process_memory_fraction(0.25)
import c1_eval as E
import score as S

store = torch.load(C.STORE, mmap=True, map_location="cpu", weights_only=False)
from sidecar import Cohort, packed_indices  # noqa: E402

z = np.load(C.CACHE / "pairs.npz")
xptr, eptr = store["node_ptr"].numpy(), store["edge_ptr"].numpy()
unseen = C.clean_rows(z, 60000) if hasattr(C, 'clean_rows') else None
xi, ptr = packed_indices(xptr, unseen)
ei, eps = packed_indices(eptr, unseen)
c = object.__new__(Cohort)
c.x, c.edge, c.bond = (store["all_x"].numpy()[xi].astype(np.int32), store["all_edge_index"].numpy()[:, ei].astype(np.int32),
                       store["all_edge_attr"].numpy()[ei].astype(np.int32))
c.xptr, c.eptr = ptr, eps
c.labels, c.valid = store["all_y"].numpy()[unseen].copy(), store["all_valid"].numpy()[unseen].copy()
c.pos = store["all_pos"].numpy()[xi].astype(np.float32)
c.num_rows, c.start = len(unseen), 0
front = E.arms.load_predictor("base", C.M1_500K)
centers = S.BIN_CENTERS.cuda().double()
M = (centers[:, None] - centers[None]).abs()
acc = {k: torch.zeros(4, dtype=torch.float64, device="cuda") for k in ("spd3", "ge4_lt8")}
with torch.no_grad():
    for cpu, rows in c.batches(256):
        batch = S.to_device(cpu)
        g, i, j = S.pair_index(batch)
        distance, _ = S.true_bins(batch, g, i, j)
        spd = S.shortest_paths(batch)[g, i, j]
        probs = front(batch, g, i, j)["probs"].double()
        probs = probs / probs.sum(-1, keepdim=True)
        med = S.readouts(probs.float())["median"].double()
        r_model = (probs * (centers[None] - med[:, None]).abs()).sum(-1)
        d_model = torch.einsum("pa,ab,pb->p", probs, M, probs)
        r_true = (med - distance.double()).abs()
        for name, mask in (("spd3", spd == 3), ("ge4_lt8", (spd >= 4) & (distance < 8))):
            acc[name] += torch.stack([r_model[mask].sum(), d_model[mask].sum(), r_true[mask].sum(), mask.sum().double()])
out = {}
for name, v in acc.items():
    r, d, t, n = (v / v[3]).tolist()[0], (v / v[3]).tolist()[1], (v / v[3]).tolist()[2], int(v[3])
    out[name] = dict(pairs=n, model_implied_risk=r, model_implied_pair_diff=d, actual_mae=t, risk_over_diff=r / d)
meas = json.load(open("results/ceiling.json"))["replicate"]["distance_diff_random"]
for name in out:
    out[name]["measured_pair_diff"] = meas[name]
    out[name]["floor_estimate"] = out[name]["risk_over_diff"] * meas[name]
out["front_gap_and_distance_clean"] = C.score_front(c)
out["clean_molecules"] = int(len(unseen))
json.dump(out, open("results/ceiling_model_clean.json", "w"), indent=1)
print(json.dumps(out, indent=1))
