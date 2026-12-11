"""M1 500K valley hit on the unseen replicate molecules (same population as the replicate agreement), rotatable SPD3."""
import json
import sys

import numpy as np
import torch

import ceiling as C
import c1_eval as E
import score as S

sys.path.insert(0, str(C.PRIMARY / "experiments" / "pcqm_stage1_rotdiag_local_20261211"))
import common as rot  # noqa: E402
from sidecar import Cohort, packed_indices  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.25)
store = torch.load(C.STORE, mmap=True, map_location="cpu", weights_only=False)
z = np.load(C.CACHE / "pairs.npz")
xptr, eptr = store["node_ptr"].numpy(), store["edge_ptr"].numpy()
pos_all = store["all_pos"].numpy()
unseen = np.array(sorted({int(r) for k, a, b in zip(z["kind"], z["a"], z["b"]) if k != "other_stereo"
                          for r in (a, b) if r >= 550_000}))[:30_000]
xi, ptr = packed_indices(xptr, unseen)
ei, eps = packed_indices(eptr, unseen)
c = object.__new__(Cohort)
c.x, c.edge, c.bond = (store["all_x"].numpy()[xi].astype(np.int32), store["all_edge_index"].numpy()[:, ei].astype(np.int32),
                       store["all_edge_attr"].numpy()[ei].astype(np.int32))
c.xptr, c.eptr = ptr, eps
c.labels, c.valid = store["all_y"].numpy()[unseen].copy(), store["all_valid"].numpy()[unseen].copy()
c.pos = pos_all[xi].astype(np.float32)
c.num_rows, c.start = len(unseen), 0


def quads_of(local):
    row = unseen[local]
    a, b, e0, e1 = xptr[row], xptr[row + 1], eptr[row], eptr[row + 1]
    mol = rot.Mol(store["all_x"][a:b].numpy().astype(np.int32), store["all_edge_index"][:, e0:e1].numpy().astype(np.int32),
                  store["all_edge_attr"][e0:e1].numpy().astype(np.int32))
    q = np.asarray([p for i, j, h, cls, p in rot.pairs34(mol) if h == 3 and cls in rot.ROT], dtype=np.int64).reshape(-1, 4)
    if not len(q):
        return q, None
    phi, d30, d120 = rot.torsion_geometry(pos_all[a:b].astype(np.float64), q)
    return q, (phi, d30, d120)


front = E.arms.load_predictor("base", C.M1_500K)
hits = {k: [0, 0] for k in ("mode", "median", "window")}
with torch.no_grad():
    for cpu, rows in c.batches(128):
        batch = S.to_device(cpu)
        g, i, j = S.pair_index(batch)
        reads = S.readouts(front(batch, g, i, j)["probs"])
        width = batch.execution_layout["mask"].shape[1]
        dense = {k: torch.zeros(len(rows), width, width, device="cuda") for k in hits}
        for k in hits:
            dense[k][g, i, j] = reads[k]
            dense[k] = (dense[k] + dense[k].transpose(1, 2)).cpu().numpy()
        for b, local in enumerate(rows):
            if not c.valid[local]:
                continue
            q, geo = quads_of(local)
            if geo is None:
                continue
            truth = rot.valley_of(geo[0])
            for k in hits:
                pred = dense[k][b, q[:, 0], q[:, 3]]
                guess = np.where(pred < geo[1], 0, np.where(pred < geo[2], 1, 2))
                hits[k][0] += int((guess == truth).sum())
                hits[k][1] += len(q)
out = {k: dict(pairs=v[1], hit=v[0] / v[1]) for k, v in hits.items()}
(C.HERE / "results" / "ceiling_valley.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
