"""Cache M1 (eval) distributions: every SPD3 pair and every rotatable SPD4 pair of dev and of train [0, 50000)."""
import time

from common import (CACHE, NBINS, ROT, d1, load_shard, mol_of, np, pairs34, rot_bond, rt, torch,
                    torsion_geometry, coords, watchdog)

from models import weight_hash
from molgap.gptrans_execution_hotpath import development_cpu_view
from sidecar import to_device_pure2d


def pair_table(cohort):
    cols = dict(row=[], i=[], j=[], spd=[], cls=[], a=[], b=[], phi=[], d30=[], d120=[], dist=[])
    for r in range(cohort.num_rows):
        if not cohort.valid[r]:
            continue
        mol = mol_of(cohort, r)
        keep = [p for p in pairs34(mol) if p[2] == 3 or p[3] in ROT]
        if not keep:
            continue
        pos = coords(cohort, r)
        quads = [p[4] if p[2] == 3 else p[4][:4] for p in keep]  # geometry columns are used for SPD3 only
        phi, d30, d120 = torsion_geometry(pos, quads)
        i = np.array([p[0] for p in keep])
        j = np.array([p[1] for p in keep])
        bonds = [rot_bond(mol, p[4]) for p in keep]
        for name, value in (("row", np.full(len(keep), r)), ("i", i), ("j", j), ("spd", [p[2] for p in keep]),
                            ("cls", [p[3] for p in keep]), ("a", [min(e) for e in bonds]),
                            ("b", [max(e) for e in bonds]), ("phi", phi), ("d30", d30), ("d120", d120),
                            ("dist", np.linalg.norm(pos[i] - pos[j], axis=1))):
            cols[name].append(np.asarray(value))
    return {k: np.concatenate(v) for k, v in cols.items()}


@torch.no_grad()
def main():
    watchdog()
    CACHE.mkdir(exist_ok=True)
    m1 = rt.accepted_model("m1", rt.ARTIFACTS / rt.CHECKPOINTS["m1"][0]).eval()
    assert weight_hash(m1) == d1.M1_WEIGHT_SHA
    for name, k in (("dev", 10), ("train50k", 0)):
        started = time.perf_counter()
        cohort = load_shard(k)
        table = pair_table(cohort)
        total = len(table["row"])
        probs = np.empty((total, NBINS), dtype=np.float32)
        first = np.searchsorted(table["row"], np.arange(cohort.num_rows + 1))  # table is sorted by row
        for cpu, rows in cohort.batches(d1.BATCH):
            batch = to_device_pure2d(development_cpu_view(cpu))
            _, pair = m1(batch)
            index = np.concatenate([np.arange(first[r], first[r + 1]) for r in rows])
            graph = np.repeat(np.arange(len(rows)), first[rows + 1] - first[rows])
            g, i, j = (torch.from_numpy(v).long().cuda() for v in (graph, table["i"][index], table["j"][index]))
            probs[index] = m1.logits(pair, g, i, j).softmax(-1).cpu().numpy()
        table["probs"] = probs
        np.savez(CACHE / f"{name}.npz", **table)
        rot3 = (table["spd"] == 3) & np.isin(table["cls"], ROT)
        print(name, "spd3", int((table["spd"] == 3).sum()), "rot3", int(rot3.sum()),
              "rot4", int((table["spd"] == 4).sum()), f"{time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
