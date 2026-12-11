"""Shared audit helpers for Step 0, Step A-v2 and eval_v2: fixed 5,000-row dev cohort, atom/edge relabelling, M2 zero-shot gap, spread stats.

One automorphism detector everywhere: topo_prep.automorphic_flags (exact). Dev rows [500000, 550000) only; no protected role is read.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402
import topo_prep  # noqa: E402
from molgap.gptrans_execution_backend import prepare_layout  # noqa: E402
from sidecar import sha256_file, to_device  # noqa: E402

COHORT_FILE = HERE / "cohort_5k_rows.json"
M2_DIR = "D:/molgap-artifacts/tgt-neural-dist-500k-20261204/retrieved_stage2_v1/tgt_m2_500k/M2_sigma015"
M2_SHA_PREFIX = "00165a4e"


def cohort_5k_rows():
    """Stride-10 local dev rows 0, 10, ..., 49990 (global rows 500000 + 10k). Written once; every later script reads this file."""
    if not COHORT_FILE.is_file():
        local = np.arange(0, 50_000, 10)
        COHORT_FILE.write_text(json.dumps(dict(rule="stride-10 over dev rows [500000, 550000)", n=len(local), global_first=500_000,
                                               global_last=int(500_000 + local[-1]), local_rows=local.tolist(),
                                               rows_sha256=hashlib.sha256(local.astype("<i8").tobytes()).hexdigest())), encoding="utf-8")
    return np.array(json.loads(COHORT_FILE.read_text(encoding="utf-8"))["local_rows"])


def cohort_batches(cohort, rows, size=256):
    """Size-sorted batches of the given local rows. Returns [(cpu_batch, rows)]."""
    rows = np.asarray(rows)
    order = rows[np.argsort(cohort.sizes()[rows], kind="stable")]
    return [(cohort.make_batch(order[o:o + size]), order[o:o + size]) for o in range(0, len(order), size)]


def slice_graphs(cpu):
    ptr, ei = cpu.ptr.numpy(), cpu.edge_index.numpy()
    out = []
    for m in range(len(ptr) - 1):
        lo, hi = ptr[m], ptr[m + 1]
        sel = np.flatnonzero((ei[0] >= lo) & (ei[0] < hi))
        out.append(Data(x=cpu.x[lo:hi], edge_index=torch.from_numpy(ei[:, sel] - lo).long(), edge_attr=cpu.edge_attr[sel],
                        pos=cpu.pos[lo:hi], y=cpu.y[m:m + 1], valid=bool(cpu.valid_mol[m])))
    return out


def relabel(graphs, rng):
    """Random atom order and bond order per molecule (molecule order kept). Returns (batch with topo, perms); new atom k = original atom perms[m][k]."""
    out, perms = [], []
    for g in graphs:
        n = g.x.shape[0]
        perm, eo = rng.permutation(n), rng.permutation(g.edge_index.shape[1])
        inv = np.argsort(perm)
        out.append(Data(x=g.x[perm], edge_index=torch.from_numpy(inv[g.edge_index[:, eo].numpy()]).long(), edge_attr=g.edge_attr[eo],
                        pos=g.pos[perm], y=g.y))
        perms.append(perm)
    batch = Batch.from_data_list(out)
    batch.valid_mol = torch.tensor([g.valid for g in graphs])
    return topo_prep.attach(prepare_layout(batch)), perms


def load_m2(device="cuda"):
    from models import TGTNet
    m2 = TGTNet("m2").to(device)
    path = Path(M2_DIR) / "final_ema.pt"
    sha = sha256_file(path)
    if not sha.startswith(M2_SHA_PREFIX):
        raise ValueError(f"M2 checkpoint SHA differs: {sha}")
    m2.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    mean, std = json.loads((Path(M2_DIR) / "gate2.json").read_text())["norm"]
    return m2.eval(), mean, std, sha


@torch.no_grad()
def m2_gap(m2, norm, batch, dist):
    """M2 gap prediction (eV) from a dense (B, W, W) distance matrix; diagonal zeroed."""
    mask = batch.execution_layout["mask"]
    dist = dist * (1 - torch.eye(dist.shape[1], device=dist.device))[None]
    gap, _ = m2(batch, delta=m2.dist_in(dist, mask))
    return (gap.float() * norm[1] + norm[0]).cpu().numpy()


def perm_pick(order, aut, per=400, seed=20261211):
    """Seeded stratified subset (per automorphic + per non-automorphic molecule) of `order` (local rows) with flags `aut`; identical in Step 0 and eval_v2."""
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(order[aut], per, replace=False), rng.choice(order[~aut], per, replace=False)]))


def spread_stats(values):
    """values (n_mol, n_perm) in meV -> max-min and std per molecule, p50/p90/p99."""
    v = np.asarray(values, dtype=np.float64)
    rng_, std = v.max(1) - v.min(1), v.std(1)
    pct = lambda a: {f"p{q}": float(np.percentile(a, q)) for q in (50, 90, 99)}  # noqa: E731
    return dict(n=int(len(v)), range_meV=pct(rng_), std_meV=pct(std), range_max_meV=float(rng_.max()))


def permutation_spread(dist_fn, cohort, rows, flag_of_row, m2_pack, perms=4, seed=0, device="cuda", batch_size=256):
    """Per-molecule M2 gap under `perms` random atom/bond relabellings (+ one repeat of permutation 0 as noise floor).
    dist_fn(device_batch) -> dense (B, W, W) distances; flag_of_row[local_row] = automorphic. Returns spread stats split by automorphism class."""
    m2, mean, std, _ = m2_pack
    rng = np.random.default_rng(seed)
    graphs, keep = [], []
    for cpu, r in cohort_batches(cohort, rows, batch_size):
        graphs += slice_graphs(cpu)
        keep += list(r)
    keep = np.array(keep)
    gaps = np.zeros((len(graphs), perms + 1))
    for p in range(perms):
        for o in range(0, len(graphs), batch_size):
            part = graphs[o:o + batch_size]
            batch, _ = relabel(part, rng)
            dev = to_device(batch, device)
            gaps[o:o + len(part), p] = 1000 * m2_gap(m2, (mean, std), dev, dist_fn(dev))
            if p == 0:  # repeat of the identical relabelled batch: kernel noise floor
                gaps[o:o + len(part), perms] = 1000 * m2_gap(m2, (mean, std), dev, dist_fn(dev))
    aut = np.asarray(flag_of_row)[keep]
    return dict(all=spread_stats(gaps[:, :perms]), non_automorphic=spread_stats(gaps[~aut, :perms]) if (~aut).any() else None,
                automorphic=spread_stats(gaps[aut, :perms]) if aut.any() else None,
                repeat_noise_floor_meV={name: dict(p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)), max=float(v.max()))
                                        for name, v in (("non_automorphic", np.abs(gaps[~aut, 0] - gaps[~aut, perms])),
                                                        ("automorphic", np.abs(gaps[aut, 0] - gaps[aut, perms]))) if len(v)})
