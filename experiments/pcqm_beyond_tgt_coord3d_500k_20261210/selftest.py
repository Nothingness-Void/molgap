"""Gate 2A sanity checks on hand-built molecules (no RDKit, no dataset).

1. Zero-NaN step-0 forward+backward on an untrained model (near-degenerate MDS spectrum).
2. Initializer comparison on benzene + butane + cyclohexane + an asymmetric 18-atom flexible chain:
   detach(classical MDS(dstar)) vs fixed-seed Gaussian start (convergence MAE, clashes < 1.2 A, ms/mol), then the pick.
3. Strict atom-permutation invariance: encoder dstar equivariance <= 1e-5 A on every molecule, pair-distance matrix and loss
   invariance <= 1e-4 A on the asymmetric chain (fresh and trained model).
4. Loss/metric invariance under rotation + translation + reflection of the TRUE coordinates.
5. Pure-2D invariance (`pos` absent or random) < 1e-6; parameter count 4M..6.5M.
chain18 (period-3 atom pattern, 153 pair distances from one sample) is judged at < 0.3 A: an equivariant encoder separates its atoms only by graph position.
Run: platforms/local/run.py --profile D:/molgap-machine-profile.json --script experiments/<q>/selftest.py -- [--device cuda] [--steps 600]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coordgen as cg  # noqa: E402
from molgap.gptrans_execution_backend import prepare_layout  # noqa: E402

C_ARO = [5, 0, 2, 5, 1, 0, 1, 1, 1]
C_END = [5, 0, 1, 5, 3, 0, 2, 0, 0]
C_MID = [5, 0, 2, 5, 2, 0, 2, 0, 0]
C_RING = [5, 0, 2, 5, 2, 0, 2, 0, 1]
NAMES = ["benzene", "butane", "cyclohexane", "chain18"]


def ring_edges(n):
    return [(k, (k + 1) % n) for k in range(n)]


def toy(x, pairs, bond, pos):
    ei = torch.tensor([[a for a, b in pairs] + [b for a, b in pairs], [b for a, b in pairs] + [a for a, b in pairs]])
    ea = torch.tensor([bond] * (2 * len(pairs)))
    return Data(x=torch.tensor(x), edge_index=ei, edge_attr=ea, pos=torch.tensor(pos, dtype=torch.float32), y=torch.zeros(1))


def chain18():
    """Asymmetric flexible 18-atom chain (C/N/O pattern), alternating anti/gauche dihedrals, NeRF placement."""
    bond, ang = 1.45, math.radians(112.0)
    pos = [np.array([0.0, 0.0, 0.0]), np.array([bond, 0.0, 0.0])]
    pos.append(pos[1] + bond * np.array([-math.cos(ang), math.sin(ang), 0.0]))
    for k in range(3, 18):
        dih = math.radians(180.0 if k % 3 else 65.0)
        a, b, c = pos[-3], pos[-2], pos[-1]
        bc = (c - b) / np.linalg.norm(c - b)
        n = np.cross(b - a, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        d2 = np.array([-bond * math.cos(ang), bond * math.sin(ang) * math.cos(dih), bond * math.sin(ang) * math.sin(dih)])
        pos.append(c + d2[0] * bc + d2[1] * m + d2[2] * n)
    kinds = [[5, 0, 2, 5, 2, 0, 2, 0, 0], [6, 0, 2, 5, 1, 0, 2, 0, 0], [7, 0, 2, 5, 0, 0, 2, 0, 0]]
    x = [list(kinds[k % 3]) for k in range(18)]
    x[0][2], x[17][2] = 1, 1
    return toy(x, [(k, k + 1) for k in range(17)], [0, 0, 0], [list(p) for p in pos])


def toy_batch():
    hexagon = [[1.397 * math.cos(math.pi / 3 * k), 1.397 * math.sin(math.pi / 3 * k), 0.0] for k in range(6)]
    benzene = toy([C_ARO] * 6, ring_edges(6), [3, 0, 1], hexagon)
    h = 1.53 * math.sin(math.radians(180 - 112))
    w = 1.53 * math.cos(math.radians(180 - 112))
    butane = toy([C_END, C_MID, C_MID, C_END], [(0, 1), (1, 2), (2, 3)], [0, 0, 0], [[k * w, (h if k % 2 else 0.0), 0.0] for k in range(4)])
    r, dz = 1.446, 0.25
    chair = [[r * math.cos(math.pi / 3 * k), r * math.sin(math.pi / 3 * k), dz if k % 2 else -dz] for k in range(6)]
    cyclohexane = toy([C_RING] * 6, ring_edges(6), [0, 0, 0], chair)
    batch = Batch.from_data_list([benzene, butane, cyclohexane, chain18()])
    batch.valid_mol = torch.ones(4, dtype=torch.bool)
    return prepare_layout(batch)


def permuted(batch, seed=1):
    """Same molecules with atom indices shuffled; perms[b][old] = new index."""
    gen = torch.Generator().manual_seed(seed)
    graphs, perms = [], []
    for g in batch.to_data_list():
        perm = torch.randperm(g.x.shape[0], generator=gen)
        inv = torch.argsort(perm)
        graphs.append(Data(x=g.x[inv], edge_index=perm[g.edge_index], edge_attr=g.edge_attr, pos=g.pos[inv], y=g.y))
        perms.append(perm)
    out = Batch.from_data_list(graphs)
    out.valid_mol = torch.ones(len(graphs), dtype=torch.bool)
    return prepare_layout(out), perms


def move(batch, device):
    from copy import copy
    return copy(batch).to(device, "x", "edge_index", "edge_attr", "batch", "execution_layout", "y", "pos", "valid_mol")


def pure2d(batch):
    from copy import copy
    out = copy(batch)
    del out.pos
    return out


def min_pair(x, mask):
    d = torch.cdist(x, x) + torch.eye(x.shape[1], device=x.device)[None] * 1e9 + (~(mask[:, :, None] & mask[:, None, :])) * 1e9
    return d.flatten(1).min(1).values


def overfit(model, batch, steps, lr=1e-3):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / steps)) + 1e-5
        opt.zero_grad()
        loss, _ = cg.training_loss(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
    return model.eval(), float(loss)


@torch.no_grad()
def report(model, batch, truth):
    x, _, m = model(batch)
    dist_err = (torch.cdist(x, x) - torch.cdist(truth, truth)).abs()
    pair = m[:, :, None] & m[:, None, :] & ~torch.eye(m.shape[1], dtype=torch.bool, device=x.device)
    far = pair & (cg.shortest_paths(batch) >= 3)
    return dict(mae=[float(dist_err[b][pair[b]].mean()) for b in range(x.shape[0])], min_pair=[float(v) for v in min_pair(x, m)],
                clashes_lt1p2=int(((torch.cdist(x, x) < 1.2) & far).sum()),
                rmsd_o3=[float(v) for v in cg.reflection_kabsch_rmsd(x, truth, m)])


def timed_forward(model, batch, dev, repeats=20):
    with torch.no_grad():
        for _ in range(3):
            model(batch)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(repeats):
            model(batch)
        if dev == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / repeats / batch.num_graphs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cg.strict_fp32()
    dev = args.device
    results = {}
    cpu_batch = toy_batch()
    batch = move(cpu_batch, dev)
    mask = batch.execution_layout["mask"]
    truth = cg.dense_positions(batch)

    # 1 step-0 forward + backward
    torch.manual_seed(0)
    fresh = cg.CoordGen(dropout=0.0, drop_path=0.0).to(dev).train()
    loss, _ = cg.training_loss(fresh, batch, best_of=2)
    loss.backward()
    grads = [p.grad for p in fresh.parameters() if p.grad is not None]
    fresh.eval()
    with torch.no_grad():
        x0, _, _ = fresh(batch)
    results["step0"] = dict(loss=float(loss), finite_grads=bool(all(torch.isfinite(g).all() for g in grads)), finite_x=bool(torch.isfinite(x0).all()),
                            min_pair_distance=[float(v) for v in min_pair(x0, mask)])

    # 2 initializer comparison
    comparison, models = {}, {}
    for init in ("mds", "random"):
        torch.manual_seed(0)
        m = cg.CoordGen(dropout=0.0, drop_path=0.0, init=init).to(dev)
        t0 = time.perf_counter()
        m, final = overfit(m, batch, args.steps)
        if dev == "cuda":
            torch.cuda.synchronize()
        comparison[init] = dict(final_loss=final, train_seconds=time.perf_counter() - t0, forward_ms_per_mol=timed_forward(m, batch, dev),
                                **report(m, batch, truth))
        models[init] = m
    results["initializer_comparison"] = comparison
    a, b = comparison["mds"], comparison["random"]
    # the Gaussian start is atom-index dependent (not permutation invariant), so it can only win on fit, never be adopted
    results["initializer_pick"] = "mds"
    results["random_fits_chain18_better"] = bool(b["mae"][3] < a["mae"][3])
    model = models["mds"]
    stats = report(model, batch, truth)
    results["symmetric_no_collapse"] = bool(all(v > 0.9 for v in stats["min_pair"][:3]) and all(v < 0.05 for v in stats["mae"][:3]))

    # 3 permutation invariance (fresh init and trained mds model)
    perm_cpu, perms = permuted(cpu_batch)
    pbatch = move(perm_cpu, dev)
    ptruth = cg.dense_positions(pbatch)
    inv = {}
    for label, mdl in (("init", fresh), ("trained", model)):
        with torch.no_grad():
            h, p, mk = mdl.encode(batch)
            x, ds = mdl.decode(h, p, mk)
            hp, pp, mkp = mdl.encode(pbatch)
            xp, dsp = mdl.decode(hp, pp, mkp)
            ds_gap, xd_gap = 0.0, {}
            for b, name in enumerate(NAMES):
                n = len(perms[b])
                idx = perms[b].to(dev)  # atom i of the original is atom idx[i] of the permuted copy
                ds_gap = max(ds_gap, float((ds[b, :n, :n] - dsp[b][idx][:, idx]).abs().max()))
                xd_gap[name] = float((torch.cdist(x[b, :n], x[b, :n]) - torch.cdist(xp[b][idx], xp[b][idx])).abs().max())
            ref_loss, _ = cg.molecule_losses(batch, x, ds, cg.dense_positions(batch), cg.shortest_paths(batch))
            per_loss, _ = cg.molecule_losses(pbatch, xp, dsp, ptruth, cg.shortest_paths(pbatch))
        inv[label] = dict(dstar_max_abs_diff=ds_gap, pair_distance_max_abs_diff=xd_gap, loss_abs_diff=[float((ref_loss - per_loss).abs()[b]) for b in range(4)])
    results["permutation"] = inv

    # 4 loss invariance under E(3) + reflection of the true coordinates
    with torch.no_grad():
        dense_true, spd = cg.dense_positions(batch), cg.shortest_paths(batch)
        xx, dstar, _ = model(batch)
        base, _ = cg.molecule_losses(batch, xx, dstar, dense_true, spd)
        q, _ = torch.linalg.qr(torch.randn(3, 3, device=dev, dtype=torch.float64))
        for sign in (1.0, -1.0):
            rot = q.clone()
            rot[:, 0] *= sign * torch.det(q).sign()
            moved = ((dense_true.double() @ rot.T + torch.tensor([3.0, -2.0, 7.0], device=dev, dtype=torch.float64)).float()) * mask[..., None]
            other, _ = cg.molecule_losses(batch, xx, dstar, moved, spd)
            results[f"loss_invariance_det{int(torch.det(rot).sign())}_max_abs_diff"] = float((base - other).abs().max())
        results["kabsch_o3_reflected_self_rmsd_max"] = float(cg.reflection_kabsch_rmsd(xx, xx * torch.tensor([1.0, 1.0, -1.0], device=dev), mask).max())

    # 5 pure-2D invariance under deterministic kernels (CUDA index_add_ is order-nondeterministic by default)
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    with torch.no_grad():
        ref, _, _ = model(batch)
        a2, _, _ = model(pure2d(batch))
        noisy = move(toy_batch(), dev)
        noisy.pos = torch.randn_like(noisy.pos) * 10
        b2, _, _ = model(noisy)
        results["mutated_pos_max_abs_diff"] = max(float((ref - a2).abs().max()), float((ref - b2).abs().max()))
    torch.use_deterministic_algorithms(previous)

    n = cg.parameter_count(cg.CoordGen())
    results["parameters"] = n
    perm_ok = all(v["dstar_max_abs_diff"] <= 1e-5 and v["pair_distance_max_abs_diff"]["chain18"] <= 1e-4 and v["loss_abs_diff"][3] <= 1e-4 for v in inv.values())
    results["checks"] = dict(
        step0_finite=bool(results["step0"]["finite_grads"] and results["step0"]["finite_x"] and math.isfinite(results["step0"]["loss"])),
        step0_distinct=bool(min(results["step0"]["min_pair_distance"]) > 0.05),
        symmetric_no_collapse=results["symmetric_no_collapse"],
        chain18_overfit_lt_0p3=bool(stats["mae"][3] < 0.3),
        permutation_invariant=bool(perm_ok),
        loss_invariant=bool(max(v for k, v in results.items() if k.startswith("loss_invariance")) < 1e-4),
        kabsch_reflection=bool(results["kabsch_o3_reflected_self_rmsd_max"] < 1e-3),
        pure2d_invariant=bool(results["mutated_pos_max_abs_diff"] < 1e-6),
        params_in_range=bool(4_000_000 <= n <= 6_500_000))
    results["all_pass"] = all(results["checks"].values())
    print(json.dumps(results, indent=1))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
