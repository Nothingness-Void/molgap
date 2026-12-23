"""Fragment-coherent M2 pretraining noise: smooth noise with a chosen length nu, and torsion noise.

Torsion noise rotates the far-side sub-tree of every rotatable bond about that bond by an angle drawn from N(0, tau^2).
A rotatable bond is a single, non-ring (bridge) bond whose two end atoms both have a heavy-atom degree >= 2 and no
triple bond (the SMARTS `[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]`). Bond lengths and bond angles stay exact, so only pairs
three or more bonds apart move. The whole batch is processed with tensor operations and no per-molecule loop.

Imported by path (the module name `noise` is the parent experiment's file).
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from noise import noisy_distances, smooth_noise  # parent TGT Eq. 7 code: the member recipe
from sidecar import dense_positions, pair_index, shortest_paths, to_device

SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SINGLE, TRIPLE = 0, 2  # OGB bond type feature, edge_attr[:, 0]


@torch.no_grad()
def rotatable_bonds(batch):
    """(g, a, b, far, rank): one row per rotatable bond, a < b. far (n, L) is the set of atoms behind b (b included).

    Far sets come from squaring (adjacency without the bond + I) until paths of any length are covered, so a bond is a
    bridge exactly when `a` is not in the far set. Rows are sorted by molecule; rank is the bond's index in its molecule.
    """
    layout = batch.execution_layout
    size, widest = layout["mask"].shape
    graph, src, dst = layout["edges"]
    kind = batch.edge_attr[:, 0]
    adjacency = torch.zeros((size, widest, widest), dtype=torch.bool, device=graph.device)
    adjacency[graph, src, dst] = True
    single = torch.zeros_like(adjacency)
    single[graph, src, dst] = kind == SINGLE
    triple = torch.zeros((size, widest), dtype=torch.long, device=graph.device)
    triple.index_put_((graph, src), (kind == TRIPLE).long(), accumulate=True)
    degree, triple = adjacency.sum(-1), triple > 0
    ok = (degree >= 2) & ~triple
    upper = torch.triu(torch.ones(widest, widest, dtype=torch.bool, device=graph.device), 1)
    g, a, b = (single & upper & ok[:, :, None] & ok[:, None, :]).nonzero(as_tuple=True)
    walk = adjacency[g].float()
    index = torch.arange(len(g), device=g.device)
    walk[index, a, b] = 0.0
    walk[index, b, a] = 0.0
    walk = walk + torch.eye(widest, device=g.device)
    for _ in range(max(1, int(np.ceil(np.log2(widest))))):
        walk = (walk @ walk).clamp_(max=1.0)
    far = walk[index, b] > 0
    keep = ~far[index, a]  # a reachable from b without the bond: the bond is in a ring
    g, a, b, far = g[keep], a[keep], b[keep], far[keep]
    count = torch.bincount(g, minlength=size)
    rank = torch.arange(len(g), device=g.device) - (count.cumsum(0) - count)[g]
    return g, a, b, far, rank


@torch.no_grad()
def torsion_positions(dense, batch, tau_rad, generator):
    """dense (B, L, 3) clean positions -> positions after random torsions, slot by slot with exact rigid composition."""
    g, a, b, far, rank = rotatable_bonds(batch)
    if not len(g):
        return dense
    theta = torch.randn(len(g), device=dense.device, generator=generator) * tau_rad
    per_slot = torch.bincount(rank).tolist()
    order = torch.argsort(rank, stable=True)
    pos = dense.clone()
    for ids in order.split(per_slot):
        rows, left, right = g[ids], a[ids], b[ids]
        current = pos[rows]  # (m, L, 3): earlier slots already applied
        local = torch.arange(len(ids), device=dense.device)
        origin = current[local, left]
        axis = current[local, right] - origin
        axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        angle = theta[ids][:, None, None]
        v = current - origin[:, None]
        along = (v * axis[:, None]).sum(-1, keepdim=True)
        turned = v * angle.cos() + torch.cross(axis[:, None].expand_as(v), v, dim=-1) * angle.sin() \
            + axis[:, None] * along * (1.0 - angle.cos())
        pos[rows] = torch.where(far[ids][..., None], origin[:, None] + turned, current)
    return pos


def noisy_distances_for(cfg, batch, dense, mask, generator):
    """Noisy (B, L, L) distances for Stage2Task.distances; the default config is the member recipe, bit for bit."""
    if cfg.get("noise_type", "smooth") == "torsion":
        shifted = torsion_positions(dense, batch, float(cfg["noise_tau_deg"]) * np.pi / 180.0, generator)
        return torch.cdist(shifted, shifted)
    return noisy_distances(dense, mask.float(), cfg["noise_sigma"], generator,
                           nu=cfg["noise_nu"], normalize=cfg["noise_normalize"])


# ------------------------------------------------------------------ audit
def smooth_spec(sigma, nu):
    def apply(dense, mask, batch, generator):
        return dense + smooth_noise(dense, mask, sigma, generator, nu=nu)
    return apply


def torsion_spec(tau_deg):
    def apply(dense, mask, batch, generator):
        return torsion_positions(dense, batch, tau_deg * np.pi / 180.0, generator)
    return apply


STRATA = {"<=12": lambda n: n <= 12, "13-16": lambda n: (n > 12) & (n <= 16), "17-20": lambda n: n >= 17}


@torch.no_grad()
def prepare(cohort, rows, device="cuda", batch_size=256):
    """Everything the audit reuses for every noise spec: device batches, clean distances, path lengths, bond counts."""
    sizes, out = np.diff(cohort.xptr)[rows], []
    for start in range(0, len(rows), batch_size):
        batch = to_device(cohort.make_batch(rows[start:start + batch_size]), device)
        dense, mask = dense_positions(batch), batch.execution_layout["mask"]
        g, i, j = pair_index(batch)
        out.append(dict(batch=batch, dense=dense, mask=mask, pairs=(g, i, j),
                        clean=(dense[g, i] - dense[g, j]).norm(dim=-1), spd=shortest_paths(batch)[g, i, j],
                        bonds=torch.bincount(rotatable_bonds(batch)[0], minlength=batch.num_graphs).cpu().numpy(),
                        sizes=sizes[start:start + batch_size]))
    return out


@torch.no_grad()
def audit(prepared, specs, seed=7, device="cuda"):
    """Distance MAE per shortest-path length and displacement, per atom-count stratum and pooled ("all"), per spec.

    specs: {name: apply(dense, mask_float, batch, generator) -> noisy positions}. Pooled values weight every pair equally.
    """
    result = {}
    for name, apply in specs.items():
        generator = torch.Generator(device=device).manual_seed(seed)
        acc = {s: dict(mols=0, rot=0, nrot=0, atoms=0, sq=0.0, worst=0.0, err=[0.0] * 4, cnt=[0] * 4) for s in (*STRATA, "all")}
        for item in prepared:
            batch, dense, mask, (g, i, j) = item["batch"], item["dense"], item["mask"], item["pairs"]
            noisy = apply(dense, mask.float(), batch, generator)
            shift = (noisy - dense).norm(dim=-1)
            diff = ((noisy[g, i] - noisy[g, j]).norm(dim=-1) - item["clean"]).abs()
            for key, pick in (*STRATA.items(), ("all", lambda x: x >= 0)):
                sel = pick(item["sizes"])
                if not sel.any():
                    continue
                chosen = torch.from_numpy(sel).to(dense.device)
                atom, a = mask & chosen[:, None], acc[key]
                a["mols"] += int(sel.sum())
                a["rot"] += int((item["bonds"][sel] > 0).sum())
                a["nrot"] += int(item["bonds"][sel].sum())
                a["atoms"] += int(atom.sum())
                a["sq"] += float(shift[atom].square().sum()) / 3.0
                a["worst"] = max(a["worst"], float(shift[atom].max()))
                inside = chosen[g]
                for k in range(4):
                    pairs = inside & ((item["spd"] == k + 1) if k < 3 else (item["spd"] >= 4))
                    a["err"][k] += float(diff[pairs].sum())
                    a["cnt"][k] += int(pairs.sum())
        result[name] = {key: dict(
            molecules=a["mols"], frac_with_rotatable=a["rot"] / a["mols"], rotatable_per_molecule=a["nrot"] / a["mols"],
            per_axis_rms=(a["sq"] / a["atoms"]) ** 0.5, max_displacement=a["worst"],
            **{name: a["err"][k] / max(a["cnt"][k], 1) for k, name in enumerate(("mae_spd1", "mae_spd2", "mae_spd3", "mae_ge4"))})
            for key, a in acc.items() if a["mols"]}
    return result


def calibrate(prepared, make_spec, target, start, device="cuda", seed=7, rounds=8, tolerance=0.005):
    """Secant search of the one noise scale (sigma or tau_deg) whose pooled >=4-hop MAE equals `target`."""
    trace, x = [], start
    for _ in range(rounds):
        y = audit(prepared, {"s": make_spec(x)}, seed, device)["s"]["all"]["mae_ge4"]
        trace.append((x, y))
        if abs(y / target - 1.0) <= tolerance:
            break
        if len(trace) == 1:
            x = x * target / y
        else:
            (x0, y0), (x1, y1) = trace[-2:]
            x = x1 + (target - y1) * (x1 - x0) / (y1 - y0) if y1 != y0 else x1
    return x, trace
