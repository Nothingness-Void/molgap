"""Cure Alpha training losses.

Layer 1 (strictly equivariant K_+): d_+ Huber stress (SPD weights 3,4,2,4,1), reflection-even path-Gram loss (bonds 1-4 incl. the 1st-4th dot product),
squared-distance / far-pair stress, weak decaying unprojected-Gram warm start.
Layer 2 (refined X): the same stress + bond-angle cos + far-pair stress + steric clash (SPD>=3, d < 1.5 A) + all-pair overlap (d < 0.8 A), computed against
DFT coordinates RE-LABELLED to the closest graph automorphism of the DFT assignment (detached choice, gradient flows through X only):
stage 1 = exact automorphism subgroup (<= 16 elements, topo_prep.aut_perms), stage 2 = independent twin groups (<= 4 atoms, all 24 permutations).
This stops a random modal-lift twin sign from cancelling 50/50 against an arbitrary DFT atom order.
"""
import itertools

import torch
import torch.nn.functional as F

from geometry import dense_true, pair_dist

NO_PATH = 127
WEIGHTS = dict(bucket=(3.0, 4.0, 2.0, 4.0, 1.0), path=0.5, sqdist=0.25, far=0.25, angle=0.5, clash=2.0, overlap=1.0, beta=0.02,
               unproj_start=0.10, unproj_end=0.0, unproj_decay_fraction=0.10)
PERMS4 = torch.tensor(list(itertools.permutations(range(4))))  # (24, 4)


def true_gram_d2(pos):
    gram = pos @ pos.transpose(1, 2)
    diag = gram.diagonal(dim1=1, dim2=2)
    return gram, (diag[:, :, None] + diag[:, None, :] - 2 * gram).clamp_min(0.0)


def _bucket_mean(per_pair, spd, upper, weights):
    bucket = spd.clamp(1, 5) - 1
    w = per_pair.new_tensor(weights)
    total, count = [], []
    for k in range(5):
        sel = (upper & (bucket == k)).to(per_pair.dtype)
        total.append((per_pair * sel).sum((1, 2)))
        count.append(sel.sum((1, 2)))
    total, count = torch.stack(total, 1), torch.stack(count, 1)
    wk = w[None] * (count > 0)
    return ((total / count.clamp_min(1.0)) * wk).sum(1) / wk.sum(1).clamp_min(1e-9)


def _mean_over(per_pair, sel):
    sel = sel.to(per_pair.dtype)
    return (per_pair * sel).sum((1, 2)) / sel.sum((1, 2)).clamp_min(1.0)


def unproj_weight_at(epoch, passes, w=WEIGHTS):
    span = max(w["unproj_decay_fraction"] * passes, 1e-9)
    return w["unproj_start"] + (w["unproj_end"] - w["unproj_start"]) * min(1.0, epoch / span)


# ------------------------------------------------------------------------------------------------- twin / automorphism alignment
def _relabel(d_t, pi):
    """d_al[b, i, j] = d_t[b, pi_i, pi_j]."""
    size, width = pi.shape
    rows = d_t.gather(1, pi[:, :, None].expand(size, width, width))
    return rows.gather(2, pi[:, None, :].expand(size, width, width))


@torch.no_grad()
def align_assignment(d_pred, pos, topo, mask, iters=2):
    """pi (B, W): predicted atom i is matched with DFT atom pi[i] (identity unless a graph automorphism lowers the L1 distance mismatch)."""
    size, width = mask.shape
    pi = torch.arange(width, device=mask.device).expand(size, width).clone()
    d_t = pair_dist(pos)
    pm = (mask[:, :, None] & mask[:, None, :] & ~torch.eye(width, dtype=torch.bool, device=mask.device)).to(d_pred.dtype)
    aut = topo["aut"].long()
    twin_graph, twin_atoms = topo["twin_graph"].long(), topo["twin_atoms"].long()
    use_aut = bool((topo["n_aut"] > 1).any())
    perms = PERMS4.to(mask.device)
    fixed = perms == torch.arange(4, device=mask.device)[None]
    for _ in range(iters):
        if use_aut:  # stage 1: exact automorphism subgroup, all elements scored against the current assignment
            d_al = _relabel(d_t, pi)
            k = aut.shape[1]
            rows = d_al[:, None].expand(size, k, width, width).gather(2, aut[:, :, :, None].expand(size, k, width, width))
            cand = rows.gather(3, aut[:, :, None, :].expand(size, k, width, width))
            cost = ((cand - d_pred[:, None]).abs() * pm[:, None]).sum((2, 3))
            best = aut[torch.arange(size, device=mask.device), cost.argmin(1)]
            pi = pi.gather(1, best)
        if len(twin_graph):  # stage 2: independent twin groups (disjoint atoms), all slot permutations
            d_al = _relabel(d_t, pi)
            slot_ok = twin_atoms >= 0
            idx = twin_atoms.clamp_min(0)
            row_pred, row_al = d_pred[twin_graph[:, None], idx], d_al[twin_graph[:, None], idx]  # (G, 4, W)
            cand = row_al[:, perms]  # (G, 24, 4, W)
            ingroup = torch.zeros(len(idx), width, device=mask.device).scatter_add_(1, idx, slot_ok.float()) > 0
            colmask = (mask[twin_graph] & ~ingroup).to(d_pred.dtype)
            cost = ((cand - row_pred[:, None]).abs() * colmask[:, None, None, :] * slot_ok[:, None, :, None]).sum((2, 3))
            valid = (slot_ok[:, None, :] | fixed[None]).all(-1)
            best = cost.masked_fill(~valid, float("inf")).argmin(1)
            src = twin_atoms.gather(1, perms[best]).clamp_min(0)
            old = pi[twin_graph[:, None], src]
            new = pi.clone()
            new[twin_graph[:, None].expand_as(idx)[slot_ok], twin_atoms[slot_ok]] = old[slot_ok]
            pi = new
    return pi


def aligned_positions(d_pred, pos, topo, mask):
    pi = align_assignment(d_pred, pos, topo, mask)
    return pos.gather(1, pi[..., None].expand(*pi.shape, 3)), pi


# ------------------------------------------------------------------------------------------------- terms
def _angle_loss(x, pos_al, spd, mask, valid):
    size, width = mask.shape
    adj = (spd == 1) & mask[:, :, None] & mask[:, None, :]
    tri = adj[:, :, :, None] & adj[:, :, None, :] & torch.triu(torch.ones(width, width, dtype=torch.bool, device=mask.device), 1)[None, None]
    tri = tri & valid[:, None, None, None]
    b, k, i, j = tri.nonzero(as_tuple=True)

    def cos(p):
        u, v = p[b, i] - p[b, k], p[b, j] - p[b, k]
        return (u * v).sum(-1) / ((u.square().sum(-1) + 1e-8).sqrt() * (v.square().sum(-1) + 1e-8).sqrt())

    count = torch.bincount(b, minlength=size).clamp_min(1)
    return torch.zeros(size, device=x.device, dtype=x.dtype).index_add_(0, b, (cos(x) - cos(pos_al)).abs()) / count


def _path_loss(out, topo, gram_t, d2_t, size, width):
    k_flat, g_flat, d2_flat, d2t_flat = out["K"].reshape(-1), gram_t.reshape(-1), out["d2"].reshape(-1), d2_t.reshape(-1)
    loss, count = out["d2"].new_zeros(size), out["d2"].new_zeros(size)
    for length in (2, 3, 4):
        paths = topo[f"paths{length}"].long()
        g, a = paths[:, 0], paths[:, 1:]
        cell = g[:, None, None] * width * width + a[:, :, None] * width + a[:, None, :]
        hmat = out["d2"].new_zeros(length, length + 1)
        idx = torch.arange(length)
        hmat[idx, idx], hmat[idx, idx + 1] = -1.0, 1.0
        pred = torch.einsum("kp,npq,lq->nkl", hmat, k_flat[cell], hmat)
        true = torch.einsum("kp,npq,lq->nkl", hmat, g_flat[cell], hmat)
        per_path = (pred - true).abs().mean((1, 2))
        if length == 4:  # dedicated 1st-4th bond dot product: 0.5 (d04^2 - d14^2 - d03^2 + d13^2)
            c = lambda i, j: g * width * width + a[:, i] * width + a[:, j]  # noqa: E731
            dot = lambda f: 0.5 * (f[c(0, 4)] - f[c(1, 4)] - f[c(0, 3)] + f[c(1, 3)])  # noqa: E731
            per_path = per_path + (dot(d2_flat) - dot(d2t_flat)).abs()
        loss = loss.index_add(0, g, per_path)
        count = count.index_add(0, g, torch.ones_like(per_path))
    return loss / count.clamp_min(1.0)


def molecule_losses(out, batch, w=WEIGHTS, unproj_weight=0.0):
    """(total (B,), terms {name: (B,)}); invalid (no-DFT) molecules are zeroed by the caller's valid mask."""
    layout = batch.execution_layout
    topo, mask = layout["topo"], layout["mask"]
    size, width = mask.shape
    pos = dense_true(batch)
    gram_t, d2_t = true_gram_d2(pos)
    d_t = d2_t.sqrt()
    spd = topo["spd"].long()
    valid = batch.valid_mol
    real = mask[:, :, None] & mask[:, None, :]
    upper = real & torch.triu(torch.ones(width, width, dtype=torch.bool, device=mask.device), 1)[None] & valid[:, None, None]
    far_sel = upper & (spd >= 3) & (spd < NO_PATH)
    huber = lambda a, b: F.smooth_l1_loss(a, b, beta=w["beta"], reduction="none")  # noqa: E731
    sq = lambda d2a, d2b: ((d2a - d2b).abs() / 16.0).clamp(max=4.0)  # noqa: E731

    # layer 1: equivariant K_+ against the raw DFT matrix (every term is invariant under relabelling by a graph automorphism)
    d_p, d2_p = out["d_plus"], out["d2"]
    k_dist = _bucket_mean(huber(d_p, d_t), spd, upper, w["bucket"])
    k_sq, k_far = _mean_over(sq(d2_p, d2_t), upper), _mean_over(sq(d2_p, d2_t), far_sel)
    path = _path_loss(out, topo, gram_t, d2_t, size, width)

    # layer 2: refined X against the automorphism-aligned DFT coordinates
    x = out["x"]
    d_x = pair_dist(x)
    pos_al, pi = aligned_positions(d_x.detach(), pos, topo, mask)
    gram_al, d2_al = true_gram_d2(pos_al)
    d_al = d2_al.sqrt()
    d2_x = d_x.square()
    x_dist = _bucket_mean(huber(d_x, d_al), spd, upper, w["bucket"])
    x_sq, x_far = _mean_over(sq(d2_x, d2_al), upper), _mean_over(sq(d2_x, d2_al), far_sel)
    clash = _mean_over(F.relu(1.5 - d_x).square(), far_sel & (d_al >= 2.0))
    overlap = _mean_over(F.relu(0.8 - d_x).square(), upper)
    angle = _angle_loss(x, pos_al, spd, mask, valid)
    unproj = _mean_over((out["A"] - gram_al).abs(), real & valid[:, None, None]) / _mean_over(gram_al.abs(), real).clamp_min(1.0)

    with torch.no_grad():
        min_pair = torch.where(upper, d_x, torch.full_like(d_x, 1e9)).amin((1, 2))
        x_overlap_rate = ((min_pair < 0.3) & upper.any(2).any(1)).float()
        moved = (pi != torch.arange(width, device=pi.device)).any(1).float()
    total = (k_dist + w["path"] * path + w["sqdist"] * k_sq + w["far"] * k_far + unproj_weight * unproj
             + x_dist + w["angle"] * angle + w["sqdist"] * x_sq + w["far"] * x_far + w["clash"] * clash + w["overlap"] * overlap)
    terms = dict(k_dist=k_dist, path=path, x_dist=x_dist, angle=angle, clash=clash, overlap=overlap, unproj=unproj,
                 x_overlap_rate=x_overlap_rate, aligned_moved=moved)
    return total * valid.to(total.dtype), terms


def training_loss(model, batch, unproj_weight):
    out = model(batch)
    total, terms = molecule_losses(out, batch, unproj_weight=unproj_weight)
    valid = batch.valid_mol.float()
    denom = valid.sum().clamp_min(1.0)
    return total.sum() / denom, {k: (v * valid).sum().detach() / denom for k, v in terms.items()}
