"""SpectralPath-GramNet: sparse directed-bond + atom encoder -> symmetric pair state -> smooth rank-3 PSD Gram K3.

1,419,417 trainable parameters (asserted at construction). Pure 2D inference: no RDKit, no ETKDG, no atom coordinates,
no atom-index input anywhere (every operation is permutation equivariant). LayerNorm only, no BatchNorm, no virtual token.
Parameter-free helpers: static topology channels, SPD pool weights, degree normalisation, affine-free LayerNorm views.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
TGT = HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"
for p in (HERE, TGT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from spectral import served_x, spectral_k3  # noqa: E402

PARAM_TARGET = 1_419_417
ATOM_DIMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)  # chirality CW/CCW merged: 174 -> 173 rows
BOND_DIMS = (5, 6, 2)
CHIRALITY_MAP = (0, 1, 1, 2, 3)
SPD_BUCKETS = (1, 2, 3, 4, 5)
M1_REFERENCE_A = {"1": 0.0354, "2": 0.0315, "3": 0.1310, "4": 0.2059, "5": 0.4808, "all": 0.2210}
DEFAULT = dict(atom=128, bond=96, blocks=6, hidden_atom=224, hidden_bond=224, pivot=16, gram_rank=16)
LOSS_WEIGHTS = dict(bucket=(3.0, 4.0, 2.0, 4.0, 1.0), path=0.5, sqdist=0.25, far=0.25, clash=2.0, overlap=1.0, beta=0.02,
                    unproj_start=0.15, unproj_end=0.05, unproj_decay_fraction=0.10)
NO_PATH = 127


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plain_norm(x):
    return F.layer_norm(x, x.shape[-1:])


class Block(nn.Module):
    def __init__(self, atom, bond, hid_a, hid_b):
        super().__init__()
        self.norm_a, self.norm_b = nn.LayerNorm(atom), nn.LayerNorm(bond)
        self.bond_mlp = nn.Sequential(nn.Linear(2 * bond + 2 * atom, hid_b), nn.SiLU(), nn.Linear(hid_b, bond))
        self.atom_mlp = nn.Sequential(nn.Linear(atom + bond + atom, hid_a), nn.SiLU(), nn.Linear(hid_a, atom))

    def forward(self, h, hb, ctx):
        src, dst, rev, deg, graph, mask_count = ctx["src"], ctx["dst"], ctx["rev"], ctx["deg"], ctx["graph"], ctx["count"]
        a, b = self.norm_a(h), self.norm_b(hb)
        incoming = b.new_zeros(h.shape[0], b.shape[-1]).index_add_(0, dst, b)
        nb = (incoming[src] - b[rev]) / (deg[src] - 1).clamp_min(1.0)[:, None]  # mean of non-backtracking incoming bonds
        mean_in = incoming / deg.clamp_min(1.0)[:, None]
        g = torch.zeros(mask_count.shape[0], a.shape[-1], dtype=a.dtype, device=a.device).index_add_(0, graph, a) / mask_count[:, None]
        new_bond = self.bond_mlp(torch.cat([b, nb, a[src], a[dst]], -1))
        new_atom = self.atom_mlp(torch.cat([a, mean_in, g[graph]], -1))
        return h + new_atom, hb + new_bond


class SpectralPathGramNet(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        c = {**DEFAULT, **kw}
        self.cfg = c
        A, B = c["atom"], c["bond"]
        self.atom_embed = nn.Embedding(sum(ATOM_DIMS), A)
        self.bond_embed = nn.Embedding(sum(BOND_DIMS), B)
        self.atom_stem, self.bond_stem = nn.Linear(8, A), nn.Linear(8, B)
        self.blocks = nn.ModuleList(Block(A, B, c["hidden_atom"], c["hidden_bond"]) for _ in range(c["blocks"]))
        self.path_proj = nn.Linear(B, 32)  # 4 ordered slots x 8 channels
        self.endpoint_proj = nn.Linear(A, 8)
        self.pair_stem = nn.Linear(96, 32)
        self.pivot = nn.Linear(32, c["pivot"])
        self.score = nn.Sequential(nn.Linear(32 + c["pivot"], 24), nn.SiLU(), nn.Linear(24, 1))
        self.gram_factor = nn.Linear(A, c["gram_rank"])
        self.register_buffer("atom_offset", torch.tensor(np.r_[0, np.cumsum(ATOM_DIMS)[:-1]]), persistent=False)
        self.register_buffer("bond_offset", torch.tensor(np.r_[0, np.cumsum(BOND_DIMS)[:-1]]), persistent=False)
        self.register_buffer("chirality", torch.tensor(CHIRALITY_MAP), persistent=False)
        if c == {**DEFAULT} and parameter_count(self) != PARAM_TARGET:
            raise AssertionError(f"parameter count {parameter_count(self)} != {PARAM_TARGET}")

    # ------------------------------------------------------------------ encoder + pair state
    def encode(self, batch):
        """Sparse directed-bond + atom encoder (6 residual blocks). Returns atom states, bond states and the shared index context."""
        layout = batch.execution_layout
        topo, mask = layout["topo"], layout["mask"]
        dt = self.atom_stem.weight.dtype
        src, dst = batch.edge_index[0].long(), batch.edge_index[1].long()
        n, edges = batch.x.shape[0], src.shape[0]
        x = batch.x.long().clone()
        x[:, 1] = self.chirality[x[:, 1]]
        h = self.atom_embed(x + self.atom_offset).sum(1) + self.atom_stem(topo["atom_feat"].to(dt))
        hb = self.bond_embed(batch.edge_attr.long() + self.bond_offset).sum(1) + self.bond_stem(topo["bond_feat"].to(dt))
        deg = torch.zeros(n, dtype=dt, device=h.device).index_add_(0, src, torch.ones(edges, dtype=dt, device=h.device))
        ctx = dict(src=src, dst=dst, rev=topo["rev"].long(), deg=deg, graph=batch.batch.long(), count=mask.sum(1).to(dt))
        for block in self.blocks:
            h, hb = block(h, hb, ctx)
        return h, hb, ctx

    def forward(self, batch, rr_stp=False, route="auto", serve=True):
        layout = batch.execution_layout
        topo, mask = layout["topo"], layout["mask"]
        size, width = mask.shape
        dt = self.atom_stem.weight.dtype
        graph_e, ls, ld = layout["edges"]
        flat_index = layout["flat_index"]
        spd = topo["spd"]
        h, hb, ctx = self.encode(batch)
        deg, count, edges = ctx["deg"], ctx["count"], ctx["src"].shape[0]
        pair_cells = size * width * width
        eid = torch.full((pair_cells,), -1, dtype=torch.long, device=h.device)
        eid[graph_e * width * width + ls * width + ld] = torch.arange(edges, device=h.device)
        dense_h = h.new_zeros(size * width, h.shape[-1]).index_copy_(0, flat_index, plain_norm(h)).view(size, width, -1)
        mask_f = mask.to(dt)
        pair_real = mask[:, :, None] & mask[:, None, :]
        spd_l = spd.long()
        deg_dense = deg.new_zeros(size * width).index_copy_(0, flat_index, deg).view(size, width)

        # ordered simple paths (positional slots), both directions enumerated, then symmetrised
        proj = self.path_proj(plain_norm(hb)).view(edges, 4, 8)
        ordered = h.new_zeros(pair_cells, 32)
        path_counts = []
        for length in (2, 3, 4):
            paths = topo[f"paths{length}"].long()
            g, a = paths[:, 0], paths[:, 1:]
            bonds = eid[g[:, None] * width * width + a[:, :-1] * width + a[:, 1:]]
            feat = torch.cat([proj[bonds[:, k], k] for k in range(length)] + [h.new_zeros(len(g), 8 * (4 - length))], -1)
            cell = g * width * width + a[:, 0] * width + a[:, -1]
            total = h.new_zeros(pair_cells, 32).index_add_(0, cell, feat)
            cnt = h.new_zeros(pair_cells).index_add_(0, cell, torch.ones_like(cell, dtype=dt))
            ordered = ordered + total / cnt.clamp_min(1.0)[:, None]
            path_counts.append(torch.log1p(cnt))
        ordered = ordered.view(size, width, width, 32)
        ordered = 0.5 * (ordered + ordered.transpose(1, 2))
        path_counts = torch.stack(path_counts, -1).view(size, width, width, 3)
        path_counts = 0.5 * (path_counts + path_counts.transpose(1, 2))

        # endpoint + exact-SPD global pool (shared 128 -> 8 projection)
        q = self.endpoint_proj(dense_h) * mask_f[..., None]
        weight = (1.0 / (1.0 + spd.to(dt))) * ((spd < NO_PATH) & pair_real & (spd > 0))
        pooled = torch.einsum("bik,bkc->bic", weight, q)
        endpoint = torch.cat([q[:, :, None] + q[:, None], q[:, :, None] * q[:, None],
                              pooled[:, :, None] + pooled[:, None], pooled[:, :, None] * pooled[:, None]], -1)

        static = self.static_topology(spd_l, pair_real, eid, topo, layout, dense_deg=deg_dense, batch=batch, path_counts=path_counts,
                                      size=size, width=width, dt=dt)
        pair = F.silu(self.pair_stem(torch.cat([static, ordered, endpoint], -1))) * pair_real[..., None]

        # 16-channel degree-normalised shared pivot: SPD in {1, 2} -> contract -> SPD in {3, 4}
        near = (((spd_l == 1) | (spd_l == 2)) & pair_real).to(dt)
        scale = deg_dense.clamp_min(1.0).rsqrt()
        flow = self.pivot(pair) * near[..., None] * scale[:, :, None, None] * scale[:, None, :, None]
        contracted = torch.einsum("bikr,bjkr->bijr", flow, flow)
        far = (((spd_l == 3) | (spd_l == 4)) & pair_real).to(dt)
        contracted = contracted * far[..., None]

        score = self.score(torch.cat([pair, contracted], -1)).squeeze(-1)
        score = 0.5 * (score + score.transpose(1, 2))
        zf = self.gram_factor(dense_h) * mask_f[..., None]
        gram = score + zf @ zf.transpose(1, 2) / self.cfg["gram_rank"]
        pm = pair_real.to(dt)
        gram = gram * pm
        n_real = count.clamp_min(1.0)[:, None, None]
        centered = gram - gram.sum(2, keepdim=True) / n_real - gram.sum(1, keepdim=True) / n_real + gram.sum((1, 2), keepdim=True) / n_real ** 2
        A = 0.5 * (centered + centered.transpose(1, 2)) * pm
        K, lam, U = spectral_k3(A, rr_stp, route, mask.sum(1))
        diag = K.diagonal(dim1=1, dim2=2)
        d2 = (diag[:, :, None] + diag[:, None, :] - 2 * K) * pm
        out = dict(A=A, K=K, d2=d2, lam=lam, mask=mask)
        if serve:
            out["x"] = served_x(lam, U, A) * mask_f[..., None]
        return out

    @staticmethod
    def static_topology(spd, pair_real, eid, topo, layout, *, dense_deg, batch, path_counts, size, width, dt):
        """32 parameter-free channels: SPD one-hot (9), bond features of adjacent pairs, ring/bridge/degree/overflow flags."""
        sp = spd.clamp(max=8)
        onehot = F.one_hot(sp, 9).to(dt) * pair_real[..., None]  # 0..7, >= 8 (padding rows zeroed)
        edge_id = eid.view(size, width, width)
        adjacent = (edge_id >= 0).to(dt)
        safe = edge_id.clamp_min(0)
        attr = batch.edge_attr.long()
        bond_type = F.one_hot(attr[:, 0], 5).to(dt)[safe] * adjacent[..., None]
        conj = attr[:, 2].to(dt)[safe] * adjacent
        stereo = (attr[:, 1] != 0).to(dt)[safe] * adjacent
        bridge = topo["bond_feat"][:, 4].to(dt)[safe] * adjacent
        flat = layout["flat_index"]
        ring = topo["atom_feat"][:, :4].to(dt)
        ring_dense = ring.new_zeros(size * width, 4).index_copy_(0, flat, ring).view(size, width, 4)
        shared = ring_dense[:, :, None] * ring_dense[:, None]
        overflow = topo["overflow"].to(dt)[:, None, None, :].expand(size, width, width, 3)
        d_i, d_j = dense_deg[:, :, None], dense_deg[:, None, :]
        misc = torch.stack([d_i * d_j / 16.0, (d_i + d_j) / 8.0, sp.to(dt) / 10.0, 1.0 / (1.0 + sp.to(dt)), pair_real.to(dt)], -1)
        static = torch.cat([onehot, bond_type, conj[..., None], stereo[..., None], shared, path_counts, overflow, bridge[..., None], misc], -1)
        return static * pair_real[..., None]  # 9 + 5 + 1 + 1 + 4 + 3 + 3 + 1 + 5 = 32


# ------------------------------------------------------------------------------------------------- losses
def dense_true(batch):
    layout = batch.execution_layout
    size, width = layout["mask"].shape
    pos = batch.pos.new_zeros(size * width, 3).index_copy_(0, layout["flat_index"], batch.pos).view(size, width, 3)
    mask = layout["mask"].to(pos.dtype)
    count = mask.sum(1).clamp_min(1.0)[:, None, None]
    pos = (pos - (pos * mask[..., None]).sum(1, keepdim=True) / count) * mask[..., None]
    return pos


def true_gram_d2(pos):
    gram = pos @ pos.transpose(1, 2)
    diag = gram.diagonal(dim1=1, dim2=2)
    return gram, (diag[:, :, None] + diag[:, None, :] - 2 * gram).clamp_min(0.0)


def _bucket_mean(per_pair, spd, upper, weights):
    bucket = (spd.clamp(1, 5) - 1)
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


def molecule_losses(out, batch, w=LOSS_WEIGHTS, unproj_weight=0.05):
    """Per-molecule loss (B,). Every target is O(3)-invariant; reflections/rotations of the DFT frame change nothing."""
    layout = batch.execution_layout
    topo, mask = layout["topo"], layout["mask"]
    size, width = mask.shape
    pos = dense_true(batch)
    gram_t, d2_t = true_gram_d2(pos)
    d_t = d2_t.sqrt()
    d2 = out["d2"]
    d_h = (d2.clamp_min(0.0) + 1e-8).sqrt()
    spd = topo["spd"].long()
    real = mask[:, :, None] & mask[:, None, :]
    upper = real & torch.triu(torch.ones(width, width, dtype=torch.bool, device=mask.device), 1)[None] & batch.valid_mol[:, None, None]
    dist = _bucket_mean(F.smooth_l1_loss(d_h, d_t, beta=w["beta"], reduction="none"), spd, upper, w["bucket"])
    sq_err = ((d2 - d2_t).abs() / 16.0).clamp(max=4.0)
    sq = _mean_over(sq_err, upper)
    far_sel = upper & (spd >= 3) & (spd < NO_PATH)
    far = _mean_over(sq_err, far_sel)
    clash = _mean_over(F.relu(1.8 ** 2 - d2).square(), far_sel & (d_t >= 2.0))
    overlap = _mean_over(F.relu(0.8 ** 2 - d2).square(), upper)
    unproj = _mean_over((out["A"] - gram_t).abs(), real & batch.valid_mol[:, None, None]) / _mean_over(gram_t.abs(), real).clamp_min(1.0)

    path_terms, dot14 = [], d2.new_zeros(size)
    k_flat, g_flat, d2_flat, d2t_flat = out["K"].reshape(-1), gram_t.reshape(-1), d2.reshape(-1), d2_t.reshape(-1)
    path_loss, path_count = d2.new_zeros(size), d2.new_zeros(size)
    valid = batch.valid_mol.to(d2.dtype)
    for length in (2, 3, 4):
        paths = topo[f"paths{length}"].long()
        g, a = paths[:, 0], paths[:, 1:]
        cell = g[:, None, None] * width * width + a[:, :, None] * width + a[:, None, :]
        hmat = d2.new_zeros(length, length + 1)
        idx = torch.arange(length)
        hmat[idx, idx], hmat[idx, idx + 1] = -1.0, 1.0
        pred = torch.einsum("kp,npq,lq->nkl", hmat, k_flat[cell], hmat)
        true = torch.einsum("kp,npq,lq->nkl", hmat, g_flat[cell], hmat)
        per_path = (pred - true).abs().mean((1, 2))
        if length == 4:  # dedicated 1st-4th bond dot product: 0.5 (d04^2 - d14^2 - d03^2 + d13^2)
            c = lambda i, j: g * width * width + a[:, i] * width + a[:, j]  # noqa: E731
            dot = lambda f: 0.5 * (f[c(0, 4)] - f[c(1, 4)] - f[c(0, 3)] + f[c(1, 3)])  # noqa: E731
            per_path = per_path + (dot(d2_flat) - dot(d2t_flat)).abs()
        path_loss = path_loss.index_add(0, g, per_path)
        path_count = path_count.index_add(0, g, torch.ones_like(per_path))
    path = path_loss / path_count.clamp_min(1.0)
    terms = dict(dist=dist, path=path, sqdist=sq, far=far, clash=clash, overlap=overlap, unproj=unproj)
    total = dist + w["path"] * path + w["sqdist"] * sq + w["far"] * far + w["clash"] * clash + w["overlap"] * overlap + unproj_weight * unproj
    return total * valid, terms


def unproj_weight_at(epoch, passes, w=LOSS_WEIGHTS):
    span = max(w["unproj_decay_fraction"] * passes, 1e-9)
    return w["unproj_start"] + (w["unproj_end"] - w["unproj_start"]) * min(1.0, epoch / span)


def training_loss(model, batch, unproj_weight, rr_stp=False):
    out = model(batch, rr_stp=rr_stp, serve=False)
    total, terms = molecule_losses(out, batch, unproj_weight=unproj_weight)
    valid = batch.valid_mol.float()
    denom = valid.sum().clamp_min(1.0)
    return total.sum() / denom, {k: (v * valid).sum().detach() / denom for k, v in terms.items()}


# ------------------------------------------------------------------------------------------------- evaluation
def reflection_kabsch_rmsd(x, y, mask):
    """O(3) Procrustes RMSD per molecule (reflections allowed). Metric only: never differentiated."""
    with torch.no_grad():
        x, y, m = x.double(), y.double(), mask.double()[..., None]
        n = m.sum(1).clamp_min(1)
        x = (x - (x * m).sum(1, keepdim=True) / n[:, None]) * m
        y = (y - (y * m).sum(1, keepdim=True) / n[:, None]) * m
        sigma = torch.linalg.svdvals(x.transpose(1, 2) @ y).sum(-1)
        rmsd2 = ((x.square().sum((1, 2)) + y.square().sum((1, 2)) - 2 * sigma) / n[:, 0]).clamp_min(0)
        return rmsd2.sqrt().float()


@torch.no_grad()
def batch_geometry(model, batch):
    """Accumulators for one device batch, metric definitions identical to Gate 2A (true d < 8 A, SPD buckets, clash d < 1.2 A at SPD >= 3)."""
    out = model(batch)
    layout = batch.execution_layout
    mask = layout["mask"]
    spd = layout["topo"]["spd"].long()
    pos = dense_true(batch)
    d_t = true_gram_d2(pos)[1].sqrt()
    d_h = (out["d2"].clamp_min(0.0) + 1e-8).sqrt()
    size, width = mask.shape
    upper = mask[:, :, None] & mask[:, None, :] & torch.triu(torch.ones(width, width, dtype=torch.bool, device=mask.device), 1)[None] \
        & batch.valid_mol[:, None, None]
    err = (d_h - d_t).abs()
    near = upper & (d_t < 8.0)
    acc = dict(buckets={}, all=(float((err * near).sum()), int(near.sum())))
    for b in SPD_BUCKETS:
        sel = near & ((spd == b) if b < 5 else (spd >= 5))
        acc["buckets"][b] = (float((err * sel).sum()), int(sel.sum()))
    far = upper & (spd >= 3)
    acc["clash12"] = (int((far & (d_h < 1.2)).sum()), int(far.sum()))
    acc["clash15"] = (int((far & (d_h < 1.5)).sum()), int(far.sum()))
    min_pair = torch.where(upper, d_h, torch.full_like(d_h, 1e9)).amin((1, 2))
    has = upper.any(2).any(1)
    acc["overlap03"] = (int(((min_pair < 0.3) & has).sum()), int(has.sum()))
    rmsd = reflection_kabsch_rmsd(out["x"], pos, mask)
    acc["rmsd_sum"], acc["rmsd_n"] = float((rmsd * has).sum()), int(has.sum())
    return acc, out, rmsd, has


def merge_geometry(accs):
    out = dict(buckets={b: [0.0, 0] for b in SPD_BUCKETS}, all=[0.0, 0], clash12=[0, 0], clash15=[0, 0], overlap03=[0, 0], rmsd=[0.0, 0])
    for a in accs:
        for b in SPD_BUCKETS:
            out["buckets"][b][0] += a["buckets"][b][0]
            out["buckets"][b][1] += a["buckets"][b][1]
        for key in ("all", "clash12", "clash15", "overlap03"):
            out[key][0] += a[key][0]
            out[key][1] += a[key][1]
        out["rmsd"][0] += a["rmsd_sum"]
        out["rmsd"][1] += a["rmsd_n"]
    res = {f"mae_spd{b}" if b < 5 else "mae_spd5plus": out["buckets"][b][0] / max(out["buckets"][b][1], 1) for b in SPD_BUCKETS}
    res["mae_all_near"] = out["all"][0] / max(out["all"][1], 1)
    res["clash_lt1.2_rate"] = out["clash12"][0] / max(out["clash12"][1], 1)
    res["clash_lt1.5_rate"] = out["clash15"][0] / max(out["clash15"][1], 1)
    res["overlap_lt0.3_mol_rate"] = out["overlap03"][0] / max(out["overlap03"][1], 1)
    res["rmsd_o3_mean"] = out["rmsd"][0] / max(out["rmsd"][1], 1)
    res["pairs_near"], res["pairs_spd_ge3"], res["molecules"] = out["all"][1], out["clash12"][1], out["rmsd"][1]
    return res
