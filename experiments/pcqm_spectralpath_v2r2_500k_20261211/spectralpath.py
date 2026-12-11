"""SpectralPath-GramNet v2 (Cure Alpha): sparse directed-bond + atom encoder -> symmetric pair state -> 1-Lipschitz ReLU PSD Gram K_+
-> index-free modal-lift X0 -> 3-5 step lightweight equivariant 3D refinement.

Encoder 1,419,417 parameters (asserted, unchanged from v1) + refiner (~11-15K). Pure 2D inference: no RDKit, no ETKDG, no atom coordinates,
no atom-index input anywhere (every operation is permutation equivariant; the only non-equivariant freedom is the symmetric-twin choice
inside X, which the training loss aligns to the DFT labels through the graph automorphism group). LayerNorm only, no BatchNorm, no virtual token.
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

from spectral import modal_lift, spectral_kplus  # noqa: E402
from spectral import LIFT as spectral_lift_cfg  # noqa: E402

PARAM_TARGET = 1_419_417  # encoder + heads (everything except the refiner)
ATOM_DIMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)  # chirality CW/CCW merged: 174 -> 173 rows
BOND_DIMS = (5, 6, 2)
CHIRALITY_MAP = (0, 1, 1, 2, 3)
SPD_BUCKETS = (1, 2, 3, 4, 5)
M1_REFERENCE_A = {"1": 0.0354, "2": 0.0315, "3": 0.1310, "4": 0.2059, "5": 0.4808, "all": 0.2210}
DEFAULT = dict(atom=128, bond=96, blocks=6, hidden_atom=224, hidden_bond=224, pivot=16, gram_rank=16, steps=8, refine_hidden=32, refine_rbf=24, refine_cap=2.0)
ENCODER_KEYS = ('atom', 'bond', 'blocks', 'hidden_atom', 'hidden_bond', 'pivot', 'gram_rank')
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


class _Step(nn.Module):
    """One E(3)-equivariant radial + pair-gated coordinate update (Gate 2A step, hidden 32)."""

    def __init__(self, hid, rbf, cap=0.0):
        super().__init__()
        self.cap = cap
        self.node = nn.Linear(hid, hid)
        self.rbf = nn.Linear(rbf, hid)
        self.gap = nn.Linear(1, hid, bias=False)
        self.gate = nn.Linear(hid, 2)
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([1.0, 0.0]))

    def forward(self, hi, pe, d, d_plus, unit, pm, mu):
        h = self.node(hi)
        rbf = torch.exp(-0.5 * ((d[..., None] - mu) / 0.35).square())
        m = F.silu(h[:, :, None] + h[:, None, :] + pe + self.rbf(rbf) + self.gap((d_plus - d)[..., None]))
        g = self.gate(m)
        radial = g[..., 0] * (d_plus - d) + g[..., 1]
        if self.cap > 0:  # Round 2: smooth bound |radial| < cap (Angstrom) per pair and step; identity slope at 0, so no new parameters
            radial = self.cap * torch.tanh(radial / self.cap)
        radial = radial * pm
        return (radial[..., None] * unit).sum(2)


class Refiner(nn.Module):
    """`steps` unrolled equivariant steps from X0 toward the equivariant target distances d_+ (state dtype float32 or float64)."""

    def __init__(self, atom, pair, hid, rbf, steps, cap=0.0):
        super().__init__()
        self.node_proj, self.pair_proj = nn.Linear(atom, hid), nn.Linear(pair, hid)
        self.steps = nn.ModuleList(_Step(hid, rbf, cap) for _ in range(steps))
        self.register_buffer("mu", torch.linspace(0.0, 8.0, rbf), persistent=False)

    def forward(self, h, p, d_plus, x, mask):
        if not len(self.steps):
            return x
        hi, pe = self.node_proj(h), self.pair_proj(p)
        width = mask.shape[1]
        pm = (mask[:, :, None] & mask[:, None, :] & ~torch.eye(width, dtype=torch.bool, device=mask.device)).to(x.dtype)
        count = mask.sum(1).clamp_min(1).to(x.dtype)[:, None, None]
        for step in self.steps:
            diff = x[:, :, None] - x[:, None, :]
            d = (diff.square().sum(-1) + 1e-8).sqrt()
            x = x + step(hi, pe, d, d_plus, diff / d[..., None], pm, self.mu.to(x.dtype)) / count
        return x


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
        self.refiner = Refiner(A, 32, c["refine_hidden"], c["refine_rbf"], c["steps"], c["refine_cap"])
        if all(c[k] == DEFAULT[k] for k in ENCODER_KEYS) and parameter_count(self) - parameter_count(self.refiner) != PARAM_TARGET:
            raise AssertionError(f"encoder parameter count {parameter_count(self) - parameter_count(self.refiner)} != {PARAM_TARGET}")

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

    def forward(self, batch, route="auto"):
        layout = batch.execution_layout
        topo, mask = layout["topo"], layout["mask"]
        size, width = mask.shape
        dt = self.atom_stem.weight.dtype
        graph_e, ls, ld = layout["edges"]
        cfg_lift = spectral_lift_cfg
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
        K, lam, U = spectral_kplus(A, route, mask.sum(1))
        diag = K.diagonal(dim1=1, dim2=2)
        d2 = (diag[:, :, None] + diag[:, None, :] - 2 * K) * pm
        off = 1.0 - torch.eye(width, dtype=dt, device=h.device)[None]
        d_plus = (d2.clamp_min(0.0) + 1e-8).sqrt() * off * pm  # strictly equivariant target distances of K_+
        x0 = modal_lift(lam, U, topo["lift"], cfg_lift) * mask_f[..., None]
        x = self.refiner(dense_h, pair, d_plus, x0, mask) * mask_f[..., None]
        return dict(A=A, K=K, d2=d2, d_plus=d_plus, lam=lam, U=U, x0=x0, x=x, mask=mask)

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
