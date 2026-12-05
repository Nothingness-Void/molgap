"""DeMol-CIN with local distance hooks, optional through-space SDPA, and a denoising head."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from molgap.demol_cin import MAX_RING_SIZE, BatchContext, CellBlock, DeMolCIN, _scatter_add, _scatter_mean

RBF_COUNT = 32
CUTOFF = 8.5
HEADS = 4


def zero_projection(d_in, d_out):
    layer = nn.Linear(d_in, d_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def indexed_distances(batch, distance, ctx):
    layout = batch.execution_layout
    graph = batch.batch
    local = layout["flat_index"] - graph * layout["max_nodes"]
    bond = distance[graph[ctx.u], local[ctx.u], local[ctx.v]] if batch.bond_attr.numel() else distance.new_empty(0)
    angle = distance[graph[ctx.c], local[ctx.other_src], local[ctx.other_dst]] if ctx.has_lg else distance.new_empty(0)
    return bond, angle


class CellBlock3D(CellBlock):
    def __init__(self, d_a=144, d_b=112, d_r=112, d_v=144, *, use_through_space=True):
        super().__init__(d_a, d_b, d_r, d_v)
        self.bond_length = zero_projection(RBF_COUNT, d_b)
        self.angle_gate = zero_projection(RBF_COUNT, d_b)
        self.angle_message = zero_projection(RBF_COUNT, d_b)
        self.use_through_space = use_through_space
        if use_through_space:
            self.qkv = nn.Linear(d_a, 3 * d_a)
            self.spatial_bias = nn.Linear(RBF_COUNT, HEADS)
            self.spatial_out = zero_projection(d_a, d_a)

    def spatial(self, h_a, layout, rbf_dense, log_cutoff):
        keep, flat = layout["mask"], layout["flat_index"]
        bsz, width = keep.shape
        channels = h_a.shape[-1]
        dense = h_a.new_zeros((bsz * width, channels))
        dense[flat] = self.na(h_a)
        qkv = self.qkv(dense.view(bsz, width, channels))
        q, k, v = qkv.view(bsz, width, 3, HEADS, channels // HEADS).permute(2, 0, 3, 1, 4).unbind()
        bias = self.spatial_bias(rbf_dense).permute(0, 3, 1, 2) + log_cutoff[:, None]
        bias = bias.masked_fill(~keep[:, None, None, :], -torch.inf).contiguous()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.spatial_out(out.transpose(1, 2).reshape(bsz * width, channels))[flat]

    def forward(self, h_a, h_b, h_r, h_v, batch, bsz, ctx, rbf_bond, rbf_angle, rbf_dense, log_cutoff):
        h_b = h_b + self.bond_length(rbf_bond)
        na, nb, nr, nv = self.na(h_a), self.nb(h_b), self.nr(h_r), self.nv(h_v)
        n_a, n_b, n_r = na.shape[0], nb.shape[0], nr.shape[0]
        if n_b > 0:
            u, v = ctx.u, ctx.v
            na_u, na_v = na[u], na[v]
            pair_a = torch.cat((nb, na_u + na_v, (na_u - na_v).abs()), dim=-1)
            mb = self.b2a(pair_a)
            h_a = h_a + _scatter_add(mb, u, n_a) + _scatter_add(mb, v, n_a)
            h_b = h_b + self.a2b(pair_a)
        if ctx.has_lg:
            src, dst, c = ctx.src, ctx.dst, ctx.c
            other_src, other_dst = ctx.other_src, ctx.other_dst
            nb_src, nb_dst, na_c = nb[src], nb[dst], na[c]
            na_other_src = na[other_src]
            gate_input = torch.cat((nb_src, nb_dst, na_c, na[other_dst] - na_other_src), dim=-1)
            gate = torch.sigmoid(self.lg_gate[0](gate_input) + self.angle_gate(rbf_angle))
            msg = self.lg_msg(torch.cat((nb_src, na_other_src - na_c), dim=-1)) + self.angle_message(rbf_angle)
            h_b = h_b + self.lg_out(_scatter_add(gate * msg, dst, n_b))
        if self.use_through_space:
            spatial = self.spatial(h_a, batch.execution_layout, rbf_dense, log_cutoff)
            h_a = h_a + spatial
            # Keep the base pre-LN snapshot for ring/global, with the new spatial residual.
            na = na + spatial
        if n_r > 0:
            ra_a, ra_r, rb_b, rb_r = ctx.ra_a, ctx.ra_r, ctx.rb_b, ctx.rb_r
            ra_mean = _scatter_mean(na[ra_a], ra_r, n_r, ctx.cnt_ra_r)
            rb_mean = _scatter_mean(nb[rb_b], rb_r, n_r, ctx.cnt_rb_r)
            h_r = h_r + self.r_in(torch.cat((nr, ra_mean, rb_mean), dim=-1))
            nr2 = self.nr(h_r)
            h_a = h_a + _scatter_mean(self.r2a(nr2[ra_r]), ra_a, n_a, ctx.cnt_ra_a)
            h_b = h_b + _scatter_mean(self.r2b(nr2[rb_r]), rb_b, n_b, ctx.cnt_rb_b)
        va = _scatter_mean(na, batch.batch, bsz, ctx.cnt_atom_graph)
        vb = _scatter_mean(nb, batch.bond_batch, bsz, ctx.cnt_bond_graph)
        vr = _scatter_mean(nr, batch.ring_batch, bsz, ctx.cnt_ring_graph)
        h_v = h_v + self.v_upd(torch.cat((nv, va, vb, vr), dim=-1))
        nv2 = self.nv(h_v)
        h_a = h_a + self.v2a(nv2)[batch.batch]
        if n_b > 0:
            h_b = h_b + self.v2b(nv2)[batch.bond_batch]
        if n_r > 0:
            h_r = h_r + self.v2r(nv2)[batch.ring_batch]
        return h_a + self.ffn_a(h_a), h_b + self.ffn_b(h_b), h_r + self.ffn_r(h_r), h_v


class DeMol3D(DeMolCIN):
    def __init__(self, *, use_through_space: bool = True):
        super().__init__(drop_path=0.10)
        self.use_through_space = use_through_space
        d_a, d_b = self.atom_spse_proj.out_features, self.bond_spse_proj.out_features
        self.head = nn.Sequential(nn.LayerNorm(2 * d_a), nn.Linear(2 * d_a, 128), nn.GELU(), nn.Linear(128, 64))
        self.initial_bond_length = zero_projection(RBF_COUNT, d_b)
        # Both arms start with the same shared parameters for a given seed.
        for index, original in enumerate(self.blocks):
            block = CellBlock3D(use_through_space=use_through_space)
            block.load_state_dict(original.state_dict(), strict=False)
            self.blocks[index] = block
        self.register_buffer("centers", torch.linspace(0, CUTOFF, RBF_COUNT), persistent=False)

    def rbf(self, distance):
        return torch.exp(-0.5 * ((distance.clamp(0, CUTOFF)[..., None] - self.centers) / (CUTOFF / (RBF_COUNT - 1))).square())

    def logits(self, ha, g, i, j):
        hi, hj = ha[g, i], ha[g, j]
        return self.head(torch.cat((hi + hj, (hi - hj).abs()), dim=-1)).float()

    def forward(self, batch, D):
        layout = batch.execution_layout
        bsz, width = layout["mask"].shape
        h_a = self.atom_emb(batch.x.long()) + self.atom_spse_proj(batch.atom_spse)
        ctx = batch.cell_ctx
        d_bond, d_angle = indexed_distances(batch, D, ctx)
        rbf_bond, rbf_angle = self.rbf(d_bond), self.rbf(d_angle)
        if batch.bond_attr.numel():
            h_b = self.bond_emb(batch.bond_attr.long()) + self.bond_spse_proj(batch.bond_spse)
            h_b = h_b + self.initial_bond_length(rbf_bond)
        else:
            h_b = h_a.new_zeros((0, self.bond_spse_proj.out_features))
        h_r = self.ring_emb(batch.ring_size.long().clamp(0, MAX_RING_SIZE))
        h_v = self.virt_init.expand(bsz, -1)
        rbf_dense = log_cutoff = None
        if self.use_through_space:
            rbf_dense = self.rbf(D)
            log_cutoff = (0.5 * ((D.clamp(0, CUTOFF) * (math.pi / CUTOFF)).cos() + 1)).clamp_min(1e-6).log()
        for block in self.blocks:
            incoming = h_a, h_b, h_r, h_v
            outgoing = block(*incoming, batch, bsz, ctx, rbf_bond, rbf_angle, rbf_dense, log_cutoff)
            if self.training:
                keep = (torch.rand((bsz, 1), device=h_a.device) >= self.drop_path).to(h_a.dtype)
                scales = keep[batch.batch], keep[batch.bond_batch], keep[batch.ring_batch], keep
                outgoing = tuple(old + (new - old) * (scale / (1 - self.drop_path))
                                 for old, new, scale in zip(incoming, outgoing, scales))
            h_a, h_b, h_r, h_v = outgoing
        ha, hb, hr, hv = self.norm_a(h_a), self.norm_b(h_b), self.norm_r(h_r), self.norm_v(h_v)
        gap = self.readout(torch.cat((
            _scatter_mean(ha, batch.batch, bsz, ctx.cnt_atom_graph),
            _scatter_add(ha, batch.batch, bsz) * 0.1,
            _scatter_mean(hb, batch.bond_batch, bsz, ctx.cnt_bond_graph),
            _scatter_mean(hr, batch.ring_batch, bsz, ctx.cnt_ring_graph),
            hv,
        ), dim=-1)).squeeze(-1)
        dense_ha = ha.new_zeros((bsz * width, ha.shape[-1]))
        dense_ha[layout["flat_index"]] = ha
        return gap, dense_ha.view(bsz, width, -1)

