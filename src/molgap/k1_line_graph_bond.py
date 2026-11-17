"""Line-graph bond global multi-head self-attention and bond-aware readout for K1."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_substrate import ModelSubstrate


class _Ctx:
    """Ephemeral per-forward non-tensor buffer shared across wrapped K1 submodules."""

    def __init__(self):
        self.clear()

    def reset(self, batch, x):
        self.clear()
        if batch is None:
            batch = x.new_zeros(x.shape[0], dtype=torch.long)
        if batch.shape[0] != x.shape[0]:
            raise ValueError("batch length must match node count")
        self.batch = batch
        self.num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0

    def clear(self):
        self.batch = None
        self.num_graphs = 0
        self.lg = None
        self.bond_pool = None


class _LocalBlock0Wrapper(nn.Module):
    """Wrap local_blocks[0] to capture batch/num_graphs and reset _Ctx each forward."""

    def __init__(self, base, ctx: _Ctx):
        super().__init__()
        self.dropout = float(base.dropout)
        self.conv = base.conv
        self.mlp = base.mlp
        self.norm1 = base.norm1
        self.norm3 = base.norm3
        self.norm_with_batch = bool(base.norm_with_batch)
        self._ctx = ctx

    def _normalize(self, normalizer, value, batch):
        return normalizer(value, batch=batch) if self.norm_with_batch else normalizer(value)

    def forward(self, x, edge_index, batch, *, edge_attr):
        self._ctx.reset(batch, x)
        local = F.dropout(self.conv(x, edge_index, edge_attr=edge_attr), p=self.dropout, training=self.training)
        output = self._normalize(self.norm1, local + x, batch)
        return self._normalize(self.norm3, output + self.mlp(output), batch)


def _build_line_graph_topology(edge_index, num_nodes: int, batch, num_graphs: int):
    dev = edge_index.device
    lo, hi = torch.minimum(edge_index[0], edge_index[1]), torch.maximum(edge_index[0], edge_index[1])
    unique_keys, inv = torch.unique(lo * num_nodes + hi, sorted=True, return_inverse=True)
    lo_b = torch.div(unique_keys, num_nodes, rounding_mode="floor")
    hi_b = unique_keys % num_nodes
    bond_batch = batch[lo_b]

    order = torch.argsort(bond_batch, stable=True)
    sorted_bb = bond_batch[order]
    counts = torch.bincount(sorted_bb, minlength=num_graphs)
    e_max = int(counts.max().item())
    offsets = counts.cumsum(0) - counts
    pos = torch.arange(unique_keys.shape[0], device=dev) - offsets[sorted_bb]
    b_idx = torch.empty_like(pos)
    b_idx[order] = pos

    valid_bond = torch.zeros((num_graphs, e_max), dtype=torch.bool, device=dev)
    valid_bond[bond_batch, b_idx] = True
    lo_pad = torch.full((num_graphs, e_max), -1, dtype=torch.long, device=dev)
    hi_pad = torch.full((num_graphs, e_max), -1, dtype=torch.long, device=dev)
    lo_pad[bond_batch, b_idx] = lo_b
    hi_pad[bond_batch, b_idx] = hi_b

    pair_valid = valid_bond.unsqueeze(2) & valid_bond.unsqueeze(1)
    adj = ((lo_pad.unsqueeze(2) == lo_pad.unsqueeze(1)) | (lo_pad.unsqueeze(2) == hi_pad.unsqueeze(1))
           | (hi_pad.unsqueeze(2) == lo_pad.unsqueeze(1)) | (hi_pad.unsqueeze(2) == hi_pad.unsqueeze(1))) & pair_valid

    reach = torch.eye(e_max, dtype=torch.bool, device=dev).unsqueeze(0) & pair_valid
    dist_lg = torch.full((num_graphs, e_max, e_max), 7, dtype=torch.long, device=dev)
    dist_lg[reach] = 0
    adj_f = adj.float()
    for step in range(1, 6):
        reach = (reach.float() @ adj_f) > 0
        dist_lg[reach & (dist_lg == 7)] = step
    conn = reach.float()
    for _ in range(3):
        conn = ((conn @ conn) > 0).float()
    dist_lg[(conn > 0) & (dist_lg == 7)] = 6
    return inv, bond_batch, b_idx, e_max, valid_bond, dist_lg


class _LineGraphEdgeUpdate(nn.Module):
    """Wrap edge_updates[idx] with undirected line-graph attention and FFN."""

    def __init__(self, base, ctx: _Ctx, is_last: bool = False):
        super().__init__()
        self.base = base
        self._ctx = ctx
        self.is_last = is_last
        self.norm1 = nn.LayerNorm(64)
        self.qkv_proj = nn.Linear(64, 384)
        self.dist_bias = nn.Embedding(8, 4)
        self.gate_proj = nn.Linear(64, 4)
        self.out_proj = nn.Linear(128, 64, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        self.norm2 = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 192), nn.SiLU(), nn.Linear(192, 64))
        nn.init.normal_(self.ffn[-1].weight, std=0.02)
        nn.init.zeros_(self.ffn[-1].bias)
        self.res_norm = nn.LayerNorm(64)

    def forward(self, h, edge_index, edge_state):
        edge_state = self.base(h, edge_index, edge_state)
        num_edges, channels = edge_state.shape
        num_graphs = self._ctx.num_graphs
        if num_edges == 0:
            if self.is_last:
                self._ctx.bond_pool = edge_state.new_zeros((num_graphs, channels))
            return edge_state

        if self._ctx.lg is None:
            self._ctx.lg = _build_line_graph_topology(edge_index, h.shape[0], self._ctx.batch, num_graphs)
        inv, bond_batch, b_idx, e_max, valid_bond, dist_lg = self._ctx.lg

        num_bonds = bond_batch.shape[0]
        bond_sym = edge_state.new_zeros((num_bonds, channels))
        bond_sym.index_add_(0, inv, edge_state)
        deg = edge_state.new_zeros((num_bonds, 1))
        deg.index_add_(0, inv, edge_state.new_ones((num_edges, 1)))
        bond_sym = bond_sym / deg.clamp_min(1.0)

        x_b = bond_sym.new_zeros((num_graphs, e_max, channels))
        x_b[bond_batch, b_idx] = bond_sym

        h_b = self.norm1(x_b)
        qkv = self.qkv_proj(h_b).view(num_graphs, e_max, 3, 4, 32).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        attn = (q @ k.transpose(-2, -1)) * (32 ** -0.5) + self.dist_bias(dist_lg).permute(0, 3, 1, 2)

        key_valid = valid_bond.unsqueeze(1).unsqueeze(2).clone()
        key_valid[:, :, :, 0] = key_valid[:, :, :, 0] | (~valid_bond.any(dim=-1, keepdim=True).unsqueeze(1))
        probs = torch.softmax(attn.masked_fill(~key_valid, float("-inf")), dim=-1)
        probs = probs * valid_bond.unsqueeze(1).unsqueeze(-1).float()

        gate = torch.sigmoid(self.gate_proj(h_b)).transpose(1, 2).unsqueeze(-1)
        out = ((probs @ v) * gate).transpose(1, 2).contiguous().view(num_graphs, e_max, 128)
        x_b = x_b + self.out_proj(out)
        x_b = (x_b + self.ffn(self.norm2(x_b))) * valid_bond.unsqueeze(-1).float()

        edge_state = self.res_norm(edge_state + (x_b[bond_batch, b_idx] - bond_sym)[inv])
        if self.is_last:
            self._ctx.bond_pool = x_b.sum(dim=1) / valid_bond.sum(dim=1, keepdim=True).clamp_min(1).float()
        return edge_state


class _BondAwareHead(nn.Module):
    """Fuse pooled undirected bond state into atom representation before base head."""

    def __init__(self, base, ctx: _Ctx):
        super().__init__()
        self.base = base
        self._ctx = ctx
        self.bond_readout = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 192), nn.SiLU(), nn.Linear(192, 192))
        nn.init.normal_(self.bond_readout[-1].weight, std=0.02)
        nn.init.zeros_(self.bond_readout[-1].bias)

    def forward(self, atom_repr):
        try:
            bond_pool = self._ctx.bond_pool
            if bond_pool is None:
                bond_pool = atom_repr.new_zeros((atom_repr.shape[0], 64))
            elif bond_pool.shape[0] != atom_repr.shape[0]:
                bond_pool = bond_pool[: atom_repr.shape[0]]
            return self.base(atom_repr + self.bond_readout(bond_pool))
        finally:
            self._ctx.clear()


def apply_addon(model, config=None):
    """Attach line-graph bond attention at edge_updates.{2,5,8} and bond-aware head."""
    del config
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "neural_atom_k1")
    ctx = _Ctx()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        block0 = _LocalBlock0Wrapper(model.local_blocks[0], ctx)
        edge2 = _LineGraphEdgeUpdate(model.edge_updates[2], ctx, is_last=False)
        edge5 = _LineGraphEdgeUpdate(model.edge_updates[5], ctx, is_last=False)
        edge8 = _LineGraphEdgeUpdate(model.edge_updates[8], ctx, is_last=True)
        head = _BondAwareHead(model.head, ctx)
    owner.replace_submodule("line_graph_ctx", "local_blocks.0", block0)
    owner.replace_submodule("line_graph_edge_2", "edge_updates.2", edge2)
    owner.replace_submodule("line_graph_edge_5", "edge_updates.5", edge5)
    owner.replace_submodule("line_graph_edge_8", "edge_updates.8", edge8)
    owner.replace_submodule("line_graph_head", "head", head)
    return model
