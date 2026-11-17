"""16-step symmetric RRWP edge injection + 6-head global atom mixer for K1."""
from __future__ import annotations

import torch
from torch import nn

from .model_substrate import ModelSubstrate

_RW_STEPS = 16
_HIDDEN = 192
_HEADS = 6
_HEAD_DIM = _HIDDEN // _HEADS
_EDGE_DIM = 64


class _Ctx:
    """Ephemeral per-forward context; cleared at final mixer exit."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.p_sym = None
        self.edge_rrwp = None
        self.edge_index = None
        self.g_e = None
        self.u_loc = None
        self.v_loc = None
        self.flat_idx = None
        self.valid = None
        self.graphs = 0
        self.max_nodes = 0
        self.latest_edge_state = None


def _compute_rrwp(edge_index, batch, num_nodes: int, ctx: _Ctx) -> None:
    device = batch.device
    counts = torch.bincount(batch)
    graphs = counts.numel()
    max_nodes = int(counts.max().item()) if graphs > 0 else 0
    ptr = counts.cumsum(0) - counts
    local_idx = torch.arange(num_nodes, device=device, dtype=torch.long) - ptr[batch]
    flat_idx = local_idx + batch * max_nodes
    valid = torch.zeros(graphs * max_nodes, device=device, dtype=torch.bool)
    valid[flat_idx] = True
    valid = valid.view(graphs, max_nodes)

    adj = torch.zeros((graphs, max_nodes, max_nodes), device=device, dtype=torch.float32)
    num_edges = edge_index.shape[1]
    if num_edges > 0:
        src, dst = edge_index[0], edge_index[1]
        g_e = batch[src]
        u_loc = local_idx[src]
        v_loc = local_idx[dst]
        adj[g_e, u_loc, v_loc] = 1.0
    else:
        g_e = u_loc = v_loc = None

    deg = adj.sum(dim=-1, keepdim=True)
    trans = torch.where(deg > 0, adj / deg.clamp_min(1.0), torch.zeros_like(adj))
    eye = torch.eye(max_nodes, device=device, dtype=torch.float32).unsqueeze(0).expand(graphs, -1, -1)

    steps = [eye]
    cur = eye
    for _ in range(1, _RW_STEPS):
        cur = torch.matmul(trans, cur)
        steps.append(0.5 * (cur + cur.transpose(-2, -1)))
    p_sym = torch.stack(steps, dim=-1)

    ctx.p_sym = p_sym
    ctx.edge_rrwp = p_sym[g_e, u_loc, v_loc] if num_edges > 0 else None
    ctx.edge_index = edge_index
    ctx.g_e = g_e
    ctx.u_loc = u_loc
    ctx.v_loc = v_loc
    ctx.flat_idx = flat_idx
    ctx.valid = valid
    ctx.graphs = graphs
    ctx.max_nodes = max_nodes
    ctx.latest_edge_state = None


class _RRWPLocal0(nn.Module):
    def __init__(self, base: nn.Module, ctx: _Ctx) -> None:
        super().__init__()
        self.base = base
        self._ctx = ctx

    def forward(self, x, edge_index, batch, *, edge_attr):
        _compute_rrwp(edge_index, batch, x.shape[0], self._ctx)
        return self.base(x, edge_index, batch, edge_attr=edge_attr)


class _RRWPEdgeUpdate(nn.Module):
    def __init__(self, base: nn.Module, ctx: _Ctx) -> None:
        super().__init__()
        self.base = base
        self._ctx = ctx
        self.rrwp_edge_proj = nn.Linear(_RW_STEPS, _EDGE_DIM, bias=False)
        nn.init.normal_(self.rrwp_edge_proj.weight, std=0.02)
        self.rrwp_norm = nn.LayerNorm(_EDGE_DIM)

    def forward(self, h, edge_index, edge_state):
        out = self.base(h, edge_index, edge_state)
        if edge_index.shape[1] > 0 and self._ctx.edge_rrwp is not None:
            out = self.rrwp_norm(out + self.rrwp_edge_proj(self._ctx.edge_rrwp))
        self._ctx.latest_edge_state = out
        return out


class _RRWPGlobalMixer(nn.Module):
    def __init__(self, base: nn.Module, ctx: _Ctx, *, is_final: bool) -> None:
        super().__init__()
        self.base = base
        self._ctx = ctx
        self._is_final = is_final
        self.active_slots = 1
        self.attn_norm = nn.LayerNorm(_HIDDEN)
        self.q_proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.k_proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.v_proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        self.rrwp_bias_mlp = nn.Sequential(
            nn.Linear(_RW_STEPS, 32),
            nn.SiLU(),
            nn.Linear(32, _HEADS),
        )
        self.bond_bias_proj = nn.Linear(_EDGE_DIM, _HEADS)
        self.gate_proj = nn.Linear(_HIDDEN, _HEADS)
        self.out_proj = nn.Linear(_HIDDEN, _HIDDEN, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        self.dropout = nn.Dropout(0.05)

    def _global_attn(self, h_out, batch, layout):
        ctx = self._ctx
        graphs, max_nodes = ctx.graphs, ctx.max_nodes
        if layout is not None:
            dense, valid = layout.pack(h_out, batch)
        else:
            dense = h_out.new_zeros((graphs * max_nodes, _HIDDEN))
            dense[ctx.flat_idx] = h_out
            dense = dense.view(graphs, max_nodes, _HIDDEN)
            valid = ctx.valid

        x_norm = self.attn_norm(dense)
        q = self.q_proj(x_norm).view(graphs, max_nodes, _HEADS, _HEAD_DIM).transpose(1, 2)
        k = self.k_proj(x_norm).view(graphs, max_nodes, _HEADS, _HEAD_DIM).transpose(1, 2)
        v = self.v_proj(x_norm).view(graphs, max_nodes, _HEADS, _HEAD_DIM).transpose(1, 2)
        q = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + 1e-6)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (_HEAD_DIM ** -0.5)
        bias = self.rrwp_bias_mlp(ctx.p_sym)
        if ctx.latest_edge_state is not None and ctx.latest_edge_state.shape[0] > 0:
            edge_bias = self.bond_bias_proj(ctx.latest_edge_state)
            flat_uv = (ctx.g_e * max_nodes + ctx.u_loc) * max_nodes + ctx.v_loc
            flat_vu = (ctx.g_e * max_nodes + ctx.v_loc) * max_nodes + ctx.u_loc
            bias = (
                bias.reshape(-1, _HEADS)
                .index_add(0, flat_uv, edge_bias)
                .index_add(0, flat_vu, edge_bias)
                .view(graphs, max_nodes, max_nodes, _HEADS)
            )
        logits = logits + bias.permute(0, 3, 1, 2)
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))

        attn = torch.softmax(logits, dim=-1)
        ctx_vec = torch.matmul(attn, v).transpose(1, 2).reshape(graphs, max_nodes, _HEADS, _HEAD_DIM)
        gate = torch.sigmoid(self.gate_proj(x_norm)).unsqueeze(-1)
        dense_out = self.out_proj((ctx_vec * gate).reshape(graphs, max_nodes, _HIDDEN))
        packed = (
            layout.unpack(dense_out)
            if layout is not None
            else dense_out.reshape(graphs * max_nodes, _HIDDEN).index_select(0, ctx.flat_idx)
        )
        return h_out + self.dropout(packed)

    def forward(self, hidden, batch):
        try:
            layout = getattr(self, "_execution_dense_layout", None)
            if layout is not None:
                self.base._execution_dense_layout = layout
            try:
                h_out = self.base(hidden, batch)
            finally:
                if hasattr(self.base, "_execution_dense_layout"):
                    del self.base._execution_dense_layout
            if self._ctx.p_sym is None:
                return h_out
            return self._global_attn(h_out, batch, layout)
        finally:
            if self._is_final:
                self._ctx.clear()


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "neural_atom_k1")
    ctx = _Ctx()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        owner.replace_submodule("k1_rrwp_local_0", "local_blocks.0", _RRWPLocal0(model.local_blocks[0], ctx))
        for idx in range(1, 9):
            owner.replace_submodule(
                f"k1_rrwp_edge_{idx}",
                f"edge_updates.{idx}",
                _RRWPEdgeUpdate(model.edge_updates[idx], ctx),
            )
        for layer in ("3", "6", "9"):
            owner.replace_submodule(
                f"k1_rrwp_mixer_{layer}",
                f"neural_atom_mixers.{layer}",
                _RRWPGlobalMixer(model.neural_atom_mixers[layer], ctx, is_final=(layer == "9")),
            )
    return model
