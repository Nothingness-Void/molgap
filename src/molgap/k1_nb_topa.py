"""O(|E|) non-backtracking directed bond flow and 8x8 zero-diag Top-A routing."""
import torch
from torch import nn
import torch.nn.functional as F

from .model_substrate import ModelSubstrate


def _init_linear(module: nn.Linear, std: float = 0.02) -> None:
    nn.init.normal_(module.weight, std=std)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class NBEdgeUpdate(nn.Module):
    """Wrap an existing K1 edge_update with O(|E|) non-backtracking directed flow."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.nb_norm = nn.LayerNorm(64)
        self.nb_in_proj = nn.Linear(64, 64, bias=False)
        self.nb_out_proj = nn.Linear(64, 64, bias=False)
        self.post_norm = nn.LayerNorm(64)
        _init_linear(self.nb_in_proj, 0.02)
        _init_linear(self.nb_out_proj, 0.02)

    def forward(self, h, edge_index, edge_state):
        base_out = self.base(h, edge_index, edge_state)
        num_edges = edge_index.shape[1]
        if num_edges == 0:
            return self.post_norm(base_out)
        u, v = edge_index
        n_nodes = h.shape[0]
        fwd_key = u * n_nodes + v
        rev_key = v * n_nodes + u
        sorted_keys, perm = torch.sort(fwd_key)
        pos = torch.searchsorted(sorted_keys, rev_key).clamp(max=num_edges - 1)
        has_rev = sorted_keys[pos] == rev_key
        rev_idx = perm[pos]
        tilde_e = self.nb_in_proj(self.nb_norm(edge_state))
        total_in = edge_state.new_zeros((n_nodes, 64))
        total_in.index_add_(0, v, tilde_e)
        deg_in = edge_state.new_zeros(n_nodes)
        deg_in.index_add_(0, v, torch.ones_like(v, dtype=edge_state.dtype))
        rev_e = torch.where(has_rev.unsqueeze(-1), tilde_e[rev_idx], 0.0)
        inv_sqrt_deg = (deg_in[u] - has_rev.to(edge_state.dtype)).clamp_min(1.0).rsqrt().unsqueeze(-1)
        nb_msg = (total_in[u] - rev_e) * inv_sqrt_deg
        return self.post_norm(base_out + self.nb_out_proj(F.silu(nb_msg)))


class TopALocalBlock(nn.Module):
    """Wrap a K1 LocalGPSBlock with lightweight 8x8 zero-diag cross-head transport."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.dropout = float(base.dropout)
        self.conv = base.conv
        self.mlp = base.mlp
        self.norm1 = base.norm1
        self.norm3 = base.norm3
        self.norm_with_batch = bool(base.norm_with_batch)
        self.val_norm = nn.LayerNorm(192)
        self.val_proj = nn.Linear(192, 192, bias=False)
        self.edge_norm = nn.LayerNorm(64)
        self.omega_weight = nn.Parameter(torch.empty(56, 64))
        self.omega_bias = nn.Parameter(torch.zeros(56))
        self.edge_gate = nn.Linear(64, 192)
        self.out_proj = nn.Linear(192, 192, bias=False)
        _init_linear(self.val_proj, 0.02)
        _init_linear(self.edge_gate, 0.02)
        _init_linear(self.out_proj, 0.02)
        nn.init.normal_(self.omega_weight, std=0.02)
        rows, cols = zip(*((i, j) for i in range(8) for j in range(8) if i != j))
        self.register_buffer("off_row", torch.tensor(rows, dtype=torch.long), persistent=False)
        self.register_buffer("off_col", torch.tensor(cols, dtype=torch.long), persistent=False)

    def _normalize(self, normalizer, value, batch):
        if self.norm_with_batch:
            return normalizer(value, batch=batch)
        return normalizer(value)

    def forward(self, x, edge_index, batch, *, edge_attr):
        num_edges = edge_index.shape[1]
        if num_edges == 0:
            topa_local = torch.zeros_like(x)
        else:
            u, v = edge_index
            v_u = self.val_proj(self.val_norm(x))[u].view(num_edges, 8, 24)
            off_diag = 0.25 * torch.tanh(
                F.linear(self.edge_norm(edge_attr), self.omega_weight, self.omega_bias)
            )
            omega = edge_attr.new_zeros((num_edges, 8, 8))
            omega[:, self.off_row, self.off_col] = off_diag
            routed = torch.bmm(omega, v_u).reshape(num_edges, 192) * torch.sigmoid(self.edge_gate(edge_attr))
            agg = x.new_zeros((x.shape[0], 192))
            agg.index_add_(0, v, routed)
            deg_v = x.new_zeros(x.shape[0])
            deg_v.index_add_(0, v, torch.ones_like(v, dtype=x.dtype))
            topa_local = self.out_proj(agg * deg_v.clamp_min(1.0).rsqrt().unsqueeze(-1))
        local = F.dropout(
            self.conv(x, edge_index, edge_attr=edge_attr) + topa_local,
            p=self.dropout,
            training=self.training,
        )
        output = self._normalize(self.norm1, local + x, batch)
        output = output + self.mlp(output)
        return self._normalize(self.norm3, output, batch)


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None)
    if owner is None:
        owner = ModelSubstrate(model, "neural_atom_k1")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for idx in range(len(model.edge_updates)):
            owner.replace_submodule(f"nb_edge_{idx}", f"edge_updates.{idx}", NBEdgeUpdate(model.edge_updates[idx]))
        for idx in range(len(model.local_blocks)):
            owner.replace_submodule(f"topa_local_{idx}", f"local_blocks.{idx}", TopALocalBlock(model.local_blocks[idx]))
    return model
