"""Permutation-invariant undirected bond-token mixer with QK-Norm and gated output."""
from __future__ import annotations

import torch
from torch import nn

from .gptrans_bond_pair_norm import construct_family_model
from .model_substrate import ModelSubstrate

LAYERS = (3, 6, 9, 12)


class TokenGTBondMixer(nn.Module):
    """Add explicit bond tokens and stabilized global attention over graph/atom/bond."""

    def __init__(
        self,
        node_channels: int = 256,
        pair_channels: int = 32,
        tok_channels: int = 128,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = tok_channels // num_heads
        self.scale = self.head_dim**-0.5
        self.node_norm = nn.LayerNorm(node_channels)
        self.pair_norm = nn.LayerNorm(pair_channels)
        self.node_proj = nn.Linear(node_channels, tok_channels)
        self.bond_proj = nn.Sequential(
            nn.Linear(2 * node_channels + pair_channels, tok_channels),
            nn.GELU(),
            nn.Linear(tok_channels, tok_channels),
        )
        self.type_emb = nn.Embedding(3, tok_channels)
        self.incidence_bias = nn.Embedding(5, num_heads)
        self.pair_bias = nn.Linear(pair_channels, num_heads)
        self.qkv = nn.Linear(tok_channels, 3 * tok_channels)
        self.q_gain = nn.Parameter(torch.ones(num_heads, 1, self.head_dim))
        self.k_gain = nn.Parameter(torch.ones(num_heads, 1, self.head_dim))
        self.gate = nn.Linear(tok_channels, tok_channels)
        self.output = nn.Linear(tok_channels, node_channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, node, pair, padding, edges):
        bsz, n_plus_1, _ = node.shape
        node_valid = ~padding[:, 0, 0, :]
        normed_node = self.node_norm(node)
        normed_pair = self.pair_norm(pair.permute(0, 2, 3, 1))

        graph, source, target = edges
        undir = source < target
        g_b, u_b, v_b = graph[undir], source[undir], target[undir]
        bond_counts = torch.bincount(g_b, minlength=bsz)
        m_max = max(int(bond_counts.max().item()), 1)
        bond_valid = torch.arange(m_max, device=node.device).unsqueeze(0) < bond_counts.unsqueeze(1)
        bond_tok = node.new_zeros((bsz, m_max, self.qkv.in_features))
        bond_u = torch.zeros((bsz, m_max), dtype=torch.long, device=node.device)
        bond_v = torch.zeros((bsz, m_max), dtype=torch.long, device=node.device)
        if g_b.numel() > 0:
            offsets = bond_counts.cumsum(0) - bond_counts
            b_idx = torch.arange(g_b.numel(), device=node.device) - offsets[g_b]
            h_u, h_v = normed_node[g_b, u_b], normed_node[g_b, v_b]
            p_uv = 0.5 * (normed_pair[g_b, u_b, v_b] + normed_pair[g_b, v_b, u_b])
            bond_feat = torch.cat((h_u + h_v, (h_u - h_v).abs(), p_uv), dim=-1)
            bond_tok[g_b, b_idx] = self.bond_proj(bond_feat)
            bond_u[g_b, b_idx] = u_b
            bond_v[g_b, b_idx] = v_b

        node_ids = torch.zeros((bsz, n_plus_1), dtype=torch.long, device=node.device)
        node_ids[:, 1:] = 1
        node_tok = self.node_proj(normed_node) + self.type_emb(node_ids)
        bond_tok = bond_tok + self.type_emb(torch.full((bsz, m_max), 2, dtype=torch.long, device=node.device))
        tok_valid = torch.cat((node_valid, bond_valid), dim=1)
        tokens = torch.cat((node_tok, bond_tok), dim=1).masked_fill(~tok_valid.unsqueeze(-1), 0.0)
        seq_len = n_plus_1 + m_max

        inc = torch.zeros((bsz, seq_len, seq_len), dtype=torch.long, device=node.device)
        inc[:, 0, :] = 4
        inc[:, :, 0] = 4
        a_idx = torch.arange(n_plus_1, device=node.device).view(1, n_plus_1, 1)
        is_inc = (a_idx > 0) & bond_valid.unsqueeze(1) & ((a_idx == bond_u.unsqueeze(1)) | (a_idx == bond_v.unsqueeze(1)))
        inc[:, :n_plus_1, n_plus_1:] = torch.where(is_inc, 2, inc[:, :n_plus_1, n_plus_1:])
        inc[:, n_plus_1:, :n_plus_1] = torch.where(is_inc.transpose(1, 2), 2, inc[:, n_plus_1:, :n_plus_1])
        b_share = bond_valid.unsqueeze(2) & bond_valid.unsqueeze(1) & (
            (bond_u.unsqueeze(2) == bond_u.unsqueeze(1))
            | (bond_u.unsqueeze(2) == bond_v.unsqueeze(1))
            | (bond_v.unsqueeze(2) == bond_u.unsqueeze(1))
            | (bond_v.unsqueeze(2) == bond_v.unsqueeze(1))
        )
        inc[:, n_plus_1:, n_plus_1:] = torch.where(b_share, 3, 0)
        diag = torch.arange(seq_len, device=node.device)
        inc[:, diag, diag] = 1
        bias = self.incidence_bias(inc).permute(0, 3, 1, 2)
        bias[:, :, :n_plus_1, :n_plus_1] = bias[:, :, :n_plus_1, :n_plus_1] + self.pair_bias(normed_pair).permute(0, 3, 1, 2)

        qkv = self.qkv(tokens).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + 1e-6) * self.q_gain
        k = k * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + 1e-6) * self.k_gain
        logits = (q @ k.transpose(-2, -1)) * self.scale + bias
        logits = logits.masked_fill(~tok_valid[:, None, None, :], torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(bsz, seq_len, -1)
        out = out * torch.sigmoid(self.gate(tokens))
        return self.output(out[:, :n_plus_1]).masked_fill(~node_valid.unsqueeze(-1), 0.0)


class TokenGTBondLocalBlock(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.tokengt = TokenGTBondMixer()

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        tok_delta = self.tokengt(node, pair, padding, edges)
        node, pair = self.base(node, pair, padding, edges, flat_target=flat_target)
        return node + tok_delta, pair


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "gptrans_t")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for depth in LAYERS:
            path = f"blocks.{depth - 1}"
            owner.replace_submodule(f"tokengt_bond_{depth}", path, TokenGTBondLocalBlock(model.get_submodule(path)))
    return model


def mount(recipe, model):
    return apply_addon(model)


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "tokengt_bond_token_ema999":
        raise ValueError("Unknown TokenGT bond mode")
    return FamilyModePolicy(
        construct=construct_family_model,
        mount=mount,
        objective_name="degree_bond_local_ema999",
    )
