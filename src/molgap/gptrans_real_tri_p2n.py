"""Real-atom triangle pair update + real-atom Pair->Node vector feedback for GPTrans-T."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .gptrans_bond_pair_norm import construct_family_model
from .model_substrate import ModelSubstrate

LAYERS = (2, 4, 6, 8, 10)


class RealAtomTriangleMultiplicativeUpdate(nn.Module):
    """Apply asymmetric outgoing/incoming triangle updates on real-atom pair states."""

    def __init__(self, pair_channels: int = 32, rank: int = 16) -> None:
        super().__init__()
        self.pair_channels = pair_channels
        self.rank = rank
        self.norm_in = nn.LayerNorm(pair_channels)
        self.in_proj = nn.Linear(pair_channels, 8 * rank)
        self.norm_mid = nn.LayerNorm(2 * rank)
        self.gate_proj = nn.Linear(pair_channels, pair_channels)
        self.out_proj = nn.Linear(2 * rank, pair_channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, pair: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        if pair.shape[2] <= 1:
            return pair
        real_valid = ~padding[:, 0, 0, 1:]
        pair_mask = (real_valid.unsqueeze(1) & real_valid.unsqueeze(2)).unsqueeze(-1)
        p_real = pair[:, :, 1:, 1:].permute(0, 2, 3, 1)
        z = self.norm_in(p_real).masked_fill(~pair_mask, 0.0)
        a_out, ga_out, b_out, gb_out, a_in, ga_in, b_in, gb_in = self.in_proj(z).chunk(8, dim=-1)
        l_out = (a_out * torch.sigmoid(ga_out)).masked_fill(~pair_mask, 0.0)
        r_out = (b_out * torch.sigmoid(gb_out)).masked_fill(~pair_mask, 0.0)
        l_in = (a_in * torch.sigmoid(ga_in)).masked_fill(~pair_mask, 0.0)
        r_in = (b_in * torch.sigmoid(gb_in)).masked_fill(~pair_mask, 0.0)
        inv_sqrt_n = real_valid.float().sum(dim=-1).clamp_min(1.0).rsqrt().view(-1, 1, 1, 1)
        tri_out = torch.einsum("bikc,bjkc->bijc", l_out, r_out) * inv_sqrt_n
        tri_in = torch.einsum("bkic,bkjc->bijc", l_in, r_in) * inv_sqrt_n
        h = self.norm_mid(torch.cat((tri_out, tri_in), dim=-1))
        gate = torch.sigmoid(self.gate_proj(z))
        delta_real = (self.out_proj(h) * gate).masked_fill(~pair_mask, 0.0)
        delta_full = F.pad(delta_real.permute(0, 3, 1, 2), (1, 0, 1, 0))
        return pair + delta_full


class RealTriP2NBondLocalBlock(nn.Module):
    """Wrap a GPTrans-T block with pre-GPA triangle update and real-atom pair->node feedback."""

    def __init__(self, base: nn.Module, *, node_channels: int = 256, pair_channels: int = 32) -> None:
        super().__init__()
        self.base = base
        self.tri_pair = RealAtomTriangleMultiplicativeUpdate(pair_channels=pair_channels)
        self.p2n_norm = nn.LayerNorm(pair_channels)
        self.p2n_attn = nn.Linear(pair_channels, pair_channels)
        self.p2n_out = nn.Linear(pair_channels, node_channels)
        nn.init.zeros_(self.p2n_out.weight)
        nn.init.zeros_(self.p2n_out.bias)

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        pair = self.tri_pair(pair, padding)
        if pair.shape[2] > 1:
            real_valid = ~padding[:, 0, 0, 1:]
            has_any = real_valid.any(dim=-1, keepdim=True)
            z = self.p2n_norm(pair[:, :, 1:, 1:].permute(0, 2, 3, 1))
            gate_logits = self.p2n_attn(z)
            safe_j = torch.where(
                has_any.unsqueeze(-1),
                real_valid.unsqueeze(1),
                torch.ones_like(real_valid).unsqueeze(1),
            ).unsqueeze(-1)
            weights = torch.softmax(gate_logits.masked_fill(~safe_j, float("-inf")), dim=2) * has_any.view(-1, 1, 1, 1).to(z.dtype)
            m = (weights * z).sum(dim=2) * real_valid.unsqueeze(-1).to(z.dtype)
            delta_nodes = self.base.core.drop_path(self.p2n_out(m)) * real_valid.unsqueeze(-1).to(node.dtype)
            node = torch.cat((node[:, :1], node[:, 1:] + delta_nodes), dim=1)
        return self.base(node, pair, padding, edges, flat_target=flat_target)


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "gptrans_t")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for depth in LAYERS:
            path = f"blocks.{depth - 1}"
            owner.replace_submodule(f"real_tri_p2n_{depth}", path, RealTriP2NBondLocalBlock(model.get_submodule(path)))
    return model


def mount(recipe, model):
    return apply_addon(model)


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "real_tri_p2n_ema999":
        raise ValueError("Unknown real-atom triangle P2N mode")
    return FamilyModePolicy(
        construct=construct_family_model,
        mount=mount,
        objective_name="degree_bond_local_ema999",
    )
