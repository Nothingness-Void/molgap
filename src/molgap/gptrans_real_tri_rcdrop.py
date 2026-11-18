"""Real-atom asymmetric low-rank triangle pair update with structured row/col dropout."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .gptrans_bond_pair_norm import construct_family_model
from .model_substrate import ModelSubstrate

LAYERS = (2, 4, 6, 8, 10)
ROW_LAYERS = frozenset((2, 6, 10))


class RealAtomTriangleRCDropUpdate(nn.Module):
    """Apply real-atom triangle updates with post-gate row- or column-shared dropout."""

    def __init__(
        self,
        pair_channels: int = 32,
        rank: int = 16,
        drop_mode: str = "row",
        drop_prob: float = 0.20,
    ) -> None:
        super().__init__()
        if drop_mode not in {"row", "col"}:
            raise ValueError(f"Unsupported drop_mode: {drop_mode}")
        self.pair_channels = pair_channels
        self.rank = rank
        self.drop_mode = drop_mode
        self.drop_prob = drop_prob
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
        if self.training and self.drop_prob > 0.0:
            keep = 1.0 - self.drop_prob
            bsz, n_real, _, ch = delta_real.shape
            shape = (bsz, n_real, 1, ch) if self.drop_mode == "row" else (bsz, 1, n_real, ch)
            mask = delta_real.new_empty(shape).bernoulli_(keep) / keep
            delta_real = (delta_real * mask).masked_fill(~pair_mask, 0.0)
        delta_full = F.pad(delta_real.permute(0, 3, 1, 2), (1, 0, 1, 0))
        return pair + delta_full


class RealTriRCDropBondLocalBlock(nn.Module):
    """Wrap a GPTrans-T block with structured-dropout real-atom triangle pair updates."""

    def __init__(self, base: nn.Module, *, drop_mode: str, drop_prob: float = 0.20) -> None:
        super().__init__()
        self.base = base
        self.tri_pair = RealAtomTriangleRCDropUpdate(drop_mode=drop_mode, drop_prob=drop_prob)

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        node, pair = self.base(node, pair, padding, edges, flat_target=flat_target)
        pair = self.tri_pair(pair, padding)
        return node, pair


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "gptrans_t")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for depth in LAYERS:
            path = f"blocks.{depth - 1}"
            drop_mode = "row" if depth in ROW_LAYERS else "col"
            owner.replace_submodule(
                f"real_tri_rcdrop_{depth}",
                path,
                RealTriRCDropBondLocalBlock(model.get_submodule(path), drop_mode=drop_mode, drop_prob=0.20),
            )
    return model


def mount(recipe, model):
    return apply_addon(model)


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "real_tri_rcdrop_ema999":
        raise ValueError("Unknown real-atom triangle rcdrop mode")
    return FamilyModePolicy(
        construct=construct_family_model,
        mount=mount,
        objective_name="degree_bond_local_ema999",
    )
