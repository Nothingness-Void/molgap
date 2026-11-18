"""Real-atom triangle multiplicative pair update + L12 virtual-query pair pooling readout for GPTrans-T."""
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


class RealTriBondLocalBlock(nn.Module):
    """Wrap a GPTrans-T block with real-atom triangle multiplicative pair updates."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.tri_pair = RealAtomTriangleMultiplicativeUpdate()

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        node, pair = self.base(node, pair, padding, edges, flat_target=flat_target)
        pair = self.tri_pair(pair, padding)
        return node, pair


class VirtualPairReadoutBlock(nn.Module):
    """Wrap block 12 with virtual-query attention pooling over real-atom pair states into pair[:,:,0,0]."""

    def __init__(self, base_block12: nn.Module) -> None:
        super().__init__()
        self.block12 = base_block12
        self.node_norm = nn.LayerNorm(256)
        self.q_proj = nn.Linear(256, 32)
        self.pair_norm = nn.LayerNorm(32)
        self.vread_out = nn.Linear(32, 32)
        nn.init.zeros_(self.vread_out.weight)
        nn.init.zeros_(self.vread_out.bias)

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        node, pair = self.block12(node, pair, padding, edges, flat_target=flat_target)
        if pair.shape[2] <= 1:
            return node, pair
        bsz, ch, L, _ = pair.shape
        n_real = L - 1
        real_valid = ~padding[:, 0, 0, 1:]
        valid_pairs = (real_valid.unsqueeze(1) & real_valid.unsqueeze(2)).reshape(bsz, n_real * n_real)
        has_any = valid_pairs.any(dim=-1, keepdim=True)
        q = self.q_proj(self.node_norm(node[:, 0]))
        z = self.pair_norm(pair[:, :, 1:, 1:].permute(0, 2, 3, 1)).reshape(bsz, n_real * n_real, 32)
        logits = (z * q.unsqueeze(1)).sum(dim=-1) * (32.0 ** -0.5)
        safe_valid = torch.where(has_any, valid_pairs, torch.ones_like(valid_pairs))
        logits = logits.masked_fill(~safe_valid, float("-inf"))
        alpha = torch.softmax(logits, dim=-1) * has_any.to(logits.dtype)
        p_mol = torch.einsum("bm,bmc->bc", alpha, z)
        delta_v00 = self.vread_out(p_mol)
        pair = pair + F.pad(delta_v00.view(bsz, ch, 1, 1), (0, n_real, 0, n_real))
        return node, pair


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "gptrans_t")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for depth in LAYERS:
            path = f"blocks.{depth - 1}"
            owner.replace_submodule(f"real_tri_pair_{depth}", path, RealTriBondLocalBlock(model.get_submodule(path)))
        owner.replace_submodule("real_tri_vread_12", "blocks.11", VirtualPairReadoutBlock(model.get_submodule("blocks.11")))
    return model


def mount(recipe, model):
    return apply_addon(model)


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "real_tri_vread_ema999":
        raise ValueError("Unknown real-atom triangle virtual-pair readout mode")
    return FamilyModePolicy(
        construct=construct_family_model,
        mount=mount,
        objective_name="degree_bond_local_ema999",
    )
