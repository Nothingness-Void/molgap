"""16-step symmetric RRWP pair injection and Pre-LN SwiGLU PairTransition."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .gptrans_bond_pair_norm import construct_family_model
from .model_substrate import ModelSubstrate

RRWP_STEPS = 16
NUM_BLOCKS = 12


class RRWPPairFFNBlock(nn.Module):
    """Wrap a GPTrans-T block with optional entry RRWP injection and exit SwiGLU pair FFN."""

    def __init__(self, base: nn.Module, *, inject_rrwp: bool, pair_channels: int = 32, hidden_channels: int = 64) -> None:
        super().__init__()
        self.base = base
        self.inject_rrwp = inject_rrwp
        if inject_rrwp:
            self.rrwp_mlp = nn.Sequential(
                nn.Linear(RRWP_STEPS, pair_channels),
                nn.GELU(),
                nn.Linear(pair_channels, pair_channels),
            )
            nn.init.zeros_(self.rrwp_mlp[2].weight)
            nn.init.zeros_(self.rrwp_mlp[2].bias)
        self.pair_norm = nn.LayerNorm(pair_channels)
        self.swiglu_in = nn.Linear(pair_channels, 2 * hidden_channels)
        self.dropout = nn.Dropout(0.1)
        self.swiglu_out = nn.Linear(hidden_channels, pair_channels)
        nn.init.zeros_(self.swiglu_out.weight)
        nn.init.zeros_(self.swiglu_out.bias)

    def _compute_rrwp_delta(self, node: torch.Tensor, padding: torch.Tensor, edges) -> torch.Tensor | None:
        n_real = node.shape[1] - 1
        if n_real <= 0:
            return None
        graph, u, v = edges
        real_valid = ~padding[:, 0, 0, 1:]
        real_pair_mask = (real_valid.unsqueeze(1) & real_valid.unsqueeze(2)).unsqueeze(-1)
        adj = node.new_zeros((node.shape[0], n_real, n_real))
        if graph.numel() > 0:
            adj[graph, u - 1, v - 1] = 1.0
        trans = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
        steps = []
        walk = trans
        for step in range(RRWP_STEPS):
            if step > 0:
                walk = torch.bmm(walk, trans)
            steps.append(0.5 * (walk + walk.transpose(-1, -2)))
        rrwp = torch.stack(steps, dim=-1)
        rrwp_proj = self.rrwp_mlp(rrwp).masked_fill(~real_pair_mask, 0.0).permute(0, 3, 1, 2)
        return F.pad(rrwp_proj, (1, 0, 1, 0))

    def forward(self, node, pair, padding, edges, *, flat_target=None):
        if self.inject_rrwp:
            rrwp_delta = self._compute_rrwp_delta(node, padding, edges)
            if rrwp_delta is not None:
                pair = pair + rrwp_delta

        node, pair = self.base(node, pair, padding, edges, flat_target=flat_target)

        valid_1d = ~padding[:, 0, 0, :]
        pair_valid = (valid_1d.unsqueeze(1) & valid_1d.unsqueeze(2)).unsqueeze(-1)
        p = pair.permute(0, 2, 3, 1)
        h = self.pair_norm(p)
        u_gate, v_val = self.swiglu_in(h).chunk(2, dim=-1)
        delta = self.swiglu_out(self.dropout(F.silu(u_gate) * v_val))
        delta = delta.masked_fill(~pair_valid, 0.0).permute(0, 3, 1, 2)
        return node, pair + delta


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "gptrans_t")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for depth in range(1, NUM_BLOCKS + 1):
            path = f"blocks.{depth - 1}"
            owner.replace_submodule(
                f"rrwp_pairffn_{depth}",
                path,
                RRWPPairFFNBlock(model.get_submodule(path), inject_rrwp=(depth == 1)),
            )
    return model


def mount(recipe, model):
    return apply_addon(model)


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "rrwp_pairffn_ema999":
        raise ValueError("Unknown RRWP PairFFN mode")
    return FamilyModePolicy(
        construct=construct_family_model,
        mount=mount,
        objective_name="degree_bond_local_ema999",
    )
