"""512-bin HL-Gauss distributional readout with CDF median decoding for GPTrans-T."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .gptrans_bond_pair_norm import construct_family_model
from .model_substrate import ModelSubstrate

NUM_BINS = 512
V_MIN = -4.6
V_MAX = 5.0
DELTA = (V_MAX - V_MIN) / NUM_BINS
SIGMA = 0.75 * DELTA


def decode_cdf_median(logits: torch.Tensor) -> torch.Tensor:
    """Decode the continuous 0.5-quantile (median) from bin logits via linear CDF interpolation."""
    probs = torch.softmax(logits.float(), dim=-1)
    cdf = probs.cumsum(dim=-1)
    idx = (cdf >= 0.5).int().argmax(dim=-1)
    cdf_prev = torch.gather(F.pad(cdf, (1, 0), value=0.0), 1, idx.unsqueeze(1)).squeeze(1)
    p_bin = torch.gather(probs, 1, idx.unsqueeze(1)).squeeze(1)
    frac = torch.where(
        p_bin > 1e-12,
        ((0.5 - cdf_prev) / p_bin.clamp_min(1e-12)).clamp(0.0, 1.0),
        torch.full_like(p_bin, 0.5),
    )
    return V_MIN + (idx.to(probs.dtype) + frac) * DELTA


class HLGaussReadout(nn.Module):
    """Replace scalar linear readout head with 512-bin HL-Gauss logits + CDF median decode."""

    def __init__(self, base: nn.Sequential) -> None:
        super().__init__()
        self.proj = deepcopy(base[0])
        self.norm = deepcopy(base[1])
        self.act = nn.GELU()
        self.bin_head = nn.Linear(self.proj.out_features, NUM_BINS)
        nn.init.normal_(self.bin_head.weight, std=0.02)
        nn.init.zeros_(self.bin_head.bias)
        self._return_logits = False

    def forward(self, graph_state: torch.Tensor) -> torch.Tensor:
        logits = self.bin_head(self.act(self.norm(self.proj(graph_state))))
        if getattr(self, "_return_logits", False):
            return logits
        with torch.no_grad():
            return decode_cdf_median(logits).unsqueeze(-1)


def hl_gauss_objective(model, batch, prepared_forward, recipe):
    """Pure HL-Gauss cross-entropy loss with no-grad CDF median MAE reporting."""
    model.readout._return_logits = True
    try:
        flat = prepared_forward(model, batch)
    finally:
        model.readout._return_logits = False
    logits = flat.view(int(batch.num_graphs), NUM_BINS)
    target_norm = (batch.y.view(-1).float() - recipe.target_mean_eV) / recipe.target_std_eV
    y_c = target_norm.clamp(V_MIN + 0.5 * DELTA, V_MAX - 0.5 * DELTA)
    edges = torch.linspace(V_MIN, V_MAX, NUM_BINS + 1, device=logits.device, dtype=torch.float32)
    cdf_t = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_c.unsqueeze(1)) / (math.sqrt(2.0) * SIGMA)))
    q = (cdf_t[:, 1:] - cdf_t[:, :-1]) / (cdf_t[:, -1:] - cdf_t[:, :1]).clamp_min(1e-12)
    loss = -(q * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
    with torch.no_grad():
        pred_norm = decode_cdf_median(logits.detach())
        absolute = (pred_norm - target_norm).abs().sum()
        rows = int(batch.num_graphs)
    return loss, (absolute, rows)


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "gptrans_t")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        owner.replace_submodule("hl_gauss_readout", "readout", HLGaussReadout(model.readout))
    return model


def mount(recipe, model):
    return apply_addon(model)


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "hl_gauss_512_ema999":
        raise ValueError("Unknown HL-Gauss readout mode")
    return FamilyModePolicy(
        construct=construct_family_model,
        mount=mount,
        objective=hl_gauss_objective,
        objective_name="degree_bond_local_ema999",
    )
