"""Replace K1's 18 legacy BatchNorm1d sites with BN-free GraphRMSNorm."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .model_substrate import ModelSubstrate


class GraphRMSNorm(nn.Module):
    """Per-graph, per-channel RMS normalization keeping frozen outer affine params."""

    def __init__(self, base: nn.BatchNorm1d) -> None:
        super().__init__()
        self.eps = float(base.eps)
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=base.weight.requires_grad)
        self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=base.bias.requires_grad)

    def forward(self, x, batch=None):
        if batch is None or batch.numel() == 0:
            moment = x.square().mean(dim=0, keepdim=True)
        else:
            count = torch.bincount(batch)
            total = x.new_zeros((count.numel(), x.shape[-1]))
            total.index_add_(0, batch, x.square())
            moment = (total / count.clamp_min(1).to(x.dtype).unsqueeze(-1))[batch]
        return x * torch.rsqrt(moment + self.eps) * self.weight + self.bias


class _GraphRMSLocalBlock(nn.Module):
    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.conv = base.conv
        self.mlp = base.mlp
        self.norm1 = GraphRMSNorm(base.norm1.module)
        self.norm3 = GraphRMSNorm(base.norm3.module)
        self.dropout = float(base.dropout)
        self.norm_with_batch = True

    def forward(self, x, edge_index, batch, *, edge_attr):
        local = self.conv(x, edge_index, edge_attr=edge_attr)
        h = self.norm1(x + F.dropout(local, p=self.dropout, training=self.training), batch)
        return self.norm3(h + self.mlp(h), batch)


def apply_addon(model, config=None):
    owner = getattr(model, "_molgap_substrate", None) or ModelSubstrate(model, "neural_atom_k1")
    for idx in range(9):
        replacement = _GraphRMSLocalBlock(model.local_blocks[idx]).train(model.local_blocks[idx].training)
        owner.replace_submodule(f"k1_graph_rms_block_{idx}", f"local_blocks.{idx}", replacement)
    if any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()):
        raise ValueError("K1 GraphRMSNorm replacement left residual BatchNorm layers")
    return model
