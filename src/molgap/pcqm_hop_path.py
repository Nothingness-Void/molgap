"""Static two/three-hop path relations for bounded PCQM GraphState screens."""
from __future__ import annotations

from collections import defaultdict, deque
import math

import torch
from torch import nn

from .pcqm_gap_architecture import (
    OGBLocalGlobalGeometrySparseTriangleEdgeStateGPSWrapper,
)


BASELINE = "ogb_distance_angle_triangle_edge_state_graph_state9"
HOP_PATH_CANDIDATE = (
    "ogb_distance_angle_hop_path_triangle_edge_state_graph_state9"
)
PATH_FEATURE_DIM = 8
PATH_BLOCKS = (3, 6, 9)


class _SharedHopPathMixer(nn.Module):
    """Shared sparse 2/3-hop message path with an identity-preserving return."""

    def __init__(
        self,
        atom_channels: int,
        feature_channels: int = PATH_FEATURE_DIM,
        path_channels: int = 32,
    ) -> None:
        super().__init__()
        self.feature_norm = nn.LayerNorm(feature_channels)
        self.feature_projection = nn.Linear(feature_channels, path_channels)
        self.source_projection = nn.Linear(atom_channels, path_channels, bias=False)
        self.target_projection = nn.Linear(atom_channels, path_channels, bias=False)
        context_channels = 3 * path_channels
        self.context_norm = nn.LayerNorm(context_channels)
        self.message_value = nn.Linear(context_channels, path_channels)
        self.message_gate = nn.Linear(context_channels, path_channels)
        self.output_norm = nn.LayerNorm(path_channels)
        self.output_value = nn.Linear(path_channels, atom_channels)
        self.output_gate = nn.Linear(path_channels, atom_channels)
        nn.init.zeros_(self.output_value.weight)
        nn.init.zeros_(self.output_value.bias)

    def forward(
        self,
        h: torch.Tensor,
        hop_path_edge_index: torch.Tensor,
        hop_path_features: torch.Tensor,
    ) -> torch.Tensor:
        if hop_path_edge_index.ndim != 2 or hop_path_edge_index.shape[0] != 2:
            raise ValueError("hop_path_edge_index must have shape [2, P]")
        if tuple(hop_path_features.shape) != (
            hop_path_edge_index.shape[1],
            PATH_FEATURE_DIM,
        ):
            raise ValueError("hop_path_features must have shape [P, 8]")
        if hop_path_edge_index.shape[1] == 0:
            return h
        source, target = hop_path_edge_index
        path = torch.nn.functional.silu(
            self.feature_projection(self.feature_norm(hop_path_features.float()))
        )
        context = self.context_norm(
            torch.cat(
                [
                    self.source_projection(h[source]),
                    self.target_projection(h[target]),
                    path,
                ],
                dim=-1,
            )
        )
        message = self.message_value(context) * torch.sigmoid(
            self.message_gate(context)
        )
        aggregate = message.new_zeros((h.shape[0], message.shape[1]))
        counts = message.new_zeros((h.shape[0], 1))
        aggregate.index_add_(0, target, message)
        counts.index_add_(0, target, message.new_ones((target.shape[0], 1)))
        aggregate = aggregate / counts.clamp_min_(1.0)
        latent = self.output_norm(aggregate)
        return h + self.output_value(latent) * torch.sigmoid(
            self.output_gate(latent)
        )


class OGBHopPathGraphStateWrapper(
    OGBLocalGlobalGeometrySparseTriangleEdgeStateGPSWrapper
):
    """GraphState9 plus a shared sparse exact-shortest 2/3-hop mixer."""

    def __init__(self, *args, path_channels: int = 32, **kwargs) -> None:
        super().__init__(*args, global_mode="graph_state", **kwargs)
        self.hop_path_mixer = _SharedHopPathMixer(
            self.head[0].in_features,
            path_channels=path_channels,
        )

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        batch,
        random_walk_pe,
        wedge_edge_ids,
        edge_distance,
        wedge_angle_cos,
        geometry_valid,
        hop_path_edge_index,
        hop_path_features,
    ):
        embedding = self._encode_geometry(
            x,
            edge_index,
            edge_attr,
            batch,
            random_walk_pe,
            wedge_edge_ids,
            edge_distance,
            wedge_angle_cos,
            geometry_valid,
            auxiliary_payload=(hop_path_edge_index, hop_path_features),
        )
        return self.head(embedding)

    def _initialize_geometry_auxiliary(self, h, batch, auxiliary_payload):
        if not isinstance(auxiliary_payload, tuple) or len(auxiliary_payload) != 2:
            raise ValueError("Hop-path GraphState requires cached path relations")
        hop_path_edge_index, hop_path_features = auxiliary_payload
        return {
            "graph_state": self.graph_context.initialize(h, batch),
            "hop_path_edge_index": hop_path_edge_index,
            "hop_path_features": hop_path_features,
        }

    def _update_geometry_auxiliary(
        self,
        layer,
        h,
        edge_index,
        edge_state,
        batch,
        auxiliary_state,
    ):
        block = layer + 1
        if block in self.GLOBAL_BLOCKS:
            h, auxiliary_state["graph_state"] = self.graph_context(
                h, batch, auxiliary_state["graph_state"]
            )
        if block in PATH_BLOCKS:
            h = self.hop_path_mixer(
                h,
                auxiliary_state["hop_path_edge_index"],
                auxiliary_state["hop_path_features"],
            )
        return h, edge_state, auxiliary_state


def make_hop_path_encoder(candidate: str):
    if candidate != HOP_PATH_CANDIDATE:
        raise ValueError(f"Unknown hop-path candidate: {candidate}")
    return OGBHopPathGraphStateWrapper(
        in_channels=9,
        edge_dim=3,
        hidden_channels=192,
        num_layers=9,
        num_heads=4,
        dropout=0.1,
        n_targets=1,
        pooling="mean",
        rwse_dim=16,
        edge_state_channels=64,
        wedge_channels=16,
        geometry_basis_channels=16,
        graph_state_channels=64,
        graph_exchange_rank=32,
        path_channels=32,
    )
