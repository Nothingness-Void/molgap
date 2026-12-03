"""Matched path readouts mounted after the reviewed GPTrans encoder."""
from types import MethodType

import torch
from torch import nn

from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.v4_runtime import model_state_sha256


CHAINS = (("F_endpoint_sq", "S_cross_perm"), ("B0_backbone", "J_endpoint_prod"))
ARMS = sum(CHAINS, ())
BASE_SHA = "a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b"
BASE_PARAMS, ADDON_PARAMS = 5_871_201, 8_387


class ValenceReadout(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(43)
            self.project = nn.Linear(256, 32, bias=False)
            self.context = nn.Linear(9, 16, bias=False)
            self.readout = nn.Linear(48, 1)
        self.length_scale = nn.Parameter(torch.ones(2))
        codes = torch.arange(8192)[:, None]
        bits = ((codes >> torch.arange(9)) & 1).float()
        bits[:, :4] += 0.5 * ((codes >> torch.arange(9, 13)) & 1)
        self.register_buffer("context_bits", bits, persistent=False)

    def pool(self, encoded, paths):
        graph, u, v, left, right, length = paths.unbind(dim=1)
        projected = self.project(encoded).reshape(*encoded.shape[:2], 2, 16)
        left_gate = 1 + self.context(self.context_bits[left]).tanh()
        right_gate = 1 + self.context(self.context_bits[right]).tanh()
        p_u, q_u = (projected[graph, u] * left_gate[:, None]).tanh().unbind(dim=1)
        p_v, q_v = (projected[graph, v] * right_gate[:, None]).tanh().unbind(dim=1)
        group = graph * 3 + length - 1
        counts = encoded.new_zeros(encoded.shape[0] * 3, 1).index_add_(
            0, group, encoded.new_ones(len(group), 1))

        def sum_paths(value):
            return value.new_zeros(encoded.shape[0] * 3, value.shape[1]).index_add_(0, group, value)

        if self.arm == "F_endpoint_sq":
            value = 0.25 * ((p_u.square() + q_v.square()) + (p_v.square() + q_u.square()))
            pooled = sum_paths(value) / counts.clamp_min(1)
        else:
            matched = 0.5 * (p_u * q_v + p_v * q_u)
            pooled = sum_paths(matched) / counts.clamp_min(1)
            if self.arm == "S_cross_perm":
                p, q = 0.5 * (p_u + p_v), 0.5 * (q_u + q_v)
                # The off-diagonal mean is the exact average over all distinct-path re-pairings.
                cross = (sum_paths(p) * sum_paths(q) - sum_paths(p * q))
                pooled = torch.where(counts > 1, cross / (counts * (counts - 1)).clamp_min(1), pooled)
        scales = torch.cat((self.length_scale.new_ones(1), self.length_scale))
        return (pooled.view(-1, 3, 16) * scales[None, :, None]).flatten(1)

    def forward(self, encoded, paths):
        return self.readout(self.pool(encoded, paths)).view(-1)


def cached_edges(model, edge_index, batch, node_count):
    return edge_index


def cached_inputs(model, atom, edge_index, edge_attr, layout):
    """Reuse GPTrans feature encoders with precomputed topology and channels-last pair state."""
    size, width = atom.shape[:2]
    valid, degree, distance = layout
    atom_embedding = model.atom_encoder(atom.reshape(-1, 9).long()).view(size, width, -1)
    degree = degree.long()
    embedded = (atom_embedding * valid[:, :, None] + model.in_degree_encoder(degree)
                + model.out_degree_encoder(degree))
    token = model.graph_token.expand(size, -1, -1)
    node = model.input_dropout(model.node_norm(torch.cat((token, embedded), dim=1)))
    graph, u, v = edge_index
    pair = model.spatial_encoder(distance.long())
    pair[graph, u, v] += model.bond_encoder(edge_attr.long())
    virtual = model.virtual_pair.view(1, 1, 1, -1)
    top = virtual.expand(size, 1, width + 1, -1)
    left = virtual.expand(size, width, 1, -1)
    full = torch.cat((top, torch.cat((left, pair), dim=2)), dim=1).permute(0, 3, 1, 2)
    valid = torch.cat((torch.ones_like(valid[:, :1]), valid), dim=1)
    return node, full, ~valid[:, None, None, :]


class ExperimentModel(nn.Module):
    def __init__(self, arm, initial_state):
        super().__init__()
        self.backbone = construct_family_model(None, None)
        self.backbone.load_state_dict(initial_state, strict=True)
        self.init_sha = model_state_sha256(self.backbone)
        if self.init_sha != BASE_SHA:
            raise ValueError(f"Unexpected GPTrans seed-42 initialization {self.init_sha}")
        self.backbone._dense_inputs = MethodType(cached_inputs, self.backbone)
        self.backbone._local_edges = MethodType(cached_edges, self.backbone)
        self.path_readout = None if arm == "B0_backbone" else ValenceReadout(arm)
        if self.path_readout is not None:
            self.backbone.blocks[-1].register_forward_hook(self.capture)

    def capture(self, module, args, output):
        self.encoded = output[0][:, 1:]

    def forward(self, batch):
        prediction = self.backbone(batch.atom, batch.edges, batch.edge_attr, batch.layout).view(-1)
        if self.path_readout is not None:
            encoded = self.encoded
            del self.encoded
            prediction = prediction + self.path_readout(encoded, batch.paths)
        return prediction
