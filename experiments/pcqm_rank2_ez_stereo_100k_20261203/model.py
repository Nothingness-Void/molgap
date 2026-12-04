"""Signed COO injection at the input of the retained GPTrans pair grid."""
from types import MethodType

import torch
from torch import nn

from molgap.gptrans_bond_pair_norm import construct_family_model
from molgap.v4_runtime import model_state_sha256


CHAINS = (("A_backbone_zero", "B_root_placebo"), ("C_real_ez", "D_sign_shuffle_ez"))
ARMS = sum(CHAINS, ())
BASE_SHA = "a65034dae2d01d82eb0074eba8f2ee697d93ca259188ae45a4213e9041d1ed1b"
BASE_PARAMS, ADDON_PARAMS = 5_871_201, 192
ROOT_TYPES = ((6, 6), (6, 7), (7, 7), (6, 14), (6, 15))
TYPE_IDS = {kind: index for index, kind in enumerate(ROOT_TYPES)}


def cached_edges(model, edge_index, batch, node_count):
    return edge_index


def cached_inputs(model, atom, edge_index, edge_attr, layout):
    size, width = atom.shape[:2]
    valid, degree, distance, stereo = layout
    atom_embedding = model.atom_encoder(atom.reshape(-1, 9).long()).view(size, width, -1)
    degree = degree.long()
    embedded = (atom_embedding * valid[:, :, None] + model.in_degree_encoder(degree)
                + model.out_degree_encoder(degree))
    token = model.graph_token.expand(size, -1, -1)
    node = model.input_dropout(model.node_norm(torch.cat((token, embedded), dim=1)))
    graph, u, v = edge_index
    pair = model.spatial_encoder(distance.long())
    pair[graph, u, v] += model.bond_encoder(edge_attr.long())
    if stereo is not None:
        cells, kinds, signs = stereo
        values = model.ez_weight[kinds] * signs[:, None]
        pair.view(-1, pair.shape[-1]).index_add_(0, cells, values)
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
        if arm != ARMS[0]:
            self.backbone.ez_weight = nn.Parameter(torch.zeros(6, self.backbone.pair_channels))

    def forward(self, batch):
        return self.backbone(batch.atom, batch.edges, batch.edge_attr, batch.layout).view(-1)
