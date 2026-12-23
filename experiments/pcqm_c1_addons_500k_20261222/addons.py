"""Back-end-only C1 changes. The front M1 is never touched; every new weight is zero so step 0 equals the plain model.

structure: sigmoid edge gates on node aggregation, degree scaler log(1 + sum gates), predicted-distance centrality,
           RWSE16 node input.
"""
import types

import torch
from torch import nn

WALK_STEPS = 16
DEGREE_CENTER = 2.0


def gated_attention(self, node, pair, key_padding_mask):
    """GraphPropagationAttention.forward plus edge gates and a degree scaler on the node aggregation only."""
    batch_size, node_count, channels = node.shape
    qkv = self.qkv(node).reshape(batch_size, node_count, 3, self.num_heads, self.head_channels).permute(2, 0, 3, 1, 4)
    query, key, value = qkv.unbind(0)
    logits = (query @ key.transpose(-2, -1)) * self.scale
    logits = logits + self.pair_to_attention(pair)
    residual_logits = logits
    logits = logits.masked_fill(key_padding_mask, float("-inf"))
    attention = self.attention_dropout(torch.softmax(logits, dim=-1))
    gates = torch.sigmoid(self.edge_gate(pair))
    heads = (attention * (2.0 * gates)) @ value
    degree = torch.log1p(gates.masked_fill(key_padding_mask, 0.0).sum(-1)) - DEGREE_CENTER
    scaler = self.degree_scale.view(1, self.num_heads, 1, self.head_channels)
    heads = heads * (1.0 + scaler * degree.unsqueeze(-1))
    node_update = heads.transpose(1, 2).reshape(batch_size, node_count, channels)

    pair_update = self.attention_to_pair(attention + residual_logits)
    pair_weights = torch.softmax(pair_update.masked_fill(key_padding_mask, float("-inf")), dim=-1)
    pair_message = (pair_weights * pair_update).sum(-1).transpose(1, 2)
    node_update = node_update + self.pair_to_node(pair_message)
    return self.output_dropout(self.output(node_update)), pair_update


def return_probabilities(edges, batch_size, atoms, dtype):
    """(B, L, 16): probability that a k-step random walk on the bond graph is back at its start, k = 1..16."""
    graph, source, target = edges
    adjacency = torch.zeros((batch_size, atoms, atoms), dtype=dtype, device=graph.device)
    adjacency[graph, source - 1, target - 1] = 1.0  # edges are indexed with the virtual node at 0
    walk = adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1.0)
    power, out = walk, []
    for _ in range(WALK_STEPS):
        out.append(torch.diagonal(power, dim1=1, dim2=2))
        power = power @ walk
    return torch.stack(out, -1)


def attach_structure(model):
    """model is the C1 TGTNet (role m2); its blocks are BondLocalBlock(core=PairStateNormalizationBlock)."""
    blocks = model.backbone.blocks
    reference = blocks[0].core.attention.qkv.weight
    channels, pair_channels = reference.shape[1], model.backbone.pair_channels
    for block in blocks:
        attention = block.core.attention
        gate = nn.Conv2d(pair_channels, attention.num_heads, 1)
        nn.init.zeros_(gate.weight)
        nn.init.zeros_(gate.bias)
        attention.edge_gate = gate.to(reference.device)
        attention.degree_scale = nn.Parameter(reference.new_zeros(channels))
        attention.forward = types.MethodType(gated_attention, attention)
    first = blocks[0]
    first.centrality = nn.Linear(pair_channels, channels, bias=False).to(reference.device)
    first.walk_encoder = nn.Linear(WALK_STEPS, channels, bias=False).to(reference.device)
    nn.init.zeros_(first.centrality.weight)
    nn.init.zeros_(first.walk_encoder.weight)

    def add_node_inputs(module, args, kwargs):
        node, edges = args[0], args[3]
        atoms = node.shape[1] - 1
        extra = module.walk_encoder(return_probabilities(edges, node.shape[0], atoms, node.dtype))
        if model._delta is not None:
            extra = extra + module.centrality(model._delta.sum(-1).transpose(1, 2))
        node = node + torch.cat((extra.new_zeros(extra.shape[0], 1, extra.shape[2]), extra), 1)
        return (node, *args[1:]), kwargs

    first.register_forward_pre_hook(add_node_inputs, with_kwargs=True)


def magnitudes(model):
    """RMS of every added weight, to tell "did not help" from "never moved"."""
    out = {}
    for name, value in model.named_parameters():
        for key in ("edge_gate", "degree_scale", "centrality", "walk_encoder"):
            if key in name:
                out.setdefault(key, []).append(float(value.detach().square().mean().sqrt()))
    return {key: sum(v) / len(v) for key, v in out.items()}
