"""Opt-in forward of the same backbone, channels-last and compilable (FastGPTransV2's transforms).

Only the forward differs: modules, parameters and state_dict keys stay, so weights move freely between both.
compile="inductor" needs Triton (Linux or triton-windows); "aot_eager" traces without codegen; "eager" runs the
ported forward untraced.
"""
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from molgap.gptrans_execution_backend import prepared_shortest_path


def shortest_paths(layout, cap=20):
    """Capped shortest paths (B, N, N) of a prepared layout."""
    mask = layout["mask"]
    graph, source, target = layout["edges"]
    adjacency = torch.zeros((*mask.shape, mask.shape[1]), dtype=torch.bool, device=mask.device)
    adjacency[graph, source, target] = True
    return prepared_shortest_path(SimpleNamespace(shortest_path_cap=cap), adjacency, mask[:, None, :] & mask[:, :, None])


def cached_paths():
    """A Batches prepare step: compute each fixed batch's shortest paths once, on the CPU."""
    memo = {}

    def prepare(batch, rows):
        key = rows.tobytes()
        if key not in memo:
            memo[key] = shortest_paths(batch.execution_layout).to(torch.uint8)
        batch.execution_layout["spatial"] = memo[key]

    return prepare


def _block(block, node, pair, pad_attention, pad_pair, source_flat, target_flat, edge_flat):
    """BondLocalBlock + its PairNorm core with node (B, L, C), pair (B, L, L, P)."""
    batch, length, channels = node.shape
    first = block.message[0]
    clean = block.norm(node)
    # Factored bond projection: project nodes once, then gather 64-wide rows instead of concatenating 2C + P.
    from_source = F.linear(clean, first.weight[:, :channels], first.bias).reshape(batch * length, -1)
    from_target = F.linear(clean, first.weight[:, channels:2 * channels]).reshape(batch * length, -1)
    from_edge = F.linear(pair.reshape(batch * length * length, -1).index_select(0, edge_flat),
                         first.weight[:, 2 * channels:])
    hidden = block.message[1](from_source.index_select(0, source_flat) + from_target.index_select(0, target_flat)
                              + from_edge)
    message = block.output(hidden).to(node.dtype)
    update = node.new_zeros((batch * length, channels)).index_add_(0, target_flat, message)
    node = node + update.view(batch, length, channels)

    core = block.core
    attention = core.attention
    query, key, value = attention.qkv(core.node_norm1(node)).reshape(
        batch, length, 3, attention.num_heads, attention.head_channels).permute(2, 0, 3, 1, 4).unbind(0)
    logits = (query @ key.transpose(-2, -1)) * attention.scale
    bias = attention.pair_to_attention
    logits = logits + F.linear(pair, bias.weight.flatten(1), bias.bias).permute(0, 3, 1, 2)
    weights = attention.attention_dropout(torch.softmax(logits.masked_fill(pad_attention, float("-inf")), dim=-1))
    node_update = (weights @ value).transpose(1, 2).reshape(batch, length, channels)
    back = attention.attention_to_pair
    pair_update = F.linear((weights + logits).permute(0, 2, 3, 1), back.weight.flatten(1), back.bias)
    pair_weights = torch.softmax(pair_update.masked_fill(pad_pair, float("-inf")), dim=2)
    node_update = node_update + attention.pair_to_node((pair_weights * pair_update).sum(2))
    node_update = attention.output_dropout(attention.output(node_update))
    pair = pair + F.layer_norm(pair_update.to(pair.dtype), (pair.shape[-1],))
    node = node + core.drop_path(core.attention_scale * node_update.to(node.dtype))
    node = node + core.drop_path(core.ffn_scale * core.ffn(core.node_norm2(node)).to(node.dtype))
    return node, pair


def pair_core(backbone, x, edge_attr, flat_index, mask, graph, source, target, spatial, delta):
    """Tensor-only part of the backbone (the compiled region): (gap (B, 1), final pair (B, L, L, P))."""
    size, widest = mask.shape
    length = widest + 1
    atoms = backbone.atom_encoder(x)
    dense = atoms.new_zeros((size * widest, atoms.shape[-1]))
    dense[flat_index] = atoms
    degree = (spatial == 1).sum(-1).clamp_max(511)  # equals adjacency.sum(-1): these graphs have no self-loops
    nodes = dense.view(size, widest, -1) + backbone.in_degree_encoder(degree) + backbone.out_degree_encoder(degree)
    node = torch.cat((backbone.graph_token.expand(size, -1, -1), nodes), dim=1)
    node = backbone.input_dropout(backbone.node_norm(node))

    inner = backbone.spatial_encoder(spatial)
    inner[graph, source, target] += backbone.bond_encoder(edge_attr)
    pair = inner.new_zeros((size, length, length, inner.shape[-1]))
    pair[:, 1:, 1:] = inner
    virtual = backbone.virtual_pair.permute(0, 2, 3, 1)
    pair[:, 0:1, :] += virtual
    pair[:, 1:, 0:1] += virtual
    if delta is not None:
        pair = pair + F.pad(delta.permute(0, 2, 3, 1), (0, 0, 1, 0, 1, 0))

    full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), dim=1)
    pad_attention, pad_pair = ~full[:, None, None, :], ~full[:, None, :, None]
    source_flat, target_flat = graph * length + source + 1, graph * length + target + 1
    edge_flat = source_flat * length + target + 1
    for block in backbone.blocks:
        node, pair = _block(block, node, pair, pad_attention, pad_pair, source_flat, target_flat, edge_flat)
    return backbone.readout(torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1)), pair


@lru_cache(maxsize=None)
def _compiled(backend):
    """One compiled pair_core for every model of the process."""
    if backend == "eager":
        return pair_core
    torch._dynamo.reset()
    if backend == "inductor":
        from torch._inductor import config
        # torch 2.11 (Kaggle T4) asserts in this tiling heuristic on dynamic shapes; 2.7 has no such option.
        if hasattr(config.triton, "coalesce_tiling_analysis"):
            config.triton.coalesce_tiling_analysis = False
    # Train, no-grad and eval modes specialize one code object; past the limit dynamo silently runs eager.
    for name in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 256)
    return torch.compile(pair_core, dynamic=True, backend=backend)


def _drop_grad(parameter):
    parameter.grad = None


def _keep_unused_grads_none(net):
    """The front trains only its pair logits. Eager autograd leaves the readout and the last block's node path at
    grad None; a compiled region fills zeros instead, which AdamW would weight-decay."""
    last = net.backbone.blocks[-1].core
    for module in (net.backbone.readout, last.attention.output, last.attention.pair_to_node, last.node_norm2, last.ffn):
        for parameter in module.parameters():
            parameter.register_post_accumulate_grad_hook(_drop_grad)
    for parameter in (last.attention_scale, last.ffn_scale):
        parameter.register_post_accumulate_grad_hook(_drop_grad)


def enable(net, compile):
    """Switch one TGTNet to this forward."""
    core = _compiled(compile)

    def forward(net, batch, delta):
        layout = batch.execution_layout
        spatial = layout.get("spatial")
        spatial = shortest_paths(layout, net.backbone.shortest_path_cap) if spatial is None else spatial.long()
        graph, source, target = layout["edges"]
        gap, pair = core(net.backbone, batch.x.long(), batch.edge_attr.long(), layout["flat_index"], layout["mask"],
                         graph, source, target, spatial, delta)
        return gap.view(-1), pair.permute(0, 3, 1, 2)

    if compile != "eager" and net.role == "m1" and net.backbone.readout[0].weight.requires_grad:
        _keep_unused_grads_none(net)
    net.kernel = forward
