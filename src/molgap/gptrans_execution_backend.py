"""Default prepared GPTrans inputs and instrumentation, without job authority.

Historical runtime certificates never qualify a new packaged execution identity.
"""
from types import MethodType

import torch


def prepare_layout(batch):
    """Derive the immutable graph layout on CPU before the ordinary H2D copy."""
    if batch.batch.device.type != "cpu" or batch.ptr.device.type != "cpu":
        raise ValueError("Execution layout must be prepared before H2D")
    ptr, membership = batch.ptr, batch.batch
    size, nodes = int(batch.num_graphs), len(batch.x)
    if size < 1 or len(ptr) != size + 1 or int(ptr[-1]) != nodes:
        raise ValueError("Malformed CPU graph layout")
    counts = ptr[1:] - ptr[:-1]
    if bool((counts <= 0).any()) or not torch.equal(
            membership, torch.repeat_interleave(torch.arange(size), counts)):
        raise ValueError("Graph membership must be contiguous and ordered")
    maximum = int(counts.max())
    local = torch.arange(nodes) - ptr[membership]
    graph = membership[batch.edge_index[0]]
    if not torch.equal(graph, membership[batch.edge_index[1]]):
        raise ValueError("A bond crosses graph boundaries")
    mask = torch.arange(maximum)[None, :] < counts[:, None]
    batch.execution_layout = {
        "batch_size": size, "max_nodes": maximum, "mask": mask,
        "flat_index": membership * maximum + local,
        "edges": (graph, local[batch.edge_index[0]], local[batch.edge_index[1]]),
    }
    return batch


def dense_inputs(model, x, edge_index, edge_attr, batch):
    """Same dense tensors/arithmetic, without the unused categorical dense copy."""
    layout = model._execution_layout
    size, maximum = layout["batch_size"], layout["max_nodes"]
    mask = layout["mask"]
    embedded = model.atom_encoder(x.long())
    dense = embedded.new_zeros((size * maximum, embedded.shape[-1]))
    dense[layout["flat_index"]] = embedded
    embedded = dense.view(size, maximum, -1)
    graph, source, target = layout["edges"]
    adjacency = torch.zeros((size, maximum, maximum), dtype=torch.bool, device=x.device)
    adjacency[graph, source, target] = True
    degree = adjacency.sum(-1).clamp_max(511)
    embedded = embedded + model.in_degree_encoder(degree) + model.out_degree_encoder(degree)
    token = model.graph_token.expand(size, -1, -1)
    node = model.input_dropout(model.node_norm(torch.cat((token, embedded), dim=1)))
    spatial = model._shortest_path(adjacency, mask[:, None, :] & mask[:, :, None])
    pair = model.spatial_encoder(spatial).permute(0, 3, 1, 2)
    bond = model.bond_encoder(edge_attr.long())
    pair[graph, :, source, target] += bond
    full = pair.new_zeros(size, model.pair_channels, maximum + 1, maximum + 1)
    full[:, :, 1:, 1:] = pair
    full[:, :, 0:1, :] += model.virtual_pair
    full[:, :, 1:, 0:1] += model.virtual_pair
    full_mask = torch.cat((torch.ones(size, 1, dtype=torch.bool, device=x.device), mask), 1)
    return node, full, ~full_mask[:, None, None, :]


def cached_edges(model, edge_index, batch, node_count):
    return model._execution_layout["edges"]


def prepared_shortest_path(model, adjacency, pair_mask):
    """Exact existing bounded reachability, without an unused final expansion."""
    size, maximum = adjacency.shape[:2]
    unreachable = model.shortest_path_cap + 1
    distance = torch.full((size, maximum, maximum), unreachable, dtype=torch.long, device=adjacency.device)
    diagonal = torch.eye(maximum, dtype=torch.bool, device=adjacency.device)
    distance.masked_fill_(diagonal.unsqueeze(0) & pair_mask, 0)
    frontier, adjacency_float = adjacency, adjacency.float()
    # Any reachable shortest path is simple and uses at most maximum - 1 bonds.
    # Keep the original unreachable sentinel, including for masked padding.
    last_step = min(model.shortest_path_cap, maximum - 1)
    for step in range(1, last_step + 1):
        distance.masked_fill_(frontier & (distance == unreachable) & pair_mask, step)
        if step < last_step:
            frontier = torch.bmm(frontier.float(), adjacency_float) > 0
    return distance


def bind_model_layout(model):
    """Attach the shared fast input assembly without changing model tensors."""
    from .gptrans import OGBGPTransTiny
    if not isinstance(model, OGBGPTransTiny):
        raise ValueError("Prepared GPTrans layout requires the reviewed model interface")
    if model._dense_inputs.__func__ is not OGBGPTransTiny._dense_inputs:
        raise ValueError("Input-changing addons must supply an accelerated input adapter")
    if model._local_edges is not OGBGPTransTiny._local_edges:
        raise ValueError("Edge-changing addons must supply an accelerated input adapter")
    if model._shortest_path.__func__ is not OGBGPTransTiny._shortest_path:
        raise ValueError("Distance-changing addons must supply an accelerated input adapter")
    model._dense_inputs = MethodType(dense_inputs, model)
    model._local_edges = MethodType(cached_edges, model)
    model._shortest_path = MethodType(prepared_shortest_path, model)
    return model


def prepared_forward(model, batch):
    """Registered training forward; missing preparation cannot select a fallback."""
    if not hasattr(batch, "execution_layout"):
        raise ValueError("Accelerated GPTrans requires a CPU-prepared batch layout")
    if getattr(model, "accepts_prepared_batch", False):
        return model(batch).view(-1)
    if hasattr(model, "_execution_layout"):
        raise ValueError("Nested GPTrans forward is unsupported")
    model._execution_layout = batch.execution_layout
    try:
        return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                     getattr(batch, "random_walk_pe", None)).view(-1)
    finally:
        del model._execution_layout


class PreparedLoader:
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for batch in self.loader:
            yield prepare_layout(batch)

    def __len__(self):
        return len(self.loader)


def assert_static_dataset(graphs):
    """Persistent workers must not hide random transforms or role changes."""
    for dataset in getattr(graphs, "datasets", (graphs,)):
        if getattr(dataset, "transform", None) is not None:
            raise ValueError("Execution study forbids stochastic dataset transforms")
