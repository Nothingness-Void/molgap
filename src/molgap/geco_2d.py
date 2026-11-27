"""Pure-2D bond aggregation and implicit convolution on canonical graph sequences."""
from array import array
from copy import copy
from dataclasses import replace
from math import pi

import torch
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data

from .gptrans_execution_backend import prepare_layout


def _rank(keys):
    ranks = {key: i for i, key in enumerate(sorted(set(keys.values())))}
    return {node: ranks[key] for node, key in keys.items()}


def _wl_order_nodes(x, edge_index, edge_attr):
    """Return the node indices of a canonical 2-round edge-labeled WL sequence."""
    nodes = range(len(x))
    neighbors = [[] for _ in nodes]
    degree = [0] * len(x)
    source, target = edge_index.tolist()
    for src, dst, bond in zip(source, target, edge_attr.tolist()):
        bond = tuple(bond)
        neighbors[src].append((dst, 0, bond))
        neighbors[dst].append((src, 1, bond))
        degree[src] += 1

    def refine(colors):
        return _rank({
            node: (color, tuple(sorted((colors[other], direction, bond)
                                      for other, direction, bond in neighbors[node])))
            for node, color in colors.items()
        })

    wl_colors = _rank({i: (tuple(atom), degree[i]) for i, atom in enumerate(x.tolist())})
    for _ in range(2):
        wl_colors = refine(wl_colors)
    if len(set(wl_colors.values())) == len(x):
        return torch.tensor(sorted(nodes, key=wl_colors.__getitem__), device=x.device, dtype=torch.long)

    # Individualization and refinement resolve WL ties by minimizing the
    # labeled connectivity certificate. Swappable twins need only one branch.
    incidence = [sorted(row) for row in neighbors]

    def twins(a, b):
        swap = {a: b, b: a}
        return sorted((swap.get(other, other), direction, bond)
                      for other, direction, bond in neighbors[a]) == incidence[b]

    def canonical(colors):
        while True:
            refined = refine(colors)
            if refined == colors:
                break
            colors = refined
        cells = {}
        for node, color in colors.items():
            cells.setdefault(color, []).append(node)
        tied = min((cell for cell in cells.values() if len(cell) > 1),
                   key=lambda cell: (len(cell), colors[cell[0]]), default=None)
        if tied is None:
            order = sorted(colors, key=colors.__getitem__)
            position = {node: i for i, node in enumerate(order)}
            certificate = tuple(
                (wl_colors[node], tuple(sorted((position[other], direction, bond)
                                              for other, direction, bond in neighbors[node])))
                for node in order
            )
            return certificate, order

        best = None
        representatives = []
        for node in tied:
            if any(twins(node, other) for other in representatives):
                continue
            representatives.append(node)
            branch = _rank({i: (color, i != node) for i, color in colors.items()})
            candidate = canonical(branch)
            if best is None or candidate[0] < best[0]:
                best = candidate
        return best

    # Disconnected components can be canonicalized independently, then merged
    # by the original two-round WL colors.
    unseen = set(nodes)
    components = []
    while unseen:
        component = [unseen.pop()]
        for node in component:
            for other, _, _ in neighbors[node]:
                if other in unseen:
                    unseen.remove(other)
                    component.append(other)
        components.append(canonical(_rank({node: wl_colors[node] for node in component})))
    order = [node for _, part in sorted(components, key=lambda item: item[0]) for node in part]
    return torch.tensor(sorted(order, key=wl_colors.__getitem__), device=x.device, dtype=torch.long)


def _permutations(x, edge_index, edge_attr):
    order = _wl_order_nodes(x, edge_index, edge_attr)
    position = order.argsort().tolist()
    src, dst = edge_index.tolist()
    bonds = edge_attr.tolist()
    edges = sorted(range(len(src)), key=lambda i: (position[src[i]], position[dst[i]], bonds[i]))
    return order, torch.tensor(edges, dtype=torch.long, device=x.device)


def _reorder(x, edge_index, edge_attr, nodes, edges):
    return x[nodes], nodes.argsort()[edge_index[:, edges]], edge_attr[edges]


class _OrderedGraph(Data):
    """PyG collation retains this type through the development cache."""


class _OrderedDataset(Dataset):
    def __init__(self, graphs):
        self.graphs = graphs
        self.offsets = array("q", [0])
        indices = array("i")
        for i in range(len(graphs)):
            graph = graphs[i]
            nodes, edges = _permutations(graph.x, graph.edge_index, graph.edge_attr)
            indices.extend(nodes.tolist())
            indices.extend(edges.tolist())
            self.offsets.append(len(indices))
        self.indices = torch.tensor(indices, dtype=torch.int32)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        graph = self.graphs[index]
        indices = self.indices[self.offsets[index]:self.offsets[index + 1]].long()
        nodes, edges = indices.split((graph.num_nodes, graph.num_edges))
        x, edge_index, edge_attr = _reorder(graph.x, graph.edge_index, graph.edge_attr, nodes, edges)
        labels = {name: graph[name] for name in ("y", "source_idx", "row_index") if name in graph}
        return _OrderedGraph(x=x, edge_index=edge_index, edge_attr=edge_attr, **labels)


def attach_inputs(root, sidecar, data):
    return replace(
        data,
        train=_OrderedDataset(data.train),
        development=_OrderedDataset(data.development) if data.development is not None else None,
    )


def prepare_batch(batch, *, training=False):
    layout = getattr(batch, "execution_layout", {})
    if layout.get("geco_ordered", False):
        return batch
    batch = copy(batch)
    if not isinstance(batch, _OrderedGraph):
        ptr = batch.ptr.tolist()
        edge_rows = [[] for _ in range(len(ptr) - 1)]
        for i, graph in enumerate(batch.batch[batch.edge_index[0]].tolist()):
            edge_rows[graph].append(i)
        atoms, bonds, features = [], [], []
        for start, stop, rows in zip(ptr, ptr[1:], edge_rows):
            x = batch.x[start:stop]
            rows = torch.tensor(rows, dtype=torch.long, device=x.device)
            edge_index = batch.edge_index[:, rows] - start
            edge_attr = batch.edge_attr[rows]
            ns, es = _permutations(x, edge_index, edge_attr)
            x, edge_index, edge_attr = _reorder(x, edge_index, edge_attr, ns, es)
            atoms.append(x)
            bonds.append(edge_index + start)
            features.append(edge_attr)
        batch.x = torch.cat(atoms)
        batch.edge_index = torch.cat(bonds, dim=1)
        batch.edge_attr = torch.cat(features)
        layout = {}
    if not layout:
        layout = prepare_layout(batch).execution_layout
    batch.execution_layout = {**layout, "geco_ordered": True}
    return batch


class ImplicitKernel(nn.Module):
    feature_dim = 18

    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(self.feature_dim, 64), nn.SiLU(), nn.Linear(64, d_model))

    @staticmethod
    def offset_features(length, device):
        delta = torch.arange(1 - length, length, device=device, dtype=torch.float32)[:, None] / 16.0
        bounded = delta / (1 + delta.abs())
        frequencies = delta.new_tensor((1, 2, 4, 8)) * pi
        phase = torch.cat((delta * frequencies, bounded * frequencies), dim=-1)
        return torch.cat((delta.atan(), bounded, phase.sin(), phase.cos()), dim=-1)

    def forward(self, offsets):
        return self.mlp(offsets).T.contiguous().unsqueeze(1)


class GECOBlock(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        hidden = 3 * d_model // 2
        self.norm1 = nn.LayerNorm(d_model)
        self.local_mix = nn.Linear(2 * d_model, d_model)
        self.kernel = ImplicitKernel(d_model)
        self.global_mix = nn.Linear(d_model, d_model)
        self.w_gate = nn.Linear(d_model, d_model)
        self.w_local = nn.Linear(d_model, d_model)
        self.w_global = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_in = nn.Linear(d_model, 2 * hidden)
        self.ffn_out = nn.Linear(hidden, d_model)

    def forward(self, h, mask, src, dst, bond, degree, offsets):
        batch_size, length, width = h.shape
        norm = self.norm1(h).masked_fill(~mask, 0)
        flat = norm.reshape(batch_size * length, width)
        message = F.relu(flat.index_select(0, src) + bond)
        total = torch.zeros_like(flat).index_add(0, dst, message)
        local = self.local_mix(torch.cat((total / degree, total), dim=-1)).view_as(h)

        # Cross-correlation uses source minus target as the relative offset.
        # Zeroing padded inputs removes all contributions outside each graph.
        global_signal = F.conv1d(norm.transpose(1, 2), self.kernel(offsets),
                                 padding=length - 1, groups=width)
        global_signal = self.global_mix(global_signal.transpose(1, 2)).masked_fill(~mask, 0)
        gate = F.silu(self.w_gate(norm)) * self.w_local(local) * self.w_global(global_signal)
        h = h + self.out_proj(gate)
        value, control = self.ffn_in(self.norm2(h)).chunk(2, dim=-1)
        return (h + self.ffn_out(value * F.silu(control))).masked_fill(~mask, 0)


class GECO2D(nn.Module):
    accepts_prepared_batch = True

    def __init__(self, d_model=256, num_layers=8):
        super().__init__()
        self.atom_encoder = AtomEncoder(d_model)
        self.bond_encoder = BondEncoder(d_model)
        self.blocks = nn.ModuleList(GECOBlock(d_model) for _ in range(num_layers))
        self.readout = nn.Sequential(
            nn.LayerNorm(3 * d_model), nn.Linear(3 * d_model, d_model),
            nn.SiLU(), nn.Linear(d_model, 1),
        )

    def forward(self, batch):
        batch = prepare_batch(batch, training=self.training)
        layout = batch.execution_layout
        batch_size, length = layout["batch_size"], layout["max_nodes"]
        mask = layout["mask"].unsqueeze(-1)
        index = layout["flat_index"]
        atoms = self.atom_encoder(batch.x.long())
        bond = self.bond_encoder(batch.edge_attr.long())
        h = atoms.new_zeros((batch_size * length, atoms.shape[-1])).index_copy(0, index, atoms)
        h = h.view(batch_size, length, -1)
        src, dst = index[batch.edge_index]
        degree = atoms.new_zeros((batch_size * length,)).index_add(
            0, dst, atoms.new_ones(dst.numel())).clamp_min_(1).unsqueeze(-1)
        offsets = ImplicitKernel.offset_features(length, h.device)
        for block in self.blocks:
            h = block(h, mask, src, dst, bond, degree, offsets)
        total = h.masked_fill(~mask, 0).sum(dim=1)
        maximum = h.masked_fill(~mask, -torch.inf).amax(dim=1)
        pooled = torch.cat((total / mask.sum(dim=1), 0.1 * total, maximum), dim=-1)
        return self.readout(pooled).squeeze(-1)


def construct_family_model(recipe, state):
    return GECO2D()


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "geco_2d":
        raise ValueError("Unknown GECO 2D mode")
    return FamilyModePolicy(
        construct=construct_family_model, prepare_batch=prepare_batch, attach_inputs=attach_inputs,
        objective_name="degree_bond_local_ema999", standalone_model=True, extra_batch_fields=(),
    )
