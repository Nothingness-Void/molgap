"""Standalone pure-2D Transformer over molecule, atom, bond, and ring tokens."""

from collections import deque
from copy import copy
from dataclasses import replace
from itertools import combinations

import torch
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


MODE = "unified_graph_gt"


def _rings(neighbors, bonds):
    """Enumerate all tied shortest alternate paths for each bond, up to size eight."""
    rings = set()
    for start, end in bonds:
        depth = {start: 0}
        parents = {}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            next_depth = depth[node] + 1
            if next_depth > min(7, depth.get(end, 7)):
                break
            for neighbor in neighbors[node]:
                if node == start and neighbor == end:
                    continue
                if neighbor not in depth:
                    depth[neighbor] = next_depth
                    parents[neighbor] = []
                    if neighbor != end:
                        queue.append(neighbor)
                if depth[neighbor] == next_depth:
                    parents[neighbor].append(node)
        if end in parents:
            paths = [(end,)]
            while paths:
                cycle = paths.pop()
                if cycle[-1] == start:
                    pivot = cycle.index(min(cycle))
                    cycle = cycle[pivot:] + cycle[:pivot]
                    rings.add(min(cycle, cycle[:1] + cycle[:0:-1]))
                else:
                    paths.extend(cycle + (parent,) for parent in parents[cycle[-1]])
    return sorted(rings)


def _token_graph(atomic_numbers, edges):
    """Return token types/feature rows and a flat uint8 relation matrix."""
    atoms = [i for i, number in enumerate(atomic_numbers) if number != 0]
    atom_set = set(atoms)
    bond_rows = {}
    for row, (u, v) in enumerate(edges):
        if u != v and u in atom_set and v in atom_set:
            bond_rows.setdefault((min(u, v), max(u, v)), row)
    bonds = sorted(bond_rows)
    neighbors = {atom: [] for atom in atoms}
    for u, v in bonds:
        neighbors[u].append(v)
        neighbors[v].append(u)
    rings = _rings(neighbors, bonds)

    tokens = [(0, 0)] + [(1, atom) for atom in atoms]
    tokens += [(2, bond_rows[bond]) for bond in bonds]
    tokens += [(3, len(ring)) for ring in rings]
    count = len(tokens)
    rel = bytearray([7]) * (count * count)
    rel[:count] = bytes([1]) * count
    rel[::count] = bytes([1]) * count
    rel[::count + 1] = bytes(count)

    def link(i, j, relation):
        rel[i * count + j] = rel[j * count + i] = relation

    atom_ids = {atom: i for i, atom in enumerate(atoms, 1)}
    bond_ids = {bond: i for i, bond in enumerate(bonds, 1 + len(atoms))}
    atom_bonds = {atom: [] for atom in atoms}
    atom_rings = {atom: [] for atom in atoms}
    for (u, v), token in bond_ids.items():
        link(atom_ids[u], atom_ids[v], 2)
        for atom in (u, v):
            link(atom_ids[atom], token, 3)
            atom_bonds[atom].append(token)
    for token, ring in enumerate(rings, 1 + len(atoms) + len(bonds)):
        for i, u in enumerate(ring):
            v = ring[i - 1]
            link(atom_ids[u], token, 5)
            link(bond_ids[min(u, v), max(u, v)], token, 5)
            atom_rings[u].append(token)
    for atom in atoms:
        for i, j in combinations(atom_bonds[atom], 2):
            link(i, j, 4)
        for i, j in combinations(atom_rings[atom], 2):
            link(i, j, 6)
    return torch.tensor(tokens, dtype=torch.long), torch.frombuffer(rel, dtype=torch.uint8)


class _TokenDataset(Dataset):
    """Keep cached topology in two contiguous tensors shared by loader workers."""

    def __init__(self, dataset):
        self.dataset = dataset
        tokens, relations = [], []
        self.offsets = [(0, 0)]
        for i in range(len(dataset)):
            graph = dataset[i]
            token, rel = _token_graph(graph.x[:, 0].tolist(), graph.edge_index.t().tolist())
            tokens.append(token)
            relations.append(rel)
            t, r = self.offsets[-1]
            self.offsets.append((t + len(token), r + len(rel)))
        self.tokens = torch.cat(tokens)
        self.relations = torch.cat(relations)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        graph = copy(self.dataset[index])
        t, r = self.offsets[index]
        end_t, end_r = self.offsets[index + 1]
        graph.unified_tokens = self.tokens[t:end_t]
        graph.unified_rel = self.relations[r:end_r]
        return graph


def attach_inputs(input_root, sidecar, data):
    """Precompute topology for the shuffled training stream."""
    return replace(data, train=_TokenDataset(data.train))


def _batch_tokens(batch):
    # The shared loader uses PyG's contiguous atom and edge blocks per graph.
    counts = batch.ptr.cpu() if getattr(batch, "ptr", None) is not None else torch.tensor([0, len(batch.x)])
    edge_index = batch.edge_index.cpu()
    edge_graph = torch.bucketize(edge_index[0], counts[1:], right=True)
    edge_counts = torch.bincount(edge_graph, minlength=len(counts) - 1)
    edge_ptr = F.pad(edge_counts.cumsum(0), (1, 0))

    if hasattr(batch, "unified_tokens"):
        tokens, rel = batch.unified_tokens.cpu(), batch.unified_rel.cpu()
        token_counts = batch._slice_dict["unified_tokens"].diff()
    else:
        atomic_numbers = batch.x[:, 0].tolist()
        edges = edge_index.t().tolist()
        graphs = [
            _token_graph(atomic_numbers[a:b], [(u - a, v - a) for u, v in edges[e:f]])
            for a, b, e, f in zip(counts[:-1].tolist(), counts[1:].tolist(),
                                  edge_ptr[:-1].tolist(), edge_ptr[1:].tolist())
        ]
        tokens = torch.cat([token for token, _ in graphs])
        rel = torch.cat([rel for _, rel in graphs])
        token_counts = torch.tensor([len(token) for token, _ in graphs])

    size, width = len(token_counts), int(token_counts.max())
    graph_ids = torch.arange(size)
    token_graph = torch.repeat_interleave(graph_ids, token_counts)
    local = torch.arange(len(tokens)) - (token_counts.cumsum(0) - token_counts)[token_graph]
    slots = token_graph * width + local

    kinds = tokens[:, 0]
    feature_rows = tokens[:, 1]
    atom, bond, ring = kinds == 1, kinds == 2, kinds == 3
    types = torch.full((size * width,), -1, dtype=torch.long)
    types[slots] = kinds

    pair_counts = token_counts.square()
    pair_graph = torch.repeat_interleave(graph_ids, pair_counts)
    local_pair = torch.arange(len(rel)) - (pair_counts.cumsum(0) - pair_counts)[pair_graph]
    span = token_counts[pair_graph]
    dense = torch.full((size, width, width), 7, dtype=torch.uint8)
    dense[pair_graph, local_pair // span, local_pair % span] = rel

    return (
        types.view(size, width), dense,
        slots[atom], counts[token_graph[atom]] + feature_rows[atom],
        slots[bond], edge_ptr[token_graph[bond]] + feature_rows[bond],
        slots[ring], feature_rows[ring],
        slots[kinds < 2], slots[kinds >= 2],
    )


def prepare_batch(batch, *, training):
    # The kernel transfers execution_layout recursively, including addon tensors.
    batch.execution_layout = {**getattr(batch, "execution_layout", {}), MODE: _batch_tokens(batch)}
    return batch


class UnifiedTokenBlock(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.entity_ffn = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.incidence_ffn = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x, bias, entity, higher):
        size, length, width = x.shape
        q, k, v = self.qkv(self.attention_norm(x)).view(
            size, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.attention_out(attended.transpose(1, 2).reshape(size, length, width))
        flat = self.ffn_norm(x).flatten(0, 1)
        update = torch.zeros_like(flat)
        update.index_copy_(0, entity, self.entity_ffn(flat.index_select(0, entity)))
        update.index_copy_(0, higher, self.incidence_ffn(flat.index_select(0, higher)))
        return x + update.view_as(x)


class UnifiedTokenGT(nn.Module):
    accepts_prepared_batch = True

    def __init__(self, d_model=256, num_heads=8, num_layers=8, ffn_hidden=640):
        super().__init__()
        self.atom_encoder = AtomEncoder(d_model)
        self.bond_encoder = BondEncoder(d_model)
        self.ring_encoder = nn.Embedding(10, d_model)
        self.virtual_token = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.virtual_token, std=d_model ** -0.5)
        self.type_encoder = nn.Embedding(4, d_model)
        self.rel_bias = nn.Embedding(8, num_heads)
        with torch.no_grad():
            self.rel_bias.weight.zero_()
            self.rel_bias.weight[7].fill_(-0.5)
        self.blocks = nn.ModuleList(
            UnifiedTokenBlock(d_model, num_heads, ffn_hidden) for _ in range(num_layers)
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(3 * d_model), nn.Linear(3 * d_model, d_model),
            nn.GELU(), nn.Linear(d_model, 1),
        )

    def forward(self, batch):
        layout = getattr(batch, "execution_layout", {})
        inputs = layout[MODE] if MODE in layout else _batch_tokens(batch)
        (types, rel, atom, atom_rows, bond, bond_rows, ring, sizes, entity, higher) = (
            value.to(batch.x.device) for value in inputs
        )
        x = self.type_encoder(types.clamp_min(0))
        size, length, width = x.shape
        content = x.new_zeros(size * length, width)
        content[::length] = self.virtual_token
        content.index_copy_(0, atom, self.atom_encoder(batch.x[atom_rows].long()))
        content.index_copy_(0, bond, self.bond_encoder(batch.edge_attr[bond_rows].long()))
        content.index_copy_(0, ring, self.ring_encoder(sizes.clamp(0, 9)))
        x = x + content.view_as(x)

        bias = self.rel_bias(rel.long()).permute(0, 3, 1, 2)
        bias = bias.masked_fill(types[:, None, None, :] < 0, -1e9)
        for block in self.blocks:
            x = block(x, bias, entity, higher)
        atom_mask, bond_mask = (types == 1).unsqueeze(-1), (types == 2).unsqueeze(-1)
        atom_mean = (x * atom_mask).sum(1) / atom_mask.sum(1).clamp_min(1)
        bond_mean = (x * bond_mask).sum(1) / bond_mask.sum(1).clamp_min(1)
        return self.readout(torch.cat((x[:, 0], atom_mean, bond_mean), dim=-1)).squeeze(-1)


def construct_family_model(recipe, state):
    return UnifiedTokenGT()


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != MODE:
        raise ValueError("Unknown unified token GT mode")
    return FamilyModePolicy(
        construct=construct_family_model, prepare_batch=prepare_batch, attach_inputs=attach_inputs,
        objective_name="degree_bond_local_ema999", standalone_model=True, extra_batch_fields=(),
    )
