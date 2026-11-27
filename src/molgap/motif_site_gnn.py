"""Pure-2D motif graph with directed attachment-site attention bias."""
from array import array
from collections import deque
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data
MODE = "motif_site_gnn"
WIDTH, HEADS, DIST_CAP = 256, 8, 8


def _decompose_motifs(n_nodes, edge_index, edge_attr):
    bonds = {}
    for (a, b), (kind, _, conjugated) in zip(edge_index.t().tolist(), edge_attr.tolist()):
        if a != b:
            bonds[min(a, b), max(a, b)] = (kind == 3, kind in (1, 3) or conjugated == 1)
    neighbors = [[] for _ in range(n_nodes)]
    aromatic = set()
    for (a, b), (is_aromatic, _) in sorted(bonds.items()):
        neighbors[a].append(b)
        neighbors[b].append(a)
        if is_aromatic:
            aromatic.update((a, b))

    rings, ring_bonds = set(), set()
    for a, b in sorted(bonds):
        # Alternate shortest paths give chordless cycles, including tied paths.
        distance = {a: 0}
        paths = deque([(a,)])
        while paths:
            path = paths.popleft()
            u = path[-1]
            if u == b:
                rings.add(tuple(sorted(path)))
                ring_bonds.add((a, b))
                ring_bonds.update(tuple(sorted(edge)) for edge in zip(path, path[1:]))
            elif len(path) < 8 and len(path) <= distance.get(b, 8):
                for v in neighbors[u]:
                    if (u, v) != (a, b) and len(path) <= distance.get(v, 8):
                        distance[v] = len(path)
                        paths.append((*path, v))

    motifs = [set(ring) for ring in sorted(rings)]
    ring_atoms = set().union(*motifs)
    remaining = [[] for _ in range(n_nodes)]
    for a, b in sorted(bonds.keys() - ring_bonds):
        remaining[a].append(b)
        remaining[b].append(a)
    visited = set()
    for a in range(n_nodes):
        if a in visited or (a in ring_atoms and not remaining[a]):
            continue
        component, queue = {a}, [a]
        for u in queue:
            for v in remaining[u]:
                if v not in component:
                    component.add(v)
                    queue.append(v)
        visited.update(component)
        motifs.append(component)
    count = len(motifs)
    owners = [[] for _ in range(n_nodes)]
    incidence = []
    for i, members in enumerate(motifs):
        for atom in sorted(members):
            owners[atom].append(i)
            incidence.append((i, atom))

    adjacent = [set() for _ in motifs]
    sites = {}
    shared = {}
    conjugated_pairs = set()
    for atom, membership in enumerate(owners):
        for i in membership:
            for j in membership:
                if i != j:
                    adjacent[i].add(j)
                    sites.setdefault((i, j), set()).add(atom)
                    shared[i, j] = shared.get((i, j), 0) + 1
                    if atom in aromatic:
                        conjugated_pairs.add((i, j))
    for (a, b), (_, conjugated) in bonds.items():
        for i in owners[a]:
            for j in owners[b]:
                if b in motifs[i] or a in motifs[j]:
                    continue
                adjacent[i].add(j)
                adjacent[j].add(i)
                sites.setdefault((i, j), set()).add(a)
                sites.setdefault((j, i), set()).add(b)
                if conjugated:
                    conjugated_pairs.update(((i, j), (j, i)))
    types = []
    for i in range(count):
        distances, queue = {i: 0}, [i]
        for u in queue:
            if distances[u] < DIST_CAP - 1:
                for v in adjacent[u]:
                    if v not in distances:
                        distances[v] = distances[u] + 1
                        queue.append(v)
        types.extend((distances.get(j, DIST_CAP), min(shared.get((i, j), 0), 2),
                      int((i, j) in conjugated_pairs)) for j in range(count))
    attachments = [(i * count + j, atom) for (i, j), atoms in sorted(sites.items())
                   for atom in sorted(atoms)]
    motif_sites = sorted({(i, atom) for (i, _), atoms in sites.items() for atom in atoms})
    return count, incidence, motif_sites, attachments, types


def _pack(records):
    sizes, incidence, sites, attachments, pairs = (array(code) for code in "iiiiB")
    for count, members, boundary, directed, types in records:
        sizes.extend((count, len(members), len(boundary), len(directed)))
        for storage, rows in zip((incidence, sites, attachments, pairs),
                                 (members, boundary, directed, types)):
            for row in rows:
                storage.extend(row)
    return {
        name: (torch.frombuffer(storage, dtype=dtype).view(-1, width) if storage
               else torch.empty((0, width), dtype=dtype))
        for name, storage, dtype, width in (
            ("sizes", sizes, torch.int32, 4), ("incidence", incidence, torch.int32, 2),
            ("sites", sites, torch.int32, 2), ("attachments", attachments, torch.int32, 2),
            ("types", pairs, torch.uint8, 3),
        )
    }


class _MotifData(Data):
    def __setattr__(self, key, value):
        # The family development cache keeps execution_layout and drops extra fields.
        if key == "execution_layout" and "motif_record" in self and "motif" not in value:
            value = {**value, "motif_record": self.motif_record}
        super().__setattr__(key, value)


class _MotifDataset(Dataset):
    def __init__(self, graphs):
        self.graphs = graphs
        self.records = _pack(_decompose_motifs(g.num_nodes, g.edge_index, g.edge_attr) for g in graphs)
        sizes = self.records["sizes"].long()
        lengths = torch.cat((sizes[:, 1:], sizes[:, :1].square()), dim=1)
        self.offsets = F.pad(lengths.cumsum(0), (0, 0, 1, 0)).tolist()

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        graph = _MotifData(**self.graphs[index].to_dict())
        start, end = self.offsets[index:index + 2]
        graph.motif_record = {"sizes": self.records["sizes"][index:index + 1],
                              **{name: self.records[name][lo:hi] for name, lo, hi in
                                 zip(("incidence", "sites", "attachments", "types"), start, end)}}
        return graph


def attach_inputs(input_root, sidecar, data):
    return replace(data, train=_MotifDataset(data.train),
                   development=None if data.development is None else _MotifDataset(data.development))


def _raw_records(batch, ptr):
    edges, attr = batch.edge_index.cpu(), batch.edge_attr.cpu()
    graph = batch.batch.cpu()[edges[0]]
    order = graph.argsort(stable=True)
    lengths = graph.bincount(minlength=batch.num_graphs).tolist()
    for (lo, hi), arc, features in zip(zip(ptr[:-1].tolist(), ptr[1:].tolist()),
            edges[:, order].split(lengths, dim=1), attr[order].split(lengths)):
        yield _decompose_motifs(hi - lo, arc - lo, features)


def prepare_batch(batch, *, training=False):
    layout = dict(getattr(batch, "execution_layout", {}))
    if "motif" in layout:
        return batch
    record = layout.pop("motif_record", getattr(batch, "motif_record", None))
    ptr = batch.ptr.cpu()
    if record is None:
        record = _pack(_raw_records(batch, ptr))
    count, n_incidence, n_sites, n_attachments = record["sizes"].long().T
    graphs = torch.arange(len(count))
    width = int(count.max()) + 1
    motif_start = count.cumsum(0) - count
    pair_counts = count.square()
    pair_start = pair_counts.cumsum(0) - pair_counts

    def global_rows(name, lengths, offsets):
        rows = record[name].long()
        graph = graphs.repeat_interleave(lengths, output_size=len(rows))
        return rows[:, 0] + offsets[graph], rows[:, 1] + ptr[graph]

    motif_graph = graphs.repeat_interleave(count)
    motif_pos = motif_graph * width + torch.arange(len(motif_graph)) - motif_start[motif_graph] + 1
    types = record["types"].long()
    pair_graph = graphs.repeat_interleave(pair_counts, output_size=len(types))
    local = torch.arange(len(types)) - pair_start[pair_graph]
    m = count[pair_graph]
    i, j = local // m, local % m
    layout["motif"] = {
        "incidence": global_rows("incidence", n_incidence, motif_start),
        "sites": global_rows("sites", n_sites, motif_start),
        "attachments": global_rows("attachments", n_attachments, pair_start),
        "types": types,
        "pair_pos": (pair_graph * width + i + 1) * width + j + 1,
        "reverse": pair_start[pair_graph] + j * m + i,
        "motif_pos": motif_pos,
        "mask": torch.arange(width)[None, :] <= count[:, None],
    }
    batch.execution_layout = layout
    return batch


def _mean(values, index, size):
    sums = values.new_zeros(size, values.size(-1)).index_add_(0, index, values)
    counts = values.new_zeros(size).index_add_(0, index, values.new_ones(len(index)))
    return sums / counts.clamp_min(1).unsqueeze(-1)


class _LocalGINE(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.eps = nn.Parameter(torch.zeros(()))
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 384), nn.SiLU(), nn.Linear(384, WIDTH))

    def forward(self, node, bond, source, target):
        clean = self.norm(node)
        messages = (clean[source] + bond).relu()
        aggregate = torch.zeros_like(clean).index_add_(0, target, messages)
        return node + self.mlp((1 + self.eps) * clean + aggregate)


class _MotifBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.output = nn.Linear(WIDTH, WIDTH)
        self.ffn_norm = nn.LayerNorm(WIDTH)
        self.ffn_in = nn.Linear(WIDTH, 2 * 832)
        self.ffn_out = nn.Linear(832, WIDTH)

    def forward(self, motif, bias):
        batch, count, _ = motif.shape
        q, k, v = self.qkv(self.norm(motif)).view(
            batch, count, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4).unbind()
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        motif = motif + self.output(update.transpose(1, 2).reshape_as(motif))
        gate, value = self.ffn_in(self.ffn_norm(motif)).chunk(2, dim=-1)
        return motif + self.ffn_out(F.silu(gate) * value)


class MotifSiteGNN(nn.Module):
    accepts_prepared_batch = True

    def __init__(self):
        super().__init__()
        from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

        self.atom_encoder = AtomEncoder(WIDTH)
        self.bond_encoder = BondEncoder(WIDTH)
        self.local = nn.ModuleList(_LocalGINE() for _ in range(3))
        self.motif_proj = nn.Linear(WIDTH, WIDTH)
        self.site_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.attachment_proj = nn.Linear(WIDTH, 2 * HEADS, bias=False)
        self.distance_bias = nn.Embedding(DIST_CAP + 2, HEADS)
        self.shared_bias = nn.Embedding(3, HEADS)
        self.conj_bias = nn.Embedding(2, HEADS)
        self.virtual = nn.Parameter(torch.zeros(WIDTH))
        self.blocks = nn.ModuleList(_MotifBlock() for _ in range(6))
        self.readout = nn.Sequential(nn.LayerNorm(3 * WIDTH), nn.Linear(3 * WIDTH, WIDTH),
                                     nn.SiLU(), nn.Linear(WIDTH, 1))

    def forward(self, batch):
        if "motif" not in getattr(batch, "execution_layout", {}):
            batch = prepare_batch(batch).to(batch.x.device, "execution_layout")
        layout = batch.execution_layout["motif"]
        atom = self.atom_encoder(batch.x.long())
        bond = self.bond_encoder(batch.edge_attr.long())
        source, target = batch.edge_index
        for layer in self.local:
            atom = layer(atom, bond, source, target)

        mask = layout["mask"]
        size, width = mask.shape
        pos = layout["motif_pos"]
        motif_id, member = layout["incidence"]
        site_id, site_atom = layout["sites"]
        motif = self.motif_proj(_mean(atom[member], motif_id, len(pos)))
        motif = motif + self.site_proj(_mean(atom[site_atom], site_id, len(pos)))
        dense = motif.new_zeros(size * width, WIDTH).index_copy_(0, pos, motif)
        dense = dense.view(size, width, WIDTH)
        dense = torch.cat((self.virtual.expand(size, 1, WIDTH), dense[:, 1:]), dim=1)

        distance, shared, conj = layout["types"].T
        pair_id, attached_atom = layout["attachments"]
        site_bias = _mean(self.attachment_proj(atom)[attached_atom], pair_id, len(distance))
        left, right = site_bias.chunk(2, dim=-1)
        pair_bias = self.distance_bias(distance) + self.shared_bias(shared) + self.conj_bias(conj)
        pair_bias = pair_bias + left + right[layout["reverse"]]
        bias = self.distance_bias.weight[-1].expand(size * width * width, HEADS).clone()
        bias.index_copy_(0, layout["pair_pos"], pair_bias)
        bias = bias.view(size, width, width, HEADS).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf"))
        for layer in self.blocks:
            dense = layer(dense, bias)
        real = mask[:, 1:, None]
        motif_mean = (dense[:, 1:] * real).sum(1) / real.sum(1)
        atom_mean = _mean(atom, batch.batch, size)
        return self.readout(torch.cat((dense[:, 0], motif_mean, atom_mean), dim=-1)).squeeze(-1)


def construct_family_model(recipe, state):
    return MotifSiteGNN()


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != MODE:
        raise ValueError("Unknown motif-site GNN mode")
    return FamilyModePolicy(construct=construct_family_model, prepare_batch=prepare_batch,
                            attach_inputs=attach_inputs, objective_name="degree_bond_local_ema999",
                            standalone_model=True, extra_batch_fields=())
