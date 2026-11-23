"""GPS++-style pure 2D MPNN: atom, bond and molecule states with direct bond-molecule paths, no attention."""
from __future__ import annotations

import torch
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch import nn

NUM_LAYERS = 12
D_NODE = 192  # frozen in protocol.md; multiple of 8, ratio d_n:d_e:d_g = 4:2:1
RWSE_STEPS = 16
EXPANSION = 2


def _mlp(width_in: int, width_out: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(width_in), nn.Linear(width_in, EXPANSION * width_out), nn.GELU(),
                         nn.Linear(EXPANSION * width_out, width_out))


def _sum_into(index: torch.Tensor, values: torch.Tensor, size: int) -> torch.Tensor:
    out = values.new_zeros((size, values.shape[-1]))
    out.index_add_(0, index, values)  # same deterministic primitive as BondLocal
    return out


def _rwse(layout: dict) -> torch.Tensor:
    """diag(P^k), k=1..RWSE_STEPS, P = D^-1 A, from the CPU-prepared dense layout (no cache, no 3D, no sync)."""
    with torch.no_grad():
        graphs, size = layout["batch_size"], layout["max_nodes"]
        graph, src, dst = layout["edges"]
        adj = torch.zeros((graphs, size, size), dtype=torch.float32, device=graph.device)
        adj[graph, src, dst] = 1.0
        trans = adj / adj.sum(-1, keepdim=True).clamp_min(1.0)
        walk, diags = trans, []
        for step in range(RWSE_STEPS):
            if step:
                walk = torch.bmm(walk, trans)
            diags.append(torch.diagonal(walk, dim1=-2, dim2=-1))
        return torch.stack(diags, -1).reshape(graphs * size, RWSE_STEPS)[layout["flat_index"]]


class GPSPPLayer(nn.Module):
    def __init__(self, d_n: int, d_e: int, d_g: int) -> None:
        super().__init__()
        self.bond = _mlp(2 * d_n + d_e + d_g, d_e)
        self.atom = _mlp(2 * d_n + 2 * d_e + d_g, d_n)
        self.mol = _mlp(d_g + d_n + d_e, d_g)

    def forward(self, x, e, g, edge_index, graph_of_atom, graph_of_bond):
        src, dst = edge_index[0], edge_index[1]
        e_new = e + self.bond(torch.cat((x[src], x[dst], e, g[graph_of_bond]), -1))
        n = x.shape[0]
        nb = _sum_into(dst, x[src], n)
        x_new = x + self.atom(torch.cat((x, _sum_into(dst, e_new, n), _sum_into(src, e_new, n), nb,
                                         g[graph_of_atom]), -1))
        graphs = g.shape[0]
        g_new = g + self.mol(torch.cat((g, _sum_into(graph_of_atom, x_new - x, graphs),
                                        _sum_into(graph_of_bond, e_new - e, graphs)), -1))
        return x_new, e_new, g_new


class GPSPPMPNN(nn.Module):
    accepts_prepared_batch = True

    def __init__(self, d_n: int = D_NODE, num_layers: int = NUM_LAYERS) -> None:
        super().__init__()
        d_e, d_g = d_n // 2, d_n // 4
        self.atom_encoder = AtomEncoder(d_n)
        self.bond_encoder = BondEncoder(d_e)
        self.rwse = nn.Linear(RWSE_STEPS, d_n)
        self.g_init = nn.Parameter(torch.zeros(d_g))
        self.g_proj = nn.Linear(d_n, d_g)
        self.layers = nn.ModuleList(GPSPPLayer(d_n, d_e, d_g) for _ in range(num_layers))
        self.readout = nn.Sequential(nn.LayerNorm(d_g + 2 * d_n), nn.Linear(d_g + 2 * d_n, d_n), nn.GELU(),
                                     nn.Linear(d_n, 1))

    def forward(self, batch) -> torch.Tensor:
        batch_idx, edge_index, layout = batch.batch, batch.edge_index, batch.execution_layout
        graphs = layout["batch_size"]
        x = self.atom_encoder(batch.x.long()) + self.rwse(_rwse(layout))
        e = self.bond_encoder(batch.edge_attr.long())
        counts = layout["mask"].sum(1, keepdim=True).to(x.dtype)
        g = self.g_init + self.g_proj(_sum_into(batch_idx, x, graphs) / counts)
        graph_of_bond = batch_idx[edge_index[0]]
        for layer in self.layers:
            x, e, g = layer(x, e, g, edge_index, batch_idx, graph_of_bond)
        mean = _sum_into(batch_idx, x, graphs) / counts
        total = _sum_into(batch_idx, x, graphs)
        return self.readout(torch.cat((g, mean, total), -1)).squeeze(-1)


def construct_family_model(recipe, state):
    return GPSPPMPNN()


def policy(mode):
    from .family_training_policy import FamilyModePolicy

    if mode != "gpspp_mpnn":
        raise ValueError("Unknown GPS++ MPNN mode")
    return FamilyModePolicy(
        standalone_model=True,
        construct=construct_family_model,
        objective_name="degree_bond_local_ema999",
    )
