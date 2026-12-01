import torch
from torch import nn
import torch.nn.functional as F


WIDTH = 16
DEPTH = 6
ARMS = ("sswl_dual_axis", "sswl_single_axis")
ATOM_SIZES = (119, 4, 12, 12, 10, 6, 6, 2, 2)
BOND_CODES = 1 + 5 * 6 * 2


class PairLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.pair = nn.Linear(2 * width, width)
        self.diag = nn.Linear(width, 2 * width, bias=False)
        self.graph = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                 nn.GELU(approximate="tanh"), nn.Linear(2 * width, width))

    def forward(self, h, adjacency, pair_mask, pair_count, axis2):
        z = self.norm(h) * pair_mask
        n = z.shape[1]
        diagonal = z.diagonal(dim1=1, dim2=2).transpose(1, 2)
        end_u, end_v = self.diag(diagonal).chunk(2, dim=-1)
        graph = self.graph(z.sum((1, 2)) / pair_count)
        local_u = torch.bmm(adjacency, z.flatten(2)).view_as(z)
        update = self.pair(torch.cat((z, local_u), dim=-1))
        if axis2 is not None:
            local_v = torch.bmm(adjacency, z.transpose(1, 2).reshape(-1, n, n * z.shape[-1]))
            update = update + axis2(local_v.view_as(z).transpose(1, 2))
        h = (h + F.gelu(update + end_u[:, :, None] + end_v[:, None, :] + graph[:, None, None],
                       approximate="tanh")) * pair_mask
        return (h + self.ffn(h)) * pair_mask


class SSWL(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        self.atom = nn.Embedding(sum(ATOM_SIZES), WIDTH)
        offsets = [sum(ATOM_SIZES[:index]) for index in range(len(ATOM_SIZES))]
        self.register_buffer("atom_offsets", torch.tensor(offsets))
        self.bond = nn.Embedding(BOND_CODES, WIDTH, padding_idx=0)
        self.distance = nn.Embedding(10, WIDTH)
        self.diagonal = nn.Parameter(torch.zeros(WIDTH))
        self.bond_gate = nn.Embedding(BOND_CODES, 1, padding_idx=0)
        nn.init.ones_(self.bond_gate.weight[1:])
        self.layers = nn.ModuleList(PairLayer(WIDTH) for _ in range(DEPTH))
        self.readout = nn.Sequential(nn.Linear(2 * WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, 1))
        self.axis2 = (nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in self.layers)
                      if arm == "sswl_dual_axis" else [None] * DEPTH)

    def forward(self, atom, bond, distance, valid):
        pair_mask = (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
        node_count = valid.sum(1, keepdim=True)
        pair_count = node_count.square()
        atom_state = self.atom(atom.long() + self.atom_offsets).sum(dim=-2)
        eye = torch.eye(atom.shape[1], dtype=torch.bool, device=atom.device)[None, :, :, None]
        off_diag = self.bond(bond.long()) + self.distance(distance.long())
        h = torch.where(eye, atom_state[:, :, None] + self.diagonal, off_diag) * pair_mask
        adjacency = self.bond_gate(bond.long()).squeeze(-1) * (bond != 0)
        for layer, axis2 in zip(self.layers, self.axis2):
            h = layer(h, adjacency, pair_mask, pair_count, axis2)
        diag_mean = h.diagonal(dim1=1, dim2=2).sum(-1) / node_count
        pair_mean = h.sum((1, 2)) / pair_count
        return self.readout(torch.cat((diag_mean, pair_mean), dim=-1)).squeeze(-1)
