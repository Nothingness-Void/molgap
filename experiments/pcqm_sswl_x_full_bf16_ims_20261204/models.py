"""Dual-axis SSWL-x, preserving the archived 500K checkpoint layout."""
import torch
from torch import nn
import torch.nn.functional as F

SSWL_DROP = 0.10
# name -> (node width d, pair width p, depth, node FFN hidden). Ratios kept: FFN = 9 d, p = 3 d / 16.
SSWL_CONFIGS = {"small": (128, 24, 6, 1152), "m": (192, 32, 8, 1728), "x": (256, 48, 8, 2304)}
SSWL_ATOMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)
BOND_CODES = 1 + 5 * 6 * 2


class PairLayer(nn.Module):
    def __init__(self, dual, d, p, ffn):
        super().__init__()
        self.p = p
        self.norm = nn.LayerNorm(p)
        self.pair = nn.Linear(2 * p, p)
        self.node_norm = nn.LayerNorm(d)
        self.node_input = nn.Linear(2 * p, d)
        self.virtual = nn.Linear(d + p, d)
        self.node_ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ffn),
                                      nn.GELU(approximate="tanh"), nn.Linear(ffn, d))
        self.endpoints = nn.Linear(d, 2 * p, bias=False)
        self.broadcast = nn.Linear(d, p, bias=False)
        # Extra hidden units in the control replace the second-axis weights.
        hidden = 2 * p if dual else 2 * p + p // 2
        self.ffn = nn.Sequential(nn.LayerNorm(p), nn.Linear(p, hidden),
                                 nn.GELU(approximate="tanh"), nn.Linear(hidden, p))
        self.axis2 = nn.Linear(p, p, bias=False) if dual else None

    def forward(self, h, nodes, adjacency, pair_mask, node_mask, node_count):
        z = self.norm(h) * pair_mask
        n = z.shape[1]
        pair_mean = z.sum((1, 2)) / node_count.square()
        diagonal = z.diagonal(dim1=1, dim2=2).transpose(1, 2)
        row_mean = z.sum(2) / node_count.unsqueeze(-1)
        node_mean = (self.node_norm(nodes) * node_mask).sum(1) / node_count
        virtual = self.virtual(torch.cat((node_mean, pair_mean), dim=-1))
        if self.training:
            keep = (torch.rand((len(h), 1, 1), device=h.device) >= SSWL_DROP) / (1 - SSWL_DROP)
            keep = keep.to(h.dtype)
        else:
            keep = 1.0
        node_update = self.node_input(torch.cat((diagonal, row_mean), dim=-1)) + virtual[:, None]
        nodes = (nodes + node_update * keep) * node_mask
        nodes = (nodes + self.node_ffn(nodes) * keep) * node_mask
        end_u, end_v = self.endpoints(nodes).chunk(2, dim=-1)

        local_u = torch.bmm(adjacency, z.flatten(2)).view_as(z)
        update = self.pair(torch.cat((z, local_u), dim=-1))
        if self.axis2 is not None:
            local_v = torch.bmm(adjacency, z.transpose(1, 2).reshape(-1, n, n * self.p))
            update = update + self.axis2(local_v.view_as(z).transpose(1, 2))
        keep = keep.unsqueeze(-1) if self.training else keep
        update = update + end_u[:, :, None] + end_v[:, None, :] + self.broadcast(virtual)[:, None, None]
        h = (h + F.gelu(update, approximate="tanh") * keep) * pair_mask
        return (h + self.ffn(h) * keep) * pair_mask, nodes


class SSWL(nn.Module):
    def __init__(self, arm, config="small"):
        super().__init__()
        SSWL_WIDTH, SSWL_PAIR, SSWL_DEPTH, ffn = SSWL_CONFIGS[config]
        self.atom = nn.Embedding(sum(SSWL_ATOMS), SSWL_WIDTH)
        offsets = [sum(SSWL_ATOMS[:index]) for index in range(len(SSWL_ATOMS))]
        self.register_buffer("atom_offsets", torch.tensor(offsets))
        self.diagonal = nn.Linear(SSWL_WIDTH, SSWL_PAIR)
        self.bond = nn.Embedding(BOND_CODES, SSWL_PAIR, padding_idx=0)
        self.distance = nn.Embedding(10, SSWL_PAIR)
        self.bond_gate = nn.Embedding(BOND_CODES, 1, padding_idx=0)
        nn.init.ones_(self.bond_gate.weight[1:])
        self.readout = nn.Sequential(nn.LayerNorm(SSWL_WIDTH + SSWL_PAIR),
                                     nn.Linear(SSWL_WIDTH + SSWL_PAIR, SSWL_WIDTH),
                                     nn.GELU(approximate="tanh"), nn.Linear(SSWL_WIDTH, 1))
        # Parameter matching changes allocation size. Isolate each layer's seed
        # so the same-shape projections start identically across arms.
        with torch.random.fork_rng(devices=[]):
            seed = torch.initial_seed()
            self.layers = nn.ModuleList()
            for index in range(SSWL_DEPTH):
                torch.random.default_generator.manual_seed(seed + index + 1)
                self.layers.append(PairLayer(arm == "dual", SSWL_WIDTH, SSWL_PAIR, ffn))

    def forward(self, atom, bond, distance, valid):
        node_mask = valid.unsqueeze(-1)
        pair_valid = valid[:, :, None] & valid[:, None, :]
        pair_mask = pair_valid.unsqueeze(-1)
        node_count = valid.sum(1, keepdim=True)
        nodes = self.atom(atom.long() + self.atom_offsets).sum(dim=-2) * node_mask
        eye = torch.eye(atom.shape[1], dtype=torch.bool, device=atom.device)[None, :, :, None]
        bond = bond.long()
        off_diag = self.bond(bond) + self.distance(distance.long())
        diagonal = self.diagonal(nodes)
        # Keep the large residual streams in autocast precision. FP32 inference
        # uses the original arithmetic and checkpoint representation.
        nodes = nodes.to(diagonal.dtype)
        h = torch.where(eye, diagonal[:, :, None], off_diag.to(diagonal.dtype)) * pair_mask
        adjacency = self.bond_gate(bond).squeeze(-1) * (bond != 0) * pair_valid
        for layer in self.layers:
            h, nodes = layer(h, nodes, adjacency, pair_mask, node_mask, node_count)
        node_mean = nodes.sum(1) / node_count
        pair_mean = h.sum((1, 2)) / node_count.square()
        return self.readout(torch.cat((node_mean, pair_mean), dim=-1)).squeeze(-1)
