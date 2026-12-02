"""Full-capacity PPGN and SSWL, copied unchanged from the accepted 100K screens
(branch archive: experiments/pcqm_ppgn_fullcap_100k_20261202/run_ppgn.py and
experiments/pcqm_sswl_fullcap_100k_20261202/model.py). Only two edits:
module constants carry a family prefix so one file holds both models, and PPGN
accepts the shared (atom, bond, distance, valid) input tuple of run.py."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# ---- PPGN: aligned channel contraction (matmul) vs row/column means (separable) ----
PPGN_ARMS = ("matmul", "separable")
PPGN_WIDTH, PPGN_DEPTH, PPGN_MIX, PPGN_DIAG = 160, 6, 64, 1024
PPGN_DROP = 0.10
PPGN_ATOMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)


class PairBlock(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.operands = nn.Linear(PPGN_WIDTH, 2 * PPGN_MIX)
        self.project = nn.Linear(PPGN_MIX, PPGN_WIDTH)
        self.node_update = nn.Sequential(nn.Linear(PPGN_WIDTH, PPGN_DIAG), nn.ReLU(),
                                         nn.Linear(PPGN_DIAG, PPGN_WIDTH))
        self.norm = nn.LayerNorm(PPGN_WIDTH)

    def forward(self, x, mask, inv_n):
        normalized = self.norm(x)
        left, right = (self.operands(normalized).relu() * mask).chunk(2, dim=-1)
        if self.arm == "matmul":
            mixed = torch.einsum("bcij,bcjk->bcik", left.movedim(-1, 1),
                                 right.movedim(-1, 1)).movedim(1, -1) * inv_n
        else:
            mixed = (left.sum(2, keepdim=True) * inv_n) * (right.sum(1, keepdim=True) * inv_n)
        update = self.project(mixed.contiguous())
        diagonal = normalized.diagonal(dim1=1, dim2=2).transpose(1, 2)
        update.diagonal(dim1=1, dim2=2).transpose(1, 2).add_(self.node_update(diagonal))
        if self.training:
            keep = torch.rand((len(x), 1, 1, 1), device=x.device) >= PPGN_DROP
            update = update * (keep / (1 - PPGN_DROP))
        return x + update * mask


class PPGN(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.atom = nn.Embedding(sum(PPGN_ATOMS), PPGN_WIDTH)
        self.register_buffer("atom_offsets", torch.tensor(np.cumsum((0, *PPGN_ATOMS[:-1]))))
        self.bond = nn.Embedding(61, PPGN_WIDTH, padding_idx=0)
        self.distance = nn.Embedding(10, PPGN_WIDTH)
        self.indicator = nn.Parameter(torch.zeros(PPGN_WIDTH))
        self.blocks = nn.ModuleList(PairBlock(arm) for _ in range(PPGN_DEPTH))
        self.readout = nn.Sequential(nn.Linear(2 * PPGN_WIDTH, PPGN_WIDTH), nn.ReLU(),
                                     nn.Linear(PPGN_WIDTH, 1))

    def forward(self, atoms, bond, distance, valid):
        n = atoms.shape[1]
        diagonal = torch.eye(n, device=atoms.device, dtype=torch.bool)[None, :, :, None]
        mask = (valid[:, :, None] & valid[:, None, :]).unsqueeze(-1)
        count = valid.sum(1).to(torch.float32)
        inv_n = count.reciprocal()[:, None, None, None]
        atom = self.atom(atoms.long() + self.atom_offsets).sum(-2)
        off = self.bond(bond.int()) + self.distance(distance.int()) + self.indicator
        x = torch.where(diagonal, atom[:, :, None, :], off) * mask
        for block in self.blocks:
            x = block(x, mask, inv_n)
        diagonal_sum = x.diagonal(dim1=1, dim2=2).sum(-1)
        off_sum = (x * ~diagonal).sum((1, 2))
        off_count = (count * (count - 1)).clamp_min(1)
        pooled = torch.cat((diagonal_sum / count[:, None], off_sum / off_count[:, None]), dim=-1)
        return self.readout(pooled).squeeze(-1)


# ---- SSWL: bond-local pair updates along one axis (single) or both axes (dual) ----
SSWL_ARMS = ("dual", "single")
SSWL_WIDTH, SSWL_PAIR, SSWL_DEPTH, SSWL_NODE_FFN, SSWL_DROP = 128, 24, 6, 1152, 0.10
SSWL_ATOMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)
BOND_CODES = 1 + 5 * 6 * 2


class PairLayer(nn.Module):
    def __init__(self, dual):
        super().__init__()
        p, d = SSWL_PAIR, SSWL_WIDTH
        self.norm = nn.LayerNorm(p)
        self.pair = nn.Linear(2 * p, p)
        self.node_norm = nn.LayerNorm(d)
        self.node_input = nn.Linear(2 * p, d)
        self.virtual = nn.Linear(d + p, d)
        self.node_ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, SSWL_NODE_FFN),
                                      nn.GELU(approximate="tanh"), nn.Linear(SSWL_NODE_FFN, d))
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
        else:
            keep = 1.0
        node_update = self.node_input(torch.cat((diagonal, row_mean), dim=-1)) + virtual[:, None]
        nodes = (nodes + node_update * keep) * node_mask
        nodes = (nodes + self.node_ffn(nodes) * keep) * node_mask
        end_u, end_v = self.endpoints(nodes).chunk(2, dim=-1)

        local_u = torch.bmm(adjacency, z.flatten(2)).view_as(z)
        update = self.pair(torch.cat((z, local_u), dim=-1))
        if self.axis2 is not None:
            local_v = torch.bmm(adjacency, z.transpose(1, 2).reshape(-1, n, n * SSWL_PAIR))
            update = update + self.axis2(local_v.view_as(z).transpose(1, 2))
        keep = keep.unsqueeze(-1) if self.training else keep
        update = update + end_u[:, :, None] + end_v[:, None, :] + self.broadcast(virtual)[:, None, None]
        h = (h + F.gelu(update, approximate="tanh") * keep) * pair_mask
        return (h + self.ffn(h) * keep) * pair_mask, nodes


class SSWL(nn.Module):
    def __init__(self, arm):
        super().__init__()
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
                self.layers.append(PairLayer(arm == "dual"))

    def forward(self, atom, bond, distance, valid):
        node_mask = valid.unsqueeze(-1)
        pair_valid = valid[:, :, None] & valid[:, None, :]
        pair_mask = pair_valid.unsqueeze(-1)
        node_count = valid.sum(1, keepdim=True)
        nodes = self.atom(atom.long() + self.atom_offsets).sum(dim=-2) * node_mask
        eye = torch.eye(atom.shape[1], dtype=torch.bool, device=atom.device)[None, :, :, None]
        bond = bond.long()
        off_diag = self.bond(bond) + self.distance(distance.long())
        h = torch.where(eye, self.diagonal(nodes)[:, :, None], off_diag) * pair_mask
        adjacency = self.bond_gate(bond).squeeze(-1) * (bond != 0) * pair_valid
        for layer in self.layers:
            h, nodes = layer(h, nodes, adjacency, pair_mask, node_mask, node_count)
        node_mean = nodes.sum(1) / node_count
        pair_mean = h.sum((1, 2)) / node_count.square()
        return self.readout(torch.cat((node_mean, pair_mean), dim=-1)).squeeze(-1)
