"""Primitive-keyed atom attention (PKA) and its token-keyed control, pure 2D.

Both arms take the loader tuple of the PPGN/SSWL screens: (atom [B,n,9] uint8 OGB features, bond [B,n,n] uint8 code
1 + type*12 + stereo*2 + conjugated (0 = no bond), distance [B,n,n] uint8 shortest path capped at 8, 9 = unreachable,
valid [B,n] bool). No coordinates, no RDKit, no pair state: the only n x n object is the fixed distance table.

arm "primitive": atoms are the only queries. Keys/values come from two kinds of chemical primitive that are
  rebuilt in every layer from the current atom states and never updated by attention:
    bond token (u,v):  E_bond[code] + W [LN h_u + LN h_v | |LN h_u - LN h_v|]
    group token (c):   W [LN h_c + sum over bonded j of gate(code_cj) * W_n LN h_j]
  (the group token is the radius-1 environment of c: a functional group is a typed radius-1 environment).
  Heads 0..3 softmax over the bond tokens of the molecule, heads 4..7 over its group tokens; each kind has its own
  key/value maps and a learned bias on (shortest-path distance of the atom to the primitive).
arm "atom": same heads, same two softmaxes, same distance bias and query/output maps, but keys/values come from the
  atoms themselves (own maps per module), and bond information is only an additive bias on bonded atom pairs
  (E_bias[code] per head). Bond type stays reachable; bonds and groups are not key/value carriers. Parameters are
  matched by widening the feed-forward layer.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ATOMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
WIDTH, DEPTH, HEADS, FFN, DROP = 256, 6, 8, 512, 0.10
HEAD_DIM = WIDTH // HEADS
KIND_HEADS = HEADS // 2          # heads 0..3: first kind (bonds / atom module A), heads 4..7: second kind (groups / atom module B)
KV = KIND_HEADS * HEAD_DIM       # key/value width per kind
CODES, DIST = 61, 10
ARMS = ("primitive", "atom")


def drop_path(x, training, draw=None):
    if not training:
        return x
    if draw is None:
        draw = torch.rand((len(x),) + (1,) * (x.dim() - 1), device=x.device)
    keep = draw >= DROP
    return x * (keep / (1 - DROP))


class Context:
    """Per-batch structure shared by all layers: padded bond-token list and atom-to-primitive distances."""

    def __init__(self, atom_valid, bond, distance, arm, edges=None):
        b, n = atom_valid.shape
        self.b, self.n = b, n
        self.valid = atom_valid
        self.atom_dist = distance.long()
        if arm == "atom":
            self.pair_code = bond.long()
            return
        if edges is None:
            mol, u, v = (bond > 0).triu(1).nonzero().unbind(1)
            counts = torch.bincount(mol, minlength=b)
            start = torch.cumsum(counts, 0) - counts
            slot = torch.arange(len(mol), device=bond.device) - start[mol]
            m = max(int(counts.max()), 1) if len(mol) else 1
        else:
            m, index = edges
            mol, u, v, slot = index.unbind(0)
        self.m = m
        self.mol, self.u, self.v, self.slot = mol, u, v, slot
        self.to_u, self.to_v = mol * n + u, mol * n + v
        self.code = bond[mol, u, v].long()
        self.token_valid = torch.zeros(b, m, dtype=torch.bool, device=bond.device)
        self.token_valid[mol, slot] = True
        dist = self.atom_dist
        du, dv = dist[mol, :, u], dist[mol, :, v]                 # [E,n]: distance of every atom to each endpoint
        near = torch.minimum(du, dv)
        side = (du == dv).long()                                  # equidistant endpoints: closes a ring/odd path
        self.bond_dist = torch.zeros(b, m, n, dtype=torch.long, device=bond.device)
        self.bond_side = torch.zeros_like(self.bond_dist)
        self.bond_dist[mol, slot] = near
        self.bond_side[mol, slot] = side
        self.bond_dist = self.bond_dist.transpose(1, 2)           # [B,n,M]
        self.bond_side = self.bond_side.transpose(1, 2)


class PKALayer(nn.Module):
    def __init__(self, arm, ffn):
        super().__init__()
        self.arm = arm
        self.norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH)
        if arm == "primitive":
            self.bond_type = nn.Embedding(CODES, WIDTH)
            self.bond_mix = nn.Linear(2 * WIDTH, WIDTH)
            self.gate = nn.Embedding(CODES, WIDTH)
            nn.init.ones_(self.gate.weight)
            self.neighbor = nn.Linear(WIDTH, WIDTH, bias=False)
            self.env_mix = nn.Linear(WIDTH, WIDTH)
            self.token_norm = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(2))
        self.key = nn.ModuleList(nn.Linear(WIDTH, KV, bias=False) for _ in range(2))
        self.value = nn.ModuleList(nn.Linear(WIDTH, KV, bias=False) for _ in range(2))
        self.dist_bias = nn.ModuleList(nn.Embedding(DIST, KIND_HEADS) for _ in range(2))
        if arm == "primitive":
            self.side_bias = nn.Embedding(2, KIND_HEADS)
        else:
            self.pair_bias = nn.ModuleList(nn.Embedding(CODES, KIND_HEADS) for _ in range(2))
        for table in self.dist_bias:
            nn.init.zeros_(table.weight)
        self.ffn = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, ffn), nn.GELU(approximate="tanh"),
                                 nn.Linear(ffn, WIDTH))
        self.sink = nn.Parameter(torch.zeros(2, KIND_HEADS))      # per-kind, per-head null logit (value zero)

    def tokens(self, x, ctx):
        """Build the padded bond and summed group inputs at the actual edge count."""
        b, m, n = ctx.b, ctx.m, ctx.n
        xu, xv = x[ctx.mol, ctx.u], x[ctx.mol, ctx.v]
        bond = self.bond_type(ctx.code) + self.bond_mix(torch.cat((xu + xv, (xu - xv).abs()), -1))
        padded = x.new_zeros(b, m, WIDTH)
        padded[ctx.mol, ctx.slot] = bond
        gate = self.gate(ctx.code)
        message = x.new_zeros(b * n, WIDTH)
        message.index_add_(0, ctx.to_u, gate * self.neighbor(xv))
        message.index_add_(0, ctx.to_v, gate * self.neighbor(xu))
        return padded, x + message.view(b, n, WIDTH)

    def attend(self, kind, q, k, v, bias, mask):
        b, n = q.shape[:2]
        k = k.view(b, -1, KIND_HEADS, HEAD_DIM)
        v = v.view(b, -1, KIND_HEADS, HEAD_DIM)
        logits = torch.einsum("bihd,bjhd->bijh", q, k) / HEAD_DIM ** 0.5 + bias
        logits = logits.masked_fill(~mask[:, None, :, None], float("-inf"))
        sink = self.sink[kind].expand(b, n, 1, KIND_HEADS)
        weights = torch.softmax(torch.cat((logits, sink), dim=2), dim=2)[:, :, :-1]
        return torch.einsum("bijh,bjhd->bihd", weights, v).reshape(b, n, KV)

    def forward(self, h, ctx, draws=(None, None), tail=None):
        x = self.norm(h)
        q = self.query(x).view(ctx.b, ctx.n, HEADS, HEAD_DIM)
        if self.arm == "primitive":
            src_a, src_b = self.tokens(x, ctx)
            if tail is not None:
                return tail(h, q, src_a, src_b)
        else:
            src_a = src_b = x
        return self.attention_ffn(h, q, src_a, src_b, ctx, draws)

    def attention_ffn(self, h, q, src_a, src_b, ctx, draws):
        qa, qb = q[:, :, :KIND_HEADS], q[:, :, KIND_HEADS:]
        if self.arm == "primitive":
            src_a = self.token_norm[0](src_a)
            src_b = self.token_norm[1](self.env_mix(src_b))
            bias_a = self.dist_bias[0](ctx.bond_dist) + self.side_bias(ctx.bond_side)
            bias_b = self.dist_bias[1](ctx.atom_dist)
            mask_a, mask_b = ctx.token_valid, ctx.valid
        else:
            bias_a = self.dist_bias[0](ctx.atom_dist) + self.pair_bias[0](ctx.pair_code)
            bias_b = self.dist_bias[1](ctx.atom_dist) + self.pair_bias[1](ctx.pair_code)
            mask_a = mask_b = ctx.valid
        a = self.attend(0, qa, self.key[0](src_a), self.value[0](src_a), bias_a, mask_a)
        c = self.attend(1, qb, self.key[1](src_b), self.value[1](src_b), bias_b, mask_b)
        mask = ctx.valid.unsqueeze(-1)
        h = (h + drop_path(self.out(torch.cat((a, c), -1)), self.training, draws[0])) * mask
        return (h + drop_path(self.ffn(h), self.training, draws[1])) * mask


class HardMolBackbone(nn.Module):
    def __init__(self, arm, ffn=None):
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        self.atom = nn.Embedding(sum(ATOMS), WIDTH)
        self.register_buffer("atom_offsets", torch.tensor(np.cumsum((0, *ATOMS[:-1]))))
        ffn = ffn or (FFN if arm == "primitive" else ATOM_ARM_FFN)
        # Built before the layers so embedding and readout draw the same initial values in both arms.
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(approximate="tanh"),
                                     nn.Linear(WIDTH, 1))
        self.layers = nn.ModuleList(PKALayer(arm, ffn) for _ in range(DEPTH))

    def forward(self, atoms, bond, distance, valid, *, context=None, draws=None, tails=None):
        ctx = Context(valid, bond, distance, self.arm) if context is None else context
        h = self.atom(atoms.long() + self.atom_offsets).sum(-2) * valid.unsqueeze(-1)
        for i, layer in enumerate(self.layers):
            h = layer(h, ctx, (None, None) if draws is None else draws[i], None if tails is None else tails[i])
        count = valid.sum(1, keepdim=True).clamp_min(1)
        return self.readout(h.sum(1) / count).squeeze(-1)


ATOM_ARM_FFN = 1088  # parameter matching (+0.13 %), see check_model.py


def parameters(model):
    return sum(p.numel() for p in model.parameters())
