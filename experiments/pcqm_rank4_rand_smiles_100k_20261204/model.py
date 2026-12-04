"""Bidirectional, masked, pre-RMSNorm Transformer for gap regression."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads, hidden, dropout):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.attn_norm = nn.RMSNorm(width, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attn_out = nn.Linear(width, width, bias=False)
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.ffn_out = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, keys, rope):
        b, n, d = x.shape
        qkv = self.qkv(normalize(self.attn_norm, x))
        q, k, v = qkv.view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if rope is not None:
            cos, sin = rope
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        update = F.scaled_dot_product_attention(q, k, v, attn_mask=keys)
        x = x + self.dropout(self.attn_out(update.transpose(1, 2).reshape(b, n, d)))
        gate, up = self.gate_up(normalize(self.ffn_norm, x)).chunk(2, dim=-1)
        return x + self.dropout(self.ffn_out(F.silu(gate) * up))


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def normalize(layer, x):
    return F.rms_norm(x, layer.normalized_shape, layer.weight.to(x.dtype), layer.eps)


class SequenceTransformer(nn.Module):
    def __init__(self, vocab, max_length, position, layers, width, heads, hidden, dropout):
        super().__init__()
        self.position = position
        self.embed = nn.Embedding(vocab, width, padding_idx=0)
        self.blocks = nn.ModuleList(Block(width, heads, hidden, dropout) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.readout = nn.Linear(width, 1)
        dimension = width // heads if position == "rope" else width
        frequencies = torch.exp(torch.arange(0, dimension, 2) * (-math.log(10_000) / dimension))
        angle = torch.arange(max_length)[:, None] * frequencies[None, :]
        self.register_buffer("sin", angle.sin(), persistent=False)
        self.register_buffer("cos", angle.cos(), persistent=False)
        if position == "sin":
            self.register_buffer("sinusoid", torch.stack((self.sin, self.cos), dim=-1).flatten(1) * 0.02, persistent=False)
        with torch.no_grad():
            self.embed.weight.normal_(std=0.02)
            self.embed.weight[0].zero_()

    def forward(self, ids):
        valid = ids != 0
        n = ids.shape[1]
        dtype = torch.get_autocast_dtype(ids.device.type) if torch.is_autocast_enabled(ids.device.type) else self.embed.weight.dtype
        x = self.embed(ids.long()).to(dtype)
        rope = None
        if self.position == "rope":
            rope = self.cos[:n].to(dtype), self.sin[:n].to(dtype)
        else:
            x = x + self.sinusoid[:n].to(dtype)
        # Efficient SDPA requires an additive mask with an aligned key stride.
        keys = torch.zeros_like(valid, dtype=dtype).masked_fill_(~valid, -torch.inf)[:, None, None, :]
        for block in self.blocks:
            x = block(x, keys, rope)
        # Reduce in FP32, then keep the normalized L1 loss out of autocast.
        pooled = (normalize(self.norm, x).float() * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        return self.readout(pooled).squeeze(-1)
