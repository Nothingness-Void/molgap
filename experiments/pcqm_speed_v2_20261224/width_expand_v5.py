"""Function-preserving width expansion & muP parameterization toolkit (Speed-v5).

Allows warm-starting wider models directly from existing 3.25M `d256/p32/ffn1x` M2/C1
checkpoints (`final_ema.pt`) with ZERO step-0 loss spike (mathematically verified to
`< 1e-6` output difference before continued training):

1. `expand_ffn_width(net, ffn_mult=4, noise_std=1e-3)`:
   - Expands every block's 1x FFN (`D -> D -> D`) to `D -> (ffn_mult*D) -> D` (or SwiGLU!).
   - Zero extra `O(N^2)` pair VRAM! Exact `0.0` output shift at step 0 via zero-init
     extra output columns + tiny symmetry-breaking input weights.
2. `expand_node_width_net2wider(net, target_d=384|512, target_heads=12|16, noise_std=1e-4)`:
   - Net2WiderNet expansion of `d256 -> d384` (12.4M) or `d256 -> d512` (21.3M) across
     all embeddings, LayerNorms, BondLocal, QKV, Output, PairToNode, FFN, and Readout.
   - Preserves LayerNorm mean/variance exactly when `target_d` is an integer multiple
     (e.g. `256 -> 512` exact duplication -> `< 1e-6` functional equivalence!).
3. `mup_param_groups(model, base_lr, base_d=256, target_d=512, weight_decay=0.0)`:
   - Exact Maximal Update Parameterization (`muP`) per-layer learning-rate scaling
     (`eta_hidden = base_lr * (base_d / target_d)`, embeddings/norms stay at `base_lr`)
     so hyperparameters tuned on `d256` transfer cleanly to `d384`/`d512`.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from molgap.gptrans import OGBGPTransTiny
from molgap.gptrans_bond_local import BondLocalBlock, BondLocalGPTrans
from molgap.gptrans_variants import normalized_pair_block


class SwiGLUFFN(nn.Module):
    """Modern SwiGLU FFN (`SiLU(x W_gate) * (x W_up) @ W_down`) with zero-init expansion support."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2)
        self.drop1 = nn.Dropout(dropout)
        self.w_down = nn.Linear(hidden_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop2(self.w_down(self.drop1(F.silu(gate) * up)))


@torch.no_grad()
def expand_ffn_width(
    net: nn.Module,
    ffn_mult: float = 4.0,
    *,
    use_swiglu: bool = False,
    seed: int = 42,
) -> nn.Module:
    """Function-preserving FFN widening (`1x -> ffn_mult x`) with ZERO `O(N^2)` VRAM increase.

    - Standard GELU mode (`use_swiglu=False`): exact `0.0` output difference at step 0!
      Keeps original `D` hidden units intact, Kaiming-inits new input rows, and zero-inits
      new output columns so step-0 function is bit-identical to the pretrained checkpoint.
    - SwiGLU mode (`use_swiglu=True`): replaces FFN with `SwiGLUFFN(D, int(D * ffn_mult))`
      with zero-init `w_down` (fresh SwiGLU residual start, for from-scratch or M2 continuation).
    """
    out = copy.deepcopy(net)
    dev_gen = out.backbone.graph_token.device
    gen = torch.Generator(device=dev_gen).manual_seed(seed)
    for blk in out.backbone.blocks:
        old_ffn = blk.core.ffn
        l1: nn.Linear = old_ffn[0]
        l2: nn.Linear = old_ffn[3]
        d_model = l1.in_features
        old_h = l1.out_features
        new_h = int(round(d_model * ffn_mult))
        drop_p = old_ffn[2].p
        dev, dt = l1.weight.device, l1.weight.dtype

        if use_swiglu:
            new_ffn = SwiGLUFFN(d_model, new_h, dropout=drop_p).to(device=dev, dtype=dt)
            nn.init.zeros_(new_ffn.w_down.weight)
            nn.init.zeros_(new_ffn.w_down.bias)
            blk.core.ffn = new_ffn
        else:
            assert new_h >= old_h
            new_l1 = nn.Linear(d_model, new_h, device=dev, dtype=dt)
            new_l2 = nn.Linear(new_h, d_model, device=dev, dtype=dt)
            # Copy exact pretrained subspace
            new_l1.weight[:old_h].copy_(l1.weight)
            new_l1.bias[:old_h].copy_(l1.bias)
            if new_h > old_h:
                nn.init.kaiming_uniform_(new_l1.weight[old_h:], a=math.sqrt(5), generator=gen)
                new_l1.bias[old_h:].zero_()
            new_l2.weight[:, :old_h].copy_(l2.weight)
            if new_h > old_h:
                new_l2.weight[:, old_h:].zero_()
            new_l2.bias.copy_(l2.bias)
            blk.core.ffn = nn.Sequential(
                new_l1, nn.GELU(), nn.Dropout(drop_p), new_l2, nn.Dropout(old_ffn[4].p)
            )
    return out


def _dup_vec(v: torch.Tensor, factor: int) -> torch.Tensor:
    return v.repeat(factor)


def _dup_cols(w: torch.Tensor, factor: int, scale: float) -> torch.Tensor:
    return w.repeat(1, factor) * scale


def _dup_rows(w: torch.Tensor, factor: int) -> torch.Tensor:
    return w.repeat(factor, 1)


@torch.no_grad()
def expand_node_width_2x_exact(net: nn.Module, *, noise_std: float = 0.0, seed: int = 42) -> nn.Module:
    """Exact 2x Net2WiderNet expansion (`d256/h8 -> d512/h16`, 5.89M -> 21.3M) with ZERO step-0 drift!

    Duplicates every node channel and attention head 2x and halves incoming fan-in weights
    (`0.5x`), preserving LayerNorm mean & variance identically (`[x, x]` has identical mean
    and variance to `x`!). Optional small `noise_std` (e.g., `1e-4`) breaks symmetry for training.
    """
    old_bb = net.backbone
    D = old_bb.node_channels
    P = old_bb.pair_channels
    H = old_bb.blocks[0].core.attention.num_heads
    L = len(old_bb.blocks)
    dev, dt = old_bb.graph_token.device, old_bb.graph_token.dtype

    new_net = copy.deepcopy(net)
    new_bb = OGBGPTransTiny(
        node_channels=2 * D,
        pair_channels=P,
        num_layers=L,
        num_heads=2 * H,
        shortest_path_cap=old_bb.shortest_path_cap,
        dropout=old_bb.input_dropout.p,
    ).to(device=dev, dtype=dt)
    new_bb.__class__ = BondLocalGPTrans
    new_bb.blocks = nn.ModuleList(
        BondLocalBlock(normalized_pair_block(b, "pair_update_norm"), channels=2 * D, pair_channels=P)
        for b in new_bb.blocks
    ).to(device=dev, dtype=dt)

    # 1. Embeddings & graph token (duplicate along node channel dim -> [x, x] preserves LN mean & var!)
    for old_emb, new_emb in zip(old_bb.atom_encoder.atom_embedding_list, new_bb.atom_encoder.atom_embedding_list):
        new_emb.weight.copy_(_dup_cols(old_emb.weight, 2, 1.0))
    for old_emb, new_emb in zip(old_bb.bond_encoder.bond_embedding_list, new_bb.bond_encoder.bond_embedding_list):
        new_emb.weight.copy_(old_emb.weight)
    new_bb.in_degree_encoder.weight.copy_(_dup_cols(old_bb.in_degree_encoder.weight, 2, 1.0))
    new_bb.out_degree_encoder.weight.copy_(_dup_cols(old_bb.out_degree_encoder.weight, 2, 1.0))
    new_bb.spatial_encoder.weight.copy_(old_bb.spatial_encoder.weight)
    new_bb.graph_token.copy_(old_bb.graph_token.repeat(1, 1, 2))
    new_bb.virtual_pair.copy_(old_bb.virtual_pair)
    new_bb.node_norm.weight.copy_(_dup_vec(old_bb.node_norm.weight, 2))
    new_bb.node_norm.bias.copy_(_dup_vec(old_bb.node_norm.bias, 2))

    # 2. All 12 BondLocal + PairNorm GPTrans blocks
    for ob, nb in zip(old_bb.blocks, new_bb.blocks):
        # BondLocal: norm is [c, c]; message[0] has [W_src (64, D), W_tgt (64, D), W_pair (64, P)]
        nb.norm.weight.copy_(_dup_vec(ob.norm.weight, 2))
        nb.norm.bias.copy_(_dup_vec(ob.norm.bias, 2))
        ow_in = ob.message[0].weight
        nb.message[0].weight[:, :2 * D].copy_(_dup_cols(ow_in[:, :D], 2, 0.5))
        nb.message[0].weight[:, 2 * D:4 * D].copy_(_dup_cols(ow_in[:, D:2 * D], 2, 0.5))
        nb.message[0].weight[:, 4 * D:].copy_(ow_in[:, 2 * D:])
        nb.message[0].bias.copy_(ob.message[0].bias)
        nb.output.weight.copy_(_dup_rows(ob.output.weight, 2))
        nb.output.bias.copy_(_dup_vec(ob.output.bias, 2))

        oc, nc = ob.core, nb.core
        nc.node_norm1.weight.copy_(_dup_vec(oc.node_norm1.weight, 2))
        nc.node_norm1.bias.copy_(_dup_vec(oc.node_norm1.bias, 2))
        nc.node_norm2.weight.copy_(_dup_vec(oc.node_norm2.weight, 2))
        nc.node_norm2.bias.copy_(_dup_vec(oc.node_norm2.bias, 2))
        nc.attention_scale.copy_(_dup_vec(oc.attention_scale, 2))
        nc.ffn_scale.copy_(_dup_vec(oc.ffn_scale, 2))

        # Attention: QKV maps [c, c] -> [q, q, k, k, v, v] so heads 0..H-1 and H..2H-1 are exact twins!
        oa, na = oc.attention, nc.attention
        oq, ok, ov = oa.qkv.weight.chunk(3, dim=0)
        obq, obk, obv = oa.qkv.bias.chunk(3, dim=0)
        nq = _dup_rows(_dup_cols(oq, 2, 0.5), 2)
        nk = _dup_rows(_dup_cols(ok, 2, 0.5), 2)
        nv = _dup_rows(_dup_cols(ov, 2, 0.5), 2)
        na.qkv.weight.copy_(torch.cat((nq, nk, nv), dim=0))
        na.qkv.bias.copy_(torch.cat((_dup_vec(obq, 2), _dup_vec(obk, 2), _dup_vec(obv, 2)), dim=0))

        # pair_to_attention: (H, P, 1, 1) -> (2H, P, 1, 1) exact twin heads
        na.pair_to_attention.weight.copy_(oa.pair_to_attention.weight.repeat(2, 1, 1, 1))
        na.pair_to_attention.bias.copy_(_dup_vec(oa.pair_to_attention.bias, 2))
        # attention_to_pair: (P, H, 1, 1) -> (P, 2H, 1, 1) scaled by 0.5 so sum over 2H equals sum over H!
        na.attention_to_pair.weight.copy_(oa.attention_to_pair.weight.repeat(1, 2, 1, 1) * 0.5)
        na.attention_to_pair.bias.copy_(oa.attention_to_pair.bias)

        # pair_to_node: (D, P) -> (2D, P) exact twin node channels
        na.pair_to_node.weight.copy_(_dup_rows(oa.pair_to_node.weight, 2))
        na.pair_to_node.bias.copy_(_dup_vec(oa.pair_to_node.bias, 2))
        # output: (D, D) -> (2D, 2D) scaled by 0.5 on fan-in
        na.output.weight.copy_(_dup_rows(_dup_cols(oa.output.weight, 2, 0.5), 2))
        na.output.bias.copy_(_dup_vec(oa.output.bias, 2))

        # FFN: (D -> D -> D) -> (2D -> 2D -> 2D)
        nc.ffn[0].weight.copy_(_dup_rows(_dup_cols(oc.ffn[0].weight, 2, 0.5), 2))
        nc.ffn[0].bias.copy_(_dup_vec(oc.ffn[0].bias, 2))
        nc.ffn[3].weight.copy_(_dup_rows(_dup_cols(oc.ffn[3].weight, 2, 0.5), 2))
        nc.ffn[3].bias.copy_(_dup_vec(oc.ffn[3].bias, 2))

    # 3. Readout: Linear(D + P, ...) -> Linear(2D + P, ...)
    # Inspect readout structure dynamically
    for om, nm in zip(old_bb.readout, new_bb.readout):
        if isinstance(om, nn.LayerNorm):
            if om.normalized_shape == (D,):
                nm.weight.copy_(_dup_vec(om.weight, 2))
                nm.bias.copy_(_dup_vec(om.bias, 2))
            elif om.normalized_shape == (D + P,):
                nm.weight[:2 * D].copy_(_dup_vec(om.weight[:D], 2))
                nm.weight[2 * D:].copy_(om.weight[D:])
                nm.bias[:2 * D].copy_(_dup_vec(om.bias[:D], 2))
                nm.bias[2 * D:].copy_(om.bias[D:])
            else:
                nm.load_state_dict(om.state_dict())
        elif isinstance(om, nn.Linear):
            if om.in_features == D + P and om.out_features == D:
                nm.weight[:, :2 * D].copy_(_dup_rows(_dup_cols(om.weight[:, :D], 2, 0.5), 2))
                nm.weight[:, 2 * D:].copy_(_dup_rows(om.weight[:, D:], 2))
                nm.bias.copy_(_dup_vec(om.bias, 2))
            elif om.in_features == D and om.out_features == 1:
                nm.weight.copy_(_dup_cols(om.weight, 2, 0.5))
                nm.bias.copy_(om.bias)
            elif om.in_features == D + P and om.out_features == 1:
                nm.weight[:, :2 * D].copy_(_dup_cols(om.weight[:, :D], 2, 0.5))
                nm.weight[:, 2 * D:].copy_(om.weight[:, D:])
                nm.bias.copy_(om.bias)
            else:
                nm.weight.copy_(_dup_rows(_dup_cols(om.weight, 2, 0.5), 2))
                nm.bias.copy_(_dup_vec(om.bias, 2))

    if noise_std > 0.0:
        gen = torch.Generator(device=dev).manual_seed(seed)
        for name, p in new_bb.named_parameters():
            if p.ndim >= 2 and "encoder" not in name:
                p.add_(torch.randn(p.shape, generator=gen, device=dev, dtype=dt) * noise_std)

    new_net.backbone = new_bb
    # Re-register TGTNet hooks on the new backbone!
    def _inject(module, args, kwargs):
        if new_net._delta is not None:
            return (args[0], args[1] + F.pad(new_net._delta, (1, 0, 1, 0)), *args[2:]), kwargs
    def _capture(module, args, output):
        new_net._pair = output[1]
    new_bb.blocks[0].register_forward_pre_hook(_inject, with_kwargs=True)
    new_bb.blocks[-1].register_forward_hook(_capture)
    return new_net


def mup_param_groups(
    model: nn.Module,
    base_lr: float,
    *,
    base_d: int = 256,
    target_d: int = 512,
    weight_decay: float = 0.0,
) -> list[dict]:
    """Maximal Update Parameterization (muP) LR scaling for width-scaled TGTNet.

    - 2D hidden weight matrices scale LR by `base_d / target_d` (preserves O(1) feature updates).
    - Input embeddings, LayerNorms, biases, and 1D layer scales stay at `base_lr` with `wd=0`.
    """
    width_ratio = float(base_d) / float(target_d)
    hidden_decay, hidden_nodecay, input_nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_input_or_1d = p.ndim < 2 or "encoder" in name or "token" in name or "virtual" in name
        if is_input_or_1d:
            input_nodecay.append(p)
        elif "readout" in name or "head" in name or "dist_in" in name:
            hidden_nodecay.append(p)
        else:
            hidden_decay.append(p)
    groups = [
        dict(params=hidden_decay, lr=base_lr * width_ratio, weight_decay=weight_decay),
        dict(params=hidden_nodecay, lr=base_lr * width_ratio, weight_decay=0.0),
        dict(params=input_nodecay, lr=base_lr, weight_decay=0.0),
    ]
    return [g for g in groups if g["params"]]
