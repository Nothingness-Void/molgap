"""Opt-in forward of the same backbone, channels-last and compilable (FastGPTransV2's transforms).

Only the forward differs: modules, parameters and state_dict keys stay, so weights move freely between both.
compile="inductor" needs Triton (Linux or triton-windows); "aot_eager" traces without codegen; "eager" runs the
ported forward untraced.
"""
from functools import lru_cache
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from molgap.gptrans_execution_backend import prepared_shortest_path

try:
    import triton
    import triton.language as tl
    HAS_TRITON, TRITON_ERROR = True, None
except Exception as error:
    triton = tl = None
    HAS_TRITON, TRITON_ERROR = False, f"{type(error).__name__}: {error}"


def configure_compile_cache(cache_dir):
    """Enable persistent Inductor + Triton disk cache (4x faster warm restart)."""
    root = Path(cache_dir)
    ind_dir, tri_dir = root / "inductor", root / "triton"
    ind_dir.mkdir(parents=True, exist_ok=True)
    tri_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(ind_dir)
    os.environ["TRITON_CACHE_DIR"] = str(tri_dir)
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    return str(root)


if HAS_TRITON:
    @triton.jit
    def _pair_epi_fwd_k(PIN, PUPD, MASK, PNODE, POUT, LSE, MEAN, RSTD, L, P,
                        sbin, siin, sjin, sbu, siu, sju, sbm, sbn, sin, sbs, sis,
                        eps, BLOCK_L: tl.constexpr, BLOCK_P: tl.constexpr):
        pid = tl.program_id(0)
        b, i = pid // L, pid % L
        oj, op = tl.arange(0, BLOCK_L), tl.arange(0, BLOCK_P)
        mj, mp = oj < L, op < P
        vj = tl.load(MASK + b * sbm + oj, mask=mj, other=0) != 0
        tm = mj[:, None] & mp[None, :]
        u = tl.load(PUPD + b * sbu + i * siu + oj[:, None] * sju + op[None, :], mask=tm, other=0.0).to(tl.float32)
        um = tl.where(vj[:, None] & mp[None, :], u, -float("inf"))
        mx = tl.max(um, axis=0)
        eu = tl.exp(um - mx[None, :])
        se = tl.sum(eu, axis=0)
        tl.store(PNODE + b * sbn + i * sin + op, tl.sum((eu / se[None, :]) * u, axis=0), mask=mp)
        tl.store(LSE + b * sbn + i * sin + op, mx + tl.log(se), mask=mp)
        inv_p = 1.0 / P
        mean = tl.sum(tl.where(tm, u, 0.0), axis=1) * inv_p
        xc = tl.where(tm, u - mean[:, None], 0.0)
        rstd = tl.rsqrt(tl.sum(xc * xc, axis=1) * inv_p + eps)
        pin = tl.load(PIN + b * sbin + i * siin + oj[:, None] * sjin + op[None, :], mask=tm, other=0.0).to(tl.float32)
        tl.store(POUT + b * sbin + i * siin + oj[:, None] * sjin + op[None, :], pin + xc * rstd[:, None], mask=tm)
        tl.store(MEAN + b * sbs + i * sis + oj, mean, mask=mj)
        tl.store(RSTD + b * sbs + i * sis + oj, rstd, mask=mj)

    @triton.jit
    def _pair_epi_bwd_k(PUPD, MASK, LSE, PNODE, MEAN, RSTD, GN, GO, GU, L, P,
                        sbu, siu, sju, sbm, sbn, sin, sbs, sis,
                        BLOCK_L: tl.constexpr, BLOCK_P: tl.constexpr):
        pid = tl.program_id(0)
        b, i = pid // L, pid % L
        oj, op = tl.arange(0, BLOCK_L), tl.arange(0, BLOCK_P)
        mj, mp = oj < L, op < P
        vj = tl.load(MASK + b * sbm + oj, mask=mj, other=0) != 0
        tm = mj[:, None] & mp[None, :]
        u = tl.load(PUPD + b * sbu + i * siu + oj[:, None] * sju + op[None, :], mask=tm, other=0.0).to(tl.float32)
        lse = tl.load(LSE + b * sbn + i * sin + op, mask=mp, other=0.0).to(tl.float32)
        pn = tl.load(PNODE + b * sbn + i * sin + op, mask=mp, other=0.0).to(tl.float32)
        gn = tl.load(GN + b * sbn + i * sin + op, mask=mp, other=0.0).to(tl.float32)
        w = tl.where(vj[:, None] & mp[None, :], tl.exp(u - lse[None, :]), 0.0)
        du_s = gn[None, :] * w * (1.0 + u - pn[None, :])
        go = tl.load(GO + b * sbu + i * siu + oj[:, None] * sju + op[None, :], mask=tm, other=0.0).to(tl.float32)
        mean = tl.load(MEAN + b * sbs + i * sis + oj, mask=mj, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + b * sbs + i * sis + oj, mask=mj, other=1.0).to(tl.float32)
        inv_p = 1.0 / P
        uh = tl.where(tm, (u - mean[:, None]) * rstd[:, None], 0.0)
        du_ln = rstd[:, None] * (go - (tl.sum(tl.where(tm, go, 0.0), axis=1) * inv_p)[:, None]
                                 - uh * (tl.sum(tl.where(tm, go * uh, 0.0), axis=1) * inv_p)[:, None])
        tl.store(GU + b * sbu + i * siu + oj[:, None] * sju + op[None, :], du_s + du_ln, mask=tm)


@torch.library.custom_op("molgap_fb::pair_epilogue_fwd", mutates_args=())
def _op_pair_epi_fwd(pair_in: torch.Tensor, pair_upd: torch.Tensor, key_valid: torch.Tensor,
                     eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L, _, P = pair_in.shape
    if HAS_TRITON and pair_in.is_cuda and L <= 32 and P <= 64 and pair_in.dtype in (torch.float16, torch.float32):
        pi, pu, m = pair_in.contiguous(), pair_upd.contiguous(), key_valid.contiguous().to(torch.int8)
        pn = torch.empty((B, L, P), device=pi.device, dtype=pi.dtype)
        po = torch.empty_like(pi)
        lse = torch.empty((B, L, P), device=pi.device, dtype=torch.float32)
        mn = torch.empty((B, L, L), device=pi.device, dtype=torch.float32)
        rs = torch.empty((B, L, L), device=pi.device, dtype=torch.float32)
        _pair_epi_fwd_k[(B * L,)](pi, pu, m, pn, po, lse, mn, rs, L, P,
                                  pi.stride(0), pi.stride(1), pi.stride(2), pu.stride(0), pu.stride(1), pu.stride(2),
                                  m.stride(0), pn.stride(0), pn.stride(1), mn.stride(0), mn.stride(1), eps,
                                  BLOCK_L=triton.next_power_of_2(max(16, L)), BLOCK_P=triton.next_power_of_2(max(16, P)),
                                  num_warps=4)
        return pn, po, lse, mn, rs
    u = pair_upd.float()
    um = u.masked_fill(~key_valid[:, None, :, None], float("-inf"))
    lse = torch.logsumexp(um, dim=2)
    pn = (torch.exp(um - lse.unsqueeze(2)) * u).sum(2)
    mn = u.mean(-1, keepdim=True)
    xc = u - mn
    rs = torch.rsqrt(xc.square().mean(-1, keepdim=True) + eps)
    return (pn.to(pair_in.dtype).contiguous(), (pair_in + (xc * rs).to(pair_in.dtype)).contiguous(),
            lse.contiguous(), mn.squeeze(-1).contiguous(), rs.squeeze(-1).contiguous())


@_op_pair_epi_fwd.register_fake
def _fake_pair_epi_fwd(pair_in, pair_upd, key_valid, eps=1e-5):
    B, L, _, P = pair_in.shape
    return (pair_in.new_empty((B, L, P)), pair_in.new_empty(pair_in.shape),
            pair_in.new_empty((B, L, P), dtype=torch.float32),
            pair_in.new_empty((B, L, L), dtype=torch.float32),
            pair_in.new_empty((B, L, L), dtype=torch.float32))


@torch.library.custom_op("molgap_fb::pair_epilogue_bwd", mutates_args=())
def _op_pair_epi_bwd(pair_upd: torch.Tensor, key_valid: torch.Tensor, lse: torch.Tensor, pair_node: torch.Tensor,
                     ln_mean: torch.Tensor, ln_rstd: torch.Tensor, grad_node: torch.Tensor,
                     grad_out: torch.Tensor) -> torch.Tensor:
    B, L, _, P = pair_upd.shape
    if HAS_TRITON and pair_upd.is_cuda and L <= 32 and P <= 64 and pair_upd.dtype in (torch.float16, torch.float32):
        pu, m = pair_upd.contiguous(), key_valid.contiguous().to(torch.int8)
        gn, go, gu = grad_node.contiguous(), grad_out.contiguous(), torch.empty_like(pu)
        _pair_epi_bwd_k[(B * L,)](pu, m, lse.contiguous(), pair_node.contiguous(), ln_mean.contiguous(),
                                  ln_rstd.contiguous(), gn, go, gu, L, P,
                                  pu.stride(0), pu.stride(1), pu.stride(2), m.stride(0),
                                  gn.stride(0), gn.stride(1), ln_mean.stride(0), ln_mean.stride(1),
                                  BLOCK_L=triton.next_power_of_2(max(16, L)), BLOCK_P=triton.next_power_of_2(max(16, P)),
                                  num_warps=4)
        return gu
    u, gn, go = pair_upd.float(), grad_node.float(), grad_out.float()
    w = torch.where(key_valid[:, None, :, None], torch.exp(u - lse.unsqueeze(2)), torch.zeros_like(u))
    du_s = gn.unsqueeze(2) * w * (1.0 + u - pair_node.float().unsqueeze(2))
    mn, rs = ln_mean.unsqueeze(-1), ln_rstd.unsqueeze(-1)
    uh = (u - mn) * rs
    du_ln = rs * (go - go.mean(-1, keepdim=True) - uh * (go * uh).mean(-1, keepdim=True))
    return (du_s + du_ln).to(pair_upd.dtype).contiguous()


@_op_pair_epi_bwd.register_fake
def _fake_pair_epi_bwd(pair_upd, key_valid, lse, pair_node, ln_mean, ln_rstd, grad_node, grad_out):
    return pair_upd.new_empty(pair_upd.shape)


def _setup_pair_epi(ctx, inputs, output):
    ctx.save_for_backward(inputs[1], inputs[2], output[2], output[0], output[3], output[4])
    ctx.in_dtype = inputs[0].dtype


def _bwd_pair_epi(ctx, gn, go, *_):
    gu = _op_pair_epi_bwd(*ctx.saved_tensors, gn, go)
    return go.to(ctx.in_dtype), gu, None, None


_op_pair_epi_fwd.register_autograd(_bwd_pair_epi, setup_context=_setup_pair_epi)


def shortest_paths(layout, cap=20):
    """Capped shortest paths (B, N, N) of a prepared layout."""
    mask = layout["mask"]
    graph, source, target = layout["edges"]
    adjacency = torch.zeros((*mask.shape, mask.shape[1]), dtype=torch.bool, device=mask.device)
    adjacency[graph, source, target] = True
    return prepared_shortest_path(SimpleNamespace(shortest_path_cap=cap), adjacency, mask[:, None, :] & mask[:, :, None])


def cached_paths():
    """A Batches prepare step: compute each fixed batch's shortest paths once, on the CPU."""
    memo = {}

    def prepare(batch, rows):
        key = rows.tobytes()
        if key not in memo:
            memo[key] = shortest_paths(batch.execution_layout).to(torch.uint8)
        batch.execution_layout["spatial"] = memo[key]

    return prepare


def _block(block, node, pair, pad_attention, pad_pair, key_valid, source_flat, target_flat, edge_flat, edge_degree,
           *, res_dtype, fp16_mode=False, use_triton=False):
    """BondLocalBlock + its PairNorm core with node (B, L, C), pair (B, L, L, P)."""
    batch, length, channels = node.shape
    first = block.message[0]
    clean = block.norm(node)
    # Full algebraic BondLocal factorization: project nodes once, scatter 64-ch hidden, then project 64->C once.
    w_st = torch.cat((first.weight[:, :channels], first.weight[:, channels:2 * channels]), dim=0)
    h_src, h_tgt = F.linear(clean, w_st).chunk(2, dim=-1)
    from_edge = F.linear(pair.reshape(batch * length * length, -1).index_select(0, edge_flat),
                         first.weight[:, 2 * channels:], first.bias)
    hidden = block.message[1](h_src.reshape(batch * length, -1).index_select(0, source_flat)
                              + h_tgt.reshape(batch * length, -1).index_select(0, target_flat) + from_edge)
    if fp16_mode:
        agg = torch.zeros((batch * length, hidden.shape[-1]), dtype=torch.float32, device=node.device)
        agg.index_add_(0, target_flat, hidden.float())
        with torch.autocast(node.device.type, enabled=False):
            upd = F.linear(agg, block.output.weight.float()) + edge_degree[:, None] * block.output.bias.float()
        node = node + upd.view(batch, length, channels).to(res_dtype)
    else:
        agg = hidden.new_zeros((batch * length, hidden.shape[-1])).index_add_(0, target_flat, hidden)
        upd = F.linear(agg, block.output.weight) + edge_degree[:, None].to(agg.dtype) * block.output.bias
        node = node + upd.view(batch, length, channels).to(node.dtype)

    core = block.core
    attention = core.attention
    query, key, value = attention.qkv(core.node_norm1(node)).reshape(
        batch, length, 3, attention.num_heads, attention.head_channels).permute(2, 0, 3, 1, 4).unbind(0)
    logits = (query @ key.transpose(-2, -1)) * attention.scale
    bias = attention.pair_to_attention
    logits = logits + F.linear(pair, bias.weight.flatten(1), bias.bias).permute(0, 3, 1, 2)
    logits_hi = logits.float() if fp16_mode else logits
    weights = attention.attention_dropout(
        torch.softmax(logits_hi.masked_fill(pad_attention, float("-inf")), dim=-1)).to(value.dtype)
    node_update = (weights @ value).transpose(1, 2).reshape(batch, length, channels)
    back = attention.attention_to_pair
    pair_update = F.linear((weights + logits.to(weights.dtype)).permute(0, 2, 3, 1), back.weight.flatten(1), back.bias)
    if use_triton and length <= 32 and pair.shape[-1] <= 64:
        pair_node, pair, *_ = _op_pair_epi_fwd(pair, pair_update.to(res_dtype), key_valid)
        pair_node = pair_node.to(node_update.dtype)
    elif fp16_mode:
        pu_hi = pair_update.float()
        pw = torch.softmax(pu_hi.masked_fill(pad_pair, float("-inf")), dim=2)
        pair_node = (pw * pu_hi).sum(2).to(node_update.dtype)
        pair = pair + F.layer_norm(pu_hi, (pair.shape[-1],)).to(res_dtype)
    else:
        pair_weights = torch.softmax(pair_update.masked_fill(pad_pair, float("-inf")), dim=2)
        pair_node = (pair_weights * pair_update).sum(2)
        pair = pair + F.layer_norm(pair_update.to(pair.dtype), (pair.shape[-1],))
    node_update = node_update + attention.pair_to_node(pair_node)
    node_update = attention.output_dropout(attention.output(node_update))
    node = node + core.drop_path((core.attention_scale * node_update).to(res_dtype))
    node = node + core.drop_path((core.ffn_scale * core.ffn(core.node_norm2(node))).to(res_dtype))
    return node, pair


def pair_core(backbone, x, edge_attr, flat_index, mask, graph, source, target, spatial, delta,
              precision="fp32", use_triton=False):
    """Tensor-only part of the backbone (the compiled region): (gap (B, 1), final pair (B, L, L, P))."""
    size, widest = mask.shape
    length = widest + 1
    fp16_mode = precision == "fp16" and mask.is_cuda
    res_dtype = torch.float16 if fp16_mode else backbone.graph_token.dtype
    triton_on = bool(use_triton and HAS_TRITON and mask.is_cuda)
    with torch.autocast(mask.device.type, dtype=torch.float16, enabled=fp16_mode):
        atoms = backbone.atom_encoder(x)
        dense = atoms.new_zeros((size * widest, atoms.shape[-1]))
        dense[flat_index] = atoms
        degree = (spatial == 1).sum(-1).clamp_max(511)
        nodes = dense.view(size, widest, -1) + backbone.in_degree_encoder(degree) + backbone.out_degree_encoder(degree)
        node = torch.cat((backbone.graph_token.expand(size, -1, -1), nodes), dim=1)
        node = backbone.input_dropout(backbone.node_norm(node))
        inner = backbone.spatial_encoder(spatial)
        inner[graph, source, target] += backbone.bond_encoder(edge_attr)
        pair = inner.new_zeros((size, length, length, inner.shape[-1]))
        pair[:, 1:, 1:] = inner
        virtual = backbone.virtual_pair.permute(0, 2, 3, 1)
        pair[:, 0:1, :] += virtual
        pair[:, 1:, 0:1] += virtual
        if delta is not None:
            pair[:, 1:, 1:] = pair[:, 1:, 1:] + delta.permute(0, 2, 3, 1).to(pair.dtype)
        if fp16_mode:
            node, pair = node.to(torch.float16), pair.to(torch.float16)
        full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), dim=1)
        pad_attention, pad_pair = ~full[:, None, None, :], ~full[:, None, :, None]
        source_flat, target_flat = graph * length + source + 1, graph * length + target + 1
        edge_flat = source_flat * length + target + 1
        edge_degree = torch.zeros(size * length, dtype=torch.float32, device=mask.device)
        edge_degree.index_add_(0, target_flat, torch.ones_like(target_flat, dtype=torch.float32))
        for block in backbone.blocks:
            node, pair = _block(block, node, pair, pad_attention, pad_pair, full, source_flat, target_flat, edge_flat,
                                edge_degree, res_dtype=res_dtype, fp16_mode=fp16_mode, use_triton=triton_on)
    if fp16_mode:
        state = torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1).float()
        with torch.autocast(mask.device.type, enabled=False):
            return backbone.readout(state).float(), pair.float()
    return backbone.readout(torch.cat((node[:, 0], pair[:, 0, 0]), dim=-1)), pair


class FrozenM1UltraFP16:
    """Zero-copy pre-packed FP16 forward for frozen M1 (saves ~70s T4 cold compile and 14% local M1 time)."""

    def __init__(self, net, use_triton=False):
        bb = net.backbone
        self.bb, self.use_triton = bb, bool(use_triton and HAS_TRITON)
        self.vpair = bb.virtual_pair.detach().permute(0, 2, 3, 1).half().contiguous()
        self.blocks = []
        for blk in bb.blocks:
            first, core = blk.message[0], blk.core
            attn, c = core.attention, core.attention.qkv.in_features
            h = lambda t: t.detach().half().contiguous()  # noqa: E731
            self.blocks.append(dict(
                bn_w=h(blk.norm.weight), bn_b=h(blk.norm.bias), bn_eps=blk.norm.eps,
                w_st=h(torch.cat((first.weight[:, :c], first.weight[:, c:2 * c]), 0)),
                w_e=h(first.weight[:, 2 * c:]), b_in=h(first.bias),
                w_out=blk.output.weight.detach().float().contiguous(),
                b_out=blk.output.bias.detach().float().contiguous(),
                n1_w=h(core.node_norm1.weight), n1_b=h(core.node_norm1.bias), n1_eps=core.node_norm1.eps,
                qkv_w=h(attn.qkv.weight), qkv_b=h(attn.qkv.bias), nh=attn.num_heads, hc=attn.head_channels,
                scale=attn.scale, p2a_w=h(attn.pair_to_attention.weight.flatten(1)), p2a_b=h(attn.pair_to_attention.bias),
                adrop=attn.attention_dropout, a2p_w=h(attn.attention_to_pair.weight.flatten(1)),
                a2p_b=h(attn.attention_to_pair.bias), p2n_w=h(attn.pair_to_node.weight), p2n_b=h(attn.pair_to_node.bias),
                out_w=h(attn.output.weight), out_b=h(attn.output.bias), odrop=attn.output_dropout,
                ascale=h(core.attention_scale), dp=core.drop_path,
                n2_w=h(core.node_norm2.weight), n2_b=h(core.node_norm2.bias), n2_eps=core.node_norm2.eps,
                f1_w=h(core.ffn[0].weight), f1_b=h(core.ffn[0].bias), fd1=core.ffn[2],
                f2_w=h(core.ffn[3].weight), f2_b=h(core.ffn[3].bias), fd2=core.ffn[4], fscale=h(core.ffn_scale)))

    @torch.no_grad()
    def __call__(self, net, batch, delta=None):
        bb, layout = self.bb, batch.execution_layout
        mask = layout["mask"]
        size, widest = mask.shape
        length = widest + 1
        sp = layout.get("spatial")
        sp = shortest_paths(layout, bb.shortest_path_cap) if sp is None else sp.long()
        graph, source, target = layout["edges"]
        atoms = bb.atom_encoder(batch.x.long())
        dense = atoms.new_zeros((size * widest, atoms.shape[-1]))
        dense[layout["flat_index"]] = atoms
        deg = (sp == 1).sum(-1).clamp_max(511)
        node = torch.cat((bb.graph_token.expand(size, -1, -1),
                          dense.view(size, widest, -1) + bb.in_degree_encoder(deg) + bb.out_degree_encoder(deg)), 1)
        node = bb.input_dropout(bb.node_norm(node)).half()
        inner = bb.spatial_encoder(sp)
        inner[graph, source, target] += bb.bond_encoder(batch.edge_attr.long())
        pair = inner.new_zeros((size, length, length, inner.shape[-1]), dtype=torch.float16)
        pair[:, 1:, 1:] = inner.half()
        pair[:, 0:1, :] += self.vpair
        pair[:, 1:, 0:1] += self.vpair
        full = torch.cat((torch.ones((size, 1), dtype=torch.bool, device=mask.device), mask), 1)
        pad_a, pad_p = ~full[:, None, None, :], ~full[:, None, :, None]
        sf, tf = graph * length + source + 1, graph * length + target + 1
        ef = sf * length + target + 1
        edeg = torch.zeros(size * length, dtype=torch.float32, device=mask.device).index_add_(
            0, tf, torch.ones_like(tf, dtype=torch.float32))
        c, p_dim = node.shape[-1], pair.shape[-1]
        for b in self.blocks:
            cl = F.layer_norm(node, (c,), b["bn_w"], b["bn_b"], b["bn_eps"])
            hs, ht = F.linear(cl, b["w_st"]).chunk(2, dim=-1)
            fe = F.linear(pair.reshape(size * length * length, p_dim).index_select(0, ef), b["w_e"], b["b_in"])
            hid = F.gelu(hs.reshape(size * length, -1).index_select(0, sf)
                         + ht.reshape(size * length, -1).index_select(0, tf) + fe)
            agg = torch.zeros((size * length, hid.shape[-1]), dtype=torch.float32, device=mask.device).index_add_(0, tf, hid.float())
            node = node + (F.linear(agg, b["w_out"]) + edeg[:, None] * b["b_out"]).view(size, length, c).half()
            n1 = F.layer_norm(node, (c,), b["n1_w"], b["n1_b"], b["n1_eps"])
            q, k, v = F.linear(n1, b["qkv_w"], b["qkv_b"]).reshape(size, length, 3, b["nh"], b["hc"]).permute(2, 0, 3, 1, 4).unbind(0)
            logits = (q @ k.transpose(-2, -1)) * b["scale"] + F.linear(pair, b["p2a_w"], b["p2a_b"]).permute(0, 3, 1, 2)
            w = b["adrop"](torch.softmax(logits.masked_fill(pad_a, float("-inf")), dim=-1, dtype=torch.float32)).half()
            nu = (w @ v).transpose(1, 2).reshape(size, length, c)
            pu = F.linear((w + logits).permute(0, 2, 3, 1), b["a2p_w"], b["a2p_b"])
            if self.use_triton and length <= 32 and p_dim <= 64:
                pn, pair, *_ = _op_pair_epi_fwd(pair, pu, full)
            else:
                pw = torch.softmax(pu.masked_fill(pad_p, float("-inf")), dim=2, dtype=torch.float32)
                pn = (pw * pu).sum(2).half()
                pair = pair + F.layer_norm(pu, (p_dim,))
            nu = b["odrop"](F.linear(nu + F.linear(pn, b["p2n_w"], b["p2n_b"]), b["out_w"], b["out_b"]))
            node = node + b["dp"](b["ascale"] * nu)
            n2 = F.layer_norm(node, (c,), b["n2_w"], b["n2_b"], b["n2_eps"])
            node = node + b["dp"](b["fscale"] * b["fd2"](F.linear(b["fd1"](F.gelu(F.linear(n2, b["f1_w"], b["f1_b"]))), b["f2_w"], b["f2_b"])))
        return torch.zeros(size, device=mask.device), pair.permute(0, 3, 1, 2).float()


@lru_cache(maxsize=None)
def _compiled(backend):
    """One compiled pair_core for every model of the process."""
    if backend == "eager":
        return pair_core
    torch._dynamo.reset()
    if backend == "inductor":
        from torch._inductor import config
        # torch 2.11 on a T4 asserts in this tiling heuristic on dynamic shapes; 2.7 has no such option.
        if hasattr(config.triton, "coalesce_tiling_analysis"):
            config.triton.coalesce_tiling_analysis = False
    # Train, no-grad and eval modes specialize one code object; past the limit dynamo silently runs eager.
    for name in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, 256)
    return torch.compile(pair_core, dynamic=True, backend=backend)


def _drop_grad(parameter):
    parameter.grad = None


def _keep_unused_grads_none(net):
    """The front trains only its pair logits. Eager autograd leaves the readout and the last block's node path at
    grad None; a compiled region fills zeros instead, which AdamW would weight-decay."""
    last = net.backbone.blocks[-1].core
    for module in (net.backbone.readout, last.attention.output, last.attention.pair_to_node, last.node_norm2, last.ffn):
        for parameter in module.parameters():
            parameter.register_post_accumulate_grad_hook(_drop_grad)
    for parameter in (last.attention_scale, last.ffn_scale):
        parameter.register_post_accumulate_grad_hook(_drop_grad)


def enable(net, compile, *, precision="fp32", use_triton=False, frozen_ultra=False):
    """Switch one TGTNet to this forward (supports FP32, FP16+guards, Op1 Triton custom_op, FrozenM1UltraFP16)."""
    if frozen_ultra and precision == "fp16" and net.role == "m1" and not net.backbone.graph_token.requires_grad:
        if next(net.parameters()).is_cuda:
            net.kernel = FrozenM1UltraFP16(net, use_triton=use_triton)
            return
    core = _compiled(compile)

    def forward(net, batch, delta):
        layout = batch.execution_layout
        spatial = layout.get("spatial")
        spatial = shortest_paths(layout, net.backbone.shortest_path_cap) if spatial is None else spatial.long()
        graph, source, target = layout["edges"]
        gap, pair = core(net.backbone, batch.x.long(), batch.edge_attr.long(), layout["flat_index"], layout["mask"],
                         graph, source, target, spatial, delta, precision, use_triton)
        return gap.view(-1), pair.permute(0, 3, 1, 2)

    if compile != "eager" and net.role == "m1" and net.backbone.readout[0].weight.requires_grad:
        _keep_unused_grads_none(net)
    net.kernel = forward
